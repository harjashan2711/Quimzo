"""Command-line entry point: parses arguments and runs the steps in order."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

from . import ClipforgeError, __version__
from .checks import find_tools, install_hint, print_report
from .downloader import download
from .renderer import probe, render_vertical
from .timecodes import filename_label, format_time, parse_time

EXAMPLES = """examples:
  python -m clipforge "https://www.youtube.com/watch?v=VIDEO_ID" 1:05 1:35
  python -m clipforge "C:\\Videos\\talk.mp4" 0:30 1:00
  python -m clipforge "C:\\Videos\\talk.mp4" 0:30 1:00 --captions
  python -m clipforge --check
  python -m clipforge auto "https://www.youtube.com/watch?v=VIDEO_ID" --clips 3   (see: auto --help)
"""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="clipforge",
        description="Cut a clip from a video URL or local file and make it a 1080x1920 vertical video "
        "that fills the frame and follows the speaker.",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("source", nargs="?", help="video URL (http/https) or path to a local video file")
    p.add_argument("start", nargs="?", help="clip start: seconds, MM:SS or HH:MM:SS")
    p.add_argument("end", nargs="?", help="clip end: seconds, MM:SS or HH:MM:SS")
    p.add_argument("-o", "--output-dir", default="outputs", help="where to save the result (default: ./outputs)")
    p.add_argument(
        "--captions", action="store_true",
        help="transcribe the clip locally (faster-whisper) and burn captions into the video",
    )
    p.add_argument(
        "--layout", choices=["auto", "fill", "blur"], default="auto",
        help="auto: fill the frame and follow the speaker, with the blurred layout for groups and wide "
        "shots (default); fill: always crop; blur: always the whole picture on a blurred background",
    )
    p.add_argument(
        "--prefer-fill", action=argparse.BooleanOptionalAction, default=True,
        help="with --layout auto: crop into wide shots of a person (1.25x-1.6x) and avoid the blurred layout "
        "for very short shots, so it's used only for slides, crowds and shots with no subject "
        "(default: on; --no-prefer-fill goes back to the stricter rules)",
    )
    p.add_argument(
        "--highlight", choices=["pink", "cobalt"], default="pink",
        help="colour of the word being spoken in captions (default: pink)",
    )
    p.add_argument(
        "--caption-style", default="F", choices=["F", "E", "A", "classic", "compact", "editorial", "clean"],
        help="caption look: F compact bold (default), E editorial, A clean at 55%% size, classic = the older large style",
    )
    p.add_argument(
        "--language", metavar="CODE", default=None,
        help="spoken language for captions, e.g. en (default: detect it)",
    )
    p.add_argument("--check", action="store_true", help="only check that FFmpeg and yt-dlp are installed")
    p.add_argument("--version", action="version", version=f"clipforge {__version__}")
    return p


def step(n: int, total: int, text: str) -> None:
    print(f"\n[{n}/{total}] {text}")


def safe_stem(name: str) -> str:
    stem = re.sub(r"[^\w\-]+", "_", name).strip("_")
    return stem[:60] or "clip"


def unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    i = 2
    while (candidate := path.with_name(f"{path.stem}_{i}{path.suffix}")).exists():
        i += 1
    return candidate


def write_result(data: dict) -> None:
    """If CLIPFORGE_RESULT_FILE is set (the web app does this), save a JSON summary of the outputs there."""
    target = os.environ.get("CLIPFORGE_RESULT_FILE")
    if target:
        Path(target).write_text(json.dumps(data, indent=2), encoding="utf-8")


def pretty_title(stem: str) -> str:
    """'Beat_Professional_Athlete_Win_100_000' -> 'Beat Professional Athlete Win 100 000'."""
    return re.sub(r"\s+", " ", stem.replace("_", " ")).strip() or "Untitled video"


def run(args: argparse.Namespace) -> tuple[Path, str]:
    total = 5 if args.captions else 4
    is_url = bool(re.match(r"^https?://", args.source.strip(), re.IGNORECASE))

    start = parse_time(args.start, "start time")
    end = parse_time(args.end, "end time")
    if end <= start:
        raise ClipforgeError(
            f"End time ({format_time(end)}) must be after start time ({format_time(start)})."
        )
    duration = end - start
    if args.captions:
        from .captions import require_faster_whisper
        require_faster_whisper()  # fail fast, before any download
    print(f"clipforge {__version__}: clip {format_time(start)} -> {format_time(end)} ({duration:g}s)")

    # 1. Tools
    step(1, total, "Checking tools")
    tools = find_tools()
    missing = [name for name, found in [("ffmpeg", tools.ffmpeg), ("ffprobe", tools.ffprobe)] if not found]
    if is_url and not tools.ytdlp:
        missing.append("yt-dlp")
    if missing:
        hints = "\n    ".join(install_hint(m) for m in dict.fromkeys(
            "ffmpeg" if m == "ffprobe" else m for m in missing))
        raise ClipforgeError(f"Missing required tool(s): {', '.join(missing)}", hints)
    print("    FFmpeg: ok" + ("   yt-dlp: ok" if is_url else ""))

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    workdir: Path | None = None
    capdir: Path | None = None

    try:
        # 2. Source
        if is_url:
            step(2, total, "Downloading with yt-dlp")
            workdir = Path(tempfile.mkdtemp(prefix=".download_", dir=out_dir))
            src, trimmed = download(tools.ytdlp, tools.ffmpeg, args.source.strip(), start, end, workdir)
            print(f"    Downloaded: {src.name}")
            stem = re.sub(r"_?\[[^\]]*\]$", "", src.stem)  # drop the "[video id]" part
            cut_start = 0.0 if trimmed else start
        else:
            step(2, total, "Checking local file")
            src = Path(args.source.strip().strip('"')).expanduser()
            if not src.exists():
                raise ClipforgeError(f"File not found: {src}", "Check the path. Put it in quotes if it contains spaces.")
            if not src.is_file():
                raise ClipforgeError(f"Not a file: {src}")
            if src.suffix.lower() != ".mp4":
                print(f"    Note: '{src.suffix}' isn't .mp4; trying anyway since FFmpeg reads most formats.")
            stem = src.stem
            cut_start = start

        length, has_video = probe(tools.ffprobe, src)
        if not has_video:
            raise ClipforgeError(f"No video stream found in {src.name}.")
        if length is not None:
            print(f"    Source length: {format_time(length)}")
            if cut_start >= length:
                raise ClipforgeError(
                    f"Start time {format_time(start)} is past the end of the video ({format_time(length)})."
                )
            if cut_start + duration > length + 0.5:
                print(f"    Note: end time is past the end of the video; clip will stop at {format_time(length)}.")
                duration = length - cut_start

        n = 3
        ass_file: Path | None = None
        caption_lines: list = []
        if args.captions:
            step(n, total, "Transcribing speech for captions")
            ass_file, caption_lines = make_captions(tools.ffmpeg, src, cut_start, duration, args.highlight, args.language,
                                                  getattr(args, "caption_style", "F"))
            n += 1
            if ass_file is not None:
                capdir = ass_file.parent

        # Render
        label = "Rendering 1080x1920 vertical video" + (" with captions" if ass_file else "")
        step(n, total, label)
        suffix = "_vertical_captions.mp4" if ass_file else "_vertical.mp4"
        dst = unique_path(out_dir / f"{safe_stem(stem)}_{filename_label(start)}-{filename_label(end)}{suffix}")
        render_vertical(tools.ffmpeg, src, dst, cut_start, duration, captions=ass_file, layout=args.layout,
                        prefer_fill=args.prefer_fill)
    finally:
        for d in (workdir, capdir):
            if d is not None:
                shutil.rmtree(d, ignore_errors=True)

    step(total, total, "Done")
    size_mb = dst.stat().st_size / 1_048_576
    print(f"    Saved: {dst}  ({size_mb:.1f} MB)")
    return dst, stem, caption_lines


def make_captions(ffmpeg: str, src: Path, start: float, duration: float, highlight: str = "pink", language: str | None = None,
                  style: str = "F") -> tuple[Path | None, list]:
    """Transcribe the clip and write a caption file.

    Returns (caption file, [[start, end, text], ...]); (None, []) (and says so) if there's no speech.
    """
    from .captions import extract_audio, transcribe, write_clip_captions

    capdir = Path(tempfile.mkdtemp(prefix="clipforge_captions_"))
    keep = False
    try:
        wav = capdir / "audio.wav"
        if not extract_audio(ffmpeg, src, start, duration, wav):
            print("    This clip has no audio track, so there's nothing to caption.")
            print("    Continuing without captions.")
            return None, []
        words, language = transcribe(wav, duration, language)
        if not words:
            print("    No speech detected in this clip. Continuing without captions.")
            return None, []
        ass_file = capdir / "captions.ass"
        lines = write_clip_captions(words, 0.0, duration, ass_file, highlight, style=style)
        if not lines:
            print("    No usable captions in this clip. Continuing without captions.")
            return None, []
        keep = True
        print(f"    Found {len(words)} words ({language}) -> {len(lines)} captions")
        preview = " | ".join(c[2] for c in lines[:6])
        print(f"    Preview: {preview}{' | ...' if len(lines) > 6 else ''}")
        return ass_file, lines
    finally:
        if not keep:
            shutil.rmtree(capdir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    # Avoid crashes when printing odd characters on Windows consoles.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except AttributeError:
            pass

    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "auto":
        from .autoclip import main_auto
        return main_auto(argv[1:])
    if argv and argv[0] == "web":
        from .web.server import main_web
        return main_web(argv[1:])

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.check:
        print("Checking tools:")
        ok = print_report(find_tools())
        print("\nAll set." if ok else "\nInstall the missing tools above, then reopen your terminal.")
        return 0 if ok else 1

    if not (args.source and args.start and args.end):
        parser.print_usage()
        print("\nerror: please give a source, a start time and an end time (or use --check).", file=sys.stderr)
        return 2

    try:
        dst, stem, caption_lines = run(args)
        write_result({
            "mode": "manual",
            "source_title": pretty_title(stem),
            "folder": str(dst.parent),
            "clips": [{
                "file": str(dst),
                "start": parse_time(args.start),
                "end": parse_time(args.end),
                "captions": "_captions" in dst.stem,
                "caption_lines": caption_lines,
            }],
        })
        return 0
    except ClipforgeError as e:
        sys.stdout.flush()
        print(f"\nError: {e.message}", file=sys.stderr)
        if e.hint:
            print(f"    {e.hint}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130
