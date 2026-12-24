"""Download a clip with yt-dlp, fetching only the requested time range when possible."""

from __future__ import annotations

import re
import subprocess
import sys
from collections import deque
from pathlib import Path

from . import ClipforgeError

# Messages from yt-dlp that mean "you don't have access". We stop and explain;
# clipforge never tries to get around logins, paywalls, DRM or other restrictions.
ACCESS_PATTERNS = [
    "sign in to confirm",
    "sign in to view",
    "login required",
    "log in",
    "private video",
    "members-only",
    "join this channel",
    "requires payment",
    "premium",
    "paywall",
    "drm",
    "age-restricted",
    "confirm your age",
    "not available in your country",
    "geo restricted",
    "use --cookies",
    "http error 401",
    "http error 403",
]

FFMPEG_TIME = re.compile(r"time=(\d+:\d\d:\d\d(?:\.\d+)?)")
VIDEO_EXTS ={".mp4", ".mkv", ".webm", ".mov", ".m4v"}
FORMAT = "bv*[height<=1080]+ba/b[height<=1080]/bv*+ba/b"


def _run_ytdlp(cmd: list[str]) -> tuple[int, list[str]]:
    """Run yt-dlp, show its progress on one line, return (exit code, last output lines)."""
    tail: deque[str] = deque(maxlen=40)
    on_progress_line = False
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if not line:
                continue
            tail.append(line)
            stripped = line.strip()
            ffmpeg_time = FFMPEG_TIME.search(stripped) if stripped.startswith("frame=") else None
            if line.startswith("[download]") and "%" in line:
                progress = line
            elif ffmpeg_time:  # yt-dlp uses FFmpeg for time-range downloads
                progress = f"[download] section: {ffmpeg_time.group(1)} downloaded"
            else:
                progress = None

            if progress:
                sys.stdout.write("\r    " + progress[:110].ljust(110))
                on_progress_line = True
            elif not _worth_showing(line):
                continue  # FFmpeg's internal chatter (kept in `tail` for error messages)
            else:
                if on_progress_line:
                    sys.stdout.write("\n")
                    on_progress_line = False
                sys.stdout.write("    " + line + "\n")
            sys.stdout.flush()
        proc.wait()
    except KeyboardInterrupt:
        proc.kill()
        proc.wait()
        raise
    if on_progress_line:
        sys.stdout.write("\n")
    return proc.returncode, list(tail)


def _worth_showing(line: str) -> bool:
    """yt-dlp's own messages look like '[youtube] ...', 'WARNING: ...', 'ERROR: ...'."""
    if line.startswith(("WARNING:", "ERROR:")):
        return True
    return bool(re.match(r"^\[[A-Za-z][\w:]*\] ", line)) and " @ " not in line.split("]")[0]


def _access_problem(lines: list[str]) -> bool:
    text = "\n".join(lines).lower()
    return any(p in text for p in ACCESS_PATTERNS)


def _error_lines(lines: list[str]) -> str:
    errors = [l for l in lines if "ERROR" in l]
    return "\n    ".join(errors[-3:] or lines[-3:])


def _find_output(workdir: Path) -> Path | None:
    files = [
        p for p in workdir.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS and ".part" not in p.name
    ]
    return max(files, key=lambda p: p.stat().st_size) if files else None


def _base_cmd(ytdlp: list[str], ffmpeg: str, workdir: Path) -> list[str]:
    return [
        *ytdlp,
        "--no-playlist",
        "--newline",
        "--no-part",
        "--restrict-filenames",
        "--ffmpeg-location", ffmpeg,
        "-f", FORMAT,
        "--merge-output-format", "mp4",
        "-o", str(workdir / "%(title).60B [%(id)s].%(ext)s"),
    ]


def download(
    ytdlp: list[str], ffmpeg: str, url: str, start: float, end: float, workdir: Path
) -> tuple[Path, bool]:
    """Download the video into workdir.

    Returns (path, already_trimmed). already_trimmed is True when yt-dlp fetched
    just the requested range; False when we had to fall back to the full video.
    """
    base = _base_cmd(ytdlp, ffmpeg, workdir)

    # Attempt 1: only the requested section (fast, small download).
    print(f"    Downloading only {start:g}s to {end:g}s ...")
    section_cmd = [*base, "--download-sections", f"*{start}-{end}", "--force-keyframes-at-cuts", url]
    code, lines = _run_ytdlp(section_cmd)
    if code == 0 and (path := _find_output(workdir)):
        return path, True

    if _access_problem(lines):
        raise ClipforgeError(
            "This video can't be downloaded without signing in or special access.\n    "
            + _error_lines(lines),
            "clipforge does not bypass logins, paywalls or access restrictions. "
            "Use a publicly available video, or download one you own/have rights to and pass the local file instead.",
        )

    # Attempt 2: some sites don't support partial downloads -> grab the whole video, trim later.
    print("    Partial download didn't work for this site; downloading the full video instead ...")
    return download_full(ytdlp, ffmpeg, url, workdir), False


def download_full(ytdlp: list[str], ffmpeg: str, url: str, workdir: Path) -> Path:
    """Download the whole video (up to 1080p) into workdir and return its path."""
    for leftover in workdir.iterdir():
        if leftover.is_file():
            leftover.unlink()
    code, lines = _run_ytdlp([*_base_cmd(ytdlp, ffmpeg, workdir), url])
    if code == 0 and (path := _find_output(workdir)):
        return path

    if _access_problem(lines):
        raise ClipforgeError(
            "This video requires signing in or special access.\n    " + _error_lines(lines),
            "clipforge does not bypass logins, paywalls or access restrictions.",
        )
    raise ClipforgeError(
        "yt-dlp could not download this URL.\n    " + _error_lines(lines),
        "Check the URL in a browser. If the site changed recently, update yt-dlp:  "
        f'"{sys.executable}" -m pip install -U yt-dlp',
    )
