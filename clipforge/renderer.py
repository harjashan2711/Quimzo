"""FFmpeg work: read the video length and render the 1080x1920 vertical clip.

Two layouts, chosen shot by shot (see framing.py):
- fill:  crop the source to 9:16 and follow the speaker's face (or the main action), full frame.
- blur:  the whole original, centred, on a blurred and zoomed copy of itself (the fallback when a
         crop would lose important content: groups, wide shots, slides).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import deque
from pathlib import Path

from . import ClipforgeError
from .timecodes import format_time

WIDTH, HEIGHT = 1080, 1920
LAST_RENDER: dict = {}      # facts about the latest render_vertical call: engine, seconds, smoothness of the crop
LAYOUTS = ("auto", "fill", "blur")
ANALYSIS_SHARE = 0.3   # the progress bar spends 0-30% on finding faces/shots, 30-100% on encoding

# Background: fill the 9:16 frame, blur it (at half size, which is much faster), scale back up.
# Foreground: fit the whole original inside the frame, centred on top.
SHARP_LOWRES = "unsharp=5:5:0.7:5:5:0"    # for sources below 1080p (they are enlarged more): a little stronger
SHARP_NORMAL = "unsharp=5:5:0.35:5:5:0"


def blur_layout(zoom: float = 1.0, low_res: bool = False) -> str:
    """Blurred background plus the whole original in front; zoom > 1 makes the front frame a little larger."""
    fg = f"[fg]scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos,setsar=1"
    if low_res:   # a small source enlarged to fill the frame: light sharpening after the Lanczos scaling
        fg += "," + SHARP_NORMAL
    if zoom > 1.001:   # the overlay below centres it, so the extra width is trimmed evenly at both sides
        fg += f",scale=trunc(iw*{zoom:.3f}/2)*2:trunc(ih*{zoom:.3f}/2)*2"
    return (
        f"[bg]scale={WIDTH // 2}:{HEIGHT // 2}:force_original_aspect_ratio=increase,"
        f"crop={WIDTH // 2}:{HEIGHT // 2},boxblur=20:2,scale={WIDTH}:{HEIGHT},setsar=1[bgb];"
        f"{fg}[fgs];"
        "[bgb][fgs]overlay=(W-w)/2:(H-h)/2"
    )


BLUR_LAYOUT = blur_layout(1.0)
# Fill: a 9:16 window whose size (zoom) and position are set frame by frame by sendcmd (crop.cmd),
# upscaled with Lanczos and lightly sharpened. The window is the full source height at zoom 1.0 and
# gets smaller (the picture bigger) for the zoomed wide shots.
FILL_CROP = (
    "sendcmd=f=crop.cmd,crop@q=w=trunc(ih*{wh0:.5f}*9/16/2)*2:h=trunc(ih*{wh0:.5f}/2)*2:"
    "x=iw*{x0:.5f}:y=ih*{y0:.5f},"
    f"scale={WIDTH}:{HEIGHT}:flags=lanczos,unsharp=5:5:0.35:5:5:0,setsar=1"
)
FILL_VERTICAL = (
    f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase:flags=lanczos,crop={WIDTH}:{HEIGHT},setsar=1"
)


def probe(ffprobe: str, path: Path) -> tuple[float | None, bool]:
    """Return (duration in seconds or None, has_video_stream). Raises if FFmpeg can't read the file."""
    cmd = [
        ffprobe, "-v", "error",
        "-show_entries", "format=duration:stream=codec_type",
        "-of", "default=noprint_wrappers=1",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if result.returncode != 0:
        raise ClipforgeError(
            f"FFmpeg can't read this file: {path}\n    {result.stderr.strip()[:300]}",
            "Make sure it's a real, complete video file (try opening it in a video player).",
        )
    duration = None
    has_video = False
    for line in result.stdout.splitlines():
        key, _, value = line.partition("=")
        if key == "duration":
            try:
                duration = float(value)
            except ValueError:
                pass
        elif key == "codec_type" and value == "video":
            has_video = True
    return duration, has_video


def progress_bar(done: float, total: float, lo: float = 0.0, hi: float = 1.0) -> str:
    """A text progress bar. lo/hi map this task into part of the bar (e.g. 0.3-1.0)."""
    frac = max(0.0, min(1.0, done / total)) if total > 0 else 0.0
    frac = lo + (hi - lo) * frac
    filled = int(frac * 30)
    return f"\r    [{'#' * filled}{'-' * (30 - filled)}] {frac * 100:5.1f}%  {format_time(done)} / {format_time(total)}"


def _plan_framing(ffmpeg: str, src: Path, start: float, duration: float, layout: str, prefer_fill: bool = True):
    """Run the shot/face analysis. Returns a Framing, or None for the plain blurred layout."""
    if layout == "blur":
        return None
    try:
        from . import framing
    except Exception as e:  # never fail a render because of the framing code
        print(f"    Note: fill-frame framing is unavailable ({e}); using the blurred layout.")
        return None

    ok, why = framing.available()
    if not ok:
        print(f"    Note: {why}")
        return None
    print("    Finding faces and shots for fill-frame framing")

    def show(f: float) -> None:
        sys.stdout.write(progress_bar(f * duration, duration, 0.0, ANALYSIS_SHARE))
        sys.stdout.flush()

    try:
        fr = framing.analyze(ffmpeg, src, start, duration, on_progress=show, prefer_fill=prefer_fill)
    except Exception as e:  # never fail a render because of the analysis
        sys.stdout.write("\n")
        print(f"    Note: framing analysis failed ({e}); using the blurred layout.")
        return None
    sys.stdout.write("\n")
    if layout == "fill":
        _force_fill(fr)
    print(f"    Framing: {fr.summary()}")
    for message in fr.warnings:
        print(f"    Warning: {message}")
    dump = os.environ.get("CLIPFORGE_FRAMING_DUMP")   # debugging aid: write the plan as JSON
    if dump:
        import json
        Path(dump).write_text(json.dumps({
            "fps": fr.fps, "crop_w": fr.crop_w, "src": [fr.src_w, fr.src_h], "warnings": fr.warnings,
            "shots": [vars(s) for s in fr.shots], "cuts": fr.debug.get("cuts", []),
            "offsets": fr.offsets, "tops": fr.tops, "heights": fr.heights,
            "samples": [{"i": s["i"], "faces": s["faces"]} for s in fr.debug.get("samples", [])],
            "subjects": {str(k): v for k, v in fr.debug.get("subjects", {}).items()},
        }), encoding="utf-8")
    return fr


def _force_fill(fr) -> None:
    """layout=fill: crop every shot, centring the ones that had no subject to follow."""
    centre = (1.0 - fr.crop_w) / 2
    for s in fr.shots:
        if s.mode != "fill":
            s.mode, s.reason = "fill", "forced"
    fr.offsets = [centre if o is None else o for o in fr.offsets]
    fr.tops = [0.0 if o is None else t for o, t in zip(fr.offsets, fr.tops)]


def _crop_commands(fr) -> tuple[str, tuple[float, float, float]]:
    """sendcmd lines that move and resize the crop window, and its first (x, y, height) position."""
    lines: list[str] = []
    i0 = next((i for i, o in enumerate(fr.offsets) if o is not None), None)
    first = ((fr.offsets[i0], fr.tops[i0], fr.heights[i0]) if i0 is not None
             else ((1.0 - fr.crop_w) / 2, 0.0, 1.0))
    last = None            # (x, y, height) last sent
    shot_starts = {round(s.start, 3) for s in fr.shots}
    half = 0.5 / fr.fps  # send each command half a frame early, so it never lands just after its frame
    for t, off, top, hh in zip(fr.times, fr.offsets, fr.tops, fr.heights):
        if off is None:
            last = None
            continue
        cur = (off, top, hh)
        if (last is None or abs(off - last[0]) > 0.0002 or abs(top - last[1]) > 0.0002
                or abs(hh - last[2]) > 0.0002 or round(t, 3) in shot_starts):
            at = f"{max(0.0, t - half):.4f}"
            # the size is set first, then the position (the crop's x/y are limits-checked against its size)
            lines.append(f"{at} crop@q w trunc(ih*{hh:.5f}*9/16/2)*2;")
            lines.append(f"{at} crop@q h trunc(ih*{hh:.5f}/2)*2;")
            lines.append(f"{at} crop@q x iw*{off:.5f};")
            lines.append(f"{at} crop@q y ih*{top:.5f};")
            last = cur
    return "\n".join(lines) + "\n", first


def _split_panels(shot) -> str:
    """Filter chain pieces that cut the two windows of a split shot out of [sp] and stack them (top, bottom)."""
    (xa, ya, wa, ha), (xb, yb, wb, hb) = shot.panels

    def crop(x, y, w, h):
        return (f"crop=w=trunc(iw*{w:.4f}/2)*2:h=trunc(ih*{h:.4f}/2)*2:x=iw*{x:.4f}:y=ih*{y:.4f},"
                f"scale={WIDTH}:{HEIGHT // 2}:flags=lanczos,unsharp=5:5:0.35:5:5:0,setsar=1")
    return crop(xa, ya, wa, ha), crop(xb, yb, wb, hb)


def _filter(fr, burn: str, zoom: float = 1.0, low_res: bool = False) -> str:
    """The FFmpeg filter graph for this clip. low_res: the source is below 1080p (stronger sharpening)."""
    graph = _filter_graph(fr, burn, zoom, low_res)
    return graph.replace(SHARP_NORMAL, SHARP_LOWRES) if low_res else graph


def _filter_graph(fr, burn: str, zoom: float, low_res: bool) -> str:
    fills = [s for s in fr.shots if s.mode == "fill"] if fr else []
    splits = [s for s in fr.shots if s.mode == "split" and s.panels] if fr else []
    if not fills and not splits:
        return f"[0:v]split=2[bg][fg];{blur_layout(zoom, low_res)}{burn},format=yuv420p[v]"
    if fills and not splits:
        vertical = fr.shots[0].reason == "vertical"
        x0, y0, wh0 = _crop_commands(fr)[1]
        if len(fills) == len(fr.shots):
            chain = FILL_VERTICAL if vertical else FILL_CROP.format(x0=x0, y0=y0, wh0=wh0)
            return f"[0:v]{chain}{burn},format=yuv420p[v]"
    # a mix of layouts: the blurred layout is the base; filled and split shots are laid over it while they last.
    # Each shot is tested against half-frame-shifted bounds so a frame sitting exactly on a cut can't fall between
    # two shots because of rounding.
    half = 0.5 / fr.fps
    n = 2 + (1 if fills else 0) + len(splits)
    tags = "[bg][fg]" + ("[fc]" if fills else "") + "".join(f"[sp{i}]" for i in range(len(splits)))
    graph = f"[0:v]split={n}{tags};{blur_layout(zoom, low_res)}[l0]"
    cur = "l0"
    if fills:
        x0, y0, wh0 = _crop_commands(fr)[1]
        enable = "+".join(f"between(t,{s.start - half:.4f},{s.end - half - 0.0001:.4f})" for s in fills)
        graph += f";[fc]{FILL_CROP.format(x0=x0, y0=y0, wh0=wh0)}[fl];[{cur}][fl]overlay=0:0:enable='{enable}'[l1]"
        cur = "l1"
    for i, s in enumerate(splits):
        top, bottom = _split_panels(s)
        nxt = f"s{i}"
        enable = f"between(t,{s.start - half:.4f},{s.end - half - 0.0001:.4f})"
        graph += (f";[sp{i}]split=2[spa{i}][spb{i}];[spa{i}]{top}[ta{i}];[spb{i}]{bottom}[tb{i}];"
                  f"[ta{i}][tb{i}]vstack[st{i}];[{cur}][st{i}]overlay=0:0:enable='{enable}'[{nxt}]")
        cur = nxt
    return graph + f";[{cur}]{burn.lstrip(',') or 'null'},format=yuv420p[v]"


# --------------------------------------------------------------------------- caption placement and blurred-layout size

BLUR_FG_ZOOM = 1.10        # the main frame in the blurred layout is this much bigger when nothing near the sides is lost
EDGE_BAND = 0.07           # faces or likely text this close to the left/right edge keep the frame at full width
MOUTH_WEIGHT, FACE_WEIGHT, TEXT_WEIGHT = 4.0, 0.3, 2.0


def _blur_zoom(scan_result: dict | None) -> float:
    """1.0 unless the scan clearly shows nothing important near the side edges (then BLUR_FG_ZOOM)."""
    if not scan_result:
        return 1.0
    aspect = scan_result["aspect"]
    if aspect < 0.7:      # (nearly) vertical sources already fill the frame
        return 1.0
    for s in scan_result["samples"]:
        for x, y, w, h in [*s["text"], *s["faces"]]:
            if x < EDGE_BAND or x + w > 1.0 - EDGE_BAND:
                return 1.0
    return BLUR_FG_ZOOM


def _to_output(box, t: float, fr, aspect: float, zoom: float) -> tuple[float, float, float, float]:
    """A box (fractions of the source frame) at time t, as (x0, y0, x1, y1) in 1080x1920 output pixels."""
    x, y, w, h = box
    i = None
    if fr is not None and getattr(fr, "shots", None):
        for s in fr.shots:
            if s.mode == "split" and s.panels and s.start <= t < s.end:
                cx, cy = x + w / 2, y + h / 2
                for k, (px, py, pw, ph) in enumerate(s.panels):
                    if px <= cx <= px + pw and py <= cy <= py + ph:
                        sx, sy = WIDTH / pw, (HEIGHT / 2) / ph
                        return ((x - px) * sx, k * HEIGHT / 2 + (y - py) * sy,
                                (x + w - px) * sx, k * HEIGHT / 2 + (y + h - py) * sy)
                return (0.0, 0.0, 0.0, 0.0)       # a face outside both panels is not on screen
    if fr is not None and fr.times:
        i = min(len(fr.times) - 1, max(0, int(round(t * fr.fps))))
    if i is not None and fr.offsets[i] is not None:      # a cropped (filled) shot
        wf, hf = fr.crop_w * fr.heights[i], fr.heights[i]
        ox, oy = fr.offsets[i], fr.tops[i]
        sx, sy = WIDTH / wf, HEIGHT / hf
        return ((x - ox) * sx, (y - oy) * sy, (x + w - ox) * sx, (y + h - oy) * sy)
    fit_w = WIDTH if aspect >= WIDTH / HEIGHT else HEIGHT * aspect       # the blurred layout's centred frame
    fit_h = fit_w / aspect
    z = zoom if aspect >= 0.7 else 1.0
    fw, fh = fit_w * z, fit_h * z
    return (WIDTH / 2 + (x - 0.5) * fw, HEIGHT / 2 + (y - 0.5) * fh,
            WIDTH / 2 + (x + w - 0.5) * fw, HEIGHT / 2 + (y + h - 0.5) * fh)


def _face_samples(scan_result: dict, fr, zoom: float) -> list:
    """[(t, [face boxes in output pixels])] for the whole clip, from the face scan."""
    aspect, out = scan_result["aspect"], []
    for s in scan_result["samples"]:
        faces = []
        for f in s["faces"]:
            if f[3] < 0.03:
                continue
            x0, y0, x1, y1 = _to_output(f, s["t"], fr, aspect, zoom)
            if x1 < 0 or x0 > WIDTH or y1 < 0 or y0 > HEIGHT:
                continue
            faces.append((x0, y0, x1, y1))
        out.append((s["t"], faces))
    return out


def _head_boxes(scan_result: dict | None, fr, zoom: float, t0: float, t1: float) -> list[tuple[float, float, float, float]]:
    """Every face seen between t0 and t1, as (x0, y0, x1, y1) boxes in 1080x1920 output pixels."""
    if not scan_result:
        return []
    aspect, boxes = scan_result["aspect"], []
    for s in scan_result["samples"]:
        if not (t0 - 0.3 <= s["t"] <= t1 + 0.3):
            continue
        for f in s["faces"]:
            if f[3] < 0.03:
                continue
            x0, y0, x1, y1 = _to_output(f, s["t"], fr, aspect, zoom)
            if x1 < 0 or x0 > WIDTH or y1 < 0 or y0 > HEIGHT:
                continue
            boxes.append((x0, y0, x1, y1))
    return boxes


def _caption_zones(scan_result: dict | None, fr, zoom: float, face_weight: float | None = None):
    """Build zones_for(t0, t1) for captions.reposition_ass: mouths, faces and persistent likely text."""
    if not scan_result:
        return lambda t0, t1: []
    aspect = scan_result["aspect"]
    samples = scan_result["samples"]
    # on-screen text only counts when the same line shows up in at least two samples (a lower third, a title)
    seen: dict[tuple[int, int, int], int] = {}
    for s in samples:
        for x, y, w, h in s["text"]:
            key = (round(x * 25), round(y * 25), round(w * 12))
            seen[key] = seen.get(key, 0) + 1

    def zones_for(t0: float, t1: float):
        zones = []
        for s in samples:
            if not (t0 - 0.3 <= s["t"] <= t1 + 0.3):
                continue
            for f in s["faces"]:
                if f[3] < 0.04:
                    continue
                x0, y0, x1, y1 = _to_output(f, s["t"], fr, aspect, zoom)
                if x1 < 0 or x0 > WIDTH or y1 < 0 or y0 > HEIGHT:
                    continue
                fh = y1 - y0
                zones.append((y0 + 0.60 * fh, y0 + 0.92 * fh, MOUTH_WEIGHT))   # the mouth sits about 70-85% down the face box
                zones.append((y0, y1, FACE_WEIGHT if face_weight is None else face_weight))
            for b in s["text"]:
                if seen.get((round(b[0] * 25), round(b[1] * 25), round(b[2] * 12)), 0) < 2:
                    continue
                x0, y0, x1, y1 = _to_output(b, s["t"], fr, aspect, zoom)
                if x1 < 0 or x0 > WIDTH or y1 < 0 or y0 > HEIGHT or y1 < HEIGHT * 0.45:
                    continue          # off screen, or in the upper half where captions never go
                zones.append((y0, y1, TEXT_WEIGHT))
        return zones

    return zones_for


def render_vertical(
    ffmpeg: str, src: Path, dst: Path, start: float, duration: float, captions: Path | None = None,
    layout: str = "auto", prefer_fill: bool = True, audio_filter: str | None = None,
    motion: str = "off", key_times: list | None = None, engine: str = "opencv", punch_style: str = "smooth",
    sentence_ends: list | None = None, render_fps: float = 0.0,
) -> None:
    """Cut [start, start+duration] from src and write a vertical MP4 to dst.

    captions: optional .ass subtitle file (timed from 0 = clip start) to burn into the video.
    layout:   "auto" (fill-frame where it works, blurred layout elsewhere), "fill" (always crop) or "blur".
    prefer_fill: with layout "auto", crop into wide shots of a person (1.25x-1.6x) and avoid the blurred
              layout for very short shots; only slides, crowds and shots with no subject stay blurred.
    audio_filter: optional FFmpeg -af chain for the sound (see audiofix.plan); default: the audio is copied as is.
    motion:   "off" (default here), "subtle" or "lively": slow push-in and key-word punch-ins on cropped shots (motion.py);
              key_times are the moments (seconds) of the key words; punch_style "smooth" or "cut" (motion.py),
              sentence_ends (seconds) are where the cut style cuts back.
    engine:   "opencv" (default): the subpixel engine (subpixel.py) draws every frame with exact float crops;
              "ffmpeg": the older FFmpeg crop filter (whole pixels), also the fallback if the new engine fails.
    """
    LAST_RENDER.clear()
    fr = _plan_framing(ffmpeg, src, start, duration, layout, prefer_fill)
    if fr is not None and motion and motion != "off":
        try:
            from . import motion as _motion
            st = _motion.apply(fr, key_times or [], motion, punch_style, sentence_ends)
            if st["pushed"] or st["punches"]:
                print(f"    Motion ({motion}): slow push-in on {st['pushed']} long shot(s), {st['punches']} punch-in(s) on key words")
        except Exception as e:      # never fail a render because of the zoom
            print(f"    Motion skipped ({type(e).__name__}).")
    # A light look at the clip (faces, likely on-screen text) decides how large the blurred layout's main frame
    # is and where the captions sit. If it can't run, the usual layout and caption position are used.
    uses_blur = fr is None or any(s.mode == "blur" for s in fr.shots)
    scan_result = None
    if captions is not None or uses_blur:
        try:
            from . import framing
            scan_result = framing.scan(ffmpeg, src, start, duration, hz=2.0)
        except Exception:
            scan_result = None
    zoom = _blur_zoom(scan_result) if uses_blur else 1.0
    if uses_blur and zoom > 1.0:
        print(f"    Blurred layout: main frame enlarged to {zoom * 100:.0f}% (nothing important near the sides)")
    elif uses_blur and scan_result:
        print("    Blurred layout: main frame kept at full width (possible text or a face near the sides)")
    low_res = False
    try:
        from . import framing as _fr
        src_h = fr.src_h if fr is not None and fr.src_h else _fr.source_size(ffmpeg, src)[1]
        low_res = 0 < src_h < 1080
    except Exception:
        pass
    if low_res:
        print(f"    Source is below 1080p: Lanczos scaling and light sharpening applied")
    tmp = dst.with_name(dst.stem + ".part.mp4")
    # FFmpeg filter arguments make Windows paths ("C:\...") awkward to escape, so run FFmpeg in a
    # scratch folder holding the subtitle file, the caption font and the crop commands, by plain name.
    work = Path(tempfile.mkdtemp(prefix="clipforge_render_"))
    burn = ""
    try:
        if captions is not None:
            shutil.copyfile(captions, work / "captions.ass")
            from . import placement
            fixed = False
            try:
                ass_text = (work / "captions.ass").read_text(encoding="utf-8")
                fixed = placement.is_fixed(ass_text)
                if fixed:                              # presets: one position for the whole clip, never moved per caption
                    events = placement.parse_events(ass_text)
                    if events and scan_result:
                        mouths = placement.mouth_samples(_face_samples(scan_result, fr, zoom), duration)
                        y, note = placement.choose(events, mouths, placement.default_y(events))
                        (work / "captions.ass").write_text(placement.apply(ass_text, y), encoding="utf-8")
                        print(f"    {note}")
                    elif events:
                        print(f"    Captions: one fixed place for the whole clip (y={placement.default_y(events)}); "
                              "the face check wasn't available, so the usual place is kept")
            except Exception:
                pass   # keep the usual caption position
            try:
                from .captions import reposition_ass
                if fixed:
                    raise RuntimeError("fixed placement: captions are never moved per caption")
                strict = "Quimzo-FaceStrict: 1" in (work / "captions.ass").read_text(encoding="utf-8")
                moved = reposition_ass(work / "captions.ass",
                                       _caption_zones(scan_result, fr, zoom, MOUTH_WEIGHT if strict else None))
                if moved:
                    print(f"    Captions: moved {moved} caption(s) away from a face or on-screen text")
            except Exception:
                pass   # keep the usual caption position
            try:
                from .captions import HOOK_SECONDS, place_hook_title
                note = place_hook_title(work / "captions.ass", _head_boxes(scan_result, fr, zoom, 0.0, HOOK_SECONDS))
                if note:
                    print(f"    {note}")
            except Exception:
                pass   # keep the title where it is
            from .captions import FONT_FILE
            fonts = work / "fonts"
            fonts.mkdir()
            for font in sorted(FONT_FILE.parent.glob("*")):      # every bundled font (the presets use more than one)
                if font.suffix.lower() in (".ttf", ".otf"):
                    shutil.copyfile(font, fonts / font.name)
            burn = ",ass=captions.ass:fontsdir=fonts"
        lo = ANALYSIS_SHARE if fr is not None else 0.0
        has_fill = fr is not None and any(s.mode == "fill" for s in fr.shots) and fr.shots[0].reason != "vertical"
        done = False
        if engine == "opencv" and has_fill:
            try:
                from . import subpixel
                stats = subpixel.render(ffmpeg, src, tmp, start, duration, fr, zoom, burn, work, audio_filter,
                                        SHARP_LOWRES if low_res else SHARP_NORMAL, lo, render_fps)
                print(f"    Render engine: opencv (exact float crops), {stats['frames']} frames at {stats['fps']:g} fps in {stats['seconds']}s")
                LAST_RENDER.update(engine="opencv", seconds=stats["seconds"], fps=stats["fps"], smoothness=stats.get("smoothness"))
                done = True
            except Exception as e:
                print(f"    The subpixel engine failed ({str(e)[:160]}); using the FFmpeg crop engine instead.")
        if not done:
            if has_fill:
                (work / "crop.cmd").write_text(_crop_commands(fr)[0], encoding="utf-8")
            t_run = __import__("time").monotonic()
            _run_ffmpeg(ffmpeg, src, tmp, start, duration, _filter(fr, burn, zoom, low_res), work, lo, audio_filter)
            LAST_RENDER.update(engine="ffmpeg", seconds=round(__import__("time").monotonic() - t_run, 1))
            if has_fill:
                try:
                    from . import subpixel
                    w_, h_ = fr.src_w or 1280, fr.src_h or 720
                    win = subpixel.ffmpeg_windows(fr, w_, h_)
                    LAST_RENDER["smoothness"] = subpixel.smoothness(win["x"], win["y"], win["h"], win["kind"],
                                                                    subpixel._shot_ids(fr, len(win["kind"])), fr.fps)
                except Exception:
                    pass
    finally:
        shutil.rmtree(work, ignore_errors=True)
    tmp.replace(dst)


def _run_ffmpeg(ffmpeg: str, src: Path, tmp: Path, start: float, duration: float, graph: str,
                cwd: Path, lo: float, audio_filter: str | None = None) -> None:
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostats", "-nostdin", "-y",
        "-ss", f"{start:.3f}", "-i", str(src.resolve()), "-t", f"{duration:.3f}",
        "-filter_complex", graph,
        "-map", "[v]", "-map", "0:a?",
        *(["-af", audio_filter] if audio_filter else []),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
        "-c:a", "aac", "-b:a", "160k",
        "-movflags", "+faststart",
        "-progress", "pipe:1",
        str(tmp.resolve()),
    ]

    stderr_tail: deque[str] = deque(maxlen=20)
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace", cwd=str(cwd)
    )

    def read_stderr() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            if line.strip():
                stderr_tail.append(line.rstrip())

    reader = threading.Thread(target=read_stderr, daemon=True)
    reader.start()
    shown = 0.0
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            key, _, value = line.strip().partition("=")
            if key == "out_time_us" and value.isdigit():  # microseconds of output written so far
                done = int(value) / 1_000_000
                if done > shown:  # FFmpeg's timestamp can jitter; only move forward
                    shown = done
                    sys.stdout.write(progress_bar(min(done, duration), duration, lo, 1.0))
                    sys.stdout.flush()
        proc.wait()
        reader.join(timeout=5)
    except KeyboardInterrupt:
        proc.kill()
        proc.wait()
        tmp.unlink(missing_ok=True)
        raise

    if proc.returncode != 0 or not tmp.exists():
        sys.stdout.write("\n")
        tmp.unlink(missing_ok=True)
        details = "\n    ".join(stderr_tail) or "(no details from FFmpeg)"
        raise ClipforgeError(f"FFmpeg failed while rendering the clip.\n    {details}")

    sys.stdout.write(progress_bar(duration, duration, lo, 1.0) + "\n")
