"""Still images for review: a contact sheet of a video and a poster frame of a clip."""

from __future__ import annotations

import subprocess
from pathlib import Path


def contact_sheet(
    ffmpeg: str, src: Path, duration: float, out: Path,
    count: int = 24, cols: int = 8, tile: tuple[int, int] = (224, 126),
) -> list[float] | None:
    """Grab `count` evenly spaced frames from src and tile them into one JPEG (cols wide).

    Returns the timestamp of each frame, or None if FFmpeg couldn't make the sheet.
    Each frame is fitted inside the tile with black bars, so any aspect ratio works.
    """
    if duration <= 0 or count < 1:
        return None
    rows = -(-count // cols)
    w, h = tile
    times = [round(min(duration - 0.4, (i + 0.5) * duration / count), 2) for i in range(count)]
    times = [max(0.0, t) for t in times]
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    for t in times:
        cmd += ["-ss", f"{t:.2f}", "-i", str(src)]  # fast keyframe seek per frame
    parts = [
        f"[{i}:v]trim=end_frame=1,setpts=PTS-STARTPTS,"
        f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
        f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,format=yuvj420p[f{i}]"
        for i in range(count)
    ]
    inputs = "".join(f"[f{i}]" for i in range(count))
    graph = ";".join(parts) + f";{inputs}concat=n={count}:v=1:a=0,tile={cols}x{rows}[out]"
    cmd += ["-filter_complex", graph, "-map", "[out]", "-frames:v", "1", "-q:v", "4", str(out)]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=180)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0 or not out.exists():
        out.unlink(missing_ok=True)
        return None
    return times


def poster(ffmpeg: str, clip: Path, at: float, out: Path, size: tuple[int, int] = (360, 640)) -> bool:
    """Save one frame of a vertical clip as a JPEG thumbnail."""
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-ss", f"{max(0.0, at):.2f}", "-i", str(clip), "-frames:v", "1",
        "-vf", f"scale={size[0]}:{size[1]}:force_original_aspect_ratio=decrease", "-q:v", "4", str(out),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and out.exists()
