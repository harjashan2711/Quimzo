"""Small audio measurements with FFmpeg and plain Python (no extra packages).

energy_profile() gives loudness per 50 ms window, which pacing (quiet gaps), audio clean-up (noise floor) and
ranking (speech energy, laughter/applause) all use.
"""

from __future__ import annotations

import math
import subprocess
from array import array
from pathlib import Path

RATE = 8000
WINDOW = 0.05          # seconds per energy window
FLOOR_DB = -90.0


def energy_profile(ffmpeg: str, src: Path, start: float, duration: float) -> list[float] | None:
    """RMS level in dBFS for every WINDOW seconds of [start, start+duration]; None if there's no audio."""
    cmd = [ffmpeg, "-v", "error", "-nostdin", "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{duration:.3f}",
           "-vn", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"]
    try:
        raw = subprocess.run(cmd, capture_output=True, timeout=300).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    n = int(RATE * WINDOW)
    if len(raw) < 2 * n:
        return None
    samples = array("h")
    samples.frombytes(raw[: len(raw) // 2 * 2])
    out = []
    for i in range(0, len(samples) - n + 1, n):
        chunk = samples[i:i + n]
        ms = sum(x * x for x in chunk) / n
        out.append(10 * math.log10(ms / 32768.0 ** 2) if ms > 0 else FLOOR_DB)
    return out


def percentile(values: list[float], p: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))] if s else FLOOR_DB


def levels(profile: list[float]) -> dict:
    """Noise floor (10th percentile), speech level (90th percentile) and their distance, in dB."""
    floor, speech = percentile(profile, 0.10), percentile(profile, 0.90)
    return {"floor_db": round(floor, 1), "speech_db": round(speech, 1), "snr_db": round(speech - floor, 1)}


def window_slice(profile: list[float], t0: float, t1: float) -> list[float]:
    a, b = max(0, int(t0 / WINDOW)), max(0, int(math.ceil(t1 / WINDOW)))
    return profile[a:b]
