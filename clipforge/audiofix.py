"""Audio clean-up for Shorts: optional light noise reduction, then two-pass loudness normalisation.

Only FFmpeg's built-in filters are used. plan() measures the clip and returns the exact -af chain for the render;
nothing is guessed: when the audio can't be measured, the clip keeps its original sound.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from . import audiolevel

TARGET_LUFS = -14.0
TARGET_TP = -2.0          # asked for -1.5 dB: compression and the AAC encode add up to ~0.4 dB, so aim lower
TARGET_LRA = 11.0
# Noise reduction runs only when the recording is noisy: a high noise floor AND speech not far above it.
# A clean recording is left alone because denoising it makes the voice sound thin and robotic.
NOISY_FLOOR_DB = -45.0     # noise floor (10th percentile of 50 ms levels) louder than this ...
CLEAN_SNR_DB = 28.0        # ... and speech less than this far above it = clearly noisy
DENOISE_AMOUNT_DB = 10     # afftdn noise reduction in dB (light), used only when noise is clearly present
HIGHPASS_HZ = 60
# Gentle voice EQ and light compression (off with --no-voice-eq): a rumble cut, a little less mud, a little presence,
# and 2.5:1 compression above about -21 dBFS so quiet and loud words come out even. Loudness is normalised afterwards.
VOICE_EQ = ("highpass=f=80,equalizer=f=250:t=q:w=1.2:g=-1.5,equalizer=f=3200:t=q:w=1.0:g=2.5,"
            "acompressor=threshold=0.09:ratio=2.5:attack=8:release=140:makeup=1.2")


def _run(ffmpeg: str, src: Path, start: float, duration: float, af: str, timeout: int = 600) -> str | None:
    cmd = [ffmpeg, "-hide_banner", "-nostats", "-nostdin", "-ss", f"{start:.3f}", "-i", str(src), "-t",
           f"{duration:.3f}", "-vn", "-af", af, "-f", "null", "-"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stderr if r.returncode == 0 else None


def measure_loudnorm(ffmpeg: str, src: Path, start: float, duration: float, pre: str = "") -> dict | None:
    """Pass 1 of loudnorm: the clip's loudness numbers (after the filters in `pre`, if any)."""
    af = (pre + "," if pre else "") + f"loudnorm=I={TARGET_LUFS}:TP={TARGET_TP}:LRA={TARGET_LRA}:print_format=json"
    text = _run(ffmpeg, src, start, duration, af)
    if not text:
        return None
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", text, re.S)
    if not m:
        return None
    try:
        raw = json.loads(m.group(0))
        vals = {k: float(raw[k]) for k in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")}
    except (ValueError, KeyError):
        return None
    if vals["input_i"] < -70:          # silence: nothing to normalise
        return None
    return vals


def noise_filter(levels: dict | None) -> str:
    """The light noise-reduction chain for a noisy clip, or '' when the audio is clean (or unknown)."""
    if not levels:
        return ""
    if levels["floor_db"] > NOISY_FLOOR_DB and levels["snr_db"] < CLEAN_SNR_DB:
        nf = max(-80.0, min(-20.0, levels["floor_db"]))
        return f"highpass=f={HIGHPASS_HZ},afftdn=nr={DENOISE_AMOUNT_DB}:nf={nf:.0f}"
    return ""


def loudness_of(ffmpeg: str, path: Path) -> dict | None:
    """Integrated loudness (LUFS) and true peak (dBTP) of a finished file."""
    cmd = [ffmpeg, "-hide_banner", "-nostats", "-nostdin", "-i", str(path), "-vn", "-af", "ebur128=peak=true",
           "-f", "null", "-"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=300)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0 or "Summary:" not in r.stderr:
        return None
    tail = r.stderr.split("Summary:")[-1]
    lufs = re.search(r"\n\s*I:\s*(-?[\d.]+)\s*LUFS", tail)
    peak = re.search(r"True peak:\s*\n\s*Peak:\s*(-?[\d.]+)\s*dBFS", tail)
    if not lufs:
        return None
    return {"lufs": float(lufs.group(1)), "true_peak": float(peak.group(1)) if peak else None}


def plan(ffmpeg: str, src: Path, start: float, duration: float, voice_eq: bool = True) -> dict | None:
    """Measure the clip and build its audio filter. Returns None when there is no usable audio.

    {"filter": "-af chain", "denoise": bool, "levels": {...}, "before": {"lufs", "true_peak"}}"""
    try:
        profile = audiolevel.energy_profile(ffmpeg, src, start, duration)
        if not profile:
            return None
        lv = audiolevel.levels(profile)
        denoise = noise_filter(lv)
        pre = ",".join(x for x in (denoise, VOICE_EQ if voice_eq else "") if x)
        first = measure_loudnorm(ffmpeg, src, start, duration, pre)   # measured after noise reduction, EQ and compression
        if not first:
            return None
        norm = (f"loudnorm=I={TARGET_LUFS}:TP={TARGET_TP}:LRA={TARGET_LRA}:measured_I={first['input_i']}"
                f":measured_TP={first['input_tp']}:measured_LRA={first['input_lra']}"
                f":measured_thresh={first['input_thresh']}:offset={first['target_offset']}:linear=true")
        chain = (pre + "," if pre else "") + norm
        orig = first if not pre else (measure_loudnorm(ffmpeg, src, start, duration) or first)
        return {"filter": chain, "denoise": bool(denoise), "voice_eq": voice_eq, "levels": lv,
                "before": {"lufs": orig["input_i"], "true_peak": orig["input_tp"]}}
    except Exception:
        return None
