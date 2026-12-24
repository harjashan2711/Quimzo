"""The subpixel render engine: crops, zooms and lays out every frame with exact (float) positions and sizes.

FFmpeg's crop filter works in whole pixels and its width/height are rounded to even numbers, so on a 720p source a
slowly changing crop moves in 2-pixel steps that are then enlarged about 2.7x: every step is a visible jump. Here each
source frame is read through FFmpeg (raw frames), warped with cv2.warpAffine using the exact float window of that frame
(no rounding anywhere) and sent as raw 1080x1920 frames to a second FFmpeg that adds the captions, the audio and the
encode. The blurred layout and the split screen are drawn here as well, so one clip can mix all three.

frame_plan() turns the framing result (per-frame window as fractions of the source) into one entry per output frame;
it also smooths the window centre a little inside each shot (never across a cut), which removes the small kinks left
where the 10 samples/second of the face tracker were joined.
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

OUT_W, OUT_H = 1080, 1920
POS_SIGMA = 0.20            # seconds: extra smoothing of the window centre inside a shot (never across a cut)
DECODE_MAX_W = 2560         # sources wider than this are read at this width (memory and speed)
BLUR_SIGMA = 16.0           # the blurred background (the old layout used boxblur 20 x 2 passes)
INTERP = os.environ.get("CLIPFORGE_INTERP", "cubic")   # "cubic" (default), "lanczos" (a little sharper, 4x slower) or "linear" (fastest, softer)


def _gauss(values: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.3 or len(values) < 4:
        return values
    r = int(3 * sigma) + 1
    x = np.arange(-r, r + 1)
    k = np.exp(-(x ** 2) / (2 * sigma ** 2))
    k /= k.sum()
    return np.convolve(np.pad(values, r, mode="edge"), k, mode="same")[r:-r]


def _shot_ids(fr, n: int) -> np.ndarray:
    ids = np.zeros(n, dtype=int)
    for k, s in enumerate(fr.shots):
        a, b = int(round(s.start * fr.fps)), int(round(s.end * fr.fps))
        ids[a:b] = k
    return ids


def frame_plan(fr, frame_w: int, frame_h: int) -> dict:
    """Per output frame the exact window, in pixels of the decoded frame.

    Returns {"kind": array of 0 blur / 1 fill / 2 split, "x","y","h": float arrays (window top-left and height; the
    width is h*9/16), "panels": {frame index: ((x,y,w,h), (x,y,w,h))} for split frames}."""
    n = len(fr.times)
    kind = np.zeros(n, dtype=np.int8)
    x, y, h = np.zeros(n), np.zeros(n), np.zeros(n)
    cx, cy = np.zeros(n), np.zeros(n)
    for i in range(n):
        off, top, hh = fr.offsets[i], fr.tops[i], fr.heights[i]
        if off is None:
            continue
        kind[i] = 1
        hp = hh * frame_h
        wp = hp * 9 / 16
        h[i] = hp
        cx[i] = off * frame_w + wp / 2
        cy[i] = top * frame_h + hp / 2
    ids = _shot_ids(fr, n)
    i = 0
    while i < n:                                  # smooth the centre inside each run of filled frames of one shot
        if kind[i] != 1:
            i += 1
            continue
        j = i
        while j < n and kind[j] == 1 and ids[j] == ids[i]:
            j += 1
        cx[i:j] = _gauss(cx[i:j], POS_SIGMA * fr.fps)
        cy[i:j] = _gauss(cy[i:j], POS_SIGMA * fr.fps)
        i = j
    wp = h * 9 / 16
    x = np.clip(cx - wp / 2, 0.0, np.maximum(0.0, frame_w - wp))
    y = np.clip(cy - h / 2, 0.0, np.maximum(0.0, frame_h - h))
    panels = {}
    for s in fr.shots:
        if s.mode == "split" and s.panels:
            a, b = int(round(s.start * fr.fps)), int(round(s.end * fr.fps))
            for k in range(a, min(b, n)):
                if kind[k] == 0:
                    kind[k] = 2
                    panels[k] = tuple((px * frame_w, py * frame_h, pw * frame_w, ph * frame_h) for px, py, pw, ph in s.panels)
    return {"kind": kind, "x": x, "y": y, "h": h, "panels": panels}


def window_matrix(x0: float, y0: float, w: float, h: float, out_w: int, out_h: int) -> np.ndarray:
    """The affine matrix that maps the source window [x0, x0+w) x [y0, y0+h) exactly onto the output frame.

    Pixel i covers [i, i+1), so a point u in the output comes from x0 + (u + 0.5) / s - 0.5 in the source."""
    sx, sy = out_w / w, out_h / h
    return np.array([[sx, 0.0, (0.5 - x0) * sx - 0.5], [0.0, sy, (0.5 - y0) * sy - 0.5]], dtype=np.float64)


def _flags(cv2, upscaling: bool) -> int:
    if not upscaling:
        return cv2.INTER_AREA
    return {"lanczos": cv2.INTER_LANCZOS4, "linear": cv2.INTER_LINEAR}.get(INTERP, cv2.INTER_CUBIC)


def warp_window(cv2, frame, x0: float, y0: float, w: float, h: float, out_w: int, out_h: int):
    m = window_matrix(x0, y0, w, h, out_w, out_h)
    return cv2.warpAffine(frame, m, (out_w, out_h), flags=_flags(cv2, out_w >= w), borderMode=cv2.BORDER_REPLICATE)


def blur_layout(cv2, frame, zoom: float):
    """The blurred layout: the whole picture, centred, over a blurred copy of itself (zoom enlarges the front picture)."""
    h, w = frame.shape[:2]
    g = max(OUT_W / 2 / w, OUT_H / 2 / h)
    bw, bh = max(OUT_W // 2, int(np.ceil(w * g))), max(OUT_H // 2, int(np.ceil(h * g)))
    bg = cv2.resize(frame, (bw, bh), interpolation=cv2.INTER_AREA)
    ox, oy = (bw - OUT_W // 2) // 2, (bh - OUT_H // 2) // 2
    bg = bg[oy:oy + OUT_H // 2, ox:ox + OUT_W // 2]
    bg = cv2.GaussianBlur(bg, (0, 0), BLUR_SIGMA)
    canvas = cv2.resize(bg, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
    f = min(OUT_W / w, OUT_H / h) * (zoom if zoom > 1.001 else 1.0)
    fw, fh = max(2, int(round(w * f / 2)) * 2), max(2, int(round(h * f / 2)) * 2)
    fg = cv2.resize(frame, (fw, fh), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    cx0, cy0 = (OUT_W - fw) // 2, (OUT_H - fh) // 2
    sx0, sy0 = max(0, -cx0), max(0, -cy0)
    dx0, dy0 = max(0, cx0), max(0, cy0)
    cw, ch = min(fw - sx0, OUT_W - dx0), min(fh - sy0, OUT_H - dy0)
    canvas[dy0:dy0 + ch, dx0:dx0 + cw] = fg[sy0:sy0 + ch, sx0:sx0 + cw]
    return canvas


def split_layout(cv2, frame, panels):
    top = warp_window(cv2, frame, *panels[0], OUT_W, OUT_H // 2)
    bottom = warp_window(cv2, frame, *panels[1], OUT_W, OUT_H // 2)
    return np.vstack([top, bottom])


def render_frame(cv2, frame, plan: dict, i: int, blur_zoom: float):
    k = int(plan["kind"][i])
    if k == 1:
        h = float(plan["h"][i])
        return warp_window(cv2, frame, float(plan["x"][i]), float(plan["y"][i]), h * 9 / 16, h, OUT_W, OUT_H)
    if k == 2:
        return split_layout(cv2, frame, plan["panels"][i])
    return blur_layout(cv2, frame, blur_zoom)


def window_track(plan: dict) -> list[tuple[float, float, float]]:
    """(zoom, centre x, centre y) of the window of every filled frame, for measuring smoothness: zoom is the source
    height divided by the window height (relative to the first filled frame's frame size), the centre is in pixels."""
    out = []
    for i in range(len(plan["kind"])):
        if plan["kind"][i] == 1:
            h = float(plan["h"][i])
            out.append((h, float(plan["x"][i]) + h * 9 / 32, float(plan["y"][i]) + h / 2))
        else:
            out.append((0.0, 0.0, 0.0))
    return out


def render(ffmpeg: str, src: Path, tmp: Path, start: float, duration: float, fr, blur_zoom: float, burn: str,
           cwd: Path, audio_filter: str | None, sharpen: str, lo: float = 0.0, render_fps: float = 0.0) -> dict:
    """Write the clip to tmp with the subpixel engine. Raises RuntimeError on failure (the caller falls back)."""
    import cv2
    from . import framing
    from .renderer import progress_bar
    native = framing.source_size(ffmpeg, src)       # the displayed size (rotation applied); frames are read at it
    if not native[0] or not native[1]:
        raise RuntimeError("the source size is unknown")
    w, h = native[0] - native[0] % 2, native[1] - native[1] % 2
    if w > DECODE_MAX_W:
        h = int(round(h * DECODE_MAX_W / w / 2)) * 2
        w = DECODE_MAX_W
    scale = f",scale={w}:{h}" if (w, h) != tuple(native) else ""
    plan = frame_plan(fr, w, h)
    n = len(plan["kind"])
    fps = fr.fps if not render_fps else min(render_fps, fr.fps)      # render_fps 0 = the source's own frame rate
    dec = [ffmpeg, "-v", "error", "-nostdin", "-ss", f"{start:.3f}", "-i", str(src.resolve()), "-t", f"{duration:.3f}",
           "-an", "-vf", f"fps={fps}{scale}", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    enc = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostats", "-nostdin", "-y",
           "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{OUT_W}x{OUT_H}", "-r", f"{fps}", "-i", "-",
           "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(src.resolve()),
           "-filter_complex", f"[0:v]{sharpen}{burn},format=yuv420p[v]",
           "-map", "[v]", "-map", "1:a?", *(["-af", audio_filter] if audio_filter else []),
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-c:a", "aac", "-b:a", "160k",
           "-t", f"{duration:.3f}", "-movflags", "+faststart", "-progress", "pipe:1", str(tmp.resolve())]
    tail: deque[str] = deque(maxlen=20)
    started = time.monotonic()
    time_limit = max(300.0, 40.0 * duration)
    decoder = subprocess.Popen(dec, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
    encoder = subprocess.Popen(enc, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=False,
                               cwd=str(cwd), bufsize=0)

    def read_err():
        for line in encoder.stderr:
            if line.strip():
                tail.append(line.decode("utf-8", "replace").rstrip())

    def read_progress():
        shown = 0.0
        for raw in encoder.stdout:
            key, _, value = raw.decode("utf-8", "replace").strip().partition("=")
            if key == "out_time_us" and value.isdigit():
                done = int(value) / 1_000_000
                if done > shown:
                    shown = done
                    sys.stdout.write(progress_bar(min(done, duration), duration, lo, 1.0))
                    sys.stdout.flush()

    threads = [threading.Thread(target=read_err, daemon=True), threading.Thread(target=read_progress, daemon=True)]
    for t in threads:
        t.start()
    frame_bytes = w * h * 3
    written = 0
    frames: queue.Queue = queue.Queue(maxsize=8)

    def read_frames():                       # decoding runs ahead of the drawing (frames are read in place, no copies)
        try:
            while True:
                buf = bytearray(frame_bytes)
                view, got = memoryview(buf), 0
                while got < frame_bytes:
                    k = decoder.stdout.readinto(view[got:])
                    if not k:
                        break
                    got += k
                if got < frame_bytes:
                    break
                frames.put(buf)
        finally:
            frames.put(None)

    reader = threading.Thread(target=read_frames, daemon=True)
    reader.start()
    try:
        assert decoder.stdout is not None and encoder.stdin is not None
        i = 0
        while True:
            buf = frames.get()
            if buf is None:
                break
            if time.monotonic() - started > time_limit:          # never hang: the caller falls back to the FFmpeg engine
                raise RuntimeError(f"it took longer than {time_limit:.0f} s")
            frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            out = render_frame(cv2, frame, plan, min(n - 1, int(round(i / fps * fr.fps))), blur_zoom)
            encoder.stdin.write(cv2.cvtColor(out, cv2.COLOR_BGR2YUV_I420).data)       # half the bytes of bgr24
            written += 1
            i += 1
        encoder.stdin.close()
    except BrokenPipeError:
        pass
    except RuntimeError:
        tmp.unlink(missing_ok=True)
        raise
    except KeyboardInterrupt:
        decoder.kill()
        encoder.kill()
        tmp.unlink(missing_ok=True)
        raise
    finally:
        try:
            decoder.kill()
        except Exception:
            pass
        reader.join(timeout=5)
        decoder.wait()
        encoder.wait()
        for t in threads:
            t.join(timeout=5)
    if encoder.returncode != 0 or not tmp.exists() or written == 0:
        tmp.unlink(missing_ok=True)
        sys.stdout.write("\n")
        raise RuntimeError("the subpixel engine failed: " + " | ".join(tail))
    sys.stdout.write(progress_bar(duration, duration, lo, 1.0) + "\n")
    return {"frames": written, "seconds": round(time.monotonic() - started, 1), "engine": "opencv", "fps": fps,
            "smoothness": plan_smoothness(plan, fr, fps)}


# --------------------------------------------------------------------------- smoothness of the crop plan

JERK_ZOOM_PCT = 0.10        # a change of the zoom step (percent) from one frame to the next that counts as a jerk
JERK_SHIFT_PX = 0.8         # ... or of the shift step, in pixels of the 1080x1920 output
INSTANT_CUT_PCT = 5.0       # a zoom step of this much in one frame is an intentional instant punch cut


def smoothness(x, y, h, kind, ids, fps: float) -> dict:
    """How smoothly the crop window moves, from the window of every frame (source pixels).

    Compared frame to frame inside one shot only (a real shot cut is not a jump): the zoom step (percent), the shift
    in output pixels, and how much each of them changes from one frame to the next (the jerk). A smooth ease has a
    small jerk; a whole-pixel crop that steps shows up as a large one. A zoom step of 5% or more in one frame is an
    intentional instant cut and is counted separately."""
    x, y, h = np.asarray(x, float), np.asarray(y, float), np.asarray(h, float)
    n = len(h)
    steps, shifts, ok = np.zeros(n), np.zeros(n), np.zeros(n, bool)
    cx, cy = x + h * 9 / 32, y + h / 2
    for i in range(1, n):
        if kind[i] == 1 and kind[i - 1] == 1 and ids[i] == ids[i - 1] and h[i] > 0 and h[i - 1] > 0:
            steps[i] = abs(h[i - 1] / h[i] - 1.0) * 100.0
            shifts[i] = float(np.hypot(cx[i] - cx[i - 1], cy[i] - cy[i - 1])) * (OUT_H / h[i])
            ok[i] = True
    real = ok & (steps < INSTANT_CUT_PCT)
    jz, js = np.zeros(n), np.zeros(n)
    for i in range(2, n):
        if real[i] and real[i - 1]:
            jz[i] = abs(steps[i] - steps[i - 1])
            js[i] = abs(shifts[i] - shifts[i - 1])
    sudden = real & ((jz > JERK_ZOOM_PCT) | (js > JERK_SHIFT_PX))
    return {
        "fps": round(fps, 2), "frames": int(ok.sum()),
        "max_zoom_step_pct": round(float(steps[real].max()) if real.any() else 0.0, 3),
        "max_shift_px": round(float(shifts[real].max()) if real.any() else 0.0, 2),
        "max_zoom_jerk_pct": round(float(jz.max()), 3), "max_shift_jerk_px": round(float(js.max()), 2),
        "sudden_jerks": int(sudden.sum()), "instant_punch_cuts": int((ok & (steps >= INSTANT_CUT_PCT)).sum()),
    }


def plan_smoothness(plan: dict, fr, fps: float | None = None) -> dict:
    """smoothness() of the exact windows the subpixel engine draws."""
    return smoothness(plan["x"], plan["y"], plan["h"], plan["kind"], _shot_ids(fr, len(plan["kind"])), fps or fr.fps)


def ffmpeg_windows(fr, frame_w: int, frame_h: int) -> dict:
    """The windows FFmpeg's crop filter would actually use for this plan: sendcmd only updates when a value changed by
    more than 0.0002, the size is a multiple of 2 pixels and the position a whole pixel (what the old engine does)."""
    n = len(fr.times)
    kind = np.zeros(n, dtype=np.int8)
    x, y, h = np.zeros(n), np.zeros(n), np.zeros(n)
    last = None
    for i in range(n):
        off, top, hh = fr.offsets[i], fr.tops[i], fr.heights[i]
        if off is None:
            last = None
            continue
        kind[i] = 1
        if last is None or abs(off - last[0]) > 0.0002 or abs(top - last[1]) > 0.0002 or abs(hh - last[2]) > 0.0002:
            last = (off, top, hh)
        o, t, s = last
        h[i] = int(frame_h * s / 2) * 2
        x[i], y[i] = int(frame_w * o), int(frame_h * t)
    return {"kind": kind, "x": x, "y": y, "h": h}
