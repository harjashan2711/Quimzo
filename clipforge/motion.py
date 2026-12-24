"""Dynamic zoom for filled (cropped) shots: a slow push-in on long shots and eased punch-ins on key words.

It works on the crop plan the framing step already made (per-frame crop window: offsets, tops, heights), so the
speaker tracking, the dead zone and the easing stay exactly as they are; this only makes the window a little
smaller around its own centre. Faces are always kept fully inside the window with a margin, and a close-up whose
face already fills the frame is never zoomed. Captions are burned in after the crop, so their position is untouched.

Punch styles
  smooth (default)  an eased zoom: about 0.6 s in, 0.8 s out, at most 5% (subtle) or 8% (lively), at most one every 6 s
  cut               an instant clean cut to 108% on a key word, held until the end of that sentence, then an instant
                    cut back (also at most one every 6 s)
The slow push-in on long shots is at most 4%. The numbers are all in MODES / the constants below.
"""

from __future__ import annotations

import numpy as np

MODES = {
    "off": None,
    "subtle": {"push": 0.03, "push_max": 0.04, "punch": 0.05, "gap": 6.0},
    "lively": {"push": 0.04, "push_max": 0.04, "punch": 0.08, "gap": 6.0},
}
CUT_ZOOM = 0.08            # the "cut" style: 108%
LONG_SHOT = 4.0            # seconds: only shots at least this long get a slow push-in
PUNCH_IN, PUNCH_OUT = 0.6, 0.8          # seconds of the smooth punch-in: eased up, eased down
PUNCH_LEAD = 0.45          # the smooth zoom starts this long before the key word so it peaks around the word
CUT_HOLD_MIN, CUT_HOLD_MAX = 1.0, 5.0   # the cut style holds until a sentence end within these many seconds
EDGE_KEEP = 1.0            # no punch-in in the first/last second of the clip
FACE_MARGIN = 0.025        # the face keeps this fraction of the frame inside the window on every side
MAX_FACE_SHARE = 0.62      # a face taller than this share of the window is a close-up: no zoom
CAP_HALF_WINDOW = 0.5      # seconds: the face limit is the minimum over +/- this, then smoothed (never exceeds it)
CAP_SIGMA = 0.15
SMOOTH_SIGMA = 0.12        # seconds: the smooth zoom curve gets this extra smoothing (the cut style gets none)


def _gauss(values, sigma_frames: float):
    v = np.asarray(values, dtype=float)
    if sigma_frames <= 0.5 or len(v) < 3:
        return v
    r = int(3 * sigma_frames) + 1
    x = np.arange(-r, r + 1)
    k = np.exp(-(x ** 2) / (2 * sigma_frames ** 2))
    k /= k.sum()
    return np.convolve(np.pad(v, r, mode="edge"), k, mode="same")[r:-r]


def _smootherstep(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * u * (u * (u * 6 - 15) + 10)


def punch_times(key_times: list[float], duration: float, gap: float) -> list[float]:
    """Key-word times that get a punch-in: sorted, at least `gap` seconds apart, away from the clip's ends."""
    out: list[float] = []
    for t in sorted(key_times):
        if t < EDGE_KEEP or t > duration - EDGE_KEEP - 1.0:
            continue
        if not out or t - out[-1] >= gap:
            out.append(t)
    return out


def smooth_shape(t: float, key_time: float) -> float:
    """0..1: eased up over PUNCH_IN seconds, then eased down over PUNCH_OUT seconds; it starts PUNCH_LEAD before the key word."""
    d = t - (key_time - PUNCH_LEAD)
    if d < 0 or d >= PUNCH_IN + PUNCH_OUT:
        return 0.0
    if d < PUNCH_IN:
        return _smootherstep(d / PUNCH_IN)
    return 1.0 - _smootherstep((d - PUNCH_IN) / PUNCH_OUT)


def cut_holds(punches: list[float], sentence_ends: list[float]) -> list[tuple[float, float]]:
    """(start, end) of every instant-cut zoom: from the key word to the end of its sentence (limited)."""
    out = []
    for t in punches:
        ends = [e for e in sentence_ends if e >= t + CUT_HOLD_MIN]
        end = min(ends[0] if ends else t + CUT_HOLD_MAX, t + CUT_HOLD_MAX)
        out.append((t, end))
    return out


def push_curve(times: list[float], shots: list[tuple[float, float]], cfg: dict) -> list[float]:
    """The slow push-in (>= 1) at every frame time: eased, at most cfg['push_max'] over each long shot."""
    out = []
    for t in times:
        z = 1.0
        for s, e in shots:
            if s <= t < e and e - s >= LONG_SHOT:
                amp = min(cfg["push_max"], cfg["push"] + 0.002 * (e - s - LONG_SHOT))
                z = 1.0 + amp * _smootherstep((t - s) / (e - s))
                break
        out.append(z)
    return out


def _entry_at(subjects: dict, i: int, keys: list[int]):
    """The subject entry (cx, left, right, cy, head_top, chin) at frame i, interpolated between the analysed samples."""
    if not keys:
        return None
    import bisect
    p = bisect.bisect_left(keys, i)
    lo, hi = keys[max(0, p - 1)], keys[min(len(keys) - 1, p)]
    a, b = subjects.get(lo), subjects.get(hi)
    if lo == hi:
        return a
    if a is None or b is None:            # only one side has a subject: use the nearer sample as it is
        return a if abs(lo - i) <= abs(hi - i) else b
    f = (i - lo) / (hi - lo)
    return tuple(None if (x is None or y is None) else x + (y - x) * f for x, y in zip(a, b))


def face_limit(z_wanted: float, wx: float, wy: float, cwf: float, hh: float, entry) -> float:
    """Reduce the zoom so the face stays inside the window with a margin; 1.0 for a close-up."""
    if not entry or entry[1] is None or entry[2] is None:
        return z_wanted
    cx, left, right, cy, head, chin = entry
    z = z_wanted
    need_x = 2 * max(wx - left + FACE_MARGIN, right - wx + FACE_MARGIN)
    if need_x > 0:
        z = min(z, cwf / need_x)
    if head is not None and chin is not None:
        need_y = 2 * max(wy - head + FACE_MARGIN, chin - wy + FACE_MARGIN)
        if need_y > 0:
            z = min(z, hh / need_y)
        span = chin - head
        if span > 0 and span / hh > MAX_FACE_SHARE:
            z = 1.0                   # the face already fills the frame: it needs room, not more zoom
    return max(1.0, z)


def _min_filter(values: np.ndarray, half: int) -> np.ndarray:
    n = len(values)
    out = np.empty(n)
    for i in range(n):
        out[i] = values[max(0, i - half): i + half + 1].min()
    return out


def zoom_plan(fr, key_times: list[float], mode: str, style: str = "smooth", sentence_ends: list[float] | None = None):
    """(zoom per frame (>= 1.0), stats). Pure: does not change fr."""
    cfg = MODES.get(mode)
    n = len(fr.times)
    stats = {"mode": mode, "style": style, "pushed": 0, "punches": 0, "punch_times": []}
    if not cfg or not n or not fr.shots or fr.shots[0].reason == "vertical":
        return [1.0] * n, stats
    fill = [(s.start, s.end) for s in fr.shots if s.mode == "fill"]
    if not fill:
        return [1.0] * n, stats
    duration = fr.times[-1] + 1.0 / max(fr.fps, 1.0)
    punches = punch_times([t for t in key_times if any(s <= t < e for s, e in fill)], duration, cfg["gap"])
    base = np.array(push_curve(fr.times, fill, cfg))
    if style == "cut":
        holds = cut_holds(punches, sentence_ends or [])
        punch = np.array([CUT_ZOOM if any(a <= t < b for a, b in holds) else 0.0 for t in fr.times])
    else:
        punch = np.array([cfg["punch"] * max((smooth_shape(t, p) for p in punches), default=0.0) for t in fr.times])
    want = base + punch
    subjects = (fr.debug or {}).get("subjects") or {}
    keys = sorted(subjects)
    cap = np.ones(n)
    for i in range(n):                    # cap[i] = the most zoom the face allows at this frame (1.0 = none)
        off, top, hh = fr.offsets[i], fr.tops[i], fr.heights[i]
        if off is None:
            continue
        cwf = fr.crop_w * hh
        cap[i] = face_limit(9.0, off + cwf / 2, top + hh / 2, cwf, hh, _entry_at(subjects, i, keys))
    half = max(1, int(round(CAP_HALF_WINDOW * fr.fps)))
    cap = _gauss(_min_filter(cap, half), CAP_SIGMA * fr.fps)      # never above the local minimum, and smooth
    cap = np.maximum(cap, 1.0)
    target = np.minimum(want, cap)
    if style == "cut":
        z = target                         # no smoothing: the cut stays a cut
        z = np.minimum(z, cap)
    else:
        z = np.minimum(_gauss(target, SMOOTH_SIGMA * fr.fps), cap)
    z = np.where(np.array([o is None for o in fr.offsets]), 1.0, z)
    stats["pushed"] = sum(1 for s, e in fill if e - s >= LONG_SHOT)
    stats["punches"] = len(punches)
    stats["punch_times"] = punches
    return [float(v) for v in z], stats


def apply(fr, key_times: list[float], mode: str, style: str = "smooth", sentence_ends: list[float] | None = None) -> dict:
    """Change fr.heights / fr.offsets / fr.tops in place (floats, not rounded). Returns the stats."""
    z, stats = zoom_plan(fr, key_times, mode, style, sentence_ends)
    for i, zi in enumerate(z):
        off, top, hh = fr.offsets[i], fr.tops[i], fr.heights[i]
        if off is None or zi <= 1.0005:
            continue
        cwf = fr.crop_w * hh
        wx, wy = off + cwf / 2, top + hh / 2
        new_hh = hh / zi
        new_cw = fr.crop_w * new_hh
        fr.heights[i] = new_hh
        fr.offsets[i] = float(min(max(wx - new_cw / 2, 0.0), 1.0 - new_cw))
        fr.tops[i] = float(min(max(wy - new_hh / 2, 0.0), 1.0 - new_hh))
    return stats
