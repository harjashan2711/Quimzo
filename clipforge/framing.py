"""Fill-frame framing: decide shot by shot whether to crop the source to 9:16, and where to aim the crop.

How it works (all local, OpenCV + FFmpeg):
1. Decode the clip once at ANALYSIS_W wide. Every frame feeds a cheap scene-cut detector; every few frames
   also go through the YuNet face detector and a camera-motion-compensated motion map.
2. Split the clip into shots at the cuts. For each shot (prefer_fill=True, the default):
   - a face big enough to matter, and all the main faces fit in a 9:16 crop   -> fill, follow the faces
   - small faces (a wide shot with one person or a small group)               -> fill, zoomed in 1.25x-1.6x
     on the person (less if the source resolution can't take it), head kept a little below the top edge
   - several people spread wider than the crop but one clearly talking        -> fill, follow the talker
   - no usable face but motion concentrated in one area                       -> fill, follow the action
   - a crowd (5+ faces), a group that can't share one crop, slides, nothing to follow
                                                                              -> blurred layout (fallback)
   Blurred shots shorter than SHORT_BLUR seconds next to a filled shot are filled too, so a quick cut
   never flashes the blurred layout. prefer_fill=False keeps the older, stricter rules (face >= 10% of the
   frame height or blurred layout).
3. Inside each filled shot the crop moves like a calm camera operator: gaps (a head turned down, a missed
   detection) are bridged smoothly, outliers are removed, small movements are ignored (dead zone), the rest
   is smoothed with a speed limit, the face is kept away from the crop edges, and it never pans across a cut.

Positions are fractions of the source size, so rotation and resolution don't matter.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

MODEL = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2023mar.onnx"
ANALYSIS_W = 960
SAMPLE_HZ = 10.0           # face/motion samples per second
FACE_SCORE = 0.6
MIN_FACE_H = 0.10          # a face at least 10% of the frame height = a normal face shot (no extra zoom)
MIN_FACE_WIDE = 0.04       # smallest face used to aim a zoomed crop (prefer_fill)
PROBE_MIN_FACE = 0.02      # the sharper second look at a faceless shot accepts faces this small
MAIN_FACE_RATIO = 0.65     # faces at least 65% the size of the largest are "main" faces
CROWD_FACES = 5            # this many faces in one wide shot = a crowd -> blurred layout
SPEAK_MIN = 2.0            # lip movement (grey levels) that counts as talking
SPEAK_LEAD = 1.6           # the talker must move their lips this much more than anyone else
MIN_SHOT = 0.6             # a filled shot this short between blurred ones takes their layout (no flicker)
SHORT_BLUR = 1.5           # a blurred shot this short next to a filled one is filled too (prefer_fill)
CUT_MIN = 14.0             # mean grey-level change that can be a hard cut

OUT_H = 1920               # output height in pixels
ZOOM_MIN, ZOOM_MAX = 1.25, 1.6   # extra zoom for wide shots with a person (1.0 = full-height 9:16 crop)
TARGET_FACE_H = 0.115      # a wide-shot face should end up about this fraction of the window height
MAX_UPSCALE = 2.4          # never enlarge the source pixels more than this (zoom is capped by it)
WARN_UPSCALE = 2.2         # warn when even the plain 9:16 crop must be enlarged more than this
HEAD_TOP_MIN = 0.07        # zoomed shots: the top of the head stays at least 7% of the window from the top
FACE_AT = 0.30             # zoomed shots: aim the face centre at 30% of the window height
EDGE_HARD = 0.05          # ... and never closer than this, even in a fast head move
EDGE_MARGIN = 0.12         # the face keeps this fraction of the crop width from the left/right edge
MAX_PAN = 0.8              # crop width per second: the fastest the crop may move sideways
SPLIT_PRESENCE = 0.8       # both people must be clearly detected in at least this share of a shot for the split screen
SPLIT_MIN_FACE_H = 0.06    # ... each face at least this tall (fraction of the frame height): "clearly" detected
SPLIT_IN_FRAME = 0.90      # ... and fully inside the frame in at least this share of their detections
SPLIT_IN_WINDOW = 0.85     # ... and inside their own panel window in at least this share (they don't wander off)
SPLIT_FACE_H = 0.22        # in a split panel the face should be about this fraction of the panel height
SPLIT_FACE_AT = 0.38       # ... with its centre at this fraction of the panel height (head in the upper part)
PANEL_W, PANEL_H = 1080, 960


def available() -> tuple[bool, str]:
    """(usable?, reason if not)."""
    try:
        import cv2  # noqa: F401
        import numpy  # noqa: F401
    except ImportError:
        return False, "OpenCV isn't installed (pip install -r requirements.txt), so the blurred layout is used."
    if not MODEL.is_file():
        return False, f"The face model is missing ({MODEL.name}), so the blurred layout is used."
    return True, ""


@dataclass
class Shot:
    start: float
    end: float
    mode: str              # "fill", "blur" or "split" (two people stacked top and bottom)
    reason: str            # "face", "speaker", "person", "action", "vertical", "crowd", "group", "no subject",
                           # "short", "forced", "low-res"
    zoom: float = 1.0      # extra zoom of a filled shot (1.0 = full-height crop)
    panels: tuple | None = None   # split shots: ((x, y, w, h), (x, y, w, h)) source windows (fractions), top then bottom


@dataclass
class Framing:
    aspect: float                          # source width / height
    crop_w: float                          # full-height crop width as a fraction of the source width
    fps: float = 30.0                      # analysis frame rate (= the source's)
    src_h: int = 0                         # source height in pixels (0 = unknown)
    src_w: int = 0
    shots: list[Shot] = field(default_factory=list)
    times: list[float] = field(default_factory=list)      # one per analysed frame
    offsets: list[float | None] = field(default_factory=list)  # crop left edge (fraction of width), None = blur
    tops: list[float] = field(default_factory=list)       # crop top edge (fraction of height)
    heights: list[float] = field(default_factory=list)    # crop height (fraction of the source height)
    warnings: list[str] = field(default_factory=list)
    debug: dict = field(default_factory=dict)

    @property
    def fill_fraction(self) -> float:
        total = sum(s.end - s.start for s in self.shots) or 1.0
        return sum(s.end - s.start for s in self.shots if s.mode == "fill") / total

    def summary(self) -> str:
        fill = [s for s in self.shots if s.mode == "fill"]
        blur = [s for s in self.shots if s.mode == "blur"]

        def why(shots):
            counts: dict[str, int] = {}
            for s in shots:
                counts[s.reason] = counts.get(s.reason, 0) + 1
            return ", ".join(f"{n} {r}" for r, n in counts.items())
        parts = [f"fill-frame {self.fill_fraction * 100:.0f}% ({len(fill)} shot{'s' if len(fill) != 1 else ''}"
                 f": {why(fill)})"] if fill else []
        if blur:
            parts.append(f"blurred layout {100 - self.fill_fraction * 100:.0f}% ({len(blur)} shot"
                         f"{'s' if len(blur) != 1 else ''}: {why(blur)})")
        zoomed = [s for s in fill if s.zoom > 1.01]
        split = [s for s in self.shots if s.mode == "split"]
        if split:
            parts.append(f"{len(split)} stacked split-screen shot{'s' if len(split) != 1 else ''} (two people)")
        if zoomed:
            lo, hi = min(s.zoom for s in zoomed), max(s.zoom for s in zoomed)
            parts.append(f"{len(zoomed)} zoomed shot{'s' if len(zoomed) != 1 else ''} "
                         f"({lo:.2f}x" + (f"-{hi:.2f}x" if hi - lo > 0.005 else "") + ")")
        return "; ".join(parts)


def source_size(ffmpeg: str, src: Path) -> tuple[int, int]:
    """Displayed width/height of the source in pixels (rotation applied); (0, 0) if unknown."""
    probe = ffprobe_for(ffmpeg)
    if not probe:
        return 0, 0
    out = subprocess.run([probe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height:stream_side_data=rotation:stream_tags=rotate",
                          "-of", "default=noprint_wrappers=1", str(src)],
                         capture_output=True, text=True).stdout
    vals: dict[str, str] = {}
    for line in out.splitlines():
        k, _, v = line.partition("=")
        vals.setdefault(k.strip(), v.strip())
    try:
        w, h = int(vals["width"]), int(vals["height"])
    except (KeyError, ValueError):
        return 0, 0
    try:
        rot = abs(int(float(vals.get("rotation") or vals.get("TAG:rotate") or 0))) % 180
    except ValueError:
        rot = 0
    return (h, w) if rot == 90 else (w, h)


def _decoded_size(ffmpeg: str, src: Path, start: float) -> tuple[int, int]:
    """Width/height of one decoded frame scaled to ANALYSIS_W (handles rotation metadata)."""
    cmd = [ffmpeg, "-v", "error", "-nostdin", "-ss", f"{start:.3f}", "-i", str(src),
           "-frames:v", "1", "-vf", f"scale={ANALYSIS_W}:-2", "-pix_fmt", "gray", "-f", "rawvideo", "-"]
    out = subprocess.run(cmd, capture_output=True).stdout
    if not out:
        raise RuntimeError("couldn't decode a frame")
    return ANALYSIS_W, len(out) // ANALYSIS_W


def _lip_motion(gray, hist, fx, fy, fw, fh) -> float:
    """How much the mouth area moved over the last 3 frames, minus the movement around the eyes
    (so a nodding or walking person doesn't count as talking)."""
    import numpy as np
    if len(hist) < 3 or fh < 24:
        return 0.0
    old = hist[0]
    H, W = gray.shape
    x0, x1 = int(max(0, fx + 0.2 * fw)), int(min(W, fx + 0.8 * fw))

    def region(y0, y1):
        y0, y1 = int(max(0, fy + y0 * fh)), int(min(H, fy + y1 * fh))
        if y1 - y0 < 3 or x1 - x0 < 3:
            return 0.0
        return float(np.abs(gray[y0:y1, x0:x1].astype(np.int16) - old[y0:y1, x0:x1].astype(np.int16)).mean())
    return max(0.0, region(0.62, 1.02) - region(0.22, 0.48))


def _frame_rate(ffmpeg: str, src: Path) -> float:
    """The source's frame rate (so analysis frame i lines up with rendered frame i); 30 if unknown."""
    probe = ffprobe_for(ffmpeg)
    if probe:
        out = subprocess.run([probe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "stream=r_frame_rate", "-of", "csv=p=0", str(src)],
                             capture_output=True, text=True).stdout.strip()
        try:
            num, _, den = out.partition("/")
            r = float(num) / float(den or 1)
            if 10 <= r <= 61:
                return r
        except ValueError:
            pass
    return 30.0


def _median(values, k: int):
    import numpy as np
    v = np.asarray(values, dtype=float)
    if len(v) < 3:
        return v
    h = k // 2
    return np.array([np.median(v[max(0, i - h): i + h + 1]) for i in range(len(v))])


def _gauss(values, sigma: float):
    import numpy as np
    v = np.asarray(values, dtype=float)
    if sigma <= 0 or len(v) < 3:
        return v
    r = int(3 * sigma) + 1
    x = np.arange(-r, r + 1)
    k = np.exp(-(x ** 2) / (2 * sigma ** 2))
    k /= k.sum()
    padded = np.pad(v, r, mode="edge")
    return np.convolve(padded, k, mode="same")[r:-r]


def _bridge(values):
    """Fill gaps (None) by interpolating between the known samples; hold the first/last known value at the
    ends. A head turned down or a missed detection becomes a gentle glide instead of a hold-then-jump."""
    import numpy as np
    idx = [i for i, v in enumerate(values) if v is not None]
    if not idx:
        return None
    xs = np.arange(len(values))
    return np.interp(xs, idx, [float(values[i]) for i in idx])


def _dead_zone(v, dz: float):
    held, p = [], v[0]
    for t in v:
        if t > p + dz:
            p = t - dz
        elif t < p - dz:
            p = t + dz
        held.append(p)
    return held


def _limit_speed(v, max_step: float):
    """Forward then backward pass: the path never changes faster than max_step per sample."""
    import numpy as np
    out = np.array(v, dtype=float)
    for i in range(1, len(out)):
        out[i] = out[i - 1] + np.clip(out[i] - out[i - 1], -max_step, max_step)
    for i in range(len(out) - 2, -1, -1):
        out[i] = out[i + 1] + np.clip(out[i] - out[i + 1], -max_step, max_step)
    return out


def _camera_x(cx, fl, fr, crop_w: float, rate: float, calm: float) -> list[float]:
    """Smooth subject centres (fractions of width) into crop left edges for one shot.

    cx: subject centre per sample (None = not seen); fl/fr: left/right edge of the main face(s) (None = unknown).
    The face is kept at least EDGE_MARGIN of the crop away from either side when the crop can allow it."""
    import numpy as np
    c = _bridge(cx)
    if c is None:
        return [0.5 - crop_w / 2] * len(cx)
    v = _median(c, 5)
    held = _dead_zone(v, 0.12 * crop_w)
    smooth = _gauss(held, sigma=calm * rate)
    smooth = _limit_speed(smooth, MAX_PAN * crop_w / rate)
    smooth = _gauss(smooth, sigma=0.25 * rate)
    left = smooth - crop_w / 2
    l, r = _bridge(fl), _bridge(fr)
    if l is not None and r is not None:
        l, r = _gauss(_median(l, 3), 0.1 * rate), _gauss(_median(r, 3), 0.1 * rate)

        def keep_in(path, margin):
            """Clamp the crop's left edge so the face keeps `margin` (a fraction of the crop) from both sides;
            a face wider than the crop is simply centred."""
            lo, hi = r + margin * crop_w - crop_w, l - margin * crop_w
            mid = (lo + hi) / 2
            return np.clip(path, np.minimum(lo, mid), np.maximum(hi, mid))
        # soft margin first and smoothed, so a quick head move gives a gentle pan; then a hard floor so the
        # face can never get closer than EDGE_HARD to the edge
        left = keep_in(_gauss(keep_in(left, EDGE_MARGIN), 0.25 * rate), EDGE_HARD)
    left = np.clip(left, 0.0, 1.0 - crop_w)
    return [float(x) for x in left]


def _camera_y(cy, head, chin, wh: float, rate: float) -> list[float]:
    """Crop top edges for a zoomed shot: face centre near FACE_AT of the window, head never closer than
    HEAD_TOP_MIN to the top, chin always in view. Moves slower than the sideways camera (a nod or a look
    down shouldn't bob the picture)."""
    import numpy as np
    c = _bridge(cy)
    if c is None:
        return [(1.0 - wh) / 2] * len(cy)
    want = _median(c, 7) - FACE_AT * wh
    held = _dead_zone(want, 0.06 * wh)
    top = _gauss(held, sigma=1.0 * rate)
    top = _limit_speed(top, 0.30 * wh / rate)
    h, k = _bridge(head), _bridge(chin)
    if h is not None and k is not None:
        h, k = _gauss(_median(h, 5), 0.5 * rate), _gauss(_median(k, 5), 0.5 * rate)
        hi = h - HEAD_TOP_MIN * wh                 # head must stay below the top edge
        lo = k + 0.10 * wh - wh                    # chin (plus a little neck) must stay above the bottom
        lo2 = np.minimum(lo, hi)                   # if both can't hold (very tall subject), headroom wins
        top = np.clip(top, lo2, hi)
        top = _gauss(top, 0.15 * rate)
    top = np.clip(top, 0.0, 1.0 - wh)
    return [float(x) for x in top]


def _link_tracks(ss: list[dict], min_face: float, aspect: float) -> list[dict]:
    """Link the faces of a shot's samples into tracks (one per person). Each track: {"members": [(k, face index)]}."""
    import math
    tracks: list[dict] = []
    for k, s in enumerate(ss):
        faces = [(fi, f) for fi, f in enumerate(s["faces"]) if f[3] >= min_face]
        pairs = []
        for ti, tr in enumerate(tracks):
            gap = k - tr["k"]
            if gap > 6:
                continue
            lx, ly, lh = tr["pos"]
            for fi, f in faces:
                cx, cy = f[0] + f[2] / 2, f[1] + f[3] / 2
                dist = math.hypot((cx - lx) * aspect, cy - ly)
                lim = max(1.3 * max(f[3], lh), 0.03) * (1 + 0.25 * (gap - 1))
                if dist < lim and 0.55 < f[3] / lh < 1.8:
                    pairs.append((dist, ti, fi))
        pairs.sort()
        used_t: set[int] = set()
        used_f: set[int] = set()
        for _, ti, fi in pairs:
            if ti in used_t or fi in used_f:
                continue
            used_t.add(ti)
            used_f.add(fi)
            f = s["faces"][fi]
            tracks[ti].update(pos=(f[0] + f[2] / 2, f[1] + f[3] / 2, f[3]), k=k)
            tracks[ti]["members"].append((k, fi))
        for fi, f in faces:
            if fi not in used_f:
                tracks.append({"pos": (f[0] + f[2] / 2, f[1] + f[3] / 2, f[3]), "k": k, "members": [(k, fi)]})
    return tracks


@dataclass
class People:
    """What one shot's people look like: how to frame them, or why not to."""
    kind: str                       # "fill" | "crowd" | "group" | "split"
    reason: str = "face"            # face | person | speaker | main
    zoom: float = 1.0
    small: bool = False             # faces too small for a normal face shot (a wide shot)
    entries: list = field(default_factory=list)   # per sample: (cx, left, right, cy, head_top, chin)
    breaks: list = field(default_factory=list)    # sample indexes where the followed person changes
    panels: tuple | None = None     # split: the two source windows (x, y, w, h as fractions), top panel first


def _split_panels(main: list[dict], aspect: float, z_cap: float) -> tuple | None:
    """The two source windows (x, y, w, h as fractions; left person first) for a stacked split screen, or None.

    Only when both people are clearly there: each detected in most of the shot, big enough, fully inside the frame
    and staying inside their own window, and the two faces clearly apart. Anything less keeps the single-speaker
    crop, which is the safer choice."""
    import numpy as np
    if any(t["presence"] < SPLIT_PRESENCE or t["mean_h"] < SPLIT_MIN_FACE_H for t in main):
        return None
    for t in main:
        raw = t["raw"]
        inside = ((raw[:, 0] >= 0.005) & (raw[:, 1] >= 0.005) & (raw[:, 0] + raw[:, 2] <= 0.995)
                  & (raw[:, 1] + raw[:, 3] <= 0.995))
        if float(inside.mean()) < SPLIT_IN_FRAME:
            return None
    two = sorted(main, key=lambda t: float(np.median(t["box"][:, 0] + t["box"][:, 2] / 2)))
    a, b = two
    ax = float(np.median(a["box"][:, 0] + a["box"][:, 2] / 2))
    bx = float(np.median(b["box"][:, 0] + b["box"][:, 2] / 2))
    if bx - ax < 1.2 * max(a["mean_h"], b["mean_h"]) / aspect * 1.0 + 0.0 or bx - ax < 0.12:
        return None                                   # too close together: they share one crop instead
    min_wh = min(1.0, 0.5 / z_cap) if z_cap > 0 else 1.0
    wins = []
    for tr in two:
        fh = float(np.median(tr["box"][:, 3]))
        wh = float(np.clip(fh / SPLIT_FACE_H, max(min_wh, 0.35), 1.0))
        ww = min(1.0, wh * PANEL_W / PANEL_H / aspect)
        cx = float(np.median(tr["box"][:, 0] + tr["box"][:, 2] / 2))
        cy = float(np.median(tr["box"][:, 1] + tr["box"][:, 3] / 2))
        x = float(np.clip(cx - ww / 2, 0.0, 1.0 - ww))
        y = float(np.clip(cy - SPLIT_FACE_AT * wh, 0.0, 1.0 - wh))
        raw = tr["raw"]
        fits = ((raw[:, 0] >= x) & (raw[:, 1] >= y) & (raw[:, 0] + raw[:, 2] <= x + ww)
                & (raw[:, 1] + raw[:, 3] <= y + wh))
        if float(fits.mean()) < SPLIT_IN_WINDOW:
            return None                               # they move around too much for a fixed window
        wins.append((round(x, 4), round(y, 4), round(ww, 4), round(wh, 4)))
    return tuple(wins)


def _people(ss: list[dict], min_face: float, aspect: float, crop_w: float, z_cap: float,
            force_fill: bool = False) -> People | None:
    """Decide how to frame the people of one shot (None = nobody usable).

    Faces are linked into tracks; only people who are really there (present for at least 60% as many samples as the
    most persistent one) count, so foreground audience heads that flicker in and out are ignored. Gaps in a
    person's track are bridged, so one missed detection can't flip the framing.
      - all main people fit in one crop   -> follow them as a group (zoomed in if their faces are small)
      - they don't fit                    -> follow the talker, who is chosen with hysteresis (a switch needs a
                                             clear lead for half a second and happens at most once a second);
                                             with no clear talker, the most prominent person
      - a crowd of small faces            -> "crowd"; three or more people (or any small, spread-out ones) who
                                             don't fit and nobody is clearly talking -> "group"
    force_fill: never answer "crowd"/"group" (for very short shots that must not be blurred)."""
    import numpy as np
    K = len(ss)
    tracks = [t for t in _link_tracks(ss, min_face, aspect) if t["members"]]
    if not tracks:
        return None
    best = max(len(t["members"]) for t in tracks)
    need = max(1, min(2, K))
    pers = [t for t in tracks if len(t["members"]) >= 0.6 * best and len(t["members"]) >= need]
    if not pers:
        return None
    xs = np.arange(K)
    for t in pers:
        ks = [k for k, _ in t["members"]]
        raw = np.array([ss[k]["faces"][fi][:5] for k, fi in t["members"]], dtype=float)
        t["box"] = np.stack([np.interp(xs, ks, raw[:, c]) for c in range(4)], axis=1)   # x, y, w, h per sample
        lip = np.zeros(K)
        lip[ks] = raw[:, 4]
        t["raw"] = raw
        t["lip"] = lip
        t["mean_h"] = float(raw[:, 3].mean())
        t["presence"] = len(ks) / K
    big = max(t["mean_h"] for t in pers)
    small_only = big < MIN_FACE_H
    if small_only and not force_fill and (len(pers) >= CROWD_FACES or len(tracks) >= 3 * CROWD_FACES):
        return People("crowd")
    main = [t for t in pers if t["mean_h"] >= MAIN_FACE_RATIO * big]
    want = 1.0 if not small_only else float(np.clip(TARGET_FACE_H / big, ZOOM_MIN, ZOOM_MAX))
    zoom = max(1.0, min(want, z_cap))

    def entry(boxes):
        """(cx, left, right, cy, head_top, chin) of a set of face boxes (x, y, w, h)."""
        wsum = sum(b[2] * b[3] for b in boxes)
        cx = sum((b[0] + b[2] / 2) * b[2] * b[3] for b in boxes) / wsum
        cy = sum((b[1] + b[3] / 2) * b[2] * b[3] for b in boxes) / wsum
        return (float(cx), float(min(b[0] for b in boxes)), float(max(b[0] + b[2] for b in boxes)), float(cy),
                float(min(b[1] - 0.30 * b[3] for b in boxes)), float(max(b[1] + b[3] for b in boxes)))

    widths = [max(t["box"][k, 0] + t["box"][k, 2] for t in main) - min(t["box"][k, 0] for t in main) for k in range(K)]
    if len(main) == 2 and not force_fill and float(np.percentile(widths, 80)) > (crop_w / zoom) * 0.92:
        split = _split_panels(main, aspect, z_cap)
        if split is not None:
            return People("split", "two people", 1.0, small_only, [], [], split)
    if len(main) == 1 or float(np.percentile(widths, 80)) <= (crop_w / zoom) * 0.92:
        return People("fill", "person" if zoom > 1.01 else "face", zoom, small_only, [entry([t["box"][k] for t in main]) for k in range(K)])
    # the people don't share one crop: follow the talker
    win = max(3, int(round(0.9 * SAMPLE_HZ)))
    kernel = np.ones(win) / win
    lips = [np.convolve(np.pad(t["lip"], win // 2, mode="edge"), kernel, mode="valid")[:K] for t in main]
    clear = max(float(l.max()) for l in lips) >= SPEAK_MIN
    if not clear and (len(main) >= 3 or small_only) and not force_fill:
        return People("group")      # nobody to follow: three or more people, or a spread-out wide shot
    prominent = max(range(len(main)), key=lambda i: main[i]["presence"] * main[i]["mean_h"])
    cur = int(np.argmax([l.sum() for l in lips])) if clear else prominent
    last_switch = -999
    chosen = []
    for k in range(K):
        if clear:
            cand = int(np.argmax([l[k] for l in lips]))
            if (cand != cur and lips[cand][k] >= SPEAK_MIN and lips[cand][k] >= SPEAK_LEAD * max(0.5, lips[cur][k])
                    and k - last_switch >= SAMPLE_HZ):
                cur, last_switch = cand, k
        chosen.append(cur)
    # a switch must hold for half a second, otherwise it's a blip: smooth the choice with a majority vote
    votes = np.array(chosen)
    keepv = []
    h = max(1, int(0.25 * SAMPLE_HZ))
    for k in range(K):
        seg = votes[max(0, k - h): k + h + 1]
        keepv.append(int(np.bincount(seg).argmax()))
    breaks = [k for k in range(1, K) if keepv[k] != keepv[k - 1]]
    return People("fill", "speaker" if clear else "main", zoom, small_only,
                  [entry([main[keepv[k]]["box"][k]]) for k in range(K)], breaks)


def _probe_faces(ffmpeg: str, src: Path, start: float, fps: float, a: int, b: int, ss: list[dict]) -> bool:
    """A second, sharper look at a shot where the 960px analysis found no face: decode it at up to 1920px, run the
    face detector on every other sample frame and add what it finds (small faces, a person far away) to the
    samples. Returns True if it found anything."""
    import cv2
    import numpy as np
    probe_w, probe_h = source_size(ffmpeg, src)
    if not probe_w or not probe_h:
        return False
    w2 = min(1920, probe_w)
    h2 = int(round(w2 * probe_h / probe_w / 2)) * 2
    det = cv2.FaceDetectorYN.create(str(MODEL), "", (w2, h2), 0.7, 0.3, 50)
    rate = SAMPLE_HZ / 2          # every other sample
    cmd = [ffmpeg, "-v", "error", "-nostdin", "-ss", f"{start + a / fps:.3f}", "-i", str(src),
           "-t", f"{(b - a) / fps:.3f}", "-an", "-vf", f"fps={rate},scale={w2}:{h2}", "-pix_fmt", "bgr24",
           "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    found = False
    n = 0
    fbytes = w2 * h2 * 3
    assert proc.stdout is not None
    while True:
        buf = proc.stdout.read(fbytes)
        if len(buf) < fbytes:
            break
        frame = np.frombuffer(buf, np.uint8).reshape(h2, w2, 3)
        fi_frame = a + int(round(n * fps / rate))
        n += 1
        s = min(ss, key=lambda s: abs(s["i"] - fi_frame))
        _, faces = det.detect(frame)
        if faces is None:
            continue
        for f in faces:
            fx, fy, fw, fh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
            if fh / h2 >= PROBE_MIN_FACE:
                s["faces"].append((fx / w2, fy / h2, fw / w2, fh / h2, 0.0))
                found = True
    proc.stdout.close()
    proc.wait()
    return found


def _by_segments(path_fn, n: int, breaks: list[int], rate: float, glide: float = 0.45):
    """Camera path for a shot whose subject changes (a new talker) at the sample indexes `breaks`.

    Each stretch with one subject is smoothed on its own, so the camera never starts moving before the switch
    (a plain smoothing would look ahead and leave the person who is still talking). At a switch the camera
    glides from where it was to the new subject's path over `glide` seconds (smoothstep)."""
    import numpy as np
    bounds = [0] + [b for b in breaks if 0 < b < n] + [n]
    if len(bounds) == 2:
        return np.asarray(path_fn(0, n), dtype=float)
    out = np.concatenate([np.asarray(path_fn(a, b), dtype=float) for a, b in zip(bounds[:-1], bounds[1:])])
    raw = out.copy()
    steps = max(2, int(round(glide * rate)))
    for a, b in zip(bounds[1:-1], bounds[2:]):
        start = raw[a - 1]
        for j in range(min(steps, b - a)):
            t = (j + 1) / (steps + 1)
            w = t * t * (3 - 2 * t)
            out[a + j] = (1 - w) * start + w * raw[a + j]
    return out


def analyze(ffmpeg: str, src: Path, start: float, duration: float, on_progress=None,
            prefer_fill: bool = True) -> Framing:
    import cv2
    import numpy as np

    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except Exception:
        pass

    w, h = _decoded_size(ffmpeg, src, start)
    aspect = w / h
    crop_w = min(1.0, (h * 9 / 16) / w)
    src_w, src_h = source_size(ffmpeg, src)
    framing = Framing(aspect=aspect, crop_w=crop_w, src_h=src_h, src_w=src_w)
    if crop_w >= 0.97:  # already vertical (or close): nothing to aim, just fill
        framing.shots = [Shot(0.0, duration, "fill", "vertical")]
        framing.times = [0.0]
        framing.offsets = [(1.0 - crop_w) / 2]
        framing.tops, framing.heights = [0.0], [1.0]
        if src_w and 1080 / src_w > WARN_UPSCALE:
            framing.warnings.append(_lowres_message(src_w, src_h, 1080 / src_w))
        return framing

    # how far the plain full-height crop must be enlarged, and the most zoom the source can take
    base_up = OUT_H / src_h if src_h else 1.0
    z_cap = (src_h * MAX_UPSCALE / OUT_H) if src_h else ZOOM_MAX
    if src_h and base_up > WARN_UPSCALE:
        framing.warnings.append(_lowres_message(src_w, src_h, base_up))

    rate = _frame_rate(ffmpeg, src)
    detector = cv2.FaceDetectorYN.create(str(MODEL), "", (w, h), FACE_SCORE, 0.3, 50)
    cmd = [ffmpeg, "-v", "error", "-nostdin", "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{duration:.3f}",
           "-an", "-vf", f"fps={rate},scale={w}:{h}", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    frame_bytes = w * h * 3

    diffs: list[float] = []
    samples: list[dict] = []          # one per analysed sample frame
    prev_small = None
    prev_motion = None
    from collections import deque
    hist: deque = deque(maxlen=4)
    n = 0
    next_sample_t = 0.0
    fps_guess = rate
    assert proc.stdout is not None
    while True:
        buf = proc.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (96, 54), interpolation=cv2.INTER_AREA).astype(np.int16)
        diffs.append(float(np.abs(small - prev_small).mean()) if prev_small is not None else 0.0)
        prev_small = small
        t = n / fps_guess
        if t >= next_sample_t:
            next_sample_t += 1.0 / SAMPLE_HZ
            s = {"i": n, "faces": [], "motion": None}
            _, faces = detector.detect(frame)
            if faces is not None:
                for f in faces:
                    fx, fy, fw, fh, score = float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[-1])
                    if score >= FACE_SCORE:
                        s["faces"].append((fx / w, fy / h, fw / w, fh / h, _lip_motion(gray, hist, fx, fy, fw, fh)))
            # motion with the camera's own pan removed
            mg = cv2.GaussianBlur(cv2.resize(gray, (160, max(2, round(160 * h / w)))), (5, 5), 0).astype(np.float32)
            if prev_motion is not None and prev_motion.shape == mg.shape:
                (dx, dy), _ = cv2.phaseCorrelate(prev_motion, mg)
                m = np.float32([[1, 0, dx], [0, 1, dy]])
                shifted = cv2.warpAffine(prev_motion, m, (mg.shape[1], mg.shape[0]), borderMode=cv2.BORDER_REPLICATE)
                d = np.abs(mg - shifted)
                d[:, :4] = 0
                d[:, -4:] = 0
                mask = d > 18
                energy = float(mask.mean())
                if energy > 0.004:
                    cols = mask.sum(axis=0).astype(float)
                    cum = np.cumsum(cols) / cols.sum()
                    xs = (np.arange(len(cols)) + 0.5) / len(cols)
                    s["motion"] = (float((cols * xs).sum() / cols.sum()),
                                   float(xs[np.searchsorted(cum, 0.15)]), float(xs[min(len(xs) - 1, np.searchsorted(cum, 0.85))]),
                                   energy)
            prev_motion = mg
            samples.append(s)
        hist.append(gray)
        n += 1
        if on_progress and n % 15 == 0:
            on_progress(min(1.0, (n / fps_guess) / duration) if duration else 0.0)
    proc.stdout.close()
    proc.wait()
    if n == 0:
        raise RuntimeError("no frames decoded")

    framing.fps = rate
    fps = rate  # analysed at the source's own frame rate, so frame i is at i / rate in the render too
    times = [i / fps for i in range(n)]
    for s in samples:
        s["t"] = s["i"] / fps

    # ---- scene cuts
    cuts = [0]
    d = np.array(diffs)
    min_gap = int(0.4 * fps)
    for i in range(1, n):
        local = np.median(d[max(1, i - 15): i + 16]) if n > 2 else 0
        if d[i] > CUT_MIN and d[i] > 3.0 * local and i - cuts[-1] >= min_gap:
            cuts.append(i)
    bounds = cuts + [n]

    min_face = MIN_FACE_WIDE if prefer_fill else MIN_FACE_H

    # ---- per shot decision. Each entry: dict(a, b, mode, reason, zoom, track[per sample])
    # a track entry is (cx, left, right, cy, head_top, chin), or None when there is nothing to aim at
    shots: list[dict] = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        ss = [s for s in samples if a <= s["i"] < b]
        if not ss:  # very short shot: use the nearest sample
            ss = [min(samples, key=lambda s: abs(s["i"] - a))]
        people = _people(ss, min_face, aspect, crop_w, z_cap)
        if people is None and prefer_fill and (b - a) / fps >= 0.5:
            # nothing found at 960px: look again, sharper, before calling it "no subject"
            if _probe_faces(ffmpeg, src, start, fps, a, b, ss):
                people = _people(ss, PROBE_MIN_FACE, aspect, crop_w, z_cap)
        if people is not None and people.kind == "split":
            shots.append(dict(a=a, b=b, mode="split", reason="two people", zoom=1.0, track=[], panels=people.panels))
            continue
        if people is not None and people.kind == "fill":
            if people.small and people.zoom < 1.12 and z_cap < 1.12:
                # the source can't be enlarged enough to make this wide shot worth cropping
                shots.append(dict(a=a, b=b, mode="blur", reason="low-res", zoom=1.0, track=[]))
            else:
                shots.append(dict(a=a, b=b, mode="fill", reason=people.reason, zoom=round(people.zoom, 3),
                                  track=people.entries, breaks=people.breaks))
            continue
        if people is not None:   # a crowd, or several people who can't share a crop and nobody is clearly talking
            shots.append(dict(a=a, b=b, mode="blur", reason=people.kind, zoom=1.0, track=[]))
            continue
        any_faces = any(s["faces"] for s in ss)
        motion = [s["motion"] for s in ss if s["motion"] is not None]
        tight = [m for m in motion if (m[2] - m[1]) <= crop_w * 1.1]
        if len(motion) >= 0.5 * len(ss) and len(tight) >= 0.6 * len(motion):
            tr = [((s["motion"][0], None, None, None, None, None)
                   if s["motion"] and (s["motion"][2] - s["motion"][1]) <= crop_w * 1.1 else None) for s in ss]
            shots.append(dict(a=a, b=b, mode="fill", reason="action", zoom=1.0, track=tr))
        else:
            # faces that were too small to use (prefer_fill off) are a "wide" shot, otherwise slides etc.
            shots.append(dict(a=a, b=b, mode="blur", reason="wide" if (any_faces and not prefer_fill) else "no subject",
                              zoom=1.0, track=[]))

    # ---- short shots
    dur = lambda sh: (sh["b"] - sh["a"]) / fps  # noqa: E731
    if prefer_fill and len(shots) > 1:
        # a quick blurred shot beside a filled one becomes filled (framed on its own subject if it has one)
        for _ in range(2):
            for k, sh in enumerate(shots):
                if sh["mode"] != "blur" or dur(sh) >= SHORT_BLUR:
                    continue
                nb = [shots[j] for j in (k - 1, k + 1) if 0 <= j < len(shots)]
                if any(x["mode"] == "fill" for x in nb):
                    ss = [s for s in samples if sh["a"] <= s["i"] < sh["b"]] or [min(samples, key=lambda s: abs(s["i"] - sh["a"]))]
                    people = _people(ss, min_face, aspect, crop_w, z_cap, force_fill=True)
                    sh.update(mode="fill", reason="short", zoom=1.0, track=people.entries if people else [],
                              breaks=people.breaks if people else [])
    for k, sh in enumerate(shots):          # a tiny filled shot between blurred ones: no layout flicker
        if dur(sh) < MIN_SHOT and sh["mode"] in ("fill", "split") and 0 < k < len(shots) - 1 and sh["reason"] != "vertical":
            if shots[k - 1]["mode"] == "blur" and shots[k + 1]["mode"] == "blur":
                sh.update(mode="blur", reason="short", zoom=1.0, track=[])
    if len(shots) > 1:
        for k, sh in enumerate(shots):      # very short shots take the layout of the previous (or next) one
            if dur(sh) < MIN_SHOT and not prefer_fill:
                ref = shots[k - 1] if k > 0 else shots[k + 1]
                if ref["mode"] != sh["mode"]:
                    sh.update(mode=ref["mode"], reason="short", zoom=1.0 if ref["mode"] == "blur" else sh["zoom"],
                              track=sh["track"] if ref["mode"] == "fill" else [])

    # ---- crop paths
    offsets: list[float | None] = [None] * n
    subjects: dict[int, tuple | None] = {}
    tops = [0.0] * n
    heights = [1.0] * n
    for sh in shots:
        a, b, mode = sh["a"], sh["b"], sh["mode"]
        framing.shots.append(Shot(a / fps, b / fps, mode, sh["reason"], sh["zoom"],
                                  sh.get("panels") if mode == "split" else None))
        if mode != "fill":
            continue
        ss = [s for s in samples if a <= s["i"] < b] or [min(samples, key=lambda s: abs(s["i"] - a))]
        tr = sh["track"] or [None] * len(ss)
        wh = 1.0 / sh["zoom"]
        cw = crop_w / sh["zoom"]
        calm = 0.6 if sh["reason"] in ("face", "speaker", "person") else 0.8
        cols = [[t[c] if t else None for t in tr] for c in range(6)]
        brk = sh.get("breaks") or []
        xs = _by_segments(lambda i, j: _camera_x(cols[0][i:j], cols[1][i:j], cols[2][i:j], cw, SAMPLE_HZ, calm),
                          len(ss), brk, SAMPLE_HZ)
        if sh["zoom"] > 1.01:
            ys = _by_segments(lambda i, j: _camera_y(cols[3][i:j], cols[4][i:j], cols[5][i:j], wh, SAMPLE_HZ),
                              len(ss), brk, SAMPLE_HZ, glide=0.7)
        else:
            ys = [0.0] * len(ss)
        st = [s["t"] for s in ss]
        for s_, t_ in zip(ss, tr):
            subjects[s_["i"]] = t_
        for i in range(a, b):
            offsets[i] = float(np.interp(times[i], st, xs))
            tops[i] = float(np.interp(times[i], st, ys))
            heights[i] = wh
    framing.times = times
    framing.offsets = offsets
    framing.tops = tops
    framing.heights = heights
    framing.debug = {"diffs": diffs, "cuts": cuts, "samples": samples, "fps": fps, "subjects": subjects}
    if on_progress:
        on_progress(1.0)
    return framing


def _lowres_message(w: int, h: int, up: float) -> str:
    return (f"This source is only {w}x{h}, so the vertical crop has to be enlarged {up:.1f}x and will look soft. "
            "A 1080p or larger source gives a sharper Short. (Wide shots are not zoomed in further.)")


def forced(framing_mode: str, aspect: float, duration: float) -> Framing:
    """A whole-clip layout without analysis (layout=blur, or fill without OpenCV)."""
    crop_w = min(1.0, (9 / 16) / aspect) if aspect else 0.316
    f = Framing(aspect=aspect, crop_w=crop_w)
    f.shots = [Shot(0.0, duration, framing_mode, "forced")]
    f.times = [0.0]
    f.offsets = [(1 - crop_w) / 2 if framing_mode == "fill" else None]
    f.tops, f.heights = [0.0], [1.0]
    return f


def ffprobe_for(ffmpeg: str) -> str | None:
    p = Path(ffmpeg)
    sib = p.with_name("ffprobe" + p.suffix)
    return str(sib) if sib.exists() else shutil.which("ffprobe")


if __name__ == "__main__":  # quick manual check: python -m clipforge.framing VIDEO START DURATION
    fr = analyze(shutil.which("ffmpeg") or "ffmpeg", Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]))
    for s in fr.shots:
        print(f"{s.start:6.2f}-{s.end:6.2f}  {s.mode:4}  {s.reason:10} zoom {s.zoom:.2f}")
    print(fr.summary())
    for wmsg in fr.warnings:
        print("Warning:", wmsg)


# --------------------------------------------------------------------------- light scan: faces and on-screen text

SCAN_W = 640               # width the light scan works at
CLEAR_FACE_H = 0.05        # a face at least this tall (fraction of the frame) counts as a clear person


def _text_boxes(gray) -> list[tuple[float, float, float, float]]:
    """Boxes (x, y, w, h as fractions of the frame) that look like lines of bright or high-contrast text.

    No OCR: strong edges are merged sideways into line-shaped blobs and kept only if they are wide, short,
    densely but not solidly filled, and contrasty. Anything doubtful is dropped, so callers can treat a hit
    as likely text and silence as 'unknown'."""
    import cv2
    import numpy as np

    h, w = gray.shape
    grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    _, edges = cv2.threshold(grad, 60, 255, cv2.THRESH_BINARY)
    line = cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, w // 40), 3))
    merged = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, line)
    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        if bh < 0.012 * h or bh > 0.10 * h or bw < 0.06 * w or bw / max(1, bh) < 2.5:
            continue
        fill = float(edges[y:y + bh, x:x + bw].mean()) / 255.0
        if not 0.16 <= fill <= 0.75:
            continue
        patch = gray[y:y + bh, x:x + bw]
        if float(patch.std()) < 45 and float(np.percentile(patch, 95)) < 205:
            continue
        boxes.append((x / w, y / h, bw / w, bh / h))
    return boxes


def scan(ffmpeg: str, src: Path, start: float, duration: float, hz: float = 2.0, want_text: bool = True) -> dict | None:
    """A quick look at [start, start+duration]: faces and likely on-screen text, `hz` samples per second.

    Returns {"aspect": width/height, "samples": [{"t": seconds from start, "faces": [(x, y, w, h), ...],
    "text": [(x, y, w, h), ...]}]} with every box as a fraction of the frame, or None if OpenCV or the face
    model isn't there or the frames can't be read. Never raises."""
    ok, _ = available()
    if not ok or duration <= 0:
        return None
    try:
        import cv2
        import numpy as np

        os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
        try:
            cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
        except Exception:
            pass
        probe = subprocess.run(
            [ffmpeg, "-v", "error", "-nostdin", "-ss", f"{start:.3f}", "-i", str(src), "-frames:v", "1",
             "-vf", f"scale={SCAN_W}:-2", "-pix_fmt", "gray", "-f", "rawvideo", "-"],
            capture_output=True, timeout=120).stdout
        if not probe:
            return None
        w, h = SCAN_W, len(probe) // SCAN_W
        detector = cv2.FaceDetectorYN.create(str(MODEL), "", (w, h), FACE_SCORE, 0.3, 50)
        cmd = [ffmpeg, "-v", "error", "-nostdin", "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{duration:.3f}",
               "-an", "-vf", f"fps={hz},scale={w}:{h}", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        samples = []
        n = 0
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(w * h * 3)
            if len(buf) < w * h * 3:
                break
            frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            faces = []
            _, found = detector.detect(frame)
            if found is not None:
                for f in found:
                    if float(f[-1]) >= FACE_SCORE:
                        faces.append((float(f[0]) / w, float(f[1]) / h, float(f[2]) / w, float(f[3]) / h))
            text = _text_boxes(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)) if want_text else []
            samples.append({"t": n / hz, "faces": faces, "text": text})
            n += 1
        proc.stdout.close()
        proc.wait()
        if not samples:
            return None
        return {"aspect": w / h, "samples": samples}
    except Exception:
        return None


def no_face_share(scan_result: dict | None) -> float | None:
    """Share (0..1) of the sampled moments with no clear person or face; None if there is no scan."""
    if not scan_result or not scan_result.get("samples"):
        return None
    samples = scan_result["samples"]
    empty = sum(1 for s in samples if not any(f[3] >= CLEAR_FACE_H for f in s["faces"]))
    return empty / len(samples)
