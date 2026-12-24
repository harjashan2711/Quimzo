"""One caption position for the whole clip.

The caption presets (F, E) are drawn at a fixed place; this module checks where the mouths are across the whole clip
(from the face scan) and decides, once, whether the default place is fine or whether one alternative place should be
used for the entire clip. Captions are never moved per caption or per shot.

    default place  -> kept if the mouth would be covered for at most MAX_COVER (40%) of the clip
    otherwise      -> the first slightly lower place (inside the platform's safe margin) that stays within that limit
                      (none within the limit: the one that covers the mouth least, and the log says so)
    Captions are never moved to the upper third (it puts them on foreheads).
"""

from __future__ import annotations

import re

FIXED_FLAG = "Quimzo-FixedPlacement: 1"
MAX_COVER = 0.40
LOWER_STEPS = (40, 80, 120)      # "slightly lower": pixels below the default centre
LOWEST_BLOCK_BOTTOM = 1600       # the caption block never reaches below this (the references go to 84% = 1612; the bottom UI starts ~1650)
SAMPLE_STEP = 0.5
HOLD = 1.0                       # a face seen within this many seconds still counts (the detector misses frames)
MOUTH_FROM, MOUTH_TO = 0.60, 0.92   # the mouth sits this far down the face box
SIDE_PAD = 20

_ROW = re.compile(r"^(Dialogue: \d+,)([^,]*),([^,]*),([^,]*),(c\d+),0,0,0,blk=(\d+);w=(\d+),(.*)$")
_POS = re.compile(r"\\pos\((\d+),(\d+)\)")


def is_fixed(ass_text: str) -> bool:
    return FIXED_FLAG in ass_text


def _secs(t: str) -> float:
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def parse_events(ass_text: str) -> list[dict]:
    """The caption events of a preset .ass file: time span, block size and the (single) position."""
    out = []
    for row in ass_text.splitlines():
        m = _ROW.match(row)
        pos = _POS.search(row)
        if m and pos:
            out.append({"start": _secs(m.group(2)), "end": _secs(m.group(3)), "h": int(m.group(6)),
                        "w": int(m.group(7)), "x": int(pos.group(1)), "y": int(pos.group(2))})
    return out


def mouth_samples(faces_by_time: list[tuple[float, list[tuple[float, float, float, float]]]], duration: float):
    """[(t, [mouth boxes])] every SAMPLE_STEP seconds. faces_by_time: (t, face boxes in output pixels).

    A face seen up to HOLD seconds earlier is carried forward, so a missed detection doesn't make the mouth vanish."""
    out, t = [], 0.0
    seen = sorted(faces_by_time, key=lambda s: s[0])
    while t < duration:
        near = [s for s in seen if abs(s[0] - t) <= SAMPLE_STEP / 2 + 1e-6 and s[1]]
        if not near:
            past = [s for s in seen if 0 <= t - s[0] <= HOLD and s[1]]
            near = past[-1:]
        boxes = []
        for _, faces in near:
            for x0, y0, x1, y1 in faces:
                h = y1 - y0
                boxes.append((x0, y0 + MOUTH_FROM * h, x1, y0 + MOUTH_TO * h))
        out.append((t, boxes))
        t += SAMPLE_STEP
    return out


def coverage(events: list[dict], mouths, y: float) -> float:
    """Share of the clip (0..1) during which a visible caption at centre `y` overlaps a mouth."""
    if not mouths:
        return 0.0
    hit = 0
    for t, boxes in mouths:
        if not boxes:
            continue
        for ev in events:
            if not (ev["start"] <= t < ev["end"]):
                continue
            c = (ev["x"] - ev["w"] / 2 - SIDE_PAD, y - ev["h"] / 2, ev["x"] + ev["w"] / 2 + SIDE_PAD, y + ev["h"] / 2)
            if any(c[0] < b[2] and b[0] < c[2] and c[1] < b[3] and b[1] < c[3] for b in boxes):
                hit += 1
                break
    return hit / len(mouths)


def choose(events: list[dict], mouths, default_y: int) -> tuple[int, str]:
    """(centre y for the whole clip, sentence for the job log). Captions never go to the upper third."""
    h = max((e["h"] for e in events), default=0)
    cands = [(default_y, "the usual place in the lower third")]
    cands += [(default_y + d, f"slightly lower ({d} px)") for d in LOWER_STEPS if default_y + d + h / 2 <= LOWEST_BLOCK_BOTTOM]
    cover = [(y, label, coverage(events, mouths, y)) for y, label in cands]
    y0, _, c0 = cover[0]
    if c0 <= MAX_COVER:
        return y0, f"Captions: one fixed place for the whole clip, {cover[0][1]} (y={y0}); it covers the mouth {c0:.0%} of the clip"
    for y, label, c in cover[1:]:
        if c <= MAX_COVER:
            return y, (f"Captions: one fixed place for the whole clip, moved {label} (y={y}) because the usual place "
                       f"covers the mouth {c0:.0%} of the clip (more than {MAX_COVER:.0%}); here it covers {c:.0%}")
    y, label, c = min(cover, key=lambda r: (r[2], cover.index(r)))
    return y, (f"Captions: one fixed place for the whole clip, {label} (y={y}); no lower-third place keeps the mouth under "
               f"{MAX_COVER:.0%} (the usual place covers it {c0:.0%}), this one covers {c:.0%}")


def apply(ass_text: str, y: int) -> str:
    """The same file with every caption at centre y (the hook title and other lines are left alone)."""
    out = []
    for row in ass_text.split(chr(10)):
        if _ROW.match(row):
            row = _POS.sub(lambda m: r"\pos(%s,%d)" % (m.group(1), y), row)
        out.append(row)
    return chr(10).join(out)


def default_y(events: list[dict]) -> int | None:
    return events[0]["y"] if events else None
