"""Pacing: cut long pauses, breaths, clear fillers and false starts out of a clip, keeping captions and audio in sync.

plan_cuts() decides what to remove (times relative to the clip start), build_clip()/render_paced() writes a tightened
copy of the clip (video + audio, a short audio fade at every join, a tiny punch-in where a cut would make the face
jump), and retime() moves the transcript words onto the new timeline. The normal rendering then works on that copy,
so framing, captions and audio all see the same clip. An optional cold open (a strong line from inside the clip)
is played first.

Modes: "light" (pauses over 0.6 s -> 0.15 s) and "tight" (the default: pauses over 0.45 s -> 0.12 s, breaths between
sentences, false starts like "I, I think").
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from . import audiolevel
from .captions import Word

MAX_PAUSE = 0.6            # light mode: a pause longer than this is shortened ...
KEEP_PAUSE = 0.15          # ... to about this much natural breathing room
MODES = {
    "light": {"max_pause": 0.6, "keep": 0.15, "breath_gap": None, "quiet_rel": 16.0, "false_starts": False},
    "tight": {"max_pause": 0.45, "keep": 0.12, "breath_gap": 0.30, "quiet_rel": 12.0, "false_starts": True},
}
FILLERS = {"um", "umm", "uh", "uhh", "uhm", "erm", "er"}   # "like" and "you know" are never cut
REPEATABLE = {"i", "the", "a", "an", "we", "it", "to", "so", "and", "but", "you", "he", "she", "they", "my", "that",
              "this", "is", "of", "in", "on", "if", "its", "your", "our", "there", "what", "when"}   # "I, I think"
FILLER_MAX = 1.2           # longer than this isn't a plain filler: leave it
FILLER_MIN = 0.10
FILLER_PAD = 0.02          # extra removed on each side of a filler (inside the gap next to it)
MIN_KEEP = 0.30            # never leave a kept piece shorter than this
MIN_TOTAL = 0.40           # don't re-encode for less than this much saved
FADE = 0.012               # seconds of audio fade at each side of every join
FADE_LOUD = 0.025          # ... when the level changes a lot across the cut (a click would be audible)
CLICK_DB = 12.0            # level change across a cut that counts as a possible click
QUIET_REL_DB = 16.0        # kept for tests: the light-mode quiet margin
END_MARGIN = 0.25          # same as the captions: words this close to the clip end don't count
JUMP_SHIFT = 0.04          # a face that moves more than this (fraction of the frame width) across a cut jumps
JUMP_SIZE = 1.10           # ... or changes size by more than this ratio
PUNCH_IN = 1.07            # the tiny zoom that hides such a jump


@dataclass
class Cut:
    start: float            # seconds from the clip start
    end: float
    kind: str               # "pause", "filler" or "falsestart"


def _bare(text: str) -> str:
    return re.sub(r"[^a-z']", "", text.lower())


def _drops_words(c: Cut) -> bool:
    return c.kind in ("filler", "falsestart")


def plan_cuts(words: list[Word], start: float, end: float, profile: list[float] | None = None,
              mode: str = "light") -> list[Cut]:
    """Pauses, breaths, clean filler words and false starts in [start, end]. `words` use source times.

    If an energy profile of the clip is given, a pause is only cut where the audio really is quiet (laughter,
    applause or music between sentences stays). Returns merged, sorted cuts in clip-relative seconds."""
    cfg = MODES.get(mode, MODES["light"])
    inside = [Word(w.start - start, w.end - start, w.text) for w in words
              if w.start >= start - 0.05 and w.start < end - END_MARGIN]
    if len(inside) < 3:
        return []
    speech = audiolevel.percentile(profile, 0.90) if profile else None

    def quiet(a: float, b: float) -> bool:
        if profile is None:
            return True
        seg = audiolevel.window_slice(profile, a, b)
        return bool(seg) and audiolevel.percentile(seg, 0.5) < (speech - cfg["quiet_rel"])

    cuts: list[Cut] = []
    dropped: set[int] = set()
    for i, w in enumerate(inside):
        if _bare(w.text) not in FILLERS or not 0 < i < len(inside) - 1:
            continue
        prev, nxt = inside[i - 1], inside[i + 1]
        dur = w.end - w.start
        if (FILLER_MIN <= dur <= FILLER_MAX and prev.end <= w.start + 0.01 and nxt.start >= w.end - 0.01
                and not prev.text.rstrip().endswith(("?", "!"))):
            cuts.append(Cut(max(prev.end, w.start - FILLER_PAD), min(nxt.start, w.end + FILLER_PAD), "filler"))
            dropped.add(i)
    if cfg["false_starts"]:         # "I, I think": the first of two identical short words goes
        for i in range(1, len(inside) - 1):
            a, b = inside[i], inside[i + 1]
            if i in dropped or _bare(a.text) != _bare(b.text) or _bare(a.text) not in REPEATABLE:
                continue
            prev = inside[i - 1]
            if (b.start - a.end <= 0.6 and prev.end <= a.start + 0.01 and a.end - a.start <= 0.7
                    and not prev.text.rstrip().endswith((".", "?", "!"))):
                cuts.append(Cut(max(prev.end, a.start - FILLER_PAD), max(a.start, b.start - FILLER_PAD), "falsestart"))
                dropped.add(i)
    kept = [w for i, w in enumerate(inside) if i not in dropped]
    for prev, nxt in zip(kept, kept[1:]):
        gap = nxt.start - prev.end
        sentence_end = prev.text.rstrip().endswith((".", "?", "!"))
        limit = cfg["max_pause"]
        if cfg["breath_gap"] is not None and sentence_end:
            limit = cfg["breath_gap"]        # tight: a breath between two sentences is trimmed as well
        if gap > limit and quiet(prev.end, nxt.start):
            a = prev.end + cfg["keep"] / 2
            cuts.append(Cut(a, a + (gap - cfg["keep"]), "pause"))
    cuts.sort(key=lambda c: c.start)
    merged: list[Cut] = []
    for c in cuts:
        if merged and c.start <= merged[-1].end + 1e-6:
            kind = merged[-1].kind if merged[-1].kind != "pause" else c.kind
            merged[-1] = Cut(merged[-1].start, max(merged[-1].end, c.end), kind)
        else:
            merged.append(c)
    result: list[Cut] = []
    last_end = 0.0
    for c in merged:
        if c.start - last_end < MIN_KEEP:     # would leave a sliver before this cut
            continue
        result.append(c)
        last_end = c.end
    if sum(c.end - c.start for c in result) < MIN_TOTAL:
        return []
    return result


def kept_segments(cuts: list[Cut], duration: float) -> list[tuple[float, float]]:
    segs, t = [], 0.0
    for c in cuts:
        if c.start > t:
            segs.append((t, c.start))
        t = max(t, c.end)
    if t < duration:
        segs.append((t, duration))
    return segs


def new_time(t: float, cuts: list[Cut]) -> float:
    """Where clip time t lands after the cuts (a time inside a cut lands on its start)."""
    removed = 0.0
    for c in cuts:
        if t >= c.end:
            removed += c.end - c.start
        elif t > c.start:
            removed += t - c.start
            break
        else:
            break
    return t - removed


def retime(words: list[Word], start: float, end: float, cuts: list[Cut]) -> list[Word]:
    """The clip's words on the tightened timeline (clip starts at 0). Words inside a cut (fillers) are dropped.

    Meant for captions.write_clip_captions(result, 0, new_duration, ...)."""
    out = []
    for w in words:
        if w.start < start - 0.05 or w.start >= end:
            continue
        a, b = max(0.0, w.start - start), w.end - start
        if any(_drops_words(c) and c.start - 0.03 <= a and b <= c.end + 0.03 for c in cuts):
            continue
        out.append(Word(new_time(a, cuts), new_time(b, cuts), w.text))
    return out


def prefix_words(words: list[Word], a: float, b: float) -> list[Word]:
    """The words of the cold-open line (source times a..b) moved to start at 0."""
    return [Word(w.start - a, min(w.end, b) - a, w.text) for w in words if w.start >= a - 0.05 and w.start < b - 0.05]


# --------------------------------------------------------------------------- checking the cut points


def join_fades(profile: list[float] | None, joins: list[float]) -> list[float]:
    """The audio fade (seconds) for each join: longer where the level jumps across the cut (a possible click).

    joins: clip times (before the cut) where one piece ends. The level around the cut is read from the 50 ms profile."""
    out = []
    for t in joins:
        if not profile:
            out.append(FADE)
            continue
        a = audiolevel.window_slice(profile, max(0.0, t - 0.10), t)
        b = audiolevel.window_slice(profile, t, t + 0.10)
        if a and b and abs(sum(a) / len(a) - sum(b) / len(b)) > CLICK_DB:
            out.append(FADE_LOUD)
        else:
            out.append(FADE)
    return out


def face_at(samples: list[dict] | None, t: float):
    """The largest clear face (x, y, w, h fractions) in the scan sample nearest to t, or None."""
    if not samples:
        return None
    s = min(samples, key=lambda s: abs(s["t"] - t))
    if abs(s["t"] - t) > 0.6:
        return None
    faces = [f for f in s["faces"] if f[3] >= 0.05]
    return max(faces, key=lambda f: f[3]) if faces else None


def jump_zooms(segments: list[tuple[float, float]], samples: list[dict] | None, aspect: float) -> list:
    """For every piece after the first: (zoom, cx, cy) if the cut before it makes the face jump, else None.

    A visible jump = the face moves by more than JUMP_SHIFT of the width or changes size by more than JUMP_SIZE.
    The piece after such a cut is punched in a little (PUNCH_IN) around the face, and pieces alternate, so two
    jumps in a row don't both zoom. Without a face scan nothing is changed."""
    zooms: list = [None] * len(segments)
    prev_zoomed = False
    for k in range(1, len(segments)):
        fa, fb = face_at(samples, segments[k - 1][1] - 0.05), face_at(samples, segments[k][0] + 0.05)
        jumpy = False
        if fa and fb:
            shift = abs((fa[0] + fa[2] / 2) - (fb[0] + fb[2] / 2)) + 0.5 * abs((fa[1] + fa[3] / 2) - (fb[1] + fb[3] / 2)) / max(aspect, 0.5)
            ratio = max(fa[3], fb[3]) / max(1e-6, min(fa[3], fb[3]))
            jumpy = shift > JUMP_SHIFT or ratio > JUMP_SIZE
        if jumpy and not prev_zoomed and fb:
            zooms[k] = (PUNCH_IN, fb[0] + fb[2] / 2, fb[1] + fb[3] / 2)
            prev_zoomed = True
        else:
            prev_zoomed = False
    return zooms


# --------------------------------------------------------------------------- writing the tightened clip


def render_paced(ffmpeg: str, src: Path, start: float, duration: float, cuts: list[Cut], dst: Path,
                 prefix: tuple[float, float] | None = None, fades: list[float] | None = None,
                 zooms: list | None = None, size: tuple[int, int] | None = None) -> float | None:
    """Write [start, start+duration] of src to dst with the cuts removed. Returns the new length, or None on failure.

    prefix: a (a, b) range in source seconds played first (the cold open). fades: the audio fade at each join (seconds).
    zooms: per piece (kept pieces only) (zoom, cx, cy) punch-ins; size: the source (w, h), needed for zooms.
    Video and audio are cut at the same instants; the copy is high quality (it is encoded again later)."""
    segs = kept_segments(cuts, duration)
    if not segs:
        return None
    pieces = ([(prefix[0] - start, prefix[1] - start)] if prefix else []) + segs
    n_pre = 1 if prefix else 0
    parts, labels = [], []
    for k, (a, b) in enumerate(pieces):
        vf = f"[0:v]trim=start={a:.4f}:end={b:.4f},setpts=PTS-STARTPTS"
        z = zooms[k - n_pre] if (zooms and k >= n_pre and k - n_pre < len(zooms)) else None
        if z and size and size[0] > 0:
            zoom, cx, cy = z
            w, h = size
            x = min(max(cx - 0.5 / zoom, 0.0), 1.0 - 1.0 / zoom)
            y = min(max(cy - 0.5 / zoom, 0.0), 1.0 - 1.0 / zoom)
            vf += (f",crop=w=trunc(iw/{zoom:.4f}/2)*2:h=trunc(ih/{zoom:.4f}/2)*2:x=iw*{x:.4f}:y=ih*{y:.4f},"
                   f"scale={w}:{h}:flags=lanczos,setsar=1")
        parts.append(vf + f"[v{k}]")
        fade = (fades[k] if fades and k < len(fades) else FADE)
        f_in = (fades[k - 1] if fades and 0 < k <= len(fades) else FADE)
        f_out = fade
        af = f"[0:a]atrim=start={a:.4f}:end={b:.4f},asetpts=PTS-STARTPTS"
        if k > 0:
            af += f",afade=t=in:st=0:d={min(f_in, (b - a) / 3):.4f}"
        if k < len(pieces) - 1:
            af += f",afade=t=out:st={max(0.0, (b - a) - min(f_out, (b - a) / 3)):.4f}:d={min(f_out, (b - a) / 3):.4f}"
        parts.append(af + f"[a{k}]")
        labels.append(f"[v{k}][a{k}]")
    graph = ";".join(parts) + ";" + "".join(labels) + f"concat=n={len(pieces)}:v=1:a=1[v][a]"
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
           "-i", str(src), "-filter_complex", graph, "-map", "[v]", "-map", "[a]",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "12", "-c:a", "aac", "-b:a", "256k", str(dst)]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=1800)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0 or not dst.exists():
        dst.unlink(missing_ok=True)
        return None
    return duration - sum(c.end - c.start for c in cuts) + ((prefix[1] - prefix[0]) if prefix else 0.0)
