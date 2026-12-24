"""Smarter ranking: Gemini's score combined with local signals measured on each candidate clip.

All the tunable numbers live in this file (WEIGHTS and the signal ranges below). Every signal is 0..1 and is
saved per clip in clips.json ("signals"), so future ratings can be used to tune the weights.

    combined = 100 * sum(weight * signal) / sum(weight of the signals that could be measured)

A signal that can't be measured (no audio, no face detector) is left out and the others share its weight, so a
missing signal never lowers a clip's score.
"""

from __future__ import annotations

from . import audiolevel

# ---- the one place to tune the ranking ---------------------------------------------------------------------------
WEIGHTS = {
    "gemini": 0.38,     # Gemini's own 1-100 score (still the biggest single vote)
    "hook": 0.13,       # how strong and self-contained the first sentence is (hooks.hook_strength)
    "context": 0.07,    # the opening does not lean on earlier context (hooks.context_free)
    "payoff": 0.08,     # the clip ends on a payoff, not a question or a half-sentence (hooks.payoff_strength)
    "face": 0.15,       # share of the clip with a clear face (a visible speaker keeps people watching)
    "energy": 0.08,     # how strong the voice is: loudness of the speech
    "pace": 0.06,       # speaking pace in words per second
    "reaction": 0.05,   # laughter or applause bursts between sentences
}
GRAPHIC_PENALTY = 20.0      # points taken off a clip that is mostly graphics (no clear face for GRAPHIC_SHARE or more)
GRAPHIC_SHARE = 0.5

ENERGY_RANGE = (-32.0, -12.0)    # dBFS of the 90th-percentile speech level that maps to 0 .. 1
PACE_IDEAL = (2.2, 3.2)          # words per second that count as a lively but easy pace (signal 1.0)
PACE_ZERO = (1.0, 5.0)           # at or beyond these the pace signal is 0
REACTION_MIN, REACTION_MAX = 0.4, 5.0    # seconds: a burst of laughter/applause lasts this long
REACTION_RISE_DB = 10.0          # a burst is this much louder than the usual level between sentences
REACTION_FULL = 2                # this many bursts = signal 1.0
# -------------------------------------------------------------------------------------------------------------------


def _clamp(v: float) -> float:
    return max(0.0, min(1.0, v))


def energy_signal(profile: list[float] | None) -> float | None:
    if not profile:
        return None
    lo, hi = ENERGY_RANGE
    return round(_clamp((audiolevel.percentile(profile, 0.90) - lo) / (hi - lo)), 3)


def pace_signal(n_words: int, seconds: float) -> float | None:
    if seconds <= 0 or n_words <= 0:
        return None
    wps = n_words / seconds
    a, b = PACE_IDEAL
    lo, hi = PACE_ZERO
    if wps < a:
        return round(_clamp((wps - lo) / (a - lo)), 3)
    if wps > b:
        return round(_clamp((hi - wps) / (hi - b)), 3)
    return 1.0


def reaction_signal(profile: list[float] | None, words, start: float, end: float) -> tuple[float | None, int]:
    """(signal, number of bursts). A burst is a stretch of loud audio where nobody is talking."""
    if not profile:
        return None, 0
    n = len(profile)
    talking = [False] * n
    for w in words:
        if w.end < start or w.start > end:
            continue
        a = max(0, int((w.start - start - 0.1) / audiolevel.WINDOW))
        b = min(n, int((w.end - start + 0.1) / audiolevel.WINDOW) + 1)
        for i in range(a, b):
            talking[i] = True
    quiet = [profile[i] for i in range(n) if not talking[i]]
    if len(quiet) < 10:
        return 0.0, 0
    base = audiolevel.percentile(quiet, 0.5)
    speech = audiolevel.percentile(profile, 0.90)
    bursts, run = 0, 0
    for i in range(n + 1):
        loud = i < n and not talking[i] and profile[i] > base + REACTION_RISE_DB and profile[i] > speech - 14.0
        if loud:
            run += 1
            continue
        secs = run * audiolevel.WINDOW
        if REACTION_MIN <= secs <= REACTION_MAX:
            bursts += 1
        run = 0
    return round(_clamp(bursts / REACTION_FULL), 3), bursts


def local_signals(profile: list[float] | None, words, start: float, end: float, hook: float | None,
                  no_face_share: float | None, payoff: float | None = None, context: float | None = None) -> dict:
    """The signals for one candidate clip (None = couldn't be measured)."""
    inside = [w for w in words if start - 0.05 <= w.start < end]
    reaction, bursts = reaction_signal(profile, words, start, end)
    return {
        "hook": hook,
        "payoff": payoff,
        "context": context,
        "face": None if no_face_share is None else round(1.0 - no_face_share, 3),
        "energy": energy_signal(profile),
        "pace": pace_signal(len(inside), end - start),
        "reaction": reaction,
        "reaction_bursts": bursts if reaction is not None else None,
        "no_face_share": None if no_face_share is None else round(no_face_share, 3),
    }


def combine(gemini_score: float, signals: dict, weights: dict | None = None) -> float:
    """The 0-100 rank score of one clip."""
    weights = weights or WEIGHTS
    values = {"gemini": _clamp(gemini_score / 100.0), **{k: signals.get(k) for k in weights if k != "gemini"}}
    used = {k: w for k, w in weights.items() if values.get(k) is not None}
    total = sum(used.values())
    if total <= 0:
        return float(gemini_score)
    score = 100.0 * sum(w * values[k] for k, w in used.items()) / total
    share = signals.get("no_face_share")
    if share is not None and share > GRAPHIC_SHARE:
        score -= GRAPHIC_PENALTY
    return round(score, 2)
