"""Hooks: how strong a clip's first sentence is as a standalone opening, and the short on-screen hook title.

hook_strength() is a cheap local guess (0..1) that also feeds the clip ranking (see ranking.py). The title itself
comes from Gemini in the same selection request (no extra request); clean_title() makes it safe to draw.
"""

from __future__ import annotations

import re

TITLE_MAX_WORDS = 6
TITLE_MAX_CHARS = 42

# Openings that lean on something said earlier.
_DEPENDENT = {"and", "but", "so", "because", "then", "also", "or", "yet", "anyway", "however", "though", "which",
              "who", "he", "she", "they", "it", "its", "them", "those", "these", "that's", "thats", "well", "yeah",
              "okay", "ok", "right", "like", "cause", "plus", "still"}
_GREETINGS = {"hi", "hey", "hello", "welcome", "greetings", "yo"}
_POWER = {"never", "secret", "why", "how", "worst", "best", "mistake", "nobody", "truth", "actually", "insane",
          "crazy", "free", "stop", "biggest", "only", "everyone", "wrong", "real", "most", "first", "last", "why",
          "dangerous", "shocking", "unbelievable", "hidden", "ruined", "changed", "proof", "scam", "worth"}

SORT_BONUS = 12.0             # a moment's score moves up to +/-6 points for hook strength (selection order only)

# Tune here: points added to / removed from the 0..1 strength.
BASE = 0.50
QUESTION_BONUS = 0.18
NUMBER_BONUS = 0.12
POWER_BONUS = 0.10
GOOD_LENGTH_BONUS = 0.10      # 5-16 words
LONG_PENALTY = 0.18           # more than 25 words
DEPENDENT_PENALTY = 0.35
GREETING_PENALTY = 0.25
SHORT_PENALTY = 0.15          # fewer than 4 words


def first_sentence(text: str) -> str:
    m = re.match(r"\s*(.+?[.?!…])(\s|$)", text.strip(), re.S)
    return (m.group(1) if m else text.strip())


def hook_strength(text: str) -> float:
    """0 (depends on earlier context / empty) to 1 (a punchy, self-contained opening)."""
    s = first_sentence(text or "")
    toks = re.findall(r"[A-Za-z0-9'%$]+", s)
    if not toks:
        return 0.0
    low = [t.lower() for t in toks]
    score = BASE
    if s.rstrip().endswith("?") or low[0] in {"why", "how", "what", "who", "when", "ever", "did", "do", "can"}:
        score += QUESTION_BONUS
    if any(ch.isdigit() for ch in s):
        score += NUMBER_BONUS
    if any(t in _POWER for t in low):
        score += POWER_BONUS
    n = len(toks)
    if 5 <= n <= 16:
        score += GOOD_LENGTH_BONUS
    elif n > 25:
        score -= LONG_PENALTY
    elif n < 4:
        score -= SHORT_PENALTY
    if low[0] in _DEPENDENT:
        score -= DEPENDENT_PENALTY
    if low[0] in _GREETINGS:
        score -= GREETING_PENALTY
    return round(max(0.0, min(1.0, score)), 3)


def clean_title(value, fallback: str = "") -> str:
    """At most TITLE_MAX_WORDS words and TITLE_MAX_CHARS characters, no emoji or markup; falls back to `fallback`."""
    def tidy(v) -> str:
        v = re.sub(r"[{}\\\r\n]", " ", str(v or ""))
        v = re.sub(r"[^\w\s'’!?%$&.,:\-]", "", v)       # no emoji / symbols the font can't draw
        words = v.split()[:TITLE_MAX_WORDS]
        out = " ".join(words).strip(" .,:-")
        while len(out) > TITLE_MAX_CHARS and " " in out:
            out = out.rsplit(" ", 1)[0].strip(" .,:-")
        return out[:TITLE_MAX_CHARS]
    return tidy(value) or tidy(fallback)


# --------------------------------------------------------------------------- payoff and context (ranking signals)

_CONTEXT_PHRASES = ("like i said", "as i said", "as i mentioned", "i mentioned", "earlier", "last time", "we talked about",
                    "remember when", "that thing", "those guys", "the other day", "as we saw", "going back to",
                    "to continue", "as i was saying", "anyway")
_CONCLUDING = ("that's why", "that is why", "which is why", "the point is", "the key is", "the secret is", "remember",
               "in the end", "at the end of the day", "that's the", "that is the", "means", "is freedom", "wins",
               "so you", "so if you", "this is how", "that's how", "the lesson", "bottom line", "the truth")
_TRAILING = {"and", "but", "so", "because", "to", "of", "the", "a", "an", "or", "that", "which", "with", "for", "in", "on",
             "if", "when", "then", "as", "like", "i", "you", "we", "they"}
_NEXT_TOPIC = ("let's talk", "let us talk", "next,", "now i'll", "now i will", "in the next", "coming up", "i'll show you")


def context_free(opening: str) -> float:
    """1.0 = the opening makes sense alone; lower when it leans on something said earlier."""
    s = first_sentence(opening or "").lower()
    toks = re.findall(r"[a-z0-9']+", s)
    if not toks:
        return 0.0
    score = 1.0
    if toks[0] in _DEPENDENT:
        score -= 0.5
    if toks[0] in _GREETINGS:
        score -= 0.3
    if any(p in s for p in _CONTEXT_PHRASES):
        score -= 0.35
    if toks[0] in {"it", "they", "he", "she", "this", "that", "these", "those", "them"}:
        score -= 0.2
    return round(max(0.0, min(1.0, score)), 3)


def last_sentence(text: str) -> str:
    parts = re.findall(r"[^.?!\u2026]+[.?!\u2026]?", (text or "").strip())
    return (parts[-1] if parts else (text or "")).strip()


def payoff_strength(closing: str) -> float:
    """0..1: does the clip end on a payoff (a conclusion), not a question, a cliffhanger or a trailing half-sentence?"""
    s = last_sentence(closing)
    low = s.lower()
    toks = re.findall(r"[a-z0-9']+", low)
    if not toks:
        return 0.0
    score = 0.5
    if s.rstrip().endswith("?"):
        score -= 0.25
    if any(p in low for p in _NEXT_TOPIC) or low.rstrip().endswith(":"):
        score -= 0.4
    if toks[-1] in _TRAILING:
        score -= 0.3
    if any(p in low for p in _CONCLUDING):
        score += 0.2
    if any(ch.isdigit() for ch in s):
        score += 0.05
    if 5 <= len(toks) <= 25:
        score += 0.1
    if s.rstrip().endswith("."):
        score += 0.1
    return round(max(0.0, min(1.0, score)), 3)
