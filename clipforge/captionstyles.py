"""Caption presets for comparison (selected with --caption-style). The default style is not touched.

    E  Editorial     small lowercase sans, one key word about 3x larger, soft shadow, no box or outline,
                     at chest level (matches the "Sample Podcast Clipping" reference).
    F  Compact bold  small heavy uppercase sans in one or two short lines, strong soft shadow, one highlighted
                     word per caption alternating #5FE6D4 / #FFD54A, in the lower third (matches the
                     "WHOP CLIPPING EXPLAINED" reference).
    A  Clean         the existing clean Lagoon style at 55% of its current size, kept for comparison.

Sizes were measured frame by frame on the two 720x1280 reference Shorts (quality/captions_/), as a fraction of the
frame height, and are set below as fractions of the 1920 px output height:
    E: small words about 3.4% (em), key word 3x that, capped at 70% of the frame width, centred at 58.5% height.
    F: em about 3.2% (cap height 2.3%), highlighted word 1.33x, two lines 1.45 em apart, lower third.
All presets: 2 to 5 words per caption, at least 0.5 s on screen, nothing past the clip end, key words are nouns,
numbers, names or strong verbs (never "when", "at", "the", "is").
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path

from .captions import (HARD_END, PAUSE_SECONDS, WIDTH, HEIGHT, Caption, Word, _ass_text, _ass_time, _boundary_cost,
                       clamp_captions, hook_title_event, words_in_range, write_ass)
from .textmetrics import FontMetrics

FONT_DIR = Path(__file__).resolve().parent / "fonts"
INTER = FONT_DIR / "Inter-Bold.otf"
MONT_EXTRABOLD = FONT_DIR / "Montserrat-ExtraBold.ttf"
MONT_BLACK = FONT_DIR / "Montserrat-Black.ttf"

STYLES = ("default", "E", "F", "A")        # "default" is the internal name of the older large style ("classic")
ALIASES = {"editorial": "E", "compact": "F", "compact-bold": "F", "clean": "A", "e": "E", "f": "F", "a": "A",
           "default": "default", "classic": "default"}

MINT, YELLOW = "5FE6D4", "FFD54A"
SOFT_MINT = "AFF2E9"          # a light tint of #5FE6D4 for key words on the editorial preset

MIN_WORDS, MAX_WORDS = 2, 5
MIN_SHOW = 0.50               # seconds every caption stays on screen
MAX_SHOW = 3.2
BRIDGE_GAP = 0.25             # hold a caption over a gap this small so it doesn't flicker
MAX_DELAY = 0.35              # a caption may appear this late (seconds after its first word) to keep the one before at 0.5 s
TAIL = 0.15                   # a caption lingers this long after its last word if nothing follows soon

# ---- measured sizes, as a fraction of the 1920 px frame height
E_SMALL_EM = 0.034
E_KEY_RATIO = 3.0
E_KEY_MAX_WIDTH = 0.70 * WIDTH
E_ROW_MAX_WIDTH = 0.80 * WIDTH
E_CENTER_Y = round(0.585 * HEIGHT)       # chest level
E_MAX_CHARS = 30
F_EM = 0.032
F_KEY_RATIO = 1.33
F_LINE_PITCH = 1.45                       # line spacing measured on the reference, in em (libass' natural 1.56 em is used)
F_CENTER_Y = 1340                         # lower third, above the Shorts/Reels bottom UI (y 1440)
F_MAX_WIDTH = 0.80 * WIDTH
F_MAX_CHARS = 26
A_SCALE = 0.55
PRESET_SAFE_BOTTOM = 1650                 # the references sit as low as 84% of the height; only used to get clear of a face
A_MAX_CHARS = 30


def normalize_style(name: str | None) -> str:
    key = (name or "default").strip().lower()
    if key not in ALIASES:
        raise ValueError(f"unknown caption style {name!r} (choose from: F, E, A, classic)")
    return ALIASES[key]


# --------------------------------------------------------------------------- key words

_STOP = set("""
a an the and or but nor so yet if then than that this these those there here when whenever where wherever while why how
what which who whom whose whether at by for from in into of off on onto out over per to up via with within without
about above across after against along among around before behind below beneath beside between beyond during except
inside near outside since through throughout toward towards under until upon
i me my mine myself you your yours yourself he him his himself she her hers herself it its itself we us our ours
ourselves they them their theirs themselves one ones someone something anyone anything everyone everything
am is are was were be been being do does did done doing have has had having will would shall should can could may
might must cannot get gets got getting go goes going went gone let lets make makes made
not no yes yeah okay ok oh um uh erm hmm well like just really very quite pretty too also even still only
actually basically literally honestly probably maybe kind sort lot lots bit much many more most some any all each
every other another such own same both either neither few little less least
now ever never always often sometimes usually again already soon later
mean means know knows think thinks said say says see sees look looks want wants need needs
""".split())
_CONTRACTION = re.compile(r"^(i|you|he|she|it|we|they|that|there|here|what|who|how|let|don|doesn|didn|isn|aren|wasn|"
                          r"weren|won|wouldn|couldn|shouldn|can|haven|hasn|hadn)['’]", re.I)
_NUMBER_WORDS = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
                 "twelve", "thirteen", "fifteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty",
                 "ninety", "hundred", "thousand", "million", "billion", "trillion", "first", "second", "third",
                 "double", "triple", "half"}
_NUMBER_WORDS -= {"one"}      # "one" is mostly a pronoun ("one of them")
_STRONG_VERBS = {
    "stop", "start", "build", "buy", "sell", "win", "lose", "lost", "break", "broke", "fix", "grow", "quit", "fail",
    "failed", "change", "changed", "create", "destroy", "destroyed", "ruin", "ruined", "love", "hate", "crush",
    "kill", "save", "pay", "paid", "earn", "learn", "teach", "prove", "fight", "dominate", "launch", "scale", "cut",
    "risk", "waste", "wasted", "beat", "conquer", "quit", "steal", "burn", "chase", "trap", "trapped", "force",
    "forced", "demand", "choose", "decide", "commit", "protect", "unlock", "transform", "avoid", "escape", "ignore",
    "regret", "master", "crash", "explode", "collapse", "rise", "drop", "skip", "hustle", "invest", "delay",
}
_STRONG = {"crazy", "insane", "huge", "massive", "terrible", "brutal", "dangerous", "impossible", "worst", "best",
           "biggest", "secret", "mistake", "truth", "lie", "freedom", "discipline", "motivation", "fear", "money",
           "success", "failure", "power", "pain", "habit", "goal", "goals", "dream", "dreams", "life", "time"}


def is_number(token: str) -> bool:
    low = token.lower()
    return any(ch.isdigit() for ch in token) or low in _NUMBER_WORDS


def _bare(token: str) -> str:
    return token.strip().strip("\"'.,;:!?()[]-‘’“”")


def key_word_candidates(texts: list[str], after_sentence_end: bool = True) -> list[tuple[float, int, str]]:
    """(score, index, kind) of every word that may be highlighted; kind is number, name, verb or noun.

    Function words, pronouns, auxiliaries, fillers, adverbs ("-ly") and contractions never qualify."""
    out = []
    for i, raw in enumerate(texts):
        w = _bare(raw)
        low = w.lower().replace("’", "'")
        if not w or low in _STOP or _CONTRACTION.match(low) or len(low) < 3 and not any(c.isdigit() for c in low):
            continue
        if is_number(w):
            out.append((4.0, i, "number"))
            continue
        prev_ends = (texts[i - 1].strip().endswith((".", "?", "!")) if i > 0 else after_sentence_end)
        if w[:1].isupper() and not prev_ends and w != "I":
            out.append((3.0, i, "name"))
            continue
        if low in _STRONG_VERBS:
            out.append((2.5, i, "verb"))
            continue
        if low.endswith("ly") or len(low) < 4 or low.endswith("ing") and len(low) < 6:
            continue                    # adverbs and short verb forms are not worth highlighting
        score = 1.0 + 0.12 * min(6, len(low) - 4) + (0.8 if low in _STRONG else 0.0)
        out.append((score, i, "noun"))
    return out


def pick_key_word(texts: list[str], after_sentence_end: bool = True) -> tuple[int, str] | None:
    """The single best word of a caption to highlight, as (index, kind), or None when nothing qualifies."""
    cands = key_word_candidates(texts, after_sentence_end)
    if not cands:
        return None
    score, i, kind = max(cands, key=lambda c: (c[0], -c[1]))
    return i, kind


def clean_picker(texts: list[str]) -> set[int]:
    """write_ass(emphasis_picker=): the same single key word, for the Clean preset."""
    k = pick_key_word(texts)
    return {k[0]} if k else set()


# --------------------------------------------------------------------------- 2-5 word captions, at least 0.5 s

def _glue(words: list[Word]) -> list[Word]:
    merged: list[Word] = []
    for w in words:
        t = w.text.strip()
        if merged and t[:1] in ("-", "'", "’") and len(t) > 1:
            prev = merged[-1]
            merged[-1] = Word(prev.start, max(prev.end, w.end), prev.text.strip() + t)
        elif t:
            merged.append(Word(w.start, w.end, t))
    return merged


def _split_run(run: list[Word], max_chars: int) -> list[list[Word]]:
    n = len(run)
    lo = MIN_WORDS if n >= MIN_WORDS else n
    best = [0.0] + [float("inf")] * n
    back = [0] * (n + 1)
    for i in range(1, n + 1):
        for j in range(max(0, i - MAX_WORDS), i):
            chunk = run[j:i]
            k = len(chunk)
            if k < lo:
                continue
            if k > 1 and (len(" ".join(w.text for w in chunk)) > max_chars or chunk[-1].end - chunk[0].start > MAX_SHOW):
                continue
            cost = best[j] + 1.0 + 0.25 * abs(k - 3)
            if j > 0:
                cost += _boundary_cost(run[j - 1], run[j], run[j - 2] if j >= 2 else None)
            if cost < best[i]:
                best[i], back[i] = cost, j
    if best[n] == float("inf"):
        return [run[i:i + MAX_WORDS] for i in range(0, n, MAX_WORDS)]
    out, i = [], n
    while i > 0:
        out.append(run[back[i]:i])
        i = back[i]
    return out[::-1]


def make_captions(words: list[Word], max_chars: int) -> list[Caption]:
    """Natural phrases of 2 to 5 words, each on screen for at least MIN_SHOW seconds (when the speech allows).

    A caption that would be too short is joined to a neighbour (never past 5 words) or held a little longer into
    the gap after it; only if neither is possible does it stay shorter."""
    merged = _glue(words)
    groups: list[list[Word]] = []
    run: list[Word] = []
    for w in merged:
        if run and w.start - run[-1].end >= PAUSE_SECONDS:
            groups += _split_run(run, max_chars)
            run = []
        run.append(w)
        if w.text.strip().rstrip("\"')”’")[-1:] in tuple(HARD_END):
            groups += _split_run(run, max_chars)
            run = []
    if run:
        groups += _split_run(run, max_chars)
    # a lone word (a one-word sentence) joins a neighbour when the limit allows
    i = 0
    while i < len(groups):
        if len(groups[i]) < MIN_WORDS and len(groups) > 1:
            if i > 0 and len(groups[i - 1]) + len(groups[i]) <= MAX_WORDS:
                groups[i - 1] += groups.pop(i)
                continue
            if i + 1 < len(groups) and len(groups[i]) + len(groups[i + 1]) <= MAX_WORDS:
                groups[i + 1] = groups[i] + groups[i + 1]
                groups.pop(i)
                continue
        i += 1

    def span_end(k: int) -> float:
        g = groups[k]
        nxt = groups[k + 1][0].start if k + 1 < len(groups) else None
        end = g[-1].end
        if nxt is not None and nxt - end < BRIDGE_GAP:
            return nxt
        return min(end + TAIL, nxt - 0.02) if nxt is not None else end + TAIL

    changed = True
    while changed:                              # join captions that can't reach MIN_SHOW
        changed = False
        for k in range(len(groups)):
            if max(span_end(k), groups[k][0].start + MIN_SHOW) - groups[k][0].start >= MIN_SHOW and \
                    span_end(k) - groups[k][0].start >= MIN_SHOW:
                continue
            nxt = groups[k + 1][0].start if k + 1 < len(groups) else None
            room = (nxt - 0.02 - groups[k][0].start) if nxt is not None else MIN_SHOW
            if room >= MIN_SHOW:
                continue                         # can be held long enough into the following gap
            if k + 1 < len(groups) and len(groups[k]) + len(groups[k + 1]) <= MAX_WORDS:
                groups[k] += groups.pop(k + 1)
                changed = True
                break
            if k > 0 and len(groups[k - 1]) + len(groups[k]) <= MAX_WORDS:
                groups[k - 1] += groups.pop(k)
                changed = True
                break
    caps: list[Caption] = []
    prev_end = -1.0
    for k, g in enumerate(groups):
        # a caption that can't be joined to a neighbour still gets its full MIN_SHOW: the next one starts a little
        # later instead (at most MAX_DELAY behind its first word, so the text never drifts far from the speech)
        start = max(g[0].start, prev_end + 0.02)
        if start - g[0].start > MAX_DELAY:
            start = g[0].start + MAX_DELAY
            if caps:
                caps[-1].end = min(caps[-1].end, start - 0.02)
        end = max(span_end(k), start + MIN_SHOW)
        caps.append(Caption(start, end, " ".join(w.text for w in g), list(g)))
        prev_end = end
    return caps


# --------------------------------------------------------------------------- fonts and sizes

_fm_cache: dict[Path, FontMetrics] = {}


def metrics(path: Path) -> FontMetrics:
    if path not in _fm_cache:
        _fm_cache[path] = FontMetrics(path)
    return _fm_cache[path]


def cap_height_em(path: Path) -> float:
    """Capital height as a fraction of the em (OS/2 sCapHeight), 0.7 if the font doesn't say."""
    fm = metrics(path)
    off = fm._tables.get("OS/2", (None,))[0]
    if off is not None and struct.unpack(">H", fm._data[off:off + 2])[0] >= 2:
        cap = struct.unpack(">h", fm._data[off + 88:off + 90])[0]
        if cap > 0:
            return cap / fm.units_per_em
    return 0.7


def ass_size(em_fraction_of_height: float, path: Path) -> int:
    """The ASS font size that gives this em height (libass maps ascent+descent to the ASS size)."""
    fm = metrics(path)
    return round(em_fraction_of_height * HEIGHT * fm.line_units / fm.units_per_em)


def _w(text: str, size: float, path: Path) -> float:
    return metrics(path).width(text, size, 0.0)


def _bgr(rgb_hex: str) -> str:
    return "&H00%s%s%s&" % (rgb_hex[4:6], rgb_hex[2:4], rgb_hex[0:2])


def _display(token: str, upper: bool, keep_case: bool = False) -> str:
    t = _ass_text(token.strip().rstrip(".,;:!?").strip("\"()"))
    if upper:
        return t.upper()
    if keep_case or t == "I" or t.startswith(("I'", "I’")):
        return t
    return t.lower()


def _header(style_lines: list[str], extra: str = "") -> str:
    return f"""[Script Info]
ScriptType: v4.00+
PlayResX: {WIDTH}
PlayResY: {HEIGHT}
WrapStyle: 2
ScaledBorderAndShadow: yes
{extra}
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
{chr(10).join(style_lines)}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


HOOK_STYLE = ("Style: Hook,Archivo Black,76,&H001C1A0E&,&H001C1A0E&,&H00D4E65F&,&H00000000,0,0,0,0,100,100,1,0,3,16,0,8,"
              "100,140,270,1")


# --------------------------------------------------------------------------- E: Editorial

def write_editorial(captions: list[Caption], path: Path) -> None:
    small = ass_size(E_SMALL_EM, INTER)
    rows = []
    for n, c in enumerate(captions):
        words = c.words or [Word(c.start, c.end, c.text)]
        texts = [w.text for w in words]
        prev_end = n == 0 or captions[n - 1].text.strip().endswith((".", "?", "!"))
        pick = pick_key_word(texts, prev_end)
        k, kind = pick if pick else (None, None)
        shown = [_display(t, False, keep_case=(i == k and kind in ("name",))) for i, t in enumerate(texts)]
        if k is not None and kind in ("number", "name"):
            col = _bgr(YELLOW)
        elif k is not None:
            col = _bgr(SOFT_MINT) if n % 2 == 0 else "&H00FFFFFF&"
        else:
            col = "&H00FFFFFF&"
        key_size = small
        wrap_post = False
        if k is not None:
            key_size = int(small * E_KEY_RATIO)
            while key_size > small * 1.6 and _w(shown[k], key_size, INTER) > E_KEY_MAX_WIDTH:
                key_size = int(key_size * 0.94)
            post = shown[k + 1:]
            while key_size > small * 1.6 and _w(" ".join([shown[k]]), key_size, INTER) + \
                    (_w(" " + " ".join(post), small, INTER) if post else 0) > E_ROW_MAX_WIDTH:
                key_size = int(key_size * 0.94)
            # still too wide at the smallest key size: the words after it go on their own small row below
            wrap_post = bool(post) and _w(shown[k], key_size, INTER) + _w(" " + " ".join(post), small, INTER) > E_ROW_MAX_WIDTH
        block = int((small * 1.2 if k else 0) + (key_size * 1.15 if k is not None else small * 1.2)
                    + (small * 1.2 if wrap_post else 0))
        cy = E_CENTER_Y
        pre_w = _w(" ".join(shown[:k]), small, INTER) if k else 0.0
        key_row = (_w(shown[k], key_size, INTER) + (0 if wrap_post or not shown[k + 1:] else
                                                    _w(" " + " ".join(shown[k + 1:]), small, INTER))) if k is not None else 0.0
        post_w = _w(" ".join(shown[k + 1:]), small, INTER) if (k is not None and wrap_post) else 0.0
        width = int(max(pre_w, key_row, post_w, _w(" ".join(shown), small, INTER) if k is None else 0.0))
        for i, w in enumerate(words):
            s = c.start if i == 0 else max(c.start, w.start)
            e = words[i + 1].start if i + 1 < len(words) else c.end
            e = min(max(e, s + 0.05), c.end) if i + 1 < len(words) else c.end
            if e <= s:
                continue
            parts = []
            for j, t in enumerate(shown):
                vis = "&H00&" if j <= i else "&HFF&"
                if j == k:
                    pop = r"\fscx84\fscy84\t(0,140,\fscx100\fscy100)" if i == k else r"\fscx100\fscy100"
                    tag = r"{\fs%d\c%s\alpha%s%s}" % (key_size, col, vis, pop)
                else:
                    tag = r"{\fs%d\c&H00FFFFFF&\alpha%s\fscx100\fscy100}" % (small, vis)
                sep = "" if j == 0 else (r"\N" if ((j == k and k > 0) or (wrap_post and j == k + 1)) else " ")
                parts.append(tag + sep + t)
            fade = r"\fad(90,0)" if i == 0 else (r"\fad(0,120)" if i == len(words) - 1 else "")
            head = r"{\an5\pos(%d,%d)\bord2.5\3c&H000000&\3a&H70&\shad3\blur5%s}" % (WIDTH // 2, cy, fade)
            rows.append(f"Dialogue: 0,{_ass_time(s)},{_ass_time(e)},E,c{n},0,0,0,blk={block};w={width},{head}{''.join(parts)}")
    style = (f"Style: E,Inter,{small},&H00FFFFFF,&H00FFFFFF,&H00000000,&H78000000,-1,0,0,0,100,100,0,0,1,0,4,5,100,100,0,1")
    extra = "Quimzo-FixedPlacement: 1"
    path.write_text(_header([style, HOOK_STYLE, HOOKF_STYLE], extra) + "\n".join(rows) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- F: Compact bold

def _split_two(shown: list[str], size: int) -> list[str]:
    one = " ".join(shown)
    if len(shown) < 3 or _w(one, size, MONT_EXTRABOLD) <= 0.62 * WIDTH:
        return [one]
    best = min(range(1, len(shown)), key=lambda k: max(_w(" ".join(shown[:k]), size, MONT_EXTRABOLD),
                                                     _w(" ".join(shown[k:]), size, MONT_EXTRABOLD)))
    return [" ".join(shown[:best]), " ".join(shown[best:])]


def write_compact(captions: list[Caption], path: Path) -> None:
    body = ass_size(F_EM, MONT_EXTRABOLD)
    key_size = int(body * F_KEY_RATIO)
    rows = []
    for n, c in enumerate(captions):
        words = c.words or [Word(c.start, c.end, c.text)]
        texts = [w.text for w in words]
        prev_end = n == 0 or captions[n - 1].text.strip().endswith((".", "?", "!"))
        pick = pick_key_word(texts, prev_end)
        k = pick[0] if pick else None
        shown = [_display(t, True) for t in texts]
        size = body
        def widest(sz: int) -> float:
            """The widest line when the highlighted word is drawn larger (and in the heavier Black face)."""
            worst, idx = 0.0, 0
            for line in _split_two(shown, sz):
                width = 0.0
                for j, tok in enumerate(line.split(" ")):
                    big = (idx == k)
                    width += _w(tok + (" " if j else ""), sz * F_KEY_RATIO if big else sz, MONT_BLACK if big else MONT_EXTRABOLD)
                    idx += 1
                worst = max(worst, width)
            return worst

        while widest(size) > F_MAX_WIDTH and size > 28:
            size = int(size * 0.94)
        lines = _split_two(shown, size)
        colour = _bgr(MINT if n % 2 == 0 else YELLOW)
        # the highlighted word keeps its place in the text: rebuild the lines word by word
        out_lines, idx = [], 0
        for line in lines:
            toks = []
            for _ in line.split(" "):
                t = shown[idx]
                if idx == k:
                    toks.append(r"{\fnMontserrat Black\fs%d\c%s}%s{\fnMontserrat ExtraBold\fs%d\c&H00FFFFFF&}"
                                % (int(size * F_KEY_RATIO), colour, t, size))
                else:
                    toks.append(t)
                idx += 1
            out_lines.append(" ".join(toks))
        block = int(len(lines) * size + (size * (F_KEY_RATIO - 1) if k is not None else 0))   # libass line = ASS size
        cy = F_CENTER_Y
        width = int(widest(size))
        head = r"{\an5\pos(%d,%d)\bord3\3c&H000000&\3a&H60&\shad6\blur6\fad(80,100)\fs%d\fnMontserrat ExtraBold}" % (WIDTH // 2, cy, size)
        text = (r"\N".join(out_lines)).replace(" ", " ")
        rows.append(f"Dialogue: 0,{_ass_time(c.start)},{_ass_time(c.end)},F,c{n},0,0,0,blk={block};w={width},{head}{text}")
    style = (f"Style: F,Montserrat ExtraBold,{body},&H00FFFFFF,&H00FFFFFF,&H00000000,&H18000000,0,0,0,0,100,100,0,0,1,0,6,5,100,100,0,1")
    extra = "Quimzo-FixedPlacement: 1"
    path.write_text(_header([style, HOOK_STYLE, HOOKF_STYLE], extra) + "\n".join(rows) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- entry point

# --------------------------------------------------------------------------- hook title (same look as F)

HOOKF_STYLE = ("Style: HookF,Montserrat ExtraBold,102,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,"
               "100,100,0,1")
HOOK_EM = 0.034                 # small heavy caps, about the size of F's captions
HOOK_TOP_FRACTION = 0.085       # the backing starts 8.5% from the top (inside the 8-14% band)
HOOK_PAD_X, HOOK_PAD_Y = 34, 22
HOOK_RADIUS = 30
HOOK_OPACITY = 0.85             # of the dark backing
HOOK_MAX_WIDTH = 0.82 * WIDTH
HOOK_SECONDS = 3.0
HOOK_FADE = (140, 180)          # milliseconds in and out


def _rounded_rect(w: int, h: int, r: int) -> str:
    """ASS drawing commands for a rounded rectangle at the origin."""
    return (f"m {r} 0 l {w - r} 0 b {w} 0 {w} 0 {w} {r} l {w} {h - r} b {w} {h} {w} {h} {w - r} {h} l {r} {h} "
            f"b 0 {h} 0 {h} 0 {h - r} l 0 {r} b 0 0 0 0 {r} 0")


def hook_title_events(text: str, duration: float) -> list[str] | None:
    """Two ASS lines for the hook title: a rounded dark backing (85% opaque) and the caps on top, one word in yellow.

    Fixed position 8.5% from the top, shown for the first 3 seconds with a quick fade in and out. It is never skipped
    because of a face (the clip title is short and sits above the head in most framings). None when there is no text."""
    words = [_display(w, True) for w in (text or "").split()][:6]
    words = [w for w in words if w]
    if not words:
        return None
    end = min(HOOK_SECONDS, max(0.0, duration - 0.3))
    if end < 0.8:
        return None
    size = ass_size(HOOK_EM, MONT_EXTRABOLD)
    avail = HOOK_MAX_WIDTH - 2 * HOOK_PAD_X
    key = pick_key_word([w.lower() for w in words], True)
    k = key[0] if key else max(range(len(words)), key=lambda i: len(words[i]))
    lines = _split_two(words, size)
    while max(_w(line, size, MONT_EXTRABOLD) for line in lines) > avail and size > 40:
        size = int(size * 0.94)
        lines = _split_two(words, size)
    # build the rows word by word so the highlighted word keeps its place
    rows, idx = [], 0
    for line in lines:
        toks = []
        for _ in line.split(" "):
            toks.append((r"{\c&H004AD5FF&}%s{\c&H00FFFFFF&}" % words[idx]) if idx == k else words[idx])
            idx += 1
        rows.append(" ".join(toks))
    text_w = max(_w(line, size, MONT_EXTRABOLD) for line in lines)
    box_w = int(text_w + 2 * HOOK_PAD_X)
    box_h = int(len(lines) * size * 0.80 + 2 * HOOK_PAD_Y)
    top = int(HOOK_TOP_FRACTION * HEIGHT)
    x0 = (WIDTH - box_w) // 2
    fad = r"\fad(%d,%d)" % HOOK_FADE
    alpha = "&H%02X&" % round((1 - HOOK_OPACITY) * 255)
    t0, t1 = _ass_time(0.0), _ass_time(end)
    back = (f"Dialogue: 1,{t0},{t1},HookF,hookbg,0,0,0,,{{\\an7\\pos({x0},{top})\\p1\\c&H000000&\\1a{alpha}\\bord0\\shad0{fad}}}"
            f"{_rounded_rect(box_w, box_h, HOOK_RADIUS)}")
    front = (f"Dialogue: 2,{t0},{t1},HookF,hooktx,0,0,0,,{{\\an5\\pos({WIDTH // 2},{top + box_h // 2})\\bord0\\shad0{fad}"
             f"\\fs{size}}}" + "\\N".join(rows))
    return [back, front]


def write_styled_captions(words: list[Word], start: float, end: float, path: Path, style: str,
                          hook_title: str | None = None, key_times_out: list | None = None) -> list[list]:
    """Like captions.write_clip_captions, for the E, F and A presets. Returns [[start, end, text], ...]."""
    style = normalize_style(style)
    if style == "default":
        raise ValueError("the default style is written by captions.write_clip_captions")
    max_chars = {"E": E_MAX_CHARS, "F": F_MAX_CHARS, "A": A_MAX_CHARS}[style]
    inside = words_in_range(words, start, end)
    caps = clamp_captions(make_captions(inside, max_chars), end - start)
    title = hook_title_events(hook_title, end - start) if hook_title else None
    if key_times_out is not None:        # when each key word is spoken (the motion step punches in on them)
        for n, c in enumerate(caps):
            prev_end = n == 0 or caps[n - 1].text.strip().endswith((".", "?", "!"))
            pick = pick_key_word([w.text for w in c.words], prev_end)
            if pick:
                key_times_out.append(c.words[pick[0]].start)
    if caps:
        if style == "E":
            write_editorial(caps, path)
        elif style == "F":
            write_compact(caps, path)
        else:
            write_ass(caps, path, "lagoon", True, A_SCALE, clean_picker)
    elif title:
        write_ass([], path)
    if title:
        with path.open("a", encoding="utf-8") as f:
            f.write(chr(10).join(title) + "\n")
    return [[round(c.start, 2), round(c.end, 2), c.text] for c in caps]
