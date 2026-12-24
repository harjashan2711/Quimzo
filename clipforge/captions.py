"""Automatic captions: transcribe a clip with faster-whisper and write an .ass subtitle file.

Only imported when --captions is used, so the rest of clipforge works without faster-whisper.
"""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
import sys
import wave
from dataclasses import dataclass, field
from pathlib import Path

from . import ClipforgeError
from .renderer import HEIGHT, WIDTH, progress_bar
from .textmetrics import FontMetrics

MODEL_SIZE = "small"

# Caption chunking: natural phrases of up to five words (two short lines), broken at sentence ends and pauses.
MAX_WORDS = 5
MAX_CHARS = 22          # at most two short lines (the type shrinks a little to fit)
MAX_CHUNK_SECONDS = 2.4
PAUSE_SECONDS = 0.6     # a gap this long starts a new caption
END_MARGIN = 0.25       # a word starting this close to the clip end is dropped from the captions
BRIDGE_GAP_SECONDS = 0.25  # hold a caption over tiny gaps so it doesn't flicker

FONT_NAME = "Archivo Black"         # clipforge/fonts/ArchivoBlack-Regular.ttf (SIL OFL), loaded via fontsdir
FONT_FILE = Path(__file__).resolve().parent / "fonts" / "ArchivoBlack-Regular.ttf"
FONT_SIZE = 148            # 25% larger than before (118); captions of 3-4 words use exactly this
SIZE_ONE_WORD = 1.35       # a one-word caption is drawn this much larger ...
SIZE_TWO_WORDS = 1.18      # ... and a two-word caption this much (longer lines stay at 1.0)
MIN_SIZE_SCALE = 0.55      # a very long word may shrink to this fraction of FONT_SIZE to fit the safe area
SPACING = 1
OUTLINE = 12            # dark outline around every letter
SHADOW = 7
POP_PEAK = 1.10            # the biggest a caption or a highlighted word gets while it pops

# Safe area for Shorts / Reels / TikTok on a 1080x1920 frame: the top ~13% has the search/menu bar, the bottom
# ~25% has the title, description and buttons, and the right edge has the like/comment/share column.
# Captions are centred on x=540, so the usable half width is limited by the right edge: 540 - 100 = 440 on the
# left would be fine, but 940 - 540 = 400 on the right is the limit.
SAFE_LEFT, SAFE_RIGHT = 100, 940
SAFE_TOP, SAFE_BOTTOM = 250, 1440
LOWER_TOP = 1060           # captions keep to the lower third (a block starting below this) unless a mouth is in the way
CAPTION_CENTER_X = WIDTH // 2
CAPTION_CENTER_Y = 1290    # a one-line caption sits here; a taller one is moved up to stay above SAFE_BOTTOM
MAX_WIDTH = 2 * min(CAPTION_CENTER_X - SAFE_LEFT, SAFE_RIGHT - CAPTION_CENTER_X)   # 800
# text width that still fits after the pop and the outline/shadow are added
MAX_TEXT_WIDTH = (MAX_WIDTH - 2 * OUTLINE - SHADOW) / POP_PEAK
# Lagoon: white text with a dark outline; the spoken word is dark text on a #5FE6D4 backing (ASS colours are &HAABBGGRR).
WHITE = "&H00FFFFFF&"
INK = "&H001C1A0E&"                       # #0E1A1C
LAGOON_MINT = "&H00D4E65F&"               # #5FE6D4
HIGHLIGHT_BORDER = 15                     # the mint backing around the spoken word
# Hook title (top of the Short, first seconds): dark type on a mint box, inside the safe margins.
HOOK_SIZE = 76
HOOK_MIN_SIZE = 46
HOOK_PAD = 16              # padding of the mint box around the text
HOOK_TOP = 270             # distance from the top edge (the top ~13% is covered by the app's own bar)
HOOK_SECONDS = 3.0
HOOK_FADE_IN, HOOK_FADE_OUT = 350, 450   # milliseconds
# "pink" is the old option name (cli.py still defaults to it); it now means the Lagoon highlight.
HIGHLIGHTS = {"lagoon": LAGOON_MINT, "pink": LAGOON_MINT, "cobalt": "&H00F0351E&"}


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class Caption:
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)


def require_faster_whisper() -> None:
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        raise ClipforgeError(
            "--captions needs the faster-whisper package, which isn't installed for this Python:\n"
            f"    {sys.executable}",
            "Run clipforge from the project's virtual environment:\n"
            "      .\\.venv\\Scripts\\python.exe -m clipforge ... --captions\n"
            "    (set it up once with:  py -3.14 -m venv .venv   then\n"
            "      .\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt)",
        ) from None


def extract_audio(ffmpeg: str, src: Path, start: float, duration: float, wav: Path) -> bool:
    """Cut the clip's audio to 16 kHz mono WAV. Returns False if the source has no audio."""
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{duration:.3f}",
        "-map", "0:a:0?", "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(wav),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if result.returncode != 0:
        raise ClipforgeError(f"FFmpeg couldn't extract the audio.\n    {result.stderr.strip()[:300]}")
    # With no audio stream, FFmpeg writes nothing (or just a 44-byte header).
    return wav.exists() and wav.stat().st_size > 1000


def _cuda_usable() -> bool:
    """True only if there's a CUDA GPU *and* the cuBLAS/cuDNN libraries CTranslate2 needs will load.

    Checking the DLLs first avoids a hard crash or a confusing error halfway through.
    """
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() < 1:
            return False
    except Exception:
        return False
    if os.name == "nt":
        libs = ["cublas64_12.dll", "cublasLt64_12.dll", "cudnn64_9.dll"]
        loader = ctypes.WinDLL
    else:
        libs = ["libcublas.so.12", "libcudnn.so.9"]
        loader = ctypes.CDLL
    for lib in libs:
        try:
            loader(lib)
        except OSError:
            return False
    return True


def _read_wav(wav: Path):
    """Load our 16 kHz mono 16-bit WAV as float32 samples.

    We decode it ourselves instead of letting faster-whisper use PyAV, whose API changes
    between versions (faster-whisper 1.2.1 + PyAV 19 fails with "metadata_errors").
    """
    import numpy as np

    with wave.open(str(wav), "rb") as f:
        frames = f.readframes(f.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def _load_model(device: str, compute_type: str):
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    import warnings

    from faster_whisper import WhisperModel

    warnings.filterwarnings("ignore", module="huggingface_hub")
    try:
        from huggingface_hub.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
    except Exception:
        pass
    try:  # already downloaded: load without touching the network
        return WhisperModel(MODEL_SIZE, device=device, compute_type=compute_type, local_files_only=True)
    except Exception:
        print("    Downloading the model (first run only) ...")
        return WhisperModel(MODEL_SIZE, device=device, compute_type=compute_type)


def _pick_language(model, audio) -> str | None:
    """Whisper's language guess, double-checked when it's not certain.

    Whisper sometimes hears accented English as Welsh with 97% confidence. When the runner-up has at
    least 1%, transcribe the first 30 s in both languages and keep the one the model is more sure of."""
    try:
        lang, prob, ranked = model.detect_language(audio, vad_filter=True)
    except Exception:
        return None
    rivals = [l for l, p in ranked[1:3] if p >= 0.01]
    if prob >= 0.99 or not rivals:
        return lang
    sample = audio[: 16000 * 30]

    def confidence(code: str) -> float:
        segs, _ = model.transcribe(sample, language=code, beam_size=1, vad_filter=True,
                                   condition_on_previous_text=False)
        segs = list(segs)
        if not segs:
            return float("-inf")
        return sum(s.avg_logprob * (s.end - s.start) for s in segs) / max(1e-6, sum(s.end - s.start for s in segs))

    scores = {code: confidence(code) for code in [lang, rivals[0]]}
    best = max(scores, key=scores.get)
    if best != lang:
        print(f"    Language: {best} (Whisper first guessed {lang}; {best} transcribes with more confidence)")
    return best


def _run_model(wav: Path, duration: float, device: str, compute_type: str,
               language: str | None = None) -> tuple[list[Word], str | None]:
    model = _load_model(device, compute_type)
    audio = _read_wav(wav)
    if not language:
        language = _pick_language(model, audio)
    segments, info = model.transcribe(
        audio,
        language=language,
        word_timestamps=True,
        vad_filter=True,               # skip silence/music so "no speech" really means no speech
        vad_parameters={"min_silence_duration_ms": 500},
        beam_size=5,
        condition_on_previous_text=False,  # fewer repeated/hallucinated lines on short clips
    )
    words: list[Word] = []
    total = max(duration, 0.001)
    sys.stdout.write(progress_bar(0, total))
    sys.stdout.flush()
    for seg in segments:  # lazy: the real work happens while iterating
        for w in seg.words or []:
            text = w.word.strip()
            if text:
                words.append(Word(float(w.start), float(w.end), text))
        sys.stdout.write(progress_bar(min(seg.end, total), total))
        sys.stdout.flush()
    sys.stdout.write(progress_bar(total, total) + "\n")
    language = info.language if words else None
    return words, language


def transcribe(wav: Path, duration: float, language: str | None = None) -> tuple[list[Word], str | None]:
    """Return (words with timestamps, detected language). Uses the GPU only if it actually works.

    language: a code like "en" to skip detection; None to detect (and double-check) it."""
    print(f"    Model: faster-whisper '{MODEL_SIZE}' (downloaded once on first use, ~480 MB)")
    if _cuda_usable():
        print("    Device: GPU (CUDA, float16)")
        try:
            return _run_model(wav, duration, "cuda", "float16", language)
        except Exception as e:  # driver/library problems: don't fail the whole run
            sys.stdout.write("\n")
            print(f"    GPU didn't work ({str(e).splitlines()[0][:120]}); switching to CPU.")
    else:
        print("    Device: CPU (int8)")
    try:
        return _run_model(wav, duration, "cpu", "int8", language)
    except Exception as e:
        sys.stdout.write("\n")
        raise ClipforgeError(
            f"Transcription failed: {type(e).__name__}: {e}",
            "If the model download was interrupted, delete the folder\n"
            "      %USERPROFILE%\\.cache\\huggingface\\hub\\models--Systran--faster-whisper-small\n"
            "    and try again.",
        ) from None


_CONNECTORS = {"and", "but", "or", "so", "because", "that", "which", "who", "whom", "whose", "if", "than",
               "then", "as", "of", "nor", "yet"}   # a caption shouldn't open with these
_HANGING = {"the", "a", "an", "of", "to", "and", "but", "or", "so", "because", "that", "which", "who", "if",
            "than", "as", "in", "on", "at", "for", "with", "from", "by", "my", "your", "his", "her", "its", "our",
            "their", "this", "these", "those", "is", "are", "was", "were", "be", "been", "am", "will", "would",
            "can", "could", "should", "do", "does", "did", "have", "has", "had", "not", "then", "also", "just"}   # ... or close with these
_SUBJECTS = {"i", "you", "we", "they", "he", "she", "it"}
_LEAD_VERBS = {"think", "know", "mean", "guess", "feel", "believe", "say", "said", "see", "hope", "bet", "wonder"}
HARD_END = ".?!"          # a sentence end always closes a caption
MIN_SHOW_BASE = 0.50      # seconds a one-word caption stays up (unless speech is genuinely faster)
MIN_SHOW_PER_WORD = 0.18  # ... plus this for every further word


def _low(text: str) -> str:
    return text.strip().strip("\"'.,;:!?()-").lower().replace("’", "'")


def _boundary_cost(prev: Word, nxt: Word, before_prev: Word | None) -> float:
    """How bad it is to start a new caption at `nxt` (lower is a better place to break)."""
    cost = 0.0
    if _low(nxt.text) in _CONNECTORS:
        cost += 5.0                       # never open a caption with a dangling connector if it can join the other
    if _low(prev.text) in _HANGING:
        cost += 6.0                       # "...to | go" and "the | end" belong together
    if _low(prev.text) in _SUBJECTS:
        cost += 4.0                       # "I | think"
    if _low(prev.text) in _LEAD_VERBS and before_prev is not None and _low(before_prev.text) in _SUBJECTS:
        cost += 1.5                       # "I think | we should" is a worse break than a clause break
    if prev.text.strip()[-1:] in ",;:":
        cost -= 1.0                       # the speaker's own punctuation
    cost -= min(1.0, max(0.0, nxt.start - prev.end) * 2.0)   # a pause is a good place to break
    return cost


def _chunk_ok(chunk: list[Word]) -> bool:
    text = " ".join(w.text for w in chunk)
    return (len(chunk) <= MAX_WORDS and len(text) <= MAX_CHARS
            and chunk[-1].end - chunk[0].start <= MAX_CHUNK_SECONDS)


def _split_phrase(run: list[Word]) -> list[list[Word]]:
    """Split one run of words (no sentence end or long pause inside) into captions of natural phrases.

    A small dynamic programme: every caption costs a little (fewer is better), one-word captions cost more,
    and each break is priced by _boundary_cost, so "I think I know" stays together while a long clause breaks
    at a pause or after a content word, not after "the", "to" or "I".
    """
    n = len(run)
    best = [0.0] + [float("inf")] * n
    back = [0] * (n + 1)
    for i in range(1, n + 1):
        for j in range(max(0, i - MAX_WORDS), i):
            chunk = run[j:i]
            if not _chunk_ok(chunk) and len(chunk) > 1:
                continue
            k = len(chunk)
            cost = best[j] + 1.0 + 0.25 * abs(k - 3) + (1.2 if k == 1 and n > 1 else 0.0)
            if j > 0:
                cost += _boundary_cost(run[j - 1], run[j], run[j - 2] if j >= 2 else None)
            if cost < best[i]:
                best[i], back[i] = cost, j
    out, i = [], n
    while i > 0:
        out.append(run[back[i]:i])
        i = back[i]
    return out[::-1]


def min_show_seconds(n_words: int) -> float:
    return MIN_SHOW_BASE + MIN_SHOW_PER_WORD * (max(1, n_words) - 1)


def group_words(words: list[Word]) -> list[Caption]:
    """Turn words into captions of natural phrases (at most two short lines, a readable pace)."""
    # Whisper sometimes splits a word ("all", "-nighters"; "it", "'s"): glue the pieces back together.
    merged: list[Word] = []
    for w in words:
        t = w.text.strip()
        if merged and t[:1] in ("-", "'", "’") and len(t) > 1:
            prev = merged[-1]
            merged[-1] = Word(prev.start, max(prev.end, w.end), prev.text.strip() + t)
        elif t:
            merged.append(Word(w.start, w.end, t))

    # Hard breaks: a sentence end or a long pause. Inside a run the phrase splitter decides.
    chunks: list[list[Word]] = []
    run: list[Word] = []
    for w in merged:
        if run and w.start - run[-1].end >= PAUSE_SECONDS:
            chunks += _split_phrase(run)
            run = []
        run.append(w)
        if w.text.strip().rstrip("\"')”’")[-1:] in tuple(HARD_END):
            chunks += _split_phrase(run)
            run = []
    if run:
        chunks += _split_phrase(run)

    captions = [Caption(c[0].start, c[-1].end, " ".join(x.text for x in c), list(c)) for c in chunks]
    for i, cap in enumerate(captions):
        nxt = captions[i + 1].start if i + 1 < len(captions) else None
        wanted = cap.start + min_show_seconds(len(cap.words))
        cap.end = max(cap.end, wanted)           # readable minimum ...
        if nxt is not None:
            if nxt - cap.end < BRIDGE_GAP_SECONDS:
                cap.end = nxt                    # hold over tiny gaps so it doesn't flicker
            cap.end = min(cap.end, nxt)          # ... but never overlap the next caption (fast speech wins)
    return captions


def clamp_captions(captions: list[Caption], duration: float, end_margin: float = 0.25) -> list[Caption]:
    """Keep captions inside the clip: drop words that start within end_margin of the end, clamp the times."""
    out: list[Caption] = []
    for c in captions:
        words = [w for w in c.words if w.start < duration - end_margin]
        if not words:
            continue
        if len(words) != len(c.words):
            c = Caption(c.start, c.end, " ".join(w.text for w in words), words)
        c.end = min(c.end, duration)
        if c.end - c.start < 0.05:
            continue
        out.append(c)
    return out


def _ass_time(t: float) -> str:
    cs = max(0, round(t * 100))
    h, cs = divmod(cs, 360_000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _ass_text(text: str) -> str:
    # Braces start override tags and backslashes start escapes in ASS; neutralise both.
    return text.replace("\\", "").replace("{", "(").replace("}", ")")


def _display_word(text: str) -> str:
    """Upper case, without trailing commas and full stops (they look like noise at this size)."""
    return _ass_text(text.strip().rstrip(".,;:").upper()) or _ass_text(text.strip().upper())


_metrics: FontMetrics | None = None


def _text_width(text: str, size: float) -> float:
    """Width in ASS pixels of one line of text at this font size (measured from the font file)."""
    global _metrics
    if _metrics is None:
        _metrics = FontMetrics(FONT_FILE) if FONT_FILE.is_file() else False  # type: ignore[assignment]
    if not _metrics:   # font file missing: assume an average Archivo Black letter
        return len(text) * 0.58 * size
    return _metrics.width(text, size, SPACING)


@dataclass
class Layout:
    size: int              # ASS font size for this caption
    split: int | None      # word index where the second line starts, or None for one line
    lines: int
    width: float           # widest line, in pixels at that size (before the pop)
    height: float          # block height, in pixels
    center_y: int          # where the caption block is centred


def layout_caption(shown: list[str], scale: float = 1.0) -> Layout:
    """Pick the font size and line break so the caption fits the safe area.

    One- and two-word captions start bigger than longer ones. Of the layouts that are possible (one line, or two
    balanced lines) the one that can keep the biggest type wins; a layout that is too wide is shrunk until it fits
    MAX_TEXT_WIDTH, which already allows for the pop and the outline."""
    n = len(shown)
    base = FONT_SIZE * scale * (SIZE_ONE_WORD if n == 1 else SIZE_TWO_WORDS if n == 2 else 1.0)
    options: list[tuple[float, int | None]] = []
    for split in [None] + (list(range(1, n)) if n >= 2 else []):
        lines = [" ".join(shown)] if split is None else [" ".join(shown[:split]), " ".join(shown[split:])]
        width = max(_text_width(t, base) for t in lines)
        size = base * min(1.0, MAX_TEXT_WIDTH / width)
        # one line is easier to read than two: only give it up when two lines allow clearly bigger type
        # (a two-word caption almost always stays on one line)
        score = size * (1.0 if split is not None else 1.15)
        if n == 2 and split is None and size < FONT_SIZE * scale:
            continue   # a two-word caption must stay bigger than a long line: stack it instead of shrinking it
        options.append((score, split))
    score, split = max(options, key=lambda o: o[0])
    lines = [" ".join(shown)] if split is None else [" ".join(shown[:split]), " ".join(shown[split:])]
    size = max(FONT_SIZE * scale * MIN_SIZE_SCALE, base * min(1.0, MAX_TEXT_WIDTH / max(_text_width(t, base) for t in lines)))
    size = int(size)
    width = max(_text_width(t, size) for t in lines)
    height = len(lines) * size
    half = height * POP_PEAK / 2 + OUTLINE * scale
    center = int(min(CAPTION_CENTER_Y, SAFE_BOTTOM - half))
    center = max(center, int(SAFE_TOP + half))
    return Layout(size, split, len(lines), width, height, center)


def _pop_tags(tau_ms: float) -> str:
    """The new-caption pop (72% -> 108% -> 100% over 170 ms), continued from tau_ms if the event starts late."""
    if tau_ms >= 170:
        return r"\fscx100\fscy100"
    if tau_ms < 90:
        v = 72 + 36 * tau_ms / 90
        return r"\fscx%d\fscy%d\t(0,%d,\fscx108\fscy108)\t(%d,%d,\fscx100\fscy100)" % (
            v, v, 90 - tau_ms, 90 - tau_ms, 170 - tau_ms)
    v = 108 - 8 * (tau_ms - 90) / 80
    return r"\fscx%d\fscy%d\t(0,%d,\fscx100\fscy100)" % (v, v, 170 - tau_ms)


# a highlighted word grows to POP_PEAK and settles back to 100% in 150 ms
WORD_POP = r"\t(0,70,\fscx%d\fscy%d)\t(70,150,\fscx100\fscy100)" % (round(POP_PEAK * 100), round(POP_PEAK * 100))


_NUMBER_WORDS = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
                 "twelve", "twenty", "thirty", "forty", "fifty", "hundred", "thousand", "million", "billion",
                 "first", "second", "third", "double", "triple", "half"}
_STRONG = {"never", "always", "best", "worst", "biggest", "huge", "insane", "crazy", "amazing", "incredible",
           "terrible", "perfect", "love", "hate", "stop", "free", "secret", "mistake", "wrong", "dangerous", "shocking",
           "destroy", "destroyed", "ruined", "changed", "won", "lost", "failed", "everything", "nothing", "nobody",
           "impossible", "disgusting", "delicious", "unbelievable", "obsessed", "hilarious", "worth", "scam", "real"}
EMPHASIS_MIN_WORDS = 3     # a caption shorter than this has nothing worth singling out


def pick_emphasis(texts: list[str]) -> set[int]:
    """Indexes of the one or two most important words of a caption: numbers first, then names, then strong words.

    Short captions (under three words) get none, three-word captions at most one."""
    if len(texts) < EMPHASIS_MIN_WORDS:
        return set()
    scored = []
    for i, raw in enumerate(texts):
        w = raw.strip().strip("\"'.,;:!?()")
        low = w.lower().replace("’", "'")
        if not w:
            continue
        if any(ch.isdigit() for ch in w) or low in _NUMBER_WORDS:
            scored.append((3.0, i))
        elif (i > 0 and w[:1].isupper() and low not in _SUBJECTS and low not in ("i'm", "i'll", "i've", "i'd")
              and not texts[i - 1].strip().endswith((".", "?", "!"))):
            scored.append((2.5, i))
        elif low in _STRONG:
            scored.append((2.0, i))
    scored.sort(key=lambda s: (-s[0], s[1]))
    limit = 1 if len(texts) == EMPHASIS_MIN_WORDS else 2
    return {i for _, i in scored[:limit]}


def write_ass(captions: list[Caption], path: Path, highlight: str = "lagoon", emphasis: bool = True,
              scale: float = 1.0, emphasis_picker=None) -> None:
    """Burned-in captions: 1-5 words in big heavy white type with a dark outline.

    The spoken word gets the Lagoon highlight (#5FE6D4 backing, dark text); "cobalt" keeps the older
    coloured-text style. Every event shows the whole caption with one word highlighted; the caption pops in
    when it appears and each highlighted word gives a small pop of its own. The Name column holds the caption's
    number so reposition_ass can move a whole caption at once. With emphasis (the default), one or two important
    words per caption (numbers, names, strong words) are set in the Lagoon colour; emphasis=False is the plain style."""
    hl = HIGHLIGHTS.get(highlight, HIGHLIGHTS["lagoon"])
    box = highlight not in ("cobalt",)
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {WIDTH}
PlayResY: {HEIGHT}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,{FONT_NAME},{round(FONT_SIZE * scale)},{WHITE},{WHITE},{INK},&H8C000000,0,0,0,0,100,100,{SPACING},0,1,{round(OUTLINE * scale)},{round(SHADOW * scale)},5,{SAFE_LEFT},{WIDTH - SAFE_RIGHT},0,1
Style: Hook,{FONT_NAME},{HOOK_SIZE},{INK},{INK},{LAGOON_MINT},&H00000000,0,0,0,0,100,100,{SPACING},0,3,{HOOK_PAD},0,8,{SAFE_LEFT},{WIDTH - SAFE_RIGHT},{HOOK_TOP},1
Style: HookF,Montserrat ExtraBold,102,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,100,100,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    for n, c in enumerate(captions):
        words = c.words or [Word(c.start, c.end, c.text)]
        shown = [_display_word(w.text) for w in words]
        emph = (emphasis_picker or pick_emphasis)([w.text for w in words]) if (emphasis and box) else set()
        lay = layout_caption(shown, scale)
        brk = lay.split
        head = r"{\pos(%d,%d)\blur0.6\fs%d" % (CAPTION_CENTER_X, lay.center_y, lay.size)
        for i, w in enumerate(words):
            s = c.start if i == 0 else max(c.start, w.start)
            e = words[i + 1].start if i + 1 < len(words) else c.end
            e = min(max(e, s + 0.04), c.end) if i + 1 < len(words) else c.end
            if e <= s:
                continue
            tau = (s - c.start) * 1000
            late = tau >= 170
            on = (r"\c%s\3c%s\bord%d" % (INK, hl, round(HIGHLIGHT_BORDER * scale))) if box else (r"\c%s" % hl)
            off = (r"\c%s\3c%s\bord%d" % (WHITE, INK, round(OUTLINE * scale))) if box else (r"\c%s" % WHITE)
            parts = []
            for k, t in enumerate(shown):
                if k != i:
                    parts.append((r"{\c%s}%s{\c%s}" % (hl, t, WHITE)) if k in emph else t)
                elif i > 0 and late:   # the word being spoken: highlight plus its own small pop
                    parts.append("{" + on + WORD_POP + "}" + t + "{" + off + r"\fscx100\fscy100}")
                else:
                    parts.append("{" + on + "}" + t + "{" + off + "}")
            text = " ".join(parts) if brk is None else " ".join(parts[:brk]) + "\\N" + " ".join(parts[brk:])
            lines.append(
                f"Dialogue: 0,{_ass_time(s)},{_ass_time(e)},Caption,c{n},0,0,0,,{head}{_pop_tags(tau)}}}{text}"
            )
    path.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")


_DIALOGUE = re.compile(r"^(Dialogue: \d+,[^,]*,[^,]*,[^,]*,)(c\d+)(,.*)$")
_POS = re.compile(r"\\pos\((\d+),(\d+)\)")


def reposition_ass(path: Path, zones_for) -> int:
    """Move captions away from faces and on-screen text. Returns how many captions were moved.

    zones_for(t0, t1) returns the areas (y0, y1, weight) in output pixels that the caption should not cover
    between those times (mouths weigh most). Each caption keeps its x, and moves only up or down inside the safe
    area, to the place that overlaps the least; nothing moves when there is no confident zone to avoid.
    """
    text = path.read_text(encoding="utf-8")
    low = re.search(r"^Quimzo-LowerTop:\s*(\d+)", text, re.M)
    lower_top = int(low.group(1)) if low else LOWER_TOP
    sb = re.search(r"^Quimzo-SafeBottom:\s*(\d+)", text, re.M)
    safe_bottom = int(sb.group(1)) if sb else SAFE_BOTTOM
    events: dict[str, list[int]] = {}
    rows = text.split("\n")
    parsed: dict[int, tuple[str, str]] = {}
    for idx, row in enumerate(rows):
        m = _DIALOGUE.match(row)
        if m:
            parsed[idx] = (m.group(2), row)
            events.setdefault(m.group(2), []).append(idx)
    moved = 0
    for name, idxs in events.items():
        times = []
        for i in idxs:
            f = rows[i].split(",", 3)
            times.append((_parse_ass_time(f[1]), _parse_ass_time(f[2])))
        t0, t1 = min(a for a, _ in times), max(b for _, b in times)
        first = rows[idxs[0]]
        pos = _POS.search(first)
        size = re.search(r"\\fs(\d+)", first)
        if not pos or not size:
            continue
        cy, fs = int(pos.group(2)), int(size.group(1))
        n_lines = 1 + first.count("\\N")
        blk = re.search(r",0,0,0,blk=(\d+)(?:;w=\d+)?,", first)       # presets that mix sizes give the block height
        half = (int(blk.group(1)) * POP_PEAK / 2 + 8) if blk else n_lines * fs * POP_PEAK / 2 + OUTLINE
        zones = zones_for(t0, t1)
        if not zones:
            continue
        lo, hi = int(SAFE_TOP + half), int(safe_bottom - half)
        if hi < lo:
            continue

        def overlap(y: float, mouth_only: bool = False) -> float:
            top, bottom = y - half, y + half
            return sum((1.0 if mouth_only else w) * max(0.0, min(bottom, z1) - max(top, z0))
                       for z0, z1, w in zones if not mouth_only or w >= 3.0)

        def cost(y: float) -> float:
            return overlap(y) + 0.25 * abs(y - cy)   # moving is a last resort: prefer the usual place

        candidates = sorted({cy, *range(lo, hi + 1, 20)})
        lower = [y for y in candidates if y - half >= lower_top]          # stay in the lower third if that works
        best = min(lower or candidates, key=cost)
        if overlap(best, mouth_only=True) > 30 or overlap(best) > 60:    # a mouth or text is still covered: look higher
            best = min(candidates, key=cost)
        if best != cy and cost(best) < cost(cy) - 20:   # only move when it really helps
            for i in idxs:
                rows[i] = _POS.sub(lambda m: r"\pos(%s,%d)" % (m.group(1), best), rows[i], count=1)
            moved += 1
    if moved:
        path.write_text("\n".join(rows), encoding="utf-8")
    return moved


def _parse_ass_time(t: str) -> float:
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def words_in_range(words: list[Word], start: float, end: float) -> list[Word]:
    """Words spoken inside [start, end], re-timed so the clip starts at 0 and never ending past the clip.

    A word that starts within END_MARGIN of the clip end is left out (it would flash and be cut off), and so
    are the first words of the next sentence when the clip ends right after a sentence end."""
    inside = [
        Word(max(0.0, w.start - start), min(end, w.end) - start, w.text)
        for w in words
        if w.start >= start - 0.05 and w.start < end - END_MARGIN
    ]
    # stray words: a few words after the last sentence end that belong to the next sentence
    last_end = max((i for i, w in enumerate(inside) if w.text.strip().rstrip("\"')\u201d\u2019")[-1:] in tuple(HARD_END)),
                   default=None)
    if last_end is not None and 0 < len(inside) - 1 - last_end <= 3 and \
            inside[-1].text.strip().rstrip("\"')\u201d\u2019")[-1:] not in tuple(HARD_END):
        inside = inside[:last_end + 1]
    return inside


def hook_title_event(text: str, duration: float) -> str | None:
    """The ASS line that shows the hook title for its first HOOK_SECONDS (None if there is no usable text)."""
    words = _display_word(text).split() if text else []
    if not words:
        return None
    avail = MAX_WIDTH - 2 * HOOK_PAD - 8
    # one line if it fits at a good size, else the most balanced two-line split
    options = [[" ".join(words)]] + [[" ".join(words[:k]), " ".join(words[k:])] for k in range(1, len(words))]
    best_lines, best_size = None, 0.0
    for lines in options:
        size = min(float(HOOK_SIZE), HOOK_SIZE * avail / max(_text_width(l, HOOK_SIZE) for l in lines))
        score = size * (1.12 if len(lines) == 1 else 1.0)
        if best_lines is None or score > best_size * (1.12 if len(best_lines) == 1 else 1.0):
            best_lines, best_size = lines, size
    size = max(HOOK_MIN_SIZE, int(best_size))
    end = min(HOOK_SECONDS, max(0.0, duration - 0.3))
    if end < 0.8:
        return None
    return (f"Dialogue: 1,{_ass_time(0.0)},{_ass_time(end)},Hook,hook,0,0,0,,"
            f"{{\\fad({HOOK_FADE_IN},{HOOK_FADE_OUT})\\fs{size}}}" + "\\N".join(best_lines))


HOOK_LIMIT_Y = 0.45 * HEIGHT      # the title never reaches below this (it is a top-of-frame element)
HOOK_STEP = 10
HOOK_BAR_Y, HOOK_BAR_SIZE = 120, 44   # the small backing bar near the top edge (last resort)
_HOOK_ROW = re.compile(r"^(Dialogue: \d+,[^,]*,[^,]*,Hook,hook,0,0,0,,)\{[^}]*\}(.*)$")


def _expand_head(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """A detected face box grown to cover hair above it, a little chin below and a margin at the sides."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    return (x0 - 0.2 * w, y0 - 0.5 * h, x1 + 0.2 * w, y1 + 0.15 * h)


def place_hook_title(path: Path, heads: list[tuple[float, float, float, float]]) -> str | None:
    """Keep the hook title off every face and head. heads: face boxes in output pixels (x0, y0, x1, y1).

    Order of attempts: the usual place; the same place smaller; lower down (still in the top 45% of the frame),
    each at three sizes; then a one-line bar near the top edge; otherwise the title is dropped. Returns a sentence
    for the job log, or None when nothing had to change (or there is no title or no face)."""
    if not heads:
        return None
    rows = path.read_text(encoding="utf-8").splitlines()
    idx = next((i for i, r in enumerate(rows) if _HOOK_ROW.match(r)), None)
    if idx is None:
        return None
    m = _HOOK_ROW.match(rows[idx])
    size_m = re.search(r"\\fs(\d+)", rows[idx])
    size = int(size_m.group(1)) if size_m else HOOK_SIZE
    lines = m.group(2).split("\\N")
    avoid = [_expand_head(h) for h in heads]

    def box(y_text: float, sz: int, ls: list[str]):
        w = max(_text_width(l, sz) for l in ls) + 2 * HOOK_PAD
        return (CAPTION_CENTER_X - w / 2, y_text - HOOK_PAD, CAPTION_CENTER_X + w / 2,
                y_text - HOOK_PAD + len(ls) * sz + 2 * HOOK_PAD + 8)

    def clear(b) -> bool:
        return not any(b[0] < a[2] and a[0] < b[2] and b[1] < a[3] and a[1] < b[3] for a in avoid)

    def write(y_text: float, sz: int, ls: list[str]) -> None:
        tags = r'{\an8\pos(%d,%d)\fad(%d,%d)\fs%d}' % (CAPTION_CENTER_X, y_text, HOOK_FADE_IN, HOOK_FADE_OUT, sz)
        rows[idx] = m.group(1) + tags + "\\N".join(ls)
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    if clear(box(HOOK_TOP, size, lines)):
        return None
    for sz in sorted({size, max(HOOK_MIN_SIZE, int(size * 0.8)), HOOK_MIN_SIZE}, reverse=True):
        y = HOOK_TOP
        while box(y, sz, lines)[3] <= HOOK_LIMIT_Y:
            if clear(box(y, sz, lines)):
                write(y, sz, lines)
                return f"Hook title: moved to y={y} at size {sz} to stay off a face"
            y += HOOK_STEP
    one = [" ".join(l.strip() for l in lines)]
    sz = int(min(HOOK_BAR_SIZE, HOOK_BAR_SIZE * (MAX_WIDTH - 2 * HOOK_PAD) / max(1.0, _text_width(one[0], HOOK_BAR_SIZE))))
    if sz >= 30 and clear(box(HOOK_BAR_Y, sz, one)):
        write(HOOK_BAR_Y, sz, one)
        return "Hook title: shown as a small bar near the top edge (a face is in the usual place)"
    del rows[idx]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return "Hook title: skipped because there is no clear space at the top (a face fills it)"


def write_clip_captions(words: list[Word], start: float, end: float, path: Path, highlight: str = "lagoon",
                        hook_title: str | None = None, emphasis: bool = True, style: str = "default",
                        key_times_out: list | None = None) -> list[list]:
    """Write an .ass caption file for one clip cut from a longer transcript.

    Returns the captions as [[start, end, text], ...] (times from the clip's start); empty if none.
    With hook_title, the title overlay for the first seconds is added to the same file (even without captions).
    """
    if style and style != "default":                 # the E / F / A comparison presets (captionstyles.py)
        from .captionstyles import write_styled_captions
        return write_styled_captions(words, start, end, path, style, hook_title, key_times_out)
    captions = clamp_captions(group_words(words_in_range(words, start, end)), end - start)
    title = hook_title_event(hook_title, end - start) if hook_title else None
    if captions or title:
        write_ass(captions, path, highlight, emphasis)
    if title:
        with path.open("a", encoding="utf-8") as f:
            f.write(title + "\n")
    return [[round(c.start, 2), round(c.end, 2), c.text] for c in captions]
