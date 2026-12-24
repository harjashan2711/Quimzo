"""Automatic mode: transcribe a whole video, ask Gemini for the best moments, render them as Shorts.

    python -m clipforge auto "VIDEO_URL_OR_FILE" --clips 3

Only the timestamped transcript text is sent to Gemini (no audio, video, title or URL).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from . import ClipforgeError, __version__, audiofix, hooks, ranking
from .checks import find_tools, install_hint
from .renderer import probe, render_vertical
from .timecodes import format_time, parse_time

MIN_CLIP = 20.0
MAX_CLIP = 60.0
MAX_SILENT_GAP = 8.0  # reject clips with a longer stretch of silence/music inside them
# Tried in this order unless GEMINI_MODEL / --model names one (which then goes first).
PREFERRED_MODELS = ["gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.8-flash"]
DEFAULT_MODEL = PREFERRED_MODELS[0]
REQUEST_TIMEOUT = 75              # seconds one generateContent request may take
TOTAL_BUDGET = 240                # seconds for the whole "Ask Gemini" step, backoff included
MIN_REQUEST_TIME = 8              # don't start a request with less than this left in the budget
API_ROOT = "https://generativelanguage.googleapis.com/v1beta"
RETRY_CODES = (429, 500, 503)
MAX_ATTEMPTS = 3                  # per model, for the codes above
BACKOFF_SECONDS = (10, 20, 40)    # wait before attempts 2, 3 (each with +/-25% jitter)
CACHE_VERSION = 1
ID_LENGTH_TOLERANCE = 2.0          # seconds, for the video-id key
CACHE_KEEP = 20                   # transcripts kept in outputs/.clipforge_web/cache
_sleep = time.sleep               # patched in tests
_clock = time.monotonic           # patched in tests
PROJECT_ROOT = Path(__file__).resolve().parent.parent

KEY_HELP = (
    "Add your key yourself (don't paste it into a chat). Get a free key at\n"
    "      https://aistudio.google.com/apikey\n"
    "    then EITHER create a file named .env in the project folder\n"
    f"      {PROJECT_ROOT}\n"
    "    containing one line:\n"
    "      GEMINI_API_KEY=your-key-here\n"
    "    OR set it for your Windows user account (then open a new terminal):\n"
    "      [Environment]::SetEnvironmentVariable('GEMINI_API_KEY', 'your-key-here', 'User')\n"
    "    The .env file is listed in .gitignore so it won't be committed."
)


@dataclass
class Moment:
    start: float
    end: float
    title: str
    hook: str
    reason: str
    score: int
    note: str = ""  # what validation changed, for review.md
    hook_title: str = ""       # up to 6 words shown at the top for the first seconds
    cold_start: float | None = None    # the strongest line inside the clip, played first with --cold-open
    cold_end: float | None = None
    hook_strength: float = 0.5  # local 0..1 guess of how strong the first sentence is as an opening
    signals: dict = field(default_factory=dict)   # local ranking signals (ranking.local_signals), when measured
    rank_score: float | None = None               # the combined 0-100 score used to order the clips

    @property
    def duration(self) -> float:
        return self.end - self.start


# --------------------------------------------------------------------------- API key


def _read_dotenv(path: Path, name: str) -> str | None:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError:
        return None
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        if key == name:
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            return value.strip() or None
    return None


def load_api_key() -> tuple[str, str]:
    """Return (key, where it came from). The key itself is never printed or written anywhere."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key, "GEMINI_API_KEY environment variable"
    for folder in dict.fromkeys([Path.cwd(), PROJECT_ROOT]):
        env_file = folder / ".env"
        key = _read_dotenv(env_file, "GEMINI_API_KEY") or ""
        if key:
            return key, f".env file ({env_file})"
    raise ClipforgeError("No Gemini API key found (GEMINI_API_KEY).", KEY_HELP)


# --------------------------------------------------------------------------- transcript cache


def cache_dir_for(out_root: Path) -> Path:
    """Where saved transcripts live: the same cache folder the web app already uses."""
    return Path(out_root) / ".clipforge_web" / "cache"


def video_fingerprint(path: Path, length: float, language: str | None) -> str:
    """Stable key for 'this video, this length, this language'.

    Based on the file's size and a hash of three 1 MiB samples (start, middle, end), so a re-download of
    the same video matches even though its path and timestamps differ. Nothing about the title, URL or
    path goes into it.
    """
    size = path.stat().st_size
    h = hashlib.sha256()
    h.update(f"{size}|{length:.2f}|{language or 'auto'}|v{CACHE_VERSION}".encode())
    chunk = 1 << 20
    with path.open("rb") as f:
        for pos in (0, max(0, size // 2 - chunk // 2), max(0, size - chunk)):
            f.seek(pos)
            h.update(f.read(chunk))
    return h.hexdigest()[:32]


def id_fingerprint(source_id: str, language: str | None) -> str:
    """Second key for downloaded videos: the site's video id (hashed, never stored) plus language.

    A fresh download of the same YouTube video can differ by a few bytes (different muxing or format),
    which changes the content key above; the id key still matches it. The saved length must agree within
    ID_LENGTH_TOLERANCE seconds, so a different video that reuses an id can't be mistaken for it.
    """
    return hashlib.sha256(f"id|{source_id}|{language or 'auto'}|v{CACHE_VERSION}".encode()).hexdigest()[:32]


def _transcript_file(cache: Path, key: str) -> Path:
    return cache / f"transcript-{key}.json"


def load_cached_transcript(cache: Path, key: str, length: float | None = None):
    """Return (words, language) from a valid saved transcript, else None. Bad files are ignored."""
    from .captions import Word

    f = _transcript_file(cache, key)
    if not f.is_file():
        return None
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
        if data.get("version") != CACHE_VERSION or data.get("key") != key:
            raise ValueError("wrong version or key")
        if length is not None and abs(float(data.get("length")) - length) > ID_LENGTH_TOLERANCE:
            return None  # a different video behind the same id: just not a match
        words = []
        for start, end, text in data["words"]:
            start, end = float(start), float(end)
            if not (0 <= start <= end) or not isinstance(text, str):
                raise ValueError("bad word")
            words.append(Word(start, end, text))
        if not words:
            raise ValueError("empty")
        language = data.get("language")
        if language is not None and not isinstance(language, str):
            raise ValueError("bad language")
        return words, language
    except (OSError, ValueError, TypeError, KeyError):
        print("    A saved transcript was found but couldn't be read, so it will be made again.")
        try:
            f.unlink()
        except OSError:
            pass
        return None


def save_transcript(cache: Path, key: str, words, language: str | None, length: float,
                    extra_keys: tuple[str, ...] = ()) -> bool:
    """Write the transcript and word timings to the cache. Returns True only if it really was saved."""
    try:
        cache.mkdir(parents=True, exist_ok=True)
        for k in extra_keys:  # same content under the video-id key; best effort
            save_transcript(cache, k, words, language, length)
        f = _transcript_file(cache, key)
        tmp = f.with_suffix(".tmp")
        payload = {
            "version": CACHE_VERSION, "key": key, "language": language, "length": round(length, 2),
            "saved": datetime.now().isoformat(timespec="seconds"),
            "words": [[round(w.start, 3), round(w.end, 3), w.text] for w in words],
        }
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(f)
        for old in sorted(cache.glob("transcript-*.json"), key=lambda p: p.stat().st_mtime)[:-CACHE_KEEP]:
            old.unlink(missing_ok=True)
        return load_check(f, key)
    except OSError:
        return False


def load_check(f: Path, key: str) -> bool:
    try:
        return json.loads(f.read_text(encoding="utf-8")).get("key") == key
    except (OSError, ValueError):
        return False


def transcript_for(src: Path, length: float, language: str | None, ffmpeg: str, workdir: Path,
                   cache: Path | None, source_id: str | None = None):
    """Step 3: reuse a saved transcript when there is one, otherwise transcribe and save it.

    Returns (words, language, reused).
    """
    from .captions import extract_audio, transcribe

    key = None
    if cache is not None:
        try:
            key = video_fingerprint(src, length, language)
        except OSError:
            key = None
    id_key = id_fingerprint(source_id, language) if (cache is not None and source_id) else None
    if key:
        hit = load_cached_transcript(cache, key)
        if not hit and id_key:
            hit = load_cached_transcript(cache, id_key, length)
        if hit:
            words, lang = hit
            print(f"    Reusing the saved transcript from an earlier try ({len(words)} words); skipping transcription.")
            return words, lang, True
    wav = workdir / "audio.wav"
    if not extract_audio(ffmpeg, src, 0.0, length, wav):
        raise ClipforgeError("This video has no audio track, so it can't be transcribed.")
    words, lang = transcribe(wav, length, language)
    wav.unlink(missing_ok=True)
    if not words:
        raise ClipforgeError("No speech was detected in this video, so there's nothing to choose clips from.")
    if key and save_transcript(cache, key, words, lang, length, (id_key,) if id_key else ()):
        print("    Transcript saved on this computer, so a retry can skip transcription.")
    return words, lang, False


# --------------------------------------------------------------------------- transcript


@dataclass
class Sentence:
    first: int      # index of the first word in the transcript
    last: int       # index of the last word
    start: float    # seconds
    end: float
    text: str


_ABBREVIATIONS = {"mr.", "mrs.", "ms.", "dr.", "vs.", "etc.", "st.", "jr.", "sr.", "e.g.", "i.e."}


def split_sentences(words) -> list[Sentence]:
    """Split the word list into sentences at . ? ! (not abbreviations), long pauses, or after 45 words."""
    out: list[Sentence] = []
    first = 0
    n = len(words)
    for i, w in enumerate(words):
        token = w.text.strip()
        gap_after = words[i + 1].start - w.end if i + 1 < n else 99.0
        closes = token.rstrip("\"')”’")[-1:] in (".", "?", "!", "…") and token.lower() not in _ABBREVIATIONS
        forced = gap_after > 2.5 or (i - first + 1 >= 45 and gap_after > 0.3)
        if closes or forced or i == n - 1:
            text = " ".join(x.text.strip() for x in words[first:i + 1])
            out.append(Sentence(first, i, words[first].start, w.end, text))
            first = i + 1
    return out


def transcript_lines(words) -> list[tuple[float, float, str]]:
    """Complete sentences with exact start/end times for the prompt.

    Very short sentences ("Right.", "Yes, exactly.") are joined to the sentence after them when the pause
    between is small, so Gemini sees whole thoughts instead of fragments. Times are never rounded away.
    """
    lines: list[list] = []
    for s in split_sentences(words):
        n = s.last - s.first + 1
        if lines and lines[-1][3] < 4 and s.start - lines[-1][1] < 1.0 and lines[-1][3] + n <= 60:
            lines[-1][1], lines[-1][2], lines[-1][3] = s.end, lines[-1][2] + " " + s.text, lines[-1][3] + n
        else:
            lines.append([s.start, s.end, s.text, n])
    return [(a, b, t) for a, b, t, _ in lines]


def speech_density(words, total: float, bins: int = 96) -> list[float]:
    """Share of each time slice that is speech (0..1): drawn as the source strip in the web app."""
    if total <= 0:
        return []
    width = total / bins
    out = [0.0] * bins
    for w in words:
        s, e = max(0.0, w.start), min(total, w.end)
        b = int(s / width)
        while s < e and b < bins:
            edge = min(e, (b + 1) * width)
            out[b] += edge - s
            s, b = edge, b + 1
    return [round(min(1.0, v / width), 3) for v in out]


# --------------------------------------------------------------------------- Gemini

RESPONSE_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "start": {"type": "NUMBER", "description": "clip start, seconds from the beginning"},
            "end": {"type": "NUMBER", "description": "clip end, seconds from the beginning"},
            "title": {"type": "STRING"},
            "hook": {"type": "STRING"},
            "hook_title": {"type": "STRING", "description": "on-screen title, at most 6 words"},
            "cold_open_start": {"type": "NUMBER", "description": "start of the strongest 2-4 second line inside the clip"},
            "cold_open_end": {"type": "NUMBER", "description": "end of that line"},
            "reason": {"type": "STRING"},
            "score": {"type": "INTEGER", "description": "1 to 100"},
        },
        "required": ["start", "end", "title", "hook", "reason", "score"],
        "propertyOrdering": ["start", "end", "title", "hook", "hook_title", "cold_open_start", "cold_open_end", "reason", "score"],
    },
}


def build_prompt(lines: list[tuple[float, float, str]], wanted: int, total: float,
                 exclude: list[tuple[float, float]] | None = None) -> str:
    transcript = "\n".join(f"[{s:.2f}-{e:.2f}] {t}" for s, e, t in lines)
    avoid = ""
    if exclude:
        spans = ", ".join(f"{a:.0f}-{b:.0f}s" for a, b in sorted(exclude))
        avoid = (f"\nThese time ranges were already considered. Do not return any moment that overlaps them "
                 f"(find different parts of the video): {spans}.\n")
    return f"""You pick moments from a video to turn into vertical short videos (YouTube Shorts / Instagram Reels).

Below is the video's transcript, one complete sentence (or two very short ones) per line. Each line starts with [start-end] in seconds from the beginning of the video. The video is {total:.0f} seconds long.

Return up to {wanted} candidate moments. A good moment:
- is between {MIN_CLIP:.0f} and {MAX_CLIP:.0f} seconds long (end - start);
- has a clear opening idea in its first sentence, a complete payoff or conclusion in its last sentence, and makes sense on its own to someone who has not seen the rest of the video;
- starts exactly at the start time of a transcript line and ends exactly at the end time of a transcript line, so it never begins or ends mid-sentence;
- opens with a first sentence that works as a strong standalone hook (a bold claim, a question, a surprising fact or number) and would grab someone who has not seen the rest of the video;
- does NOT start with a greeting, a trailing word or half-sentence, or a phrase that depends on earlier context ("and so...", "like I said", "that's why", "as I mentioned");
- does NOT end by introducing the next topic ("next, let's talk about...", "now I'll show you...") or on a cliffhanger that is never resolved;
- does not overlap any other moment you return.
{avoid}
For each moment return:
- start, end: numbers in seconds, copied from the transcript timestamps;
- title: a short, catchy title (max 60 characters);
- hook: the opening line or idea that makes a viewer stop scrolling (max 120 characters);
- hook_title: a punchy on-screen title for the first 3 seconds, at most 6 words, no emoji, no quotation marks;
- cold_open_start, cold_open_end: the single strongest 2 to 4 second line INSIDE the moment (a bold claim or the key punchline, not the opening and not its last line), as exact transcript times that start and end on whole sentences or phrases; leave both out if no line stands alone;
- reason: one or two sentences on why this moment works as a short;
- score: 1-100, how likely it is to perform well as a short. Use the whole range and be critical: weak or merely okay moments should score below 50, good ones 50-75, strong ones 75-84, and 85+ is reserved for clearly exceptional moments.

Order the list best first. Return only the JSON array.

TRANSCRIPT:
{transcript}
"""


def _http_json(req: urllib.request.Request, timeout: float = 180) -> dict:
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _scrub(text, key: str | None = None) -> str:
    """Make sure an API key can never end up in a log line, error message or saved job."""
    text = str(text)
    if key:
        text = text.replace(key, "[key hidden]")
    return re.sub(r"AIza[0-9A-Za-z_\-]{20,}", "[key hidden]", text)


def _backoff(attempt: int) -> float:
    """Seconds to wait after failed attempt number `attempt` (1-based), with jitter."""
    base = BACKOFF_SECONDS[min(attempt, len(BACKOFF_SECONDS)) - 1]
    return round(base * random.uniform(0.75, 1.25), 1)


def _api_error(e: urllib.error.HTTPError) -> tuple[int, str]:
    try:
        body = json.loads(e.read().decode("utf-8", "replace"))
        msg = body.get("error", {}).get("message", "") or str(body)[:300]
    except Exception:
        msg = e.reason or ""
    return e.code, str(msg)[:400]


def _list_flash_models(key: str, timeout: float = 30) -> list[str] | None:
    """Stable Flash / Flash-Lite models this key can call, newest first.

    Returns None when the list can't be read (network problem or an answer that isn't a model list), so
    the caller can still try the preferred order. Preview, Live, image, TTS and dated variants are excluded:
    only IDs like gemini-3.8-flash or gemini-3.5-flash-lite match.
    """
    req = urllib.request.Request(f"{API_ROOT}/models?pageSize=200", headers={"x-goog-api-key": key})
    try:
        data = _http_json(req, timeout=timeout)
        models = data["models"]
        if not isinstance(models, list):
            return None
    except Exception:
        return None
    names = []
    for m in models:
        if not isinstance(m, dict):
            continue
        name = m.get("name")
        methods = m.get("supportedGenerationMethods")
        if not isinstance(name, str) or not isinstance(methods, list) or "generateContent" not in methods:
            continue
        name = name.removeprefix("models/")
        if re.fullmatch(r"gemini-\d+(?:\.\d+)?-flash(?:-lite)?", name):
            names.append(name)

    def order(n: str):
        version = float(re.search(r"gemini-(\d+(?:\.\d+)?)", n).group(1))
        return (-version, n.endswith("-lite"))  # newest first; plain Flash before Flash-Lite

    return sorted(set(names), key=order)


def _candidate_models(key: str, override: str | None, timeout: float) -> list[str]:
    """Models to try, in order: a user override first, then the preferred list the key can use."""
    live = _list_flash_models(key, timeout)
    chosen: list[str] = []
    if override:
        chosen.append(override)
    if not live:  # unreadable (or empty) list: still try the preferred order
        chosen += PREFERRED_MODELS
    else:
        usable = [m for m in PREFERRED_MODELS if m in live]
        chosen += usable or [m for m in live if m not in PREFERRED_MODELS][:3]
    return list(dict.fromkeys(chosen))


def _is_timeout(e: BaseException) -> bool:
    if isinstance(e, TimeoutError):
        return True
    return isinstance(e, urllib.error.URLError) and (
        isinstance(e.reason, TimeoutError) or "timed out" in str(e.reason).lower())


def ask_gemini(key: str, model: str | None, prompt: str, budget: float | None = None,
               schema: dict | None = None, models: list[str] | None = None) -> tuple[list, str]:
    """Send the prompt; return (parsed JSON list, model actually used).

    `model` is a user override (GEMINI_MODEL / --model) or None for the preferred order. Each model gets a
    few tries for 429/500/503 (with backoff and jitter); a timeout or a model that stays busy moves on to
    the next one. The whole stage is capped at TOTAL_BUDGET seconds. Key errors (400/401/403) stop at once.
    """
    body = json.dumps({
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.4,
            "responseMimeType": "application/json",
            "responseSchema": schema or RESPONSE_SCHEMA,
        },
    }).encode("utf-8")

    deadline = _clock() + (TOTAL_BUDGET if budget is None else budget)
    left = lambda: deadline - _clock()  # noqa: E731
    models = list(models) if models else _candidate_models(key, override=(model or None), timeout=min(30, max(5, left())))
    print(f"    Models to try, in order: {', '.join(models)}")
    problems: list[str] = []
    reached = False  # did Gemini ever answer? then a later network error is the model's problem
    data = None
    used = None

    for i, name in enumerate(models):
        if i:
            print(f"    Switching to '{name}'.")
        attempt = 0
        while data is None:
            if left() < MIN_REQUEST_TIME:
                problems.append("time limit reached")
                print(f"    Stopping: the {TOTAL_BUDGET // 60} minute limit for this step is used up.")
                break
            attempt += 1
            req = urllib.request.Request(
                f"{API_ROOT}/models/{name}:generateContent",
                data=body,
                headers={"Content-Type": "application/json", "x-goog-api-key": key},  # key in header, not URL
                method="POST",
            )
            wait_limit = min(REQUEST_TIMEOUT, left())
            print(f"    Asking '{name}' (try {attempt}, up to {wait_limit:g}s) ...")
            try:
                data = _http_json(req, timeout=wait_limit)
                used = name
                break
            except urllib.error.HTTPError as e:
                reached = True
                code, msg = _api_error(e)
                msg = _scrub(msg, key)
                if code in (400, 401, 403) and ("key" in msg.lower() or "permission" in msg.lower()):
                    raise ClipforgeError(f"Gemini rejected the API key (HTTP {code}): {msg}", KEY_HELP) from None
                if code == 404:
                    print(f"    '{name}' isn't available for this key; skipping it.")
                    problems.append(f"{name}: not available")
                    break
                if code in RETRY_CODES:
                    if attempt < MAX_ATTEMPTS:
                        wait = min(_backoff(attempt), max(0.0, left() - MIN_REQUEST_TIME))
                        if wait >= 1:
                            print(f"    '{name}' is busy or rate-limited (HTTP {code}); retrying in {wait:g}s.")
                            _sleep(wait)
                            continue
                    print(f"    '{name}' kept answering HTTP {code}.")
                    problems.append(f"{name}: HTTP {code}")
                    break
                raise ClipforgeError(f"Gemini request failed (HTTP {code}): {msg}") from None
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                if _is_timeout(e) or reached:
                    print(f"    '{name}' timed out after {wait_limit:g}s." if _is_timeout(e)
                          else f"    Network hiccup while asking '{name}' ({_scrub(e, key)}); skipping it.")
                    problems.append(f"{name}: timeout" if _is_timeout(e) else f"{name}: network error")
                    break
                if attempt < 3:  # Gemini has never answered: this may really be the connection
                    print(f"    Network problem talking to Gemini ({_scrub(e, key)}); retrying ...")
                    _sleep(5)
                    continue
                raise ClipforgeError(
                    f"Couldn't reach the Gemini API: {_scrub(e, key)}", "Check your internet connection.") from None
        if data is not None or (problems and problems[-1] == "time limit reached"):
            break

    if data is None:
        raise ClipforgeError(
            "Gemini is busy or unavailable and didn't recover after trying "
            f"{len(models)} model(s) ({'; '.join(problems) or 'no answer'}).",
            "Try again in a few minutes.",
        )
    model = used
    if model != (models[0]):
        print(f"    Answered by model '{model}'.")
    else:
        print(f"    Model used: '{model}'.")

    candidates = data.get("candidates") or []
    if not candidates:
        reason = data.get("promptFeedback", {}).get("blockReason", "no candidates returned")
        raise ClipforgeError(f"Gemini returned no answer ({reason}).")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text)
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        raise ClipforgeError(
            "Gemini's answer wasn't valid JSON.", f"Start of the answer: {text[:200]!r}"
        ) from None
    if isinstance(result, dict):  # tolerate {"clips": [...]}
        result = next((v for v in result.values() if isinstance(v, list)), [])
    if not isinstance(result, list):
        raise ClipforgeError("Gemini's answer wasn't a JSON list of clips.")
    return result, model


# --------------------------------------------------------------------------- validation


def _as_seconds(value) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return parse_time(value)
        except ClipforgeError:
            return None
    return None


def _clean_text(value, limit: int) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _fit_to_speech(m: Moment, words, total: float) -> str | None:
    """Snap the clip to spoken words, trim silent/music lead-ins and tails, enforce 20-60 s.

    Returns None if the clip is usable (m is adjusted in place), else a rejection reason.
    """
    inside = [w for w in words if w.end > m.start + 0.05 and w.start < m.end - 0.05]
    if not inside:
        return "no speech in this range"
    notes = []

    # Start at the first spoken word (removes silence / music-only openings).
    first = inside[0]
    idx = words.index(first)
    prev_end = words[idx - 1].end if idx > 0 else 0.0
    new_start = max(prev_end, first.start - 0.15, 0.0)
    if new_start - m.start > 1.0:
        notes.append(f"skipped {new_start - m.start:.1f}s with no speech at the start")
    elif m.start - new_start > 0.5:
        notes.append("moved start back to the beginning of a word")
    m.start = new_start

    # Too long: cut at the last sentence end that keeps it within 60 s (else the last word that fits).
    if inside[-1].end - m.start > MAX_CLIP:
        fitting = [w for w in inside if w.end - m.start <= MAX_CLIP - 0.4]
        sentence_ends = [w for w in fitting if w.text[-1] in ".?!" and w.end - m.start >= MIN_CLIP]
        cut = (sentence_ends or fitting)[-1] if fitting else None
        if cut is None:
            return "can't be shortened to 60 s"
        inside = inside[: inside.index(cut) + 1]
        notes.append("shortened to fit 60 s" + (" at a sentence end" if sentence_ends else ""))

    # End just after the last spoken word (no silent tail), without running into the next word.
    last = inside[-1]
    j = words.index(last)
    next_start = words[j + 1].start if j + 1 < len(words) else total
    new_end = min(last.end + 0.35, next_start, total)
    if m.end - new_end > 2.0:
        notes.append(f"trimmed {m.end - new_end:.1f}s with no speech at the end")
    m.end = new_end

    if m.duration < MIN_CLIP:
        return f"only {m.duration:.1f}s of speech after trimming (minimum {MIN_CLIP:.0f}s)"

    longest_gap = max((b.start - a.end for a, b in zip(inside, inside[1:])), default=0.0)
    if longest_gap > MAX_SILENT_GAP:
        return f"has {longest_gap:.0f}s with no speech in the middle"

    speech = sum(w.end - w.start for w in inside)
    if speech / m.duration < 0.35:
        return f"mostly silence or music ({speech / m.duration:.0%} speech)"
    m.note = "; ".join([m.note, *notes] if m.note else notes)
    return None


# --------------------------------------------------------------------------- boundary repair

MIN_SCORE = 45                  # below this a suggestion counts as weak and is dropped
MAX_CANDIDATES = 15             # most candidates ever requested from Gemini
FOLLOWUP_MIN_BUDGET = 40        # seconds left in the Ask Gemini cap needed to try a follow-up request

_DEPENDENT_STARTS = {"and", "but", "because", "which", "or", "then", "yet", "anyway", "however", "though", "also"}
_GREETINGS = {"hi", "hey", "hello", "welcome", "greetings"}
_INTRO_ENDING = re.compile(
    r"(:\s*$)|\b(let'?s|let us) (talk|look|move|get|dive|go|start|begin)\b|\bnext(,| up| we)\b"
    r"|\bi'?ll show you\b|\bcoming up\b|\bin (this|the next) (part|section|video)\b")


def _weak_opening(text: str) -> str | None:
    low = text.strip().lower()
    first = re.sub(r"[^a-z']", "", low.split()[0]) if low.split() else ""
    if first in _GREETINGS or low.startswith(("good morning", "good evening", "good afternoon")):
        return "starts with a greeting"
    if first in _DEPENDENT_STARTS:
        return "starts with a phrase that depends on earlier context"
    return None


def _intro_ending(text: str) -> bool:
    return bool(_INTRO_ENDING.search(text.strip().lower()))


def repair_boundaries(m: Moment, words, sents: list[Sentence], total: float) -> str | None:
    """Snap a suggestion to whole sentences. Returns None if it's usable, else a rejection reason.

    - start moves to the nearest sentence start; end moves to a sentence end, and words after the final
      sentence end (the start of the next sentence) are dropped;
    - a weak opening (greeting, "and...", "which...") or an end that introduces the next topic is cut off
      once or twice, and the clip is rejected if it's still weak;
    - under 20 s, it is extended to the nearest sentence boundary (forward or backward, whichever adds less)
      up to 60 s before it is given up on.
    """
    if not sents:
        return "no sentences in the transcript"
    notes: list[str] = []
    last_i = len(sents) - 1

    # --- start: nearest sentence start
    si = next((i for i, s in enumerate(sents) if s.end > m.start + 0.05), None)
    if si is None:
        return "starts after the last spoken sentence"
    if m.start - sents[si].start > 0.3:  # inside a sentence: choose the closer sentence start
        back = m.start - sents[si].start
        fwd = sents[si + 1].start - m.start if si < last_i else float("inf")
        if fwd < back:
            si += 1
        notes.append("moved start to the start of a sentence")

    # --- end: a sentence end; stray words of the next sentence are dropped
    ei = max((i for i, s in enumerate(sents) if s.start < m.end - 0.05), default=None)
    if ei is None or ei < si:
        return "no complete sentence in this range"
    s_end = sents[ei]
    if m.end < s_end.end - 0.4:  # ends inside a sentence
        spoken = sum(1 for w in words[s_end.first:s_end.last + 1] if w.start < m.end - 0.05)
        share = (m.end - s_end.start) / max(0.1, s_end.end - s_end.start)
        if spoken <= 3 or share < 0.35:
            ei -= 1
            notes.append("removed stray words from the next sentence")
        else:
            notes.append("finished the last sentence")
        if ei < si:
            return "no complete sentence in this range"

    # --- weak opening / introduction ending: trim at most two sentences each
    for _ in range(2):
        if si < ei and _weak_opening(sents[si].text):
            si += 1
            notes.append("skipped a weak opening sentence")
    if _weak_opening(sents[si].text):
        return f"{_weak_opening(sents[si].text)}"
    for _ in range(2):
        if ei > si and _intro_ending(sents[ei].text):
            ei -= 1
            notes.append("dropped a sentence that introduces the next topic")
    if _intro_ending(sents[ei].text):
        return "ends by introducing the next topic"

    def span(a: int, b: int) -> float:
        return sents[b].end - sents[a].start

    limit = MAX_CLIP - 0.5   # room for the half-second of lead-in/tail added later
    # --- too long: drop sentences from the end until it fits
    while span(si, ei) > limit and ei > si:
        ei -= 1
    if span(si, ei) > limit:
        return "a single sentence is longer than 60 s"
    if _intro_ending(sents[ei].text):
        return "ends by introducing the next topic"

    # --- too short: extend to the nearest sentence boundary
    target = MIN_CLIP + 0.1
    if span(si, ei) < target:
        before = span(si, ei)
        fwd = None
        j = ei
        while j < last_i and span(si, j) < target:
            if sents[j + 1].start - sents[j].end > MAX_SILENT_GAP:
                break
            j += 1
        if span(si, j) >= target and span(si, j) <= limit and not _intro_ending(sents[j].text):
            fwd = j
        back = None
        k = si
        while k > 0 and span(k, ei) < target:
            if sents[k].start - sents[k - 1].end > MAX_SILENT_GAP:
                break
            k -= 1
        if span(k, ei) >= target and span(k, ei) <= limit:
            while k < ei and _weak_opening(sents[k].text):  # don't extend back into a weak opening
                k += 1
            if span(k, ei) >= target and not _weak_opening(sents[k].text):
                back = k
        options = []
        if fwd is not None:
            options.append((span(si, fwd), 0, "forward", fwd))
        if back is not None:
            options.append((span(back, ei), 1, "backward", back))
        if not options:
            return (f"only {before:.1f}s and can't be extended to {MIN_CLIP:.0f}s at a sentence boundary "
                    f"(without a weak opening or ending)")
        _, _, direction, idx = min(options)
        if direction == "forward":
            ei = idx
        else:
            si = idx
        notes.append(f"extended from {before:.1f}s to {span(si, ei):.1f}s to {'the next' if direction == 'forward' else 'the previous'} sentence boundary")

    m.start, m.end = sents[si].start, min(sents[ei].end, total)
    m.note = "; ".join(notes)
    return None


def select_moments(raw: list, words, total: float, wanted: int) -> tuple[list[Moment], list[str]]:
    """Validate Gemini's suggestions. Returns (chosen moments best-first, rejection messages)."""
    rejected: list[str] = []
    valid: list[Moment] = []
    sents = split_sentences(words)
    for i, item in enumerate(raw, 1):
        if not isinstance(item, dict):
            rejected.append(f"#{i}: not an object")
            continue
        start, end = _as_seconds(item.get("start")), _as_seconds(item.get("end"))
        label = f"#{i} \"{_clean_text(item.get('title'), 40)}\""
        if start is None or end is None:
            rejected.append(f"{label}: missing or invalid start/end")
            continue
        if start < 0 or end <= start or start >= total:
            rejected.append(f"{label}: impossible times {start:.1f}-{end:.1f}s")
            continue
        try:
            score = int(round(float(item.get("score", 0))))
        except (TypeError, ValueError):
            score = 0
        m = Moment(
            start=start,
            end=min(end, total),
            title=_clean_text(item.get("title"), 80) or "Untitled clip",
            hook=_clean_text(item.get("hook"), 200),
            hook_title=hooks.clean_title(item.get("hook_title")),
            cold_start=_as_seconds(item.get("cold_open_start")),
            cold_end=_as_seconds(item.get("cold_open_end")),
            reason=_clean_text(item.get("reason"), 500),
            score=max(1, min(100, score)),
        )
        if m.score < MIN_SCORE:
            rejected.append(f"{label}: weak (score {m.score}, below {MIN_SCORE})")
            continue
        problem = repair_boundaries(m, words, sents, total) or _fit_to_speech(m, words, total)
        if problem:
            rejected.append(f"{label}: {problem}")
            continue
        opening = " ".join(w.text.strip() for w in words if m.start - 0.05 <= w.start < m.end)[:400]
        m.hook_strength = hooks.hook_strength(opening)
        if not m.hook_title:
            m.hook_title = hooks.clean_title(m.title)
        valid.append(m)

    # a strong standalone opening moves a moment up a little; one that needs earlier context moves it down
    valid.sort(key=lambda m: m.score + hooks.SORT_BONUS * (m.hook_strength - 0.5), reverse=True)
    chosen: list[Moment] = []
    for m in valid:
        clash = next((c for c in chosen if m.start < c.end and c.start < m.end), None)
        if clash:
            rejected.append(f"\"{m.title[:40]}\": overlaps \"{clash.title[:40]}\" (lower score)")
            continue
        if len(chosen) < wanted:
            chosen.append(m)
    return chosen, rejected


def suggested_ranges(raw: list) -> list[tuple[float, float]]:
    """Time ranges of the suggestions Gemini returned (valid or not): what a follow-up should avoid."""
    out = []
    for item in raw if isinstance(raw, list) else []:
        if isinstance(item, dict):
            a, b = _as_seconds(item.get("start")), _as_seconds(item.get("end"))
            if a is not None and b is not None and b > a:
                out.append((a, b))
    return out


def _drop_reused(raw: list, used: list[tuple[float, float]]) -> tuple[list, list[str]]:
    """Remove follow-up suggestions that mostly sit inside ranges that were already used."""
    kept, notes = [], []
    for item in raw if isinstance(raw, list) else []:
        a = _as_seconds(item.get("start")) if isinstance(item, dict) else None
        b = _as_seconds(item.get("end")) if isinstance(item, dict) else None
        if a is not None and b is not None and b > a:
            overlap = max((min(b, ue) - max(a, us) for us, ue in used), default=0.0)
            if overlap > 0.3 * (b - a):
                notes.append(f"follow-up {a:.0f}-{b:.0f}s: inside a range that was already used")
                continue
        kept.append(item)
    return kept, notes


def pick_moments(key: str, model: str | None, words, lines, length: float, clips: int, pool_extra: int = 0
                 ) -> tuple[list[Moment], list[str], str]:
    """Ask Gemini for ~3x the clips wanted, keep the valid ones, and make one follow-up request if short.

    Returns (moments best-first, rejection messages, model used). Only counts, models and reasons are
    logged, never the transcript or the prompt.
    """
    started = _clock()
    wanted = min(MAX_CANDIDATES, clips * 3)
    prompt = build_prompt(lines, wanted, length)
    print(f"    Asking for {wanted} candidate moment(s) to pick {clips} from "
          f"(transcript only, {len(prompt):,} characters) ...")
    raw, used_model = ask_gemini(key, model, prompt)
    print(f"    Gemini suggested {len(raw)} moment(s)")
    moments, rejected = select_moments(raw, words, length, clips + pool_extra)

    if len(moments) < clips:
        left = TOTAL_BUDGET - (_clock() - started)
        if left < FOLLOWUP_MIN_BUDGET:
            print("    Not enough time left in this step for a follow-up request.")
        else:
            used = suggested_ranges(raw)
            more = min(MAX_CANDIDATES, (clips - len(moments)) * 3)
            print(f"    {len(moments)} of {clips} passed the checks; asking once more for {more} new "
                  f"candidate(s) outside the {len(used)} range(s) already used ...")
            try:
                raw2, model2 = ask_gemini(key, used_model, build_prompt(lines, more, length, exclude=used),
                                          budget=left)
            except ClipforgeError as e:
                print(f"    The follow-up request failed ({_scrub(e.message)[:120]}); keeping what we have.")
                raw2, model2 = [], used_model
            fresh, notes = _drop_reused(raw2, used)
            print(f"    Follow-up: {len(fresh)} new candidate(s) from '{model2}'")
            if fresh:
                moments, rejected = select_moments(list(raw) + fresh, words, length, clips + pool_extra)
            rejected += notes

    if 0 < len(moments) < clips:
        print(f"    Found {len(moments)} strong clip(s) out of the requested {clips}.")
    return moments, rejected, used_model


# --------------------------------------------------------------------------- picking clips with a visible speaker

SPEAKER_POOL_EXTRA = 3          # how many extra valid moments are looked at so a graphic-heavy one can be passed over
GRAPHIC_SHARE = 0.5             # more than this share with no clear face = "no clear speaker" for most of the clip


def _mmss(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 60}:{s % 60:02d}"


def _face_share_fn(ffmpeg: str, src: Path):
    """share(moment) -> share of it with no clear face, or None when it can't be measured."""
    try:
        from . import framing
    except Exception:
        return None

    def share(m: Moment):
        return framing.no_face_share(framing.scan(ffmpeg, src, m.start, m.duration, 1.0, False))

    return share


def rank_by_speaker(moments: list[Moment], src: Path, ffmpeg: str, clips: int, share_fn=None) -> list[Moment]:
    """Best `clips` moments, passing over ones where most of the time has no clear person or face.

    The score order is kept except that mostly-graphic moments go behind the others. They are still used if
    there aren't enough better ones. Every change is logged. If the check can't run, the order is unchanged.
    share_fn(moment) -> share (0..1) with no clear face, or None; the default looks at the video.
    """
    pool = moments[:clips + SPEAKER_POOL_EXTRA]
    if not pool:
        return moments[:clips]
    share_fn = share_fn or _face_share_fn(ffmpeg, src)
    if share_fn is None:
        print("    Speaker check skipped (face detection isn't available).")
        return moments[:clips]
    shares: list[float | None] = []
    for m in pool:
        try:
            shares.append(share_fn(m))
        except Exception:
            shares.append(None)
    return _apply_speaker_ranking(pool, shares, clips, moments)


def _apply_speaker_ranking(pool: list[Moment], shares: list[float | None], clips: int,
                           all_moments: list[Moment]) -> list[Moment]:
    if all(s is None for s in shares):
        print("    Speaker check skipped (couldn't look at the video's faces).")
        return all_moments[:clips]
    graphic = [i for i, s in enumerate(shares) if s is not None and s > GRAPHIC_SHARE]
    if not graphic:
        print(f"    Speaker check: all {len(pool)} candidate(s) show a clear person most of the time.")
        return all_moments[:clips]
    ordered_idx = [i for i in range(len(pool)) if i not in graphic] + graphic
    ordered = [pool[i] for i in ordered_idx]
    for i in graphic:
        m, new_pos = pool[i], ordered.index(pool[i])
        kept = new_pos < clips
        print(f"    Speaker check: \"{m.title[:40]}\" ({_mmss(m.start)}-{_mmss(m.end)}) is mostly graphics "
              f"({shares[i] * 100:.0f}% has no clear face); ranked #{new_pos + 1} instead of #{i + 1}"
              + (" (kept: no better valid clip)." if kept else "."))
    return ordered[:clips]


def rank_moments(moments: list[Moment], words, src: Path, ffmpeg: str, clips: int, share_fn=None) -> list[Moment]:
    """Best `clips` moments by Gemini's score combined with local signals (see ranking.py for the weights).

    The signals are saved on each moment (and later in clips.json). If measuring fails, the order is unchanged.
    share_fn(moment) -> share (0..1) of the moment with no clear face, or None."""
    from . import audiolevel
    pool = moments[:clips + SPEAKER_POOL_EXTRA]
    if not pool:
        return moments[:clips]
    share_fn = share_fn or _face_share_fn(ffmpeg, src)
    if share_fn is None:
        print("    Face check skipped (face detection isn't available).")
    for m in pool:
        try:
            profile = audiolevel.energy_profile(ffmpeg, src, m.start, m.duration)
        except Exception:
            profile = None
        try:
            share = share_fn(m) if share_fn else None
        except Exception:
            share = None
        try:
            text = " ".join(w.text.strip() for w in words if m.start - 0.05 <= w.start < m.end)
            m.signals = ranking.local_signals(profile, words, m.start, m.end, m.hook_strength, share,
                                              hooks.payoff_strength(text[-400:]), hooks.context_free(text[:300]))
            m.signals["gemini"] = round(m.score / 100.0, 3)
            m.rank_score = ranking.combine(m.score, m.signals)
        except Exception:
            m.signals, m.rank_score = {}, None
    if any(m.rank_score is None for m in pool):
        return moments[:clips]
    ordered = sorted(pool, key=lambda m: m.rank_score, reverse=True)
    for m in pool:
        s = m.signals
        if s.get("no_face_share") is not None and s["no_face_share"] > ranking.GRAPHIC_SHARE:
            print(f"    Speaker check: \"{m.title[:40]}\" ({_mmss(m.start)}-{_mmss(m.end)}) is mostly graphics "
                  f"({s['no_face_share'] * 100:.0f}% has no clear face); ranked down.")
    if [id(m) for m in ordered[:clips]] != [id(m) for m in moments[:clips]]:
        print("    Ranking: local signals changed the order Gemini suggested.")
    return ordered[:clips]


# --------------------------------------------------------------------------- proofreading the captions

PROOFREAD_SCHEMA = {"type": "ARRAY", "items": {"type": "STRING"}}
PROOFREAD_BUDGET = 45           # seconds per clip
PROOFREAD_TOTAL = 120           # seconds for all clips together
PROOFREAD_MAX_CHANGED = 0.25    # more than this share of words changed = not a proofread, so it's ignored


def build_proofread_prompt(texts: list[str]) -> str:
    numbered = "\n".join(f"{i}\t{t}" for i, t in enumerate(texts, 1))
    return f"""You proofread the automatic speech transcript of one short video clip, one numbered word per line.

Return a JSON array of exactly {len(texts)} strings: the corrected word for each line, in the same order.
- Fix only obvious transcription mistakes (misheard words, wrong homophones, misspelled names), using the surrounding words as context.
- Every item must be exactly one word with no spaces, keeping any punctuation attached as in the input.
- Never add, remove, merge or split words, never translate, and never change the meaning. If a word looks fine, return it unchanged.

WORDS:
{numbered}
"""


def validate_proofread(original: list[str], answer) -> list[str] | None:
    """The corrected words if the answer is a sane proofread of `original`, else None."""
    import difflib

    if not isinstance(answer, list) or len(answer) != len(original):
        return None
    changed = 0
    for old, new in zip(original, answer):
        if not isinstance(new, str) or not new.strip() or len(new) > 40 or re.search(r"\s", new):
            return None
        if new != old:
            changed += 1
            if difflib.SequenceMatcher(None, old.lower(), new.lower()).ratio() < 0.3:
                return None          # an unrelated word: that's rewriting, not proofreading
    if changed > max(2, PROOFREAD_MAX_CHANGED * len(original)):
        return None
    return list(answer)


def proofread_clip(key: str, model: str | None, words, start: float, end: float, budget: float = PROOFREAD_BUDGET):
    """Words with obvious transcription mistakes fixed (same words, same timings), or None to keep the originals.

    Only this clip's words are sent. Any failure or odd answer returns None: captions just stay as they were.
    """
    idx = [i for i, w in enumerate(words) if w.start >= start - 0.05 and w.start < end]
    if len(idx) < 3 or model is None:
        return None
    original = [words[i].text for i in idx]
    try:
        answer, _ = ask_gemini(key, model, build_proofread_prompt(original), budget=budget,
                               schema=PROOFREAD_SCHEMA, models=[model])
    except Exception:
        return None
    fixed = validate_proofread(original, answer)
    if not fixed:
        return None
    from .captions import Word
    out = list(words)
    for i, text in zip(idx, fixed):
        out[i] = Word(words[i].start, words[i].end, text)
    return out


# --------------------------------------------------------------------------- pacing


def validate_cold_open(m: Moment, words) -> tuple[float, float] | None:
    """The cold-open line (source seconds), snapped to whole words and checked, or None to skip it.

    It must come from Gemini's selection answer (m.cold_start / m.cold_end), lie inside the clip after its first 3
    seconds, last 2 to 4.5 seconds (a longer line is cut back to its first sentence or ~4 s), start at the start of a sentence or phrase and not on a dangling connector."""
    a, b = m.cold_start, m.cold_end
    if a is None or b is None or b <= a:
        return None
    inside = [i for i, w in enumerate(words) if w.start >= a - 0.3 and w.end <= b + 0.3 and m.start <= w.start < m.end]
    if len(inside) < 4:
        return None
    first, last = inside[0], inside[-1]
    if words[last].end - words[first].start > 4.5:      # too long: keep its beginning, up to the last sentence end within ~4 s
        cand = [i for i in inside if words[i].end <= words[first].start + 4.2]
        ends = [i for i in cand if words[i].text.rstrip().endswith((".", "?", "!"))]
        last = (ends or cand)[-1] if cand else last
    new_a, new_b = words[first].start, words[last].end
    if new_a < m.start + 3.0 or new_b > m.end - 0.5 or not 2.0 <= new_b - new_a <= 4.5:
        return None
    starts_phrase = first == 0 or words[first - 1].text.rstrip().endswith((".", "?", "!", ",")) or \
        words[first].start - words[first - 1].end >= 0.3
    if not starts_phrase or hooks.hook_strength(" ".join(w.text for w in words[first:last + 1])) < 0.3:
        return None                                  # begins mid-sentence or leans on earlier context
    return round(new_a, 3), round(new_b, 3)


def build_clip(ffmpeg: str, src: Path, m: Moment, words, dst: Path, mode: str = "tight",
               cold_open: bool = False) -> dict | None:
    """The pacing step: a copy of the moment with pauses, breaths, fillers and false starts cut out, optionally
    starting with a cold-open line. None if there is nothing to do. Never raises: any problem means the clip is
    rendered unchanged.

    Returns {"length", "words" (retimed for the captions), counts, "seconds_removed", "cold_open", "punch_ins", "seconds"}."""
    from . import audiolevel, framing, pacing
    started = time.monotonic()
    try:
        profile = audiolevel.energy_profile(ffmpeg, src, m.start, m.duration)
        if not profile:
            return None
        cuts = pacing.plan_cuts(words, m.start, m.end, profile, mode) if mode != "off" else []
        prefix = validate_cold_open(m, words) if cold_open else None
        if cold_open and not prefix:
            print("    Cold open: skipped (no valid line in the selection answer).")
        if not cuts and not prefix:
            return None
        samples, aspect, size = None, 1.0, None
        if cuts:                      # look at the faces at every cut: a visible jump gets a tiny punch-in
            try:
                scan = framing.scan(ffmpeg, src, m.start, m.duration, hz=4.0, want_text=False)
                if scan:
                    samples, aspect = scan["samples"], scan["aspect"]
                    size = framing.source_size(ffmpeg, src)
            except Exception:
                samples = None
        segs = pacing.kept_segments(cuts, m.duration)
        zooms = pacing.jump_zooms(segs, samples, aspect) if samples else None
        joins = ([prefix[1] - m.start] if prefix else []) + [b for _, b in segs[:-1]]
        fades = pacing.join_fades(profile, joins)
        length = pacing.render_paced(ffmpeg, src, m.start, m.duration, cuts, dst, prefix=prefix, fades=fades,
                                     zooms=zooms, size=size)
        if not length:
            print("    Pacing: couldn't tighten this clip; using it as it is.")
            return None
        main = pacing.retime(words, m.start, m.end, cuts)
        shift = (prefix[1] - prefix[0]) if prefix else 0.0
        out_words = (pacing.prefix_words(words, *prefix) if prefix else []) + \
            [type(w)(w.start + shift, w.end + shift, w.text) for w in main]
        info = {
            "length": round(length, 3), "words": out_words,
            "pauses_cut": sum(1 for c in cuts if c.kind == "pause"),
            "fillers_cut": sum(1 for c in cuts if c.kind == "filler"),
            "false_starts_cut": sum(1 for c in cuts if c.kind == "falsestart"),
            "seconds_removed": round(m.duration - length + shift, 2),
            "punch_ins": sum(1 for z in (zooms or []) if z), "cold_open": list(prefix) if prefix else None,
            "pacing_mode": mode, "seconds": round(time.monotonic() - started, 1),
        }
        print(f"    Pacing ({mode}): cut {info['pauses_cut']} pause(s), {info['fillers_cut']} filler(s), "
              f"{info['false_starts_cut']} false start(s); {info['punch_ins']} punch-in(s) at jumpy cuts; "
              f"{m.duration:.1f}s -> {length:.1f}s (took {info['seconds']}s)"
              + (f"; cold open {prefix[0]:.1f}-{prefix[1]:.1f}s" if prefix else ""))
        return info
    except Exception as e:
        print(f"    Pacing skipped ({type(e).__name__}: {e}).")
        return None


def tighten_clip(ffmpeg: str, src: Path, m: Moment, words, dst: Path) -> dict | None:
    """The older name for build_clip with the light mode (kept for compatibility)."""
    return build_clip(ffmpeg, src, m, words, dst, mode="light")


def sentence_end_times(words, start: float = 0.0) -> list[float]:
    """When each sentence ends, in seconds from the clip start (for the cut punch style)."""
    return [round(w.end - start, 3) for w in words if w.text.rstrip().endswith((".", "?", "!"))]


def report_audio(ffmpeg: str, dst: Path, audio: dict) -> dict:
    """Log loudness before and after the audio clean-up (job log) and return the numbers for clips.json."""
    after = audiofix.loudness_of(ffmpeg, dst) or {}
    before = audio["before"]
    info = {"denoised": audio["denoise"], "noise_floor_db": audio["levels"]["floor_db"],
            "lufs_before": round(before["lufs"], 1), "true_peak_before": round(before["true_peak"], 1),
            "lufs_after": after.get("lufs"), "true_peak_after": after.get("true_peak")}
    fmt = lambda v: "n/a" if v is None else f"{v:.1f}"  # noqa: E731
    print(f"    Audio: loudness {fmt(info['lufs_before'])} -> {fmt(info['lufs_after'])} LUFS, true peak "
          f"{fmt(info['true_peak_before'])} -> {fmt(info['true_peak_after'])} dBTP; noise reduction "
          + ("applied" if audio["denoise"] else "skipped (no clear background noise)")
          + ("; voice EQ + light compression on" if audio.get("voice_eq") else "; voice EQ off"))
    return info


# --------------------------------------------------------------------------- output


def slugify(text: str, limit: int = 40) -> str:
    slug = re.sub(r"[^\w]+", "-", text.lower()).strip("-")
    return slug[:limit].rstrip("-") or "clip"


def mmss(seconds: float) -> str:
    s = int(round(seconds))
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def write_review(path: Path, source: str, model: str, moments: list[Moment], files: list[Path],
                 rejected: list[str], language: str | None) -> None:
    lines = [
        "# clipforge auto: clip review",
        "",
        f"- Source: {source}",
        f"- Created: {datetime.now():%Y-%m-%d %H:%M}",
        f"- Transcript: faster-whisper small ({language or 'unknown language'}), sent to Gemini `{model}`",
        f"- Clips: {len(moments)}, best first",
        "",
    ]
    for n, (m, f) in enumerate(zip(moments, files), 1):
        lines += [
            f"## {n}. {m.title}",
            "",
            f"- **File:** `{f.name}`",
            f"- **Time:** {mmss(m.start)} - {mmss(m.end)} ({m.duration:.0f}s)"
            f"  ({format_time(m.start)} - {format_time(m.end)})",
            f"- **Score:** {m.score}/100",
            f"- **Hook:** {m.hook}",
            f"- **Why:** {m.reason}",
        ]
        if m.note:
            lines.append(f"- **Adjusted:** {m.note}")
        lines.append("")
    if rejected:
        lines += ["## Suggestions that were skipped", ""] + [f"- {r}" for r in rejected] + [""]
    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- main flow


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="clipforge auto",
        description="Find the best 20-60 s moments in a video with Gemini and render them as "
        "1080x1920 captioned Shorts.",
        epilog='example:\n  python -m clipforge auto "https://www.youtube.com/watch?v=VIDEO_ID" --clips 3',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("source", help="video URL (http/https) or path to a local video file")
    p.add_argument("--clips", type=int, default=3, help="how many clips to make (1-10, default 3)")
    p.add_argument("-o", "--output-dir", default="outputs", help="parent folder for results (default: ./outputs)")
    p.add_argument("--model", default=os.environ.get("GEMINI_MODEL") or None,
                   help="Gemini model to try first (or set GEMINI_MODEL). Default: "
                        + ", ".join(PREFERRED_MODELS) + ", in that order")
    p.add_argument("--layout", choices=["auto", "fill", "blur"], default="auto",
                   help="auto (default): fill the frame and follow the speaker, blurred layout for groups and "
                   "wide shots; fill: always crop; blur: always the blurred layout")
    p.add_argument("--prefer-fill", action=argparse.BooleanOptionalAction, default=True,
                   help="crop into wide shots of a person (1.25x-1.6x) and avoid the blurred layout for very short "
                   "shots (default: on; --no-prefer-fill goes back to the stricter rules)")
    p.add_argument("--highlight", choices=["lagoon", "cobalt", "pink"], default="lagoon",
                   help="style of the word being spoken in captions (default: lagoon; pink is the old name for it)")
    p.add_argument("--no-proofread", dest="proofread", action="store_false",
                   help="don't ask Gemini to fix obvious transcription mistakes in the selected clips' captions")
    p.add_argument("--caption-style", default="F", choices=["F", "E", "A", "classic", "compact", "editorial", "clean"],
                   help="caption look: F compact bold (default: small uppercase, one highlighted word, one fixed place "
                   "in the lower third), E editorial (small lowercase, one big key word), A clean (55%% size), "
                   "classic (the older large style)")
    p.add_argument("--plain-captions", dest="emphasis", action="store_false",
                   help="plain caption style: no Lagoon-coloured key words (default: one or two important words "
                   "per caption - numbers, names, strong words - are coloured #5FE6D4)")
    p.add_argument("--no-hook-title", dest="hook_title", action="store_false",
                   help="don't show the short hook title at the top of each Short for the first 3 seconds")
    p.add_argument("--no-audio-fix", dest="audio_fix", action="store_false",
                   help="keep the original sound (default: light noise reduction on noisy audio, then loudness "
                   "normalised to about -14 LUFS with a -1.5 dB true peak)")
    p.add_argument("--pacing", dest="pacing_mode", choices=["off", "light", "tight"], default="tight",
                   help="tight (default): pauses over 0.45 s cut to about 0.12 s, breaths between sentences, "
                   "um/uh/erm and false starts like 'I, I think' removed; light: pauses over 0.6 s cut to 0.15 s "
                   "and fillers only; off: keep everything")
    p.add_argument("--no-pacing", dest="pacing_mode", action="store_const", const="off", help="same as --pacing off")
    p.add_argument("--cold-open", action="store_true",
                   help="play the strongest 2-4 second line from inside the clip first (it comes from the selection "
                   "answer; skipped when missing or invalid), then the normal start")
    p.add_argument("--motion", choices=["off", "subtle", "lively"], default="subtle",
                   help="dynamic zoom: subtle (default) slow push-in 3%% on long shots and 8%% punch-ins on key words; "
                   "lively 6%% / 10%%, more often; off: none")
    p.add_argument("--punch-style", choices=["smooth", "cut"], default="smooth",
                   help="how a key-word punch-in looks: smooth (default; eased zoom, 0.6 s in and 0.8 s out, at most 5%% "
                   "subtle / 8%% lively, at most one every 6 s) or cut (an instant cut to 108%% held until the end of the "
                   "sentence, then an instant cut back)")
    p.add_argument("--render-engine", choices=["opencv", "ffmpeg"], default="opencv",
                   help="opencv (default): exact float crops frame by frame, no stepping; ffmpeg: the older whole-pixel "
                   "crop filter (also the automatic fallback)")
    p.add_argument("--render-fps", type=float, default=0.0, metavar="N",
                   help="opencv engine: draw at most N frames a second (default 0 = the source's own rate, e.g. 60). "
                   "30 is about twice as fast to render")
    p.add_argument("--no-voice-eq", dest="voice_eq", action="store_false",
                   help="skip the gentle voice EQ and light compression (the loudness step stays)")
    p.add_argument("--language", metavar="CODE", default=None,
                   help="spoken language, e.g. en (default: detect it)")
    return p


def run_auto(args: argparse.Namespace) -> None:
    from .captions import require_faster_whisper, write_clip_captions
    from .cli import pretty_title, safe_stem, step, write_result
    from .downloader import download_full
    from .media import contact_sheet

    if not 1 <= args.clips <= 10:
        raise ClipforgeError("--clips must be between 1 and 10.")
    total_steps = 6
    is_url = bool(re.match(r"^https?://", args.source.strip(), re.IGNORECASE))
    print(f"clipforge {__version__} auto: up to {args.clips} clip(s)")

    # 1. Checks (all before any slow work)
    step(1, total_steps, "Checking tools and API key")
    require_faster_whisper()
    tools = find_tools()
    missing = [n for n, ok in [("ffmpeg", tools.ffmpeg), ("ffprobe", tools.ffprobe)] if not ok]
    if is_url and not tools.ytdlp:
        missing.append("yt-dlp")
    if missing:
        raise ClipforgeError(f"Missing required tool(s): {', '.join(missing)}",
                             install_hint("yt-dlp" if missing == ["yt-dlp"] else "ffmpeg"))
    key, key_source = load_api_key()
    print(f"    FFmpeg: ok{'   yt-dlp: ok' if is_url else ''}   Gemini key: found in {key_source}")

    out_root = Path(args.output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="clipforge_auto_"))
    clip_dir: Path | None = None
    try:
        # 2. Source
        if is_url:
            step(2, total_steps, "Downloading the full video with yt-dlp")
            src = download_full(tools.ytdlp, tools.ffmpeg, args.source.strip(), workdir)
            print(f"    Downloaded: {src.name}")
            stem = re.sub(r"_?\[[^\]]*\]$", "", src.stem)
        else:
            step(2, total_steps, "Checking local file")
            src = Path(args.source.strip().strip('"')).expanduser()
            if not src.is_file():
                raise ClipforgeError(f"File not found: {src}", "Check the path. Put it in quotes if it contains spaces.")
            stem = src.stem
        length, has_video = probe(tools.ffprobe, src)
        if not has_video:
            raise ClipforgeError(f"No video stream found in {src.name}.")
        if not length:
            raise ClipforgeError("Couldn't read the video's length.")
        print(f"    Length: {format_time(length)}")
        if length < MIN_CLIP:
            raise ClipforgeError(f"The video is shorter than {MIN_CLIP:.0f}s, so there's nothing to pick from.")

        # 3. Transcribe
        step(3, total_steps, "Transcribing the full video")
        m_id = re.search(r"\[([\w-]{6,})\]$", src.stem) if is_url else None  # yt-dlp names files "title [id].mp4"
        words, language, _reused = transcript_for(
            src, length, args.language, tools.ffmpeg, workdir, cache_dir_for(out_root),
            source_id=m_id.group(1) if m_id else None)
        lines = transcript_lines(words)
        print(f"    {len(words)} words ({language}), {len(lines)} transcript lines")

        # 4. Gemini
        step(4, total_steps, "Asking Gemini for the best moments")
        moments, rejected, model = pick_moments(key, args.model, words, lines, length, args.clips,
                                                pool_extra=SPEAKER_POOL_EXTRA)

        # 5. Validate
        step(5, total_steps, "Checking and ranking the suggestions")
        for r in rejected:
            print(f"    Skipped {r}")
        if not moments:
            raise ClipforgeError(
                "None of Gemini's suggestions passed the checks (complete sentences, 20-60 s of speech, no overlaps).",
                "Try again (Gemini's picks vary between runs) or use a longer video with more talking.",
            )
        moments = rank_moments(moments, words, src, tools.ffmpeg, args.clips)
        for n, m in enumerate(moments, 1):
            print(f"    {n}. [{m.score}] {m.title}  {mmss(m.start)}-{mmss(m.end)} ({m.duration:.0f}s)")

        # 6. Render
        step(6, total_steps, f"Rendering {len(moments)} captioned Short(s)")
        clip_dir = out_root / f"{safe_stem(stem)[:40]}_auto_{datetime.now():%Y%m%d-%H%M%S}"
        clip_dir.mkdir(parents=True)
        # A contact sheet of the whole source, made while the source still exists (the web app shows it).
        print("    Making a contact sheet of the whole video ...")
        contact_times = contact_sheet(tools.ffmpeg, src, length, clip_dir / "contact.jpg")
        files: list[Path] = []
        caption_sets: list[list] = []
        clip_extras: list[dict] = []
        proof_started = time.monotonic()
        for n, m in enumerate(moments, 1):
            print(f"    Clip {n}/{len(moments)}: {m.title}  ({mmss(m.start)}-{mmss(m.end)})")
            ass = workdir / f"clip{n}.ass"
            clip_words = words
            if getattr(args, "proofread", True):
                left = PROOFREAD_TOTAL - (time.monotonic() - proof_started)
                fixed = proofread_clip(key, model, words, m.start, m.end, min(PROOFREAD_BUDGET, left)) if left > 10 else None
                print("    Caption proofreading: " + ("used" if fixed else "skipped"))
                clip_words = fixed or words
            r_src, r_start, r_dur = src, m.start, m.duration
            cap_start, cap_end, cap_words = m.start, m.end, clip_words
            extras: dict = {}
            mode = getattr(args, "pacing_mode", "tight")
            if mode != "off" or getattr(args, "cold_open", False):
                paced = build_clip(tools.ffmpeg, src, m, clip_words, workdir / f"clip{n}_paced.mp4", mode,
                                   getattr(args, "cold_open", False))
                if paced:
                    r_src, r_dur, r_start = workdir / f"clip{n}_paced.mp4", paced["length"], 0.0
                    cap_words, cap_start, cap_end = paced.pop("words"), 0.0, r_dur
                    extras["pacing"] = paced
            key_times: list = []
            lines = write_clip_captions(cap_words, cap_start, cap_end, ass, args.highlight,
                                        hook_title=m.hook_title if getattr(args, "hook_title", True) else None,
                                        emphasis=getattr(args, "emphasis", True),
                                        style=getattr(args, "caption_style", "F"), key_times_out=key_times)
            caption_sets.append(lines)
            has_caps = bool(lines) or ass.exists()
            dst = clip_dir / f"{n:02d}_{slugify(m.title)}.mp4"
            t_audio = time.monotonic()
            audio = audiofix.plan(tools.ffmpeg, r_src, r_start, r_dur, getattr(args, "voice_eq", True)) if getattr(args, "audio_fix", True) else None
            t_render = time.monotonic()
            render_vertical(tools.ffmpeg, r_src, dst, r_start, r_dur, captions=ass if has_caps else None,
                            layout=args.layout, prefer_fill=args.prefer_fill,
                            audio_filter=audio["filter"] if audio else None,
                            motion=getattr(args, "motion", "subtle"), key_times=key_times,
                            engine=getattr(args, "render_engine", "opencv"),
                            render_fps=getattr(args, "render_fps", 0.0),
                            punch_style=getattr(args, "punch_style", "smooth"),
                            sentence_ends=sentence_end_times(cap_words, cap_start))
            if audio:
                extras["audio"] = report_audio(tools.ffmpeg, dst, audio)
            from . import renderer as _renderer
            if _renderer.LAST_RENDER:
                extras["render"] = {k: v for k, v in _renderer.LAST_RENDER.items()}
            extras["timings"] = {"pacing_s": (extras.get("pacing") or {}).get("seconds", 0.0),
                                 "audio_analysis_s": round(t_render - t_audio, 1),
                                 "render_s": round(time.monotonic() - t_render, 1)}
            print(f"    Time: pacing {extras['timings']['pacing_s']}s, audio analysis {extras['timings']['audio_analysis_s']}s, "
                  f"render {extras['timings']['render_s']}s")
            files.append(dst)
            clip_extras.append(extras)
        write_review(clip_dir / "review.md", args.source.strip(), model, moments, files, rejected, language)
        result = {
            "mode": "auto",
            "source_title": pretty_title(stem),
            "source_duration": round(length, 2),
            "density": speech_density(words, length),
            "contact": {
                "file": str(clip_dir / "contact.jpg"), "times": contact_times,
                "cols": 8, "rows": 3, "tile": [224, 126], "kind": "source",
            } if contact_times else None,
            "folder": str(clip_dir),
            "model": model,
            "clips": [
                {"file": str(f), "title": m.title, "hook": m.hook, "reason": m.reason, "score": m.score,
                 "start": round(m.start, 2), "end": round(m.end, 2), "note": m.note,
                 "captions": bool(lines), "caption_lines": lines,
                 "hook_title": m.hook_title if getattr(args, "hook_title", True) else "",
                 "hook_strength": m.hook_strength,
                 **({"cold_open_line": [m.cold_start, m.cold_end]} if m.cold_start is not None else {}),
                 **({"signals": m.signals, "rank_score": m.rank_score} if m.rank_score is not None else {}), **extra}
                for m, f, lines, extra in zip(moments, files, caption_sets, clip_extras)
            ],
        }
        (clip_dir / "clips.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        write_result(result)
    except BaseException:
        if clip_dir is not None and not any(clip_dir.glob("*.mp4")):
            shutil.rmtree(clip_dir, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    print("\nDone.")
    print(f"    Folder: {clip_dir}")
    for f in files:
        print(f"      {f.name}  ({f.stat().st_size / 1_048_576:.1f} MB)")
    print("      review.md")


def main_auto(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_auto(args)
        return 0
    except ClipforgeError as e:
        sys.stdout.flush()
        print(f"\nError: {e.message}", file=sys.stderr)
        if e.hint:
            print(f"    {e.hint}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130
