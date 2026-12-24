"""Parse and format times like 90, 1:30, 01:02:03.5."""

from . import ClipforgeError

FORMAT_HINT = "Use seconds (90 or 90.5), MM:SS (1:30) or HH:MM:SS (0:01:30.25)."


def parse_time(text: str, name: str = "time") -> float:
    """Turn '1:30' / '90' / '00:01:30.5' into seconds."""
    raw = text.strip()
    parts = raw.split(":")
    if not raw or len(parts) > 3:
        raise ClipforgeError(f"Invalid {name}: '{text}'.", FORMAT_HINT)
    try:
        numbers = [float(p) for p in parts]
    except ValueError:
        raise ClipforgeError(f"Invalid {name}: '{text}'.", FORMAT_HINT) from None
    if any(n < 0 for n in numbers):
        raise ClipforgeError(f"Invalid {name}: '{text}' (negative values aren't allowed).", FORMAT_HINT)
    if len(numbers) > 1 and any(n >= 60 for n in numbers[1:]):
        raise ClipforgeError(f"Invalid {name}: '{text}' (minutes and seconds must be below 60).", FORMAT_HINT)

    seconds = 0.0
    for n in numbers:
        seconds = seconds * 60 + n
    return seconds


def format_time(seconds: float) -> str:
    """Seconds -> 'HH:MM:SS.mmm' (for display)."""
    ms = round(seconds * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def filename_label(seconds: float) -> str:
    """Seconds -> filename-safe label like '1m30s' or '1h02m03s'."""
    total = int(seconds)
    h, rest = divmod(total, 3600)
    m, s = divmod(rest, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"
