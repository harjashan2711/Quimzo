"""Find FFmpeg, ffprobe and yt-dlp, and explain how to install whatever is missing."""

from __future__ import annotations

import importlib.util
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field


@dataclass
class Tools:
    ffmpeg: str | None = None
    ffprobe: str | None = None
    ytdlp: list[str] | None = None  # command prefix, e.g. ["yt-dlp"] or [python, "-m", "yt_dlp"]
    versions: dict[str, str] = field(default_factory=dict)


def _first_line(cmd: list[str]) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20, errors="replace")
        lines = (out.stdout or out.stderr).strip().splitlines()
        return lines[0] if lines else "unknown version"
    except (OSError, subprocess.SubprocessError):
        return "unknown version"


def find_tools(versions: bool = True) -> Tools:
    """Locate the tools. versions=False skips running them (fast; used by the web app's status checks)."""
    tools = Tools()
    tools.ffmpeg = shutil.which("ffmpeg")
    tools.ffprobe = shutil.which("ffprobe")

    exe = shutil.which("yt-dlp")
    if exe:
        tools.ytdlp = [exe]
    elif importlib.util.find_spec("yt_dlp") is not None:
        tools.ytdlp = [sys.executable, "-m", "yt_dlp"]

    if not versions:
        return tools
    if tools.ffmpeg:
        tools.versions["ffmpeg"] = _first_line([tools.ffmpeg, "-hide_banner", "-version"])
    if tools.ffprobe:
        tools.versions["ffprobe"] = _first_line([tools.ffprobe, "-hide_banner", "-version"])
    if tools.ytdlp:
        tools.versions["yt-dlp"] = "yt-dlp " + _first_line([*tools.ytdlp, "--version"])
    return tools


def install_hint(tool: str) -> str:
    system = platform.system()
    if tool in ("ffmpeg", "ffprobe"):
        if system == "Windows":
            return (
                "Install FFmpeg (includes ffprobe):\n"
                "      winget install --id Gyan.FFmpeg -e\n"
                "    Then close and reopen your terminal so it's on PATH.\n"
                "    (Or download from https://www.gyan.dev/ffmpeg/builds/ and add its 'bin' folder to PATH.)"
            )
        if system == "Darwin":
            return "Install FFmpeg (includes ffprobe):\n      brew install ffmpeg"
        return "Install FFmpeg (includes ffprobe):\n      sudo apt install ffmpeg   (or your distro's package manager)"
    # yt-dlp
    if system == "Windows":
        return (
            "Install yt-dlp:\n"
            "      winget install --id yt-dlp.yt-dlp -e\n"
            "    Then close and reopen your terminal so it's on PATH."
        )
    lines = [
        "Install yt-dlp:",
        f'      "{sys.executable}" -m pip install -U yt-dlp',
    ]
    if system == "Darwin":
        lines.append("    or: brew install yt-dlp")
    return "\n".join(lines)


def print_report(tools: Tools) -> bool:
    """Print a status table. Returns True if everything is installed."""
    ok = True
    rows = [
        ("ffmpeg", tools.ffmpeg, "required"),
        ("ffprobe", tools.ffprobe, "required"),
        ("yt-dlp", tools.ytdlp and " ".join(tools.ytdlp), "needed for URLs only"),
    ]
    for name, where, need in rows:
        if where:
            print(f"  [ok]      {name:8} {tools.versions.get(name, '')}")
        else:
            ok = False
            print(f"  [missing] {name:8} ({need})")
            if not (name == "ffprobe" and not tools.ffmpeg):  # same fix as ffmpeg; don't repeat it
                print("    " + install_hint(name))
    return ok
