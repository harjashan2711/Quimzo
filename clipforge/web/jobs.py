"""Background job runner for the web interface.

Each job runs the existing clipforge command line (`python -m clipforge ...` or
`python -m clipforge auto ...`) as a child process, one job at a time. Its output is
parsed for live progress, and the result file it writes tells us which clips were made.
"""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from array import array
from pathlib import Path

from ..media import contact_sheet, poster

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

STAGE_RE = re.compile(r"^\[(\d+)/(\d+)\]\s+(.+)$")
CLIP_RE = re.compile(r"^Clip (\d+)/(\d+):\s+(.+)$")
PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)%")
SECTION_RE = re.compile(r"section:\s*(\d+):(\d\d):(\d\d(?:\.\d+)?)")
LOG_LINES = 150
ACTIVE = ("queued", "running")


class JobManager:
    def __init__(self, out_root: Path):
        self.out_root = out_root
        self.state_dir = out_root / ".clipforge_web"
        self.uploads = self.state_dir / "uploads"
        self.state_file = self.state_dir / "jobs.json"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(self.uploads, ignore_errors=True)  # leftovers from a previous session
        self.uploads.mkdir(parents=True, exist_ok=True)

        self.lock = threading.RLock()
        self.jobs: dict[str, dict] = {}
        self.procs: dict[str, subprocess.Popen] = {}
        self.queue: queue.Queue[str] = queue.Queue()
        self._load()
        threading.Thread(target=self._worker, daemon=True, name="clipforge-worker").start()

    # ------------------------------------------------------------------ persistence

    def _load(self) -> None:
        try:
            saved = json.loads(self.state_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for job in saved if isinstance(saved, list) else []:
            if not job.get("source_title") and job.get("clips"):
                # Jobs saved before titles were recorded: recover it from the clip's file name.
                stem = Path(job["clips"][0]["file"]).stem
                stem = re.sub(r"_(\d+h)?(\d+m)?\d+s-(\d+h)?(\d+m)?\d+s_vertical.*$", "", stem)
                job["source_title"] = re.sub(r"\s+", " ", stem.replace("_", " ")).strip() or None
            if not job.get("source_title"):
                job["source_title"] = _title_from_log(job.get("log") or [])
            if job.get("status") in ACTIVE:
                job["status"] = "error"
                job["error"] = {"message": "Quimzo was closed while this job was running.", "hint": None}
            self.jobs[job["id"]] = job

    def _save(self) -> None:
        with self.lock:
            data = sorted(self.jobs.values(), key=lambda j: j["created"])[-100:]
            tmp = self.state_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
            tmp.replace(self.state_file)

    # ------------------------------------------------------------------ public API

    def new_upload(self, filename: str) -> tuple[str, Path]:
        upload_id = uuid.uuid4().hex
        safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", Path(filename).name).strip(" .") or "video.mp4"
        folder = self.uploads / upload_id
        folder.mkdir(parents=True)
        return upload_id, folder / safe

    def upload_path(self, upload_id: str) -> Path | None:
        if not re.fullmatch(r"[0-9a-f]{32}", upload_id or ""):
            return None
        folder = self.uploads / upload_id
        files = [p for p in folder.iterdir() if p.is_file()] if folder.is_dir() else []
        return files[0] if files else None

    def create(self, mode: str, source: str, source_label: str, params: dict, upload_id: str | None) -> dict:
        is_url = bool(re.match(r"^https?://", source, re.IGNORECASE))
        fetch = "Download" if is_url else "Read file"
        if mode == "manual":
            plan = ["Check tools", fetch, *(["Transcribe"] if params.get("captions") else []), "Render", "Done"]
        else:
            plan = ["Check setup", fetch, "Transcribe", "Ask Gemini", "Pick clips", "Render"]
        job = {
            "plan": plan,
            "stage_frac": 0.0,
            "source_title": None if is_url else _pretty_name(source_label),
            "source_duration": None,
            "density": None,
            "id": uuid.uuid4().hex[:12],
            "mode": mode,
            "source": source,
            "source_label": source_label,
            "upload_id": upload_id,
            "params": params,
            "status": "queued",
            "stage": None,
            "percent": 0.0,
            "activity": "Waiting to start",
            "error": None,
            "log": [],
            "created": time.time(),
            "finished": None,
            "folder": None,
            "clips": [],
        }
        with self.lock:
            self.jobs[job["id"]] = job
            self._save()
        self.queue.put(job["id"])
        return job

    def get(self, job_id: str) -> dict | None:
        return self.jobs.get(job_id)

    def list_public(self) -> list[dict]:
        with self.lock:
            jobs = sorted(self.jobs.values(), key=lambda j: j["created"], reverse=True)
            return [self.public(j) for j in jobs]

    @staticmethod
    def public(job: dict) -> dict:
        """What the page may see: no file paths, no source path."""
        out = {k: v for k, v in job.items() if k not in ("source", "upload_id", "contact")}
        out["log"] = job["log"][-LOG_LINES:]
        out["clips"] = [
            {k: v for k, v in c.items() if k != "file"} | {"exists": Path(c["file"]).is_file()}
            for c in job["clips"]
        ]
        out["has_contact"] = bool(job.get("contact")) or (job["status"] == "done" and bool(job["clips"]))
        out["retry_source"] = None if job.get("upload_id") else job.get("source")
        if out.get("error"):
            out["error"] = dict(out["error"]) | friendly_error(job)
        return out

    # ------------------------------------------------------------------ review images

    def cache_dir(self, job_id: str) -> Path:
        d = self.state_dir / "cache" / job_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def poster_path(self, job_id: str, n: int) -> Path | None:
        """Thumbnail of one clip (made once, then cached in outputs/.clipforge_web/cache)."""
        with self.lock:
            job = self.jobs.get(job_id)
            if not job or not 1 <= n <= len(job["clips"]):
                return None
            clip = job["clips"][n - 1]
        out = self.cache_dir(job_id) / f"poster-{n}.jpg"
        if out.is_file():
            return out
        src = Path(clip["file"])
        length = (clip.get("end") or 0) - (clip.get("start") or 0)
        ffmpeg = _ffmpeg()
        if ffmpeg and src.is_file() and poster(ffmpeg, src, max(0.5, length * 0.4), out):
            return out
        return None

    def contact(self, job_id: str) -> tuple[dict, Path] | None:
        """(info, image) for the job's contact sheet.

        Auto jobs have one of the whole source (made by the pipeline). For manual jobs, the
        source may be gone, so the sheet is 8 frames from the clip itself, made on first request.
        """
        with self.lock:
            job = self.jobs.get(job_id)
            if not job or job["status"] != "done" or not job["clips"]:
                return None
            info = dict(job["contact"]) if job.get("contact") else None
            clip = job["clips"][0]
        if info and Path(info["file"]).is_file():
            return info, Path(info["file"])
        out = self.cache_dir(job_id) / "strip.jpg"
        length = max(1.0, (clip.get("end") or 0) - (clip.get("start") or 0))
        times = None
        if out.is_file():
            times = [round((i + 0.5) * length / 8, 2) for i in range(8)]
        else:
            ffmpeg = _ffmpeg()
            src = Path(clip["file"])
            if ffmpeg and src.is_file():
                times = contact_sheet(ffmpeg, src, length, out, count=8, cols=8, tile=(90, 160))
        if not times:
            return None
        info = {"file": str(out), "times": times, "cols": 8, "rows": 1, "tile": [90, 160], "kind": "clip"}
        return info, out

    def remove(self, job_id: str) -> bool:
        """Take a finished job off the list. Its clip files stay on disk."""
        with self.lock:
            job = self.jobs.get(job_id)
            if not job or job["status"] in ACTIVE:
                return False
            del self.jobs[job_id]
            self._save()
        shutil.rmtree(self.state_dir / "cache" / job_id, ignore_errors=True)
        return True

    def clip_peaks(self, job_id: str, n: int) -> list[float] | None:
        """Waveform for one clip (computed once, then kept with the job)."""
        with self.lock:
            job = self.jobs.get(job_id)
            if not job or not 1 <= n <= len(job["clips"]):
                return None
            clip = job["clips"][n - 1]
            if clip.get("peaks"):
                return clip["peaks"]
            path = Path(clip["file"])
        peaks = audio_peaks(path)
        with self.lock:
            clip["peaks"] = peaks
            self._save()
        return peaks

    def set_clip_status(self, job_id: str, n: int, status: str) -> dict | None:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job or not 1 <= n <= len(job["clips"]):
                return None
            job["clips"][n - 1]["status"] = status
            self._save()
            return job["clips"][n - 1]

    def cancel(self, job_id: str) -> bool:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job or job["status"] not in ACTIVE:
                return False
            job["cancel"] = True
            if job["status"] == "queued":
                self._finish(job, "cancelled")
            proc = self.procs.get(job_id)
        if proc:
            _kill_tree(proc)
        return True

    def shutdown(self) -> None:
        for proc in list(self.procs.values()):
            _kill_tree(proc)

    # ------------------------------------------------------------------ worker

    def _finish(self, job: dict, status: str) -> None:
        job["status"] = status
        job["finished"] = time.time()
        job.pop("cancel", None)
        if status == "done":
            job["percent"] = 100.0
        if job.get("upload_id"):
            shutil.rmtree(self.uploads / job["upload_id"], ignore_errors=True)
        self._save()

    def _worker(self) -> None:
        while True:
            job_id = self.queue.get()
            job = self.jobs.get(job_id)
            if not job or job["status"] != "queued":
                continue
            try:
                self._run(job)
            except Exception as e:  # never let one job kill the worker
                with self.lock:
                    job["error"] = {"message": f"Internal error: {e}", "hint": None}
                    self._finish(job, "error")

    def _command(self, job: dict) -> list[str]:
        p = job["params"]
        base = [sys.executable, "-u", "-m", "clipforge"]
        if job["mode"] == "manual":
            cmd = [*base, job["source"], p["start"], p["end"], "-o", str(self.out_root)]
            if p.get("captions"):
                cmd.append("--captions")
            return cmd
        return [*base, "auto", job["source"], "--clips", str(p["clips"]), "-o", str(self.out_root)]

    def _run(self, job: dict) -> None:
        result_file = Path(tempfile.gettempdir()) / f"clipforge_result_{job['id']}.json"
        result_file.unlink(missing_ok=True)
        env = os.environ | {
            "CLIPFORGE_RESULT_FILE": str(result_file),
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUNBUFFERED": "1",
        }
        kwargs: dict = {}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True

        with self.lock:
            if job.get("cancel"):
                return
            job["status"] = "running"
            job["activity"] = "Starting"
            self._save()
            proc = subprocess.Popen(
                self._command(job), cwd=str(PROJECT_ROOT), env=env,
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kwargs,
            )
            self.procs[job["id"]] = proc

        parser = _OutputParser(job, self.lock)
        assert proc.stdout is not None
        fd = proc.stdout.fileno()
        while True:
            chunk = os.read(fd, 8192)
            if not chunk:
                break
            parser.feed(chunk.decode("utf-8", errors="replace"))
        parser.feed("\n")
        code = proc.wait()

        result = None
        if code == 0 and not job.get("cancel"):
            try:
                result = json.loads(result_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                result = None
        result_file.unlink(missing_ok=True)
        clips = []
        if result:
            with self.lock:
                job["activity"] = "Preparing previews"
            # Waveforms are computed outside the lock so the page keeps updating meanwhile.
            clips = [_clip_entry(n, c, job) for n, c in enumerate(result.get("clips", []), 1)]
            ffmpeg = _ffmpeg()
            for clip in clips:
                clip["peaks"] = audio_peaks(Path(clip["file"]))
                if ffmpeg:  # warm the thumbnail cache so the sheet appears complete
                    length = (clip.get("end") or 0) - (clip.get("start") or 0)
                    poster(ffmpeg, Path(clip["file"]), max(0.5, length * 0.4),
                           self.cache_dir(job["id"]) / f"poster-{clip['n']}.jpg")

        with self.lock:
            self.procs.pop(job["id"], None)
            if job.get("cancel"):
                job["activity"] = "Cancelled"
                self._cleanup_partials()
                self._finish(job, "cancelled")
                return
            if code == 0 and result:
                job["folder"] = result.get("folder")
                job["source_title"] = result.get("source_title")
                job["source_duration"] = result.get("source_duration")
                job["density"] = result.get("density")
                job["contact"] = result.get("contact")
                job["clips"] = clips
                job["activity"] = f"Finished: {len(job['clips'])} clip(s)"
                self._finish(job, "done")
            else:
                if not job["error"]:
                    tail = [l for l in job["log"][-6:] if l.strip()]
                    job["error"] = {
                        "message": f"The clipping process stopped unexpectedly (exit code {code}).",
                        "hint": "\n".join(tail) or None,
                    }
                self._finish(job, "error")

    def _cleanup_partials(self) -> None:
        """After a cancel: remove half-written clips and yt-dlp's temp download folders.

        Safe because only one job runs at a time.
        """
        for p in list(self.out_root.glob("*.part.mp4")) + list(self.out_root.glob("*/*.part.mp4")):
            p.unlink(missing_ok=True)
        temp = Path(tempfile.gettempdir())
        for d in [*self.out_root.glob(".download_*"), *temp.glob("clipforge_auto_*"), *temp.glob("clipforge_captions_*"), *temp.glob("clipforge_render_*")]:
            shutil.rmtree(d, ignore_errors=True)
        for d in self.out_root.glob("*_auto_*"):
            if d.is_dir() and not any(d.glob("*.mp4")):
                shutil.rmtree(d, ignore_errors=True)


FRIENDLY = {
    "busy": "Gemini is busy right now. Your transcript is saved. Try again in a few minutes.",
    "busy_unsaved": "Gemini is busy right now. Try again in a few minutes.",
    "download": "This video couldn't be downloaded. Check that the link works, or choose a file.",
    "key": "Gemini didn't accept the key. Check GEMINI_API_KEY in your .env file.",
    "no_audio": "This video has no speech to transcribe. Choose a video with clear speech.",
}


def friendly_error(job: dict) -> dict:
    """Plain-language version of a failure ({"kind", "friendly"}), or {} to show the raw message.

    The raw text stays in the job's log. "Your transcript is saved" is only said when the pipeline
    really reported saving it (job["transcript_saved"]).
    """
    err = job.get("error") or {}
    text = f"{err.get('message') or ''} {err.get('hint') or ''}".lower()
    stage = job.get("stage") or {}
    plan = job.get("plan") or []
    stage_label = plan[stage["index"] - 1] if stage.get("index") and stage["index"] <= len(plan) else ""
    if "rejected the api key" in text:
        kind = "key"
    elif re.search(r"gemini is busy|free-tier limit|\(http (429|500|503)\)", text):
        kind = "busy" if job.get("transcript_saved") else "busy_unsaved"
    elif "no audio track" in text or "no speech was detected" in text:
        kind = "no_audio"
    elif (stage_label == "Download" or "could not download" in text or "can't be downloaded" in text
          or "requires signing in" in text):
        kind = "download"
    else:
        return {}
    return {"kind": "busy" if kind == "busy_unsaved" else kind, "friendly": FRIENDLY[kind]}


_KEY_RE = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")


def _clip_entry(n: int, c: dict, job: dict) -> dict:
    file = Path(c["file"])
    return {
        "n": n,
        "file": str(file),
        "name": file.name,
        "title": c.get("title") or file.stem,
        "hook": c.get("hook"),
        "reason": c.get("reason"),
        "score": c.get("score"),
        "start": c.get("start"),
        "end": c.get("end"),
        "note": c.get("note"),
        "captions": c.get("captions"),
        "caption_lines": c.get("caption_lines"),
        "status": "pending",
    }


def _pretty_name(name: str) -> str | None:
    """'Beat_Professional_Athlete [_c2e1NcI3Sc].mp4' -> 'Beat Professional Athlete'."""
    stem = re.sub(r"\.(mp4|mkv|webm|mov|m4v|avi)$", "", name.strip(), flags=re.IGNORECASE)
    stem = re.sub(r"\s*\[[^\]]*\]$", "", stem)
    stem = re.sub(r"\s+", " ", stem.replace("_", " ")).strip()
    return stem or None


def _title_from_log(lines: list[str]) -> str | None:
    for line in lines:
        if line.startswith("Downloaded: "):
            return _pretty_name(line[len("Downloaded: "):])
    return None


def _ffmpeg() -> str | None:
    return shutil.which("ffmpeg")  # just the path; find_tools() also runs version checks


def audio_peaks(path: Path, bins: int = 72) -> list[float]:
    """Loudness of the clip in `bins` slices (0..1), for the waveform strip under each preview."""
    ffmpeg = _ffmpeg()
    if not ffmpeg or not path.is_file():
        return []
    cmd = [ffmpeg, "-v", "error", "-nostdin", "-i", str(path), "-vn", "-ac", "1", "-ar", "4000",
           "-f", "s16le", "-"]
    try:
        raw = subprocess.run(cmd, capture_output=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    samples = array("h")
    samples.frombytes(raw[: len(raw) // 2 * 2])
    if not samples:
        return [0.0] * bins
    size = max(1, len(samples) // bins)
    levels = []
    for i in range(bins):
        chunk = samples[i * size:(i + 1) * size]
        levels.append(sum(abs(s) for s in chunk) / len(chunk) if chunk else 0.0)
    top = max(levels) or 1.0
    return [round((v / top) ** 0.6, 3) for v in levels]  # gentle curve so quiet speech still shows


BAR_RE = re.compile(r"\[[#\-]+\]\s+[\d.]+%\s+(\d+:\d\d:\d\d(?:\.\d+)?)\s*/\s*(\d+:\d\d:\d\d(?:\.\d+)?)")


def _short_tc(tc: str) -> str:
    """'00:17:06.110' -> '17:06', '01:02:03.5' -> '1:02:03'."""
    h, m, s = tc.split(":")
    h, m, s = int(h), int(m), int(float(s))
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _readable_progress(line: str, expected: float | None) -> str:
    """Turn terminal progress lines into a short sentence for the web page."""
    if m := BAR_RE.search(line):
        return f"{_short_tc(m.group(1))} of {_short_tc(m.group(2))}"
    if m := SECTION_RE.search(line):
        done = _short_tc(f"{m.group(1)}:{m.group(2)}:{m.group(3)}")
        if expected:
            t = int(round(expected))
            return f"{done} of {_short_tc(f'{t // 3600}:{t % 3600 // 60}:{t % 60}')} downloaded"
        return f"{done} downloaded"
    line = re.sub(r"^\[download\]\s*", "Downloading ", line)
    return re.sub(r"\s+", " ", line)[:140]


def _kill_tree(proc: subprocess.Popen) -> None:
    """Stop clipforge and the FFmpeg / yt-dlp processes it started."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        proc.kill()


class _OutputParser:
    """Turns clipforge's terminal output (with \\r progress bars) into job progress fields."""

    def __init__(self, job: dict, lock: threading.RLock):
        self.job = job
        self.lock = lock
        self.buf = ""
        self.stage_i = 0
        self.stage_n = 0
        self.clip_i = 0
        self.clip_n = 0
        self.frac = 0.0
        self.in_error = False
        self.last_was_progress = False
        # Partial downloads report "section: 00:00:04.41 downloaded" instead of a percentage;
        # with the clip's length we can still show how far along it is.
        self.expected = None
        p = job.get("params") or {}
        if job.get("mode") == "manual":
            try:
                from ..timecodes import parse_time
                self.expected = parse_time(p["end"]) - parse_time(p["start"])
            except Exception:
                self.expected = None

    def feed(self, text: str) -> None:
        self.buf += text
        parts = re.split(r"(\r\n|\r|\n)", self.buf)
        self.buf = parts.pop()  # incomplete tail
        for piece in parts[0::2]:
            self._line(piece)

    def _line(self, raw: str) -> None:
        line = raw.strip()
        if not line:
            return
        line = _KEY_RE.sub("[key hidden]", line)  # belt and braces: a key never reaches the log or saved jobs
        is_progress = line.startswith("[") and ("%" in line or "section:" in line) and not STAGE_RE.match(line)
        with self.lock:
            log = self.job["log"]
            if is_progress and self.last_was_progress and log:
                log[-1] = line
            else:
                log.append(line)
                if len(log) > LOG_LINES * 2:
                    del log[: len(log) - LOG_LINES]
            self.last_was_progress = is_progress

            if line.startswith("Transcript saved on this computer"):
                self.job["transcript_saved"] = True
            if line.startswith("Downloaded: ") and not self.job.get("source_title"):
                self.job["source_title"] = _pretty_name(line[len("Downloaded: "):])
            if line.startswith("Error:"):
                self.in_error = True
                self.job["error"] = {"message": line[len("Error:"):].strip(), "hint": None}
                return
            if self.in_error:
                err = self.job["error"]
                err["hint"] = (err["hint"] + "\n" if err["hint"] else "") + line
                return

            if m := STAGE_RE.match(line):
                self.stage_i, self.stage_n = int(m.group(1)), int(m.group(2))
                self.clip_i = self.clip_n = 0
                self.frac = 0.0
                self.job["stage"] = {"index": self.stage_i, "total": self.stage_n, "label": m.group(3)}
                self.job["activity"] = m.group(3)
            elif m := CLIP_RE.match(line):
                self.clip_i, self.clip_n = int(m.group(1)), int(m.group(2))
                self.frac = 0.0
                self.job["activity"] = line
            elif is_progress:
                if pm := PERCENT_RE.search(line):
                    self.frac = min(1.0, float(pm.group(1)) / 100)
                elif self.expected and (sm := SECTION_RE.search(line)):
                    h, m, s = sm.groups()
                    done = int(h) * 3600 + int(m) * 60 + float(s)
                    self.frac = max(self.frac, min(0.99, done / self.expected))
                self.job["activity"] = _readable_progress(line, self.expected)
            else:
                self.job["activity"] = line[:140]

            if self.stage_n:
                within = (self.clip_i - 1 + self.frac) / self.clip_n if self.clip_n else self.frac
                self.job["stage_frac"] = round(max(0.0, min(1.0, within)), 3)
                pct = (self.stage_i - 1 + within) / self.stage_n * 100
                # 100% is only set once the job has really finished (see _finish).
                self.job["percent"] = round(max(self.job["percent"], min(pct, 99.5)), 1)
