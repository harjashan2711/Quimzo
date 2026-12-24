"""FastAPI app for Quimzo, the local web interface of clipforge.

Start it with:   python -m clipforge web
It listens on 127.0.0.1 only. There are no accounts. Nothing is uploaded anywhere: "uploading"
a local file only copies it from the browser into this machine's outputs folder.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import webbrowser
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import unquote

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask

from .. import ClipforgeError, __version__
from ..checks import find_tools
from ..timecodes import format_time, parse_time
from .jobs import JobManager

STATIC = Path(__file__).resolve().parent / "static"
DEFAULT_PORT = 8765
URL_RE = re.compile(r"^https?://", re.IGNORECASE)


def _error(status: int, message: str, hint: str | None = None) -> HTTPException:
    return HTTPException(status_code=status, detail={"message": message, "hint": hint})


def _gemini_key_status() -> tuple[bool, str | None]:
    """(key present?, setup help). Never returns or logs the key itself."""
    from ..autoclip import load_api_key

    try:
        load_api_key()
        return True, None
    except ClipforgeError as e:
        return False, (e.message + "\n    " + (e.hint or "")).strip()


def create_app(out_root: Path, port: int) -> FastAPI:
    manager = JobManager(out_root)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        manager.shutdown()  # stop any running FFmpeg / yt-dlp when the server stops

    app = FastAPI(title="Quimzo", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.manager = manager
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    allowed_origins = {f"http://{h}" for h in allowed_hosts}

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        # Block DNS-rebinding (wrong Host) and cross-site requests from other web pages.
        if request.headers.get("host", "") not in allowed_hosts:
            return JSONResponse({"detail": {"message": "Forbidden host."}}, status_code=403)
        if request.method not in ("GET", "HEAD"):
            origin = request.headers.get("origin")
            if request.headers.get("x-clipforge") != "1" or (origin and origin not in allowed_origins):
                return JSONResponse({"detail": {"message": "Forbidden."}}, status_code=403)
        response = await call_next(request)
        if request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"  # always pick up a new version after updates
        return response

    @app.get("/")
    def landing():
        return FileResponse(STATIC / "landing.html", headers={"Cache-Control": "no-store"})

    @app.get("/studio")
    def studio():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/api/status")
    def status():
        tools = find_tools(versions=False)
        has_key, key_help = _gemini_key_status()
        return {
            "version": __version__,
            "tools": {"ffmpeg": bool(tools.ffmpeg and tools.ffprobe), "ytdlp": bool(tools.ytdlp)},
            "captions": importlib.util.find_spec("faster_whisper") is not None,
            "gemini_key": has_key,
            "gemini_help": key_help,
            "output_dir": str(out_root),
        }

    @app.put("/api/upload")
    async def upload(request: Request):
        name = unquote(request.headers.get("x-filename", "")) or "video.mp4"
        upload_id, dest = manager.new_upload(name)
        size = 0
        with open(dest, "wb") as f:
            async for chunk in request.stream():
                f.write(chunk)
                size += len(chunk)
        if size == 0:
            dest.unlink(missing_ok=True)
            raise _error(400, "The selected file was empty.")
        return {"upload_id": upload_id, "name": dest.name, "size": size}

    @app.post("/api/jobs")
    async def create_job(request: Request):
        body = await request.json()
        mode = body.get("mode")
        if mode not in ("manual", "auto"):
            raise _error(400, "Unknown mode.")

        # Source: an uploaded file, a URL, or a path to a file on this computer.
        upload_id = body.get("upload_id") or None
        source = str(body.get("source") or "").strip().strip('"')
        if upload_id:
            path = manager.upload_path(upload_id)
            if not path:
                raise _error(400, "The uploaded file is missing. Choose it again.")
            source, label = str(path), path.name
        elif URL_RE.match(source):
            label = source
        elif source:
            path = Path(source).expanduser()
            if not path.is_file():
                raise _error(400, f"File not found: {source}",
                             "Paste a video link (https://...), a full path to a video file, or use Choose file.")
            source, label = str(path.resolve()), path.name
        else:
            raise _error(400, "Add a video link or choose a video file.")

        tools = find_tools(versions=False)
        if not (tools.ffmpeg and tools.ffprobe):
            raise _error(400, "FFmpeg isn't installed or isn't on PATH.",
                         "Run: winget install --id Gyan.FFmpeg -e   then restart Quimzo from a new terminal.")
        if URL_RE.match(source) and not tools.ytdlp:
            raise _error(400, "yt-dlp is needed for links but isn't installed.",
                         "Run: winget install --id yt-dlp.yt-dlp -e   then restart Quimzo from a new terminal.")

        if mode == "manual":
            try:
                start = parse_time(str(body.get("start", "")), "start time")
                end = parse_time(str(body.get("end", "")), "end time")
            except ClipforgeError as e:
                raise _error(400, e.message, e.hint) from None
            if end <= start:
                raise _error(400, f"End time ({format_time(end)}) must be after start time ({format_time(start)}).")
            captions = bool(body.get("captions"))
            if captions and importlib.util.find_spec("faster_whisper") is None:
                raise _error(400, "Captions need faster-whisper, which isn't installed for this Python.",
                             "Start the app with .\\.venv\\Scripts\\python.exe -m clipforge web")
            params = {"start": str(body["start"]).strip(), "end": str(body["end"]).strip(), "captions": captions}
        else:
            # Check the key *before* anything is downloaded.
            has_key, key_help = _gemini_key_status()
            if not has_key:
                raise _error(400, "Auto Clips needs a Gemini API key, and none was found.", key_help)
            try:
                clips = int(body.get("clips", 3))
            except (TypeError, ValueError):
                clips = 0
            if not 1 <= clips <= 10:
                raise _error(400, "Choose between 1 and 10 clips.")
            params = {"clips": clips}

        job = manager.create(mode, source, label, params, upload_id)
        return manager.public(job)

    @app.get("/api/jobs")
    def list_jobs():
        return manager.list_public()

    def _job(job_id: str) -> dict:
        job = manager.get(job_id)
        if not job:
            raise _error(404, "Job not found.")
        return job

    def _clip(job_id: str, n: int) -> tuple[dict, dict, Path]:
        job = _job(job_id)
        if not 1 <= n <= len(job["clips"]):
            raise _error(404, "Clip not found.")
        clip = job["clips"][n - 1]
        path = Path(clip["file"])
        if not path.is_file():
            raise _error(404, f"The clip file no longer exists: {path}")
        return job, clip, path

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        _job(job_id)
        if not manager.cancel(job_id):
            raise _error(400, "This job isn't running.")
        return {"ok": True}

    @app.post("/api/jobs/{job_id}/clips/{n}/status")
    async def set_status(job_id: str, n: int, request: Request):
        status = (await request.json()).get("status")
        if status not in ("approved", "rejected", "pending"):
            raise _error(400, "Status must be approved, rejected or pending.")
        clip = manager.set_clip_status(job_id, n, status)
        if clip is None:
            raise _error(404, "Clip not found.")
        return {"ok": True, "status": status}

    @app.delete("/api/jobs/{job_id}")
    def remove_job(job_id: str):
        job = _job(job_id)
        if job["status"] in ("queued", "running"):
            raise _error(400, "Cancel this job before removing it.")
        manager.remove(job_id)
        return {"ok": True}

    @app.get("/api/jobs/{job_id}/contact")
    def contact_info(job_id: str):
        _job(job_id)
        found = manager.contact(job_id)
        if not found:
            raise _error(404, "No contact sheet for this job.")
        info, _ = found
        return {k: v for k, v in info.items() if k != "file"} | {"url": f"/api/jobs/{job_id}/contact.jpg"}

    @app.get("/api/jobs/{job_id}/contact.jpg")
    def contact_image(job_id: str):
        _job(job_id)
        found = manager.contact(job_id)
        if not found:
            raise _error(404, "No contact sheet for this job.")
        return FileResponse(found[1], media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/jobs/{job_id}/clips/{n}/poster")
    def clip_poster(job_id: str, n: int):
        _clip(job_id, n)
        path = manager.poster_path(job_id, n)
        if not path:
            raise _error(404, "Couldn't make a thumbnail for this clip.")
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/jobs/{job_id}/clips/{n}/peaks")
    def peaks(job_id: str, n: int):
        _clip(job_id, n)
        return {"peaks": manager.clip_peaks(job_id, n) or []}

    @app.get("/api/jobs/{job_id}/clips/{n}/video")
    def video(job_id: str, n: int):
        _, _, path = _clip(job_id, n)
        return FileResponse(path, media_type="video/mp4")

    @app.get("/api/jobs/{job_id}/clips/{n}/download")
    def download(job_id: str, n: int):
        _, clip, path = _clip(job_id, n)
        if clip.get("status") != "approved":
            raise _error(403, "Approve this clip before downloading it.")
        return FileResponse(path, media_type="video/mp4", filename=path.name)

    @app.get("/api/jobs/{job_id}/approved.zip")
    def download_zip(job_id: str):
        job = _job(job_id)
        files = [Path(c["file"]) for c in job["clips"] if c.get("status") == "approved"]
        files = [f for f in files if f.is_file()]
        if not files:
            raise _error(400, "No approved clips to download.")
        fd, tmp = tempfile.mkstemp(prefix="clipforge_", suffix=".zip")
        os.close(fd)
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:  # MP4s don't compress further
            for f in files:
                z.write(f, f.name)
        name = re.sub(r"[^\w\-]+", "_", Path(job.get("folder") or "clips").name)[:50] + "_approved.zip"
        return FileResponse(tmp, media_type="application/zip", filename=name,
                            background=BackgroundTask(os.unlink, tmp))

    @app.post("/api/jobs/{job_id}/open-folder")
    def open_folder(job_id: str):
        job = _job(job_id)
        folder = Path(job.get("folder") or out_root)
        if not folder.is_dir():
            raise _error(404, f"Folder not found: {folder}")
        target = Path(job["clips"][0]["file"]) if job["mode"] == "manual" and job["clips"] else None
        try:
            if os.name == "nt":
                if target and target.is_file():
                    subprocess.Popen(["explorer", f"/select,{target}"])
                else:
                    os.startfile(folder)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(folder)])
            else:
                subprocess.Popen(["xdg-open", str(folder)])
        except OSError as e:
            raise _error(500, f"Couldn't open the folder: {e}") from None
        return {"ok": True, "folder": str(folder)}

    return app


def main_web(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="clipforge web", description="Start Quimzo, the private local web app.")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"port on 127.0.0.1 (default {DEFAULT_PORT})")
    p.add_argument("-o", "--output-dir", default="outputs", help="where clips are saved (default: ./outputs)")
    p.add_argument("--no-browser", action="store_true", help="don't open the browser automatically")
    args = p.parse_args(argv)

    try:
        import uvicorn
    except ImportError:
        print("The web app needs FastAPI and uvicorn. Install them into the project's venv:\n"
              "    .\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt", file=sys.stderr)
        return 1

    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", args.port))
        except OSError:
            print(f"Port {args.port} is already in use. Is Quimzo already running? "
                  f"Open http://127.0.0.1:{args.port} or start with --port {args.port + 1}", file=sys.stderr)
            return 1

    out_root = Path(args.output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{args.port}"
    print(f"Quimzo {__version__} (local web app): {url}")
    print(f"    Clips are saved in {out_root}")
    print("    Private: only this computer can open it. Press Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(create_app(out_root, args.port), host="127.0.0.1", port=args.port, log_level="warning")
    return 0
