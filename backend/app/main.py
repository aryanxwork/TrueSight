"""TrueSight API - FastAPI application entry point."""
from __future__ import annotations

import asyncio
import logging
import re
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import AUDIO_EXTENSIONS, MB, VIDEO_EXTENSIONS, settings
from .db import db, utcnow
from .detectors.registry import registry
from .jobs import jobs
from .media import MediaError, probe
from .ratelimit import RateLimiter

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("truesight")

CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
JOB_ID_RE = re.compile(r"^[a-f0-9]{32}$")
CHUNK = 1024 * 1024
limiter = RateLimiter(settings.rate_limit_per_hour)


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings.tmp_dir.mkdir(parents=True, exist_ok=True)
    for stale in settings.tmp_dir.glob("*"):
        stale.unlink(missing_ok=True)
    await db.connect()
    if settings.preload_models:
        # Load models off the event loop so the server answers health checks immediately.
        threading.Thread(target=registry.load, name="model-loader", daemon=True).start()
    yield
    await jobs.shutdown()
    await db.close()


app = FastAPI(title="TrueSight API", version="1.0.0", lifespan=lifespan, docs_url="/api/docs", openapi_url="/api/openapi.json")
app.add_middleware(GZipMiddleware, minimum_size=1024)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


# ----------------------------------------------------------------- error shape
@app.exception_handler(StarletteHTTPException)
async def http_error(_: Request, exc: StarletteHTTPException):
    return JSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers=getattr(exc, "headers", None))


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    first = exc.errors()[0] if exc.errors() else {}
    loc = ".".join(str(p) for p in first.get("loc", []) if p != "body")
    msg = "No file was uploaded." if "file" in loc else f"Invalid request: {first.get('msg', 'bad input')} ({loc})"
    return JSONResponse({"detail": msg}, status_code=422)


@app.exception_handler(Exception)
async def unhandled_error(_: Request, exc: Exception):
    log.exception("Unhandled error: %s", exc)
    return JSONResponse({"detail": "Internal server error. Please try again."}, status_code=500)


# --------------------------------------------------------------------- helpers
def _limits() -> dict[str, Any]:
    return {
        "video": {
            "maxBytes": settings.video_max_bytes, "maxSeconds": settings.video_max_seconds,
            "minSeconds": settings.min_seconds, "extensions": sorted(VIDEO_EXTENSIONS),
        },
        "audio": {
            "maxBytes": settings.audio_max_bytes, "maxSeconds": settings.audio_max_seconds,
            "minSeconds": settings.min_seconds, "extensions": sorted(AUDIO_EXTENSIONS),
        },
    }


def _serialize(doc: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in doc.items():
        if k in {"clientId", "expiresAt", "ip"}:
            continue
        out["id" if k == "_id" else k] = v.isoformat() if isinstance(v, datetime) else v
    return out


def _clean_client_id(value: str | None) -> str | None:
    if value and CLIENT_ID_RE.match(value):
        return value
    return None


def _fmt_mb(n: int) -> str:
    return f"{n / MB:.0f} MB"


async def _save_upload(upload: UploadFile, dest: Path, max_bytes: int) -> int:
    size = 0
    try:
        with dest.open("wb") as fh:
            while chunk := await upload.read(CHUNK):
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(413, f"File is too large. The maximum is {_fmt_mb(max_bytes)}.")
                fh.write(chunk)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()
    return size


# ---------------------------------------------------------------------- routes
@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "time": utcnow().isoformat(),
        "database": {"mode": db.mode, "error": db.error},
        "models": registry.describe(),
        "queue": jobs.queue_length,
    }


@app.get("/api/config")
async def config():
    return {"limits": _limits(), "models": registry.describe()}


@app.get("/api/stats")
async def stats():
    return await db.stats()


@app.post("/api/analyze/{kind}", status_code=202)
async def analyze(
    request: Request,
    kind: Literal["video", "audio"],
    file: UploadFile = File(...),
    x_client_id: str | None = Header(default=None),
):
    rules = _limits()[kind]
    max_bytes = rules["maxBytes"]

    # Cheap checks before touching the payload.
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > max_bytes + MB:
        raise HTTPException(413, f"File is too large. The maximum for {kind} is {_fmt_mb(max_bytes)}.")
    name = (file.filename or "").strip()
    ext = Path(name).suffix.lower()
    if not name or ext not in rules["extensions"]:
        allowed = ", ".join(e.lstrip(".").upper() for e in rules["extensions"])
        raise HTTPException(415, f"Unsupported {kind} format. Allowed: {allowed}.")
    ctype = (file.content_type or "").lower()
    if ctype and not (ctype.startswith(("video/", "audio/")) or ctype in {"application/octet-stream", "application/ogg"}):
        raise HTTPException(415, f"This doesn't look like a {kind} file (type: {ctype}).")
    if jobs.queue_length >= settings.max_queue:
        raise HTTPException(503, "TrueSight is busy right now. Please try again in a minute.", headers={"Retry-After": "60"})
    if kind == "video" and not registry.video_ready or kind == "audio" and not registry.audio_ready:
        if registry.state in {"idle", "loading"}:
            raise HTTPException(503, "Detection models are still warming up. Please try again in a few seconds.", headers={"Retry-After": "15"})
        raise HTTPException(503, f"The {kind} detection models are unavailable on this server.")
    retry = limiter.check(RateLimiter.client_ip(request))
    if retry:
        raise HTTPException(429, f"Too many uploads. Try again in {max(1, retry // 60)} minute(s).", headers={"Retry-After": str(retry)})

    job_id = uuid.uuid4().hex
    dest = settings.tmp_dir / f"{job_id}{ext}"
    size = await _save_upload(file, dest, max_bytes)
    if size == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(422, "The uploaded file is empty.")

    try:
        info = await asyncio.to_thread(probe, dest)
        if kind == "video" and not info.has_video:
            raise MediaError("This file has no video track. Upload it in the Audio section instead.")
        if kind == "audio" and not info.has_audio:
            raise MediaError("This file has no audio track.")
        if info.duration and info.duration < rules["minSeconds"]:
            raise MediaError(f"The clip is too short. It must be at least {rules['minSeconds']:.0f} second long.")
        if info.duration > rules["maxSeconds"] + 0.5:
            raise MediaError(f"The clip is too long ({info.duration:.0f}s). The maximum for {kind} is {rules['maxSeconds'] / 60:.0f} minutes.")
        if kind == "video" and (not info.width or not info.height):
            raise MediaError("The video stream has no readable frames.")
    except MediaError as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(422, str(exc)) from exc

    now = utcnow()
    doc = {
        "_id": job_id,
        "kind": kind,
        "status": "queued",
        "stage": "Waiting in queue",
        "progress": 0,
        "clientId": _clean_client_id(x_client_id),
        "file": {"name": name[:200], "sizeBytes": size, "mime": ctype or None, **info.to_dict()},
        "result": None,
        "error": None,
        "createdAt": now,
        "updatedAt": now,
        "completedAt": None,
        "processingMs": None,
    }
    if (expiry := db.new_expiry()) is not None:
        doc["expiresAt"] = expiry
    await db.insert(doc)
    jobs.submit(job_id, kind, dest, info)
    return {"id": job_id, "status": "queued", "position": jobs.position(job_id)}


@app.get("/api/analyses/{job_id}")
async def get_analysis(job_id: str):
    if not JOB_ID_RE.match(job_id):
        raise HTTPException(404, "Analysis not found.")
    doc = await db.get(job_id)
    if not doc:
        raise HTTPException(404, "Analysis not found. Results are kept for a limited time.")
    out = _serialize(doc)
    if live := jobs.live.get(job_id):
        out.update(live)
    if out.get("status") in {"queued", "processing"}:
        out["position"] = jobs.position(job_id)
    out["evidence"] = jobs.evidence.get(job_id, [])
    return out


@app.get("/api/analyses")
async def list_analyses(client_id: str = Query(alias="clientId"), limit: int = Query(20, ge=1, le=50)):
    cid = _clean_client_id(client_id)
    if not cid:
        raise HTTPException(422, "Invalid client id.")
    docs = await db.list_for_client(cid, limit)
    items = []
    for d in docs:
        item = _serialize(d)
        if live := jobs.live.get(item["id"]):
            item.update(live)
        items.append(item)
    return {"items": items}


@app.delete("/api/analyses/{job_id}")
async def delete_analysis(job_id: str, x_client_id: str | None = Header(default=None)):
    cid = _clean_client_id(x_client_id)
    if not cid or not JOB_ID_RE.match(job_id):
        raise HTTPException(404, "Analysis not found.")
    if job_id in jobs.pending:
        raise HTTPException(409, "This analysis is still running.")
    if not await db.delete_for_client(job_id, cid):
        raise HTTPException(404, "Analysis not found.")
    jobs.evidence.pop(job_id, None)
    return {"deleted": True}


@app.api_route("/api/{_rest:path}", methods=["GET", "POST", "DELETE"], include_in_schema=False)
async def api_not_found(_rest: str):
    raise HTTPException(404, "Endpoint not found.")


# ------------------------------------------------------- frontend (production)
if settings.static_dir.is_dir() and (settings.static_dir / "index.html").exists():
    assets = settings.static_dir / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    async def spa(path: str):
        candidate = (settings.static_dir / path).resolve()
        if path and candidate.is_file() and settings.static_dir.resolve() in candidate.parents:
            return FileResponse(candidate)
        return FileResponse(settings.static_dir / "index.html", headers={"Cache-Control": "no-cache"})
else:
    @app.get("/", include_in_schema=False)
    async def root():
        return {"name": "TrueSight API", "docs": "/api/docs", "health": "/api/health"}
