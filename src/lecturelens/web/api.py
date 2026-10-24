"""JSON API + static frontend for the LectureLens web UI (FastAPI, localhost only)."""

from __future__ import annotations

import logging
import re
import shutil
import threading
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from lecturelens import progress, speakers
from lecturelens.config import Settings, load_settings
from lecturelens.library import VideoInfo, load_info
from lecturelens.paths import VideoPaths, list_videos, read_json, write_json_atomic
from lecturelens.timefmt import hms
from lecturelens.web.jobs import JobManager

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).with_name("static")
WHISPER_MODELS = ["tiny.en", "base.en", "small.en", "medium.en"]
VIDEO_ID = re.compile(r"^[0-9a-f]{16}$")
SLIDE_FILE = re.compile(r"^slide_\d{4}_\d{6}s\.jpg$")
SPEAKER_LABEL = re.compile(r"^SPEAKER_\d{2}$")
UPLOAD_SUFFIXES = {".mp4", ".mkv", ".mov", ".webm", ".m4a", ".mp3", ".wav", ".avi"}
# Relevance labels from where the two retrievers ranked a result.
STRONG_RANK, GOOD_RANK = 5, 3


class SpeakerName(BaseModel):
    name: str


class LectureMeta(BaseModel):
    title: str | None = None
    course: str | None = None


class PathIngest(BaseModel):
    path: str
    model: str | None = None
    diarize: bool = True
    slides: bool = True
    force: bool = False
    course: str | None = None


# --- helpers ------------------------------------------------------------------------------

COPY_CHUNK = 1 << 20


def copy_upload(fileobj, dest: Path) -> Path:
    """Stream an upload to disk in chunks (never held in RAM), atomically."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".partial")
    with tmp.open("wb") as out:
        shutil.copyfileobj(fileobj, out, COPY_CHUNK)
    tmp.replace(dest)
    return dest


def _paths(settings: Settings, video_id: str) -> VideoPaths:
    if not VIDEO_ID.match(video_id):
        raise HTTPException(404, "Lecture not found")
    paths = VideoPaths.for_video(Path(settings.data_dir), video_id)
    if not paths.manifest.exists():
        raise HTTPException(404, "Lecture not found")
    return paths


def _meta(paths: VideoPaths) -> dict[str, Any]:
    return read_json(paths.meta) if paths.meta.exists() else {}


def _created(info: VideoInfo) -> str | None:
    stamps = [s.get("finished_at") for s in info.stages.values() if s.get("finished_at")]
    if stamps:
        return min(stamps)
    return datetime.fromtimestamp(info.paths.root.stat().st_mtime, UTC).isoformat()


def _status(info: VideoInfo, jobs: JobManager) -> dict[str, Any]:
    job = jobs.active_for(info.video_id)
    if job:
        return job.snapshot(Path(info.paths.root.parent))
    prog = progress.read(info.paths.progress)
    if prog and prog.get("stage") == "error":
        return {"status": "error", "error": prog.get("error") or "Processing failed"}
    if info.complete and (not prog or prog.get("stage") == "done"):
        return {"status": "ready"}
    return {"status": "error", "error": "Processing was interrupted before it finished"}


def _speakers(info: VideoInfo) -> list[dict[str, Any]]:
    merged = read_json(info.paths.merged) if info.paths.merged.exists() else {}
    labels = merged.get("speakers", [])
    talk = merged.get("talk_seconds", {})
    names = info.names()
    return [
        {
            "label": label,
            "name": speakers.display(label, names),
            "color": i,
            "talk_seconds": talk.get(label, 0.0),
        }
        for i, label in enumerate(sorted(labels))
    ]


def _card(info: VideoInfo, jobs: JobManager) -> dict[str, Any]:
    meta = _meta(info.paths)
    slides = info.slides()
    alerts = info.alerts()["alerts"] if info.paths.alerts.exists() else []
    return {
        "id": info.video_id,
        "title": meta.get("title") or Path(info.name).stem,
        "file": info.name,
        "course": meta.get("course"),
        "duration": info.duration,
        "created": _created(info),
        "thumbnail": f"/api/lectures/{info.video_id}/slides/{slides[0]['file']}"
        if slides
        else None,
        "counts": {
            "exam": len(alerts),
            "speakers": len(info.speaker_labels()),
            "slides": len(slides),
        },
        **_status(info, jobs),
    }


def _segments(info: VideoInfo) -> list[dict[str, Any]]:
    alerts = info.alerts()["alerts"] if info.paths.alerts.exists() else []
    out = []
    for i, u in enumerate(info.utterances()):
        hit = next((a for a in alerts if a["start"] <= u["end"] and a["end"] >= u["start"]), None)
        out.append(
            {
                "id": i,
                "start": u["start"],
                "end": u["end"],
                "speaker": u["speaker"],
                "text": u["text"],
                "exam": hit is not None,
                "exam_reason": hit["reason"] if hit else None,
            }
        )
    return out


def _relevance(vector_rank: int | None, fts_rank: int | None) -> str:
    v, f = vector_rank or 10**6, fts_rank or 10**6
    if v <= STRONG_RANK and f <= STRONG_RANK:
        return "strong"
    if min(v, f) <= GOOD_RANK:
        return "good"
    return "related"


def _export(info: VideoInfo, fmt: str) -> tuple[str, str]:
    names = info.names()
    segs = info.utterances()
    if fmt == "srt":

        def ts(t: float) -> str:
            ms = int(round(t * 1000))
            h, ms = divmod(ms, 3_600_000)
            m, ms = divmod(ms, 60_000)
            s, ms = divmod(ms, 1000)
            return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

        blocks = [
            f"{i}\n{ts(u['start'])} --> {ts(u['end'])}\n"
            f"{speakers.display(u['speaker'], names)}: {u['text']}\n"
            for i, u in enumerate(segs, 1)
        ]
        return "\n".join(blocks), "application/x-subrip"
    lines = [
        f"[{hms(u['start'])}] {speakers.display(u['speaker'], names)}: {u['text']}" for u in segs
    ]
    if fmt == "md":
        title = _meta(info.paths).get("title") or Path(info.name).stem
        body = "\n\n".join(
            f"**{speakers.display(u['speaker'], names)}** `{hms(u['start'])}`  \n{u['text']}"
            for u in segs
        )
        return f"# {title}\n\n{body}\n", "text/markdown"
    return "\n".join(lines) + "\n", "text/plain"


# --- app ----------------------------------------------------------------------------------


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    data_dir = Path(settings.data_dir)
    jobs = JobManager(data_dir)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        from lecturelens import embed

        # Load the search model in the background so the first search is fast.
        threading.Thread(
            target=embed.get_embedder, args=(settings.index.embedding_model,), daemon=True
        ).start()
        yield

    app = FastAPI(title="LectureLens", docs_url="/api/docs", redoc_url=None, lifespan=lifespan)
    app.state.settings = settings
    app.state.jobs = jobs

    # --- library ---------------------------------------------------------------------------

    @app.get("/api/config")
    def config() -> dict[str, Any]:
        return {
            "whisper_models": WHISPER_MODELS,
            "defaults": {
                "model": settings.transcribe.model,
                "diarize": settings.diarize.enabled,
                "slides": settings.slides.enabled,
            },
            "data_dir": str(data_dir),
        }

    @app.get("/api/lectures")
    def lectures() -> dict[str, Any]:
        cards = [_card(load_info(p), jobs) for p in list_videos(data_dir)]
        known = {c["id"] for c in cards}
        # Jobs still hashing (no folder yet) or for brand-new videos show as cards too.
        pending = [
            {"id": None, "job_id": j.id, "title": j.title, **j.snapshot(data_dir)}
            for j in jobs.list()
            if j.status in ("queued", "running") and j.video_id not in known
        ]
        return {"lectures": pending + cards}

    @app.get("/api/lectures/{video_id}")
    def lecture(video_id: str) -> dict[str, Any]:
        info = load_info(_paths(settings, video_id))
        alerts = info.alerts() if info.paths.alerts.exists() else {"alerts": [], "dismissed": []}
        return {
            **_card(info, jobs),
            "media_url": f"/api/lectures/{video_id}/media" if info.playable else None,
            "speakers": _speakers(info),
            "segments": _segments(info),
            "slides": [
                {**s, "url": f"/api/lectures/{video_id}/slides/{s['file']}"} for s in info.slides()
            ],
            "alerts": alerts["alerts"],
            "dismissed": alerts.get("dismissed", []),
            "llm": alerts.get("llm"),
        }

    @app.patch("/api/lectures/{video_id}")
    def update_lecture(video_id: str, body: LectureMeta) -> dict[str, Any]:
        paths = _paths(settings, video_id)
        meta = _meta(paths)
        for key, value in body.model_dump(exclude_unset=True).items():
            if value and value.strip():
                meta[key] = value.strip()
            else:
                meta.pop(key, None)
        write_json_atomic(paths.meta, meta)
        return meta

    @app.put("/api/lectures/{video_id}/speakers/{label}")
    def rename_speaker(video_id: str, label: str, body: SpeakerName) -> dict[str, Any]:
        if not SPEAKER_LABEL.match(label):
            raise HTTPException(400, "Unknown speaker")
        paths = _paths(settings, video_id)
        speakers.rename(paths, label, body.name)
        return {"speakers": _speakers(load_info(paths))}

    @app.get("/api/lectures/{video_id}/media")
    def media(video_id: str) -> FileResponse:
        info = load_info(_paths(settings, video_id))
        if not info.playable:
            raise HTTPException(404, "The original recording was moved or deleted")
        return FileResponse(info.source)  # Starlette serves HTTP Range requests (seeking)

    @app.get("/api/lectures/{video_id}/slides/{name}")
    def slide(video_id: str, name: str) -> FileResponse:
        if not SLIDE_FILE.match(name):
            raise HTTPException(404, "Slide not found")
        path = _paths(settings, video_id).frames / name
        if not path.exists():
            raise HTTPException(404, "Slide not found")
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/api/lectures/{video_id}/export")
    def export(video_id: str, format: str = "txt") -> PlainTextResponse:
        if format not in ("txt", "srt", "md"):
            raise HTTPException(400, "format must be txt, srt or md")
        info = load_info(_paths(settings, video_id))
        text, mime = _export(info, format)
        stem = re.sub(r"[^\w\-]+", "_", Path(info.name).stem)
        return PlainTextResponse(
            text,
            media_type=mime,
            headers={"Content-Disposition": f'attachment; filename="{stem}.{format}"'},
        )

    @app.post("/api/lectures/{video_id}/retry")
    def retry(video_id: str) -> dict[str, Any]:
        paths = _paths(settings, video_id)
        req = read_json(paths.root / "job.json") if (paths.root / "job.json").exists() else None
        source = Path(req["source"]) if req else load_info(paths).source
        if source is None or not source.exists():
            raise HTTPException(400, "The original recording can't be found anymore")
        job = jobs.submit(source, (req or {}).get("opts", {}))
        return {"job_id": job.id}

    # --- search ----------------------------------------------------------------------------

    @app.get("/api/search")
    def search(q: str, lecture: str | None = None, limit: int = 20) -> dict[str, Any]:
        from lecturelens.search import STOPWORDS
        from lecturelens.search import search as run_search

        if lecture is not None and not VIDEO_ID.match(lecture):
            raise HTTPException(400, "Invalid lecture id")
        results = run_search(q, settings, video_id=lecture, top_k=min(max(limit, 1), 50))
        terms = [
            t for t in dict.fromkeys(re.findall(r"\w+", q.lower()))
            if len(t) > 2 and t not in STOPWORDS
        ]  # fmt: skip
        groups: dict[str, dict[str, Any]] = {}
        titles: dict[str, str] = {}
        for r in results:
            if r.video_id not in titles:
                p = VideoPaths.for_video(data_dir, r.video_id)
                info = load_info(p)
                titles[r.video_id] = _meta(p).get("title") or Path(info.name).stem
            g = groups.setdefault(
                r.video_id,
                {"lecture": {"id": r.video_id, "title": titles[r.video_id]}, "results": []},
            )
            g["results"].append(
                {
                    "start": r.start,
                    "end": r.end,
                    "speakers": r.speakers,
                    "snippet": r.snippet,
                    "relevance": _relevance(r.vector_rank, r.fts_rank),
                }
            )
        return {"query": q, "terms": terms, "groups": list(groups.values())}

    # --- ingest ----------------------------------------------------------------------------

    @app.post("/api/ingest/path")
    def ingest_path(body: PathIngest) -> dict[str, Any]:
        source = Path(body.path.strip().strip('"'))
        if not source.is_file():
            raise HTTPException(400, f"File not found: {source}")
        job = jobs.submit(source, body.model_dump(exclude={"path"}))
        return {"job_id": job.id}

    @app.post("/api/ingest/upload")
    def ingest_upload(
        file: Annotated[UploadFile, File()],
        model: Annotated[str | None, Form()] = None,
        diarize: Annotated[bool, Form()] = True,
        slides: Annotated[bool, Form()] = True,
        course: Annotated[str | None, Form()] = None,
    ) -> dict[str, Any]:
        name = Path(file.filename or "lecture.mp4").name
        if Path(name).suffix.lower() not in UPLOAD_SUFFIXES:
            raise HTTPException(400, "Unsupported file type")
        dest = data_dir / "uploads" / name
        copy_upload(file.file, dest)  # streamed to disk in chunks, never held in RAM
        opts = {"model": model, "diarize": diarize, "slides": slides, "course": course}
        job = jobs.submit(dest, opts)
        return {"job_id": job.id}

    @app.get("/api/jobs")
    def list_jobs() -> dict[str, Any]:
        return {"jobs": [j.snapshot(data_dir) for j in jobs.list()]}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Job not found")
        return job.snapshot(data_dir)

    # --- frontend --------------------------------------------------------------------------

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    return app
