"""Background ingest jobs: each runs the CLI in a subprocess (Whisper never loads into the
web server process). Progress comes from <video>/progress.json written by the pipeline."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lecturelens import progress
from lecturelens.paths import VideoPaths, compute_video_id, read_json, write_json_atomic

log = logging.getLogger(__name__)

LOG_TAIL_LINES = 40
# The final "SomethingError: message" line of a traceback is the most useful summary.
EXCEPTION_LINE = re.compile(r"^\s*[\w.]*(Error|Exception): ")
ERROR_LINE = re.compile(r"(ERROR|Error\b|failed)")


@dataclass
class Job:
    id: str
    source: Path
    opts: dict[str, Any]
    title: str
    status: str = "queued"  # queued | running | done | error
    video_id: str | None = None
    error: str | None = None
    started: float = field(default_factory=time.time)
    log: deque[str] = field(default_factory=lambda: deque(maxlen=LOG_TAIL_LINES))
    last_progress: tuple[str, float] = ("preparing", 0.0)

    def snapshot(self, data_dir: Path) -> dict[str, Any]:
        if self.video_id and self.status == "running":
            prog = progress.read(VideoPaths.for_video(data_dir, self.video_id).progress)
            # A failed read (file mid-replace) keeps the last known progress instead of
            # making the bar jump back to 0%.
            if prog and prog.get("stage") in progress.STAGE_WEIGHTS:
                self.last_progress = (prog["stage"], float(prog.get("fraction", 0.0)))
        stage, fraction = self.last_progress
        skipped = set()
        if not self.opts.get("diarize", True):
            skipped.add("diarize")
        if not self.opts.get("slides", True):
            skipped.add("slides")
        if self.status == "done":
            stage, overall = "done", 1.0
        else:
            overall = (
                progress.overall(stage, fraction, skipped)
                if stage in progress.STAGE_WEIGHTS
                else 0.0
            )
        return {
            "id": self.id,
            "title": self.title,
            "status": self.status,
            "video_id": self.video_id,
            "stage": stage,
            "label": progress.STAGE_LABELS.get(stage, "Preparing"),
            "percent": round(overall * 100),
            "error": self.error,
            "log": list(self.log)[-12:],
        }


class JobManager:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def submit(self, source: Path, opts: dict[str, Any], title: str | None = None) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], source=source, opts=opts, title=title or source.stem)
        with self._lock:
            self.jobs[job.id] = job
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job

    def list(self) -> list[Job]:
        with self._lock:
            return list(self.jobs.values())

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def active_for(self, video_id: str) -> Job | None:
        for job in self.list():
            if job.video_id == video_id and job.status in ("queued", "running"):
                return job
        return None

    def _command(self, job: Job) -> list[str]:
        o = job.opts
        cmd = [sys.executable, "-m", "lecturelens", "ingest", str(job.source)]
        cmd.append("--diarize" if o.get("diarize", True) else "--no-diarize")
        cmd.append("--slides" if o.get("slides", True) else "--no-slides")
        if o.get("model"):
            cmd += ["--whisper-model", o["model"]]
        if o.get("force"):
            cmd.append("--force")
        return cmd

    def _run(self, job: Job) -> None:
        job.status = "running"
        try:
            job.video_id = compute_video_id(job.source)
            paths = VideoPaths.for_video(self.data_dir, job.video_id).ensure()
            # Remember how it was requested (for "Retry") and any user metadata.
            write_json_atomic(
                paths.root / "job.json", {"source": str(job.source), "opts": job.opts}
            )
            if job.opts.get("course") or job.opts.get("title"):
                meta = read_json(paths.meta) if paths.meta.exists() else {}
                meta.update({k: job.opts[k] for k in ("course", "title") if job.opts.get(k)})
                write_json_atomic(paths.meta, meta)
            env = {
                **os.environ,
                "LECTURELENS_DATA_DIR": str(self.data_dir.resolve()),
                "COLUMNS": "160",
                "NO_COLOR": "1",
                "PYTHONIOENCODING": "utf-8",
            }
            proc = subprocess.Popen(
                self._command(job),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            for line in proc.stdout:
                if line.strip():
                    job.log.append(line.rstrip())
            code = proc.wait()
            if code == 0:
                job.status = "done"
            else:
                job.status = "error"
                job.error = summarize_error(list(job.log), code)
        except Exception as e:  # noqa: BLE001 - surface any failure to the UI
            log.exception("job %s failed", job.id)
            job.status, job.error = "error", str(e)[:300]


def summarize_error(lines: list[str], code: int) -> str:
    """Pick the most readable failure reason from the end of a CLI log."""
    exceptions = [ln.strip() for ln in lines if EXCEPTION_LINE.search(ln)]
    if exceptions:
        return exceptions[-1][:300]
    errors = [ln.strip() for ln in lines if ERROR_LINE.search(ln)]
    if errors:
        return errors[-1][:300]
    return f"processing stopped (exit code {code})"
