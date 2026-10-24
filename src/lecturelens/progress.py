"""Coarse ingest progress written to <video>/progress.json for the web UI to poll.

The ingest runs in a subprocess, so stages report through a small throttled JSON file
rather than shared memory. Calls are no-ops until `start()` names a target.
"""

from __future__ import annotations

import time
from pathlib import Path

from lecturelens.paths import read_json, write_json_atomic

THROTTLE_SECONDS = 1.0

# Relative cost of each stage, used to turn (stage, fraction) into one overall percentage.
STAGE_WEIGHTS = {
    "audio": 2,
    "transcribe": 45,
    "diarize": 25,
    "merge": 1,
    "chunk": 1,
    "index": 6,
    "slides": 18,
    "alerts": 2,
}
STAGE_LABELS = {
    "audio": "Extracting audio",
    "transcribe": "Transcribing",
    "diarize": "Detecting speakers",
    "merge": "Matching speakers",
    "chunk": "Organizing",
    "index": "Indexing",
    "slides": "Finding slides",
    "alerts": "Flagging exam moments",
}

_target: Path | None = None
_last_write = 0.0


def start(path: Path) -> None:
    global _target, _last_write
    _target = path
    _last_write = 0.0
    update("audio", 0.0, force=True)


def stop() -> None:
    global _target
    _target = None


def update(stage: str, fraction: float, *, force: bool = False) -> None:
    global _last_write
    if _target is None:
        return
    now = time.monotonic()
    if not force and now - _last_write < THROTTLE_SECONDS:
        return
    _last_write = now
    write_json_atomic(
        _target,
        {"stage": stage, "fraction": round(min(max(fraction, 0.0), 1.0), 4), "at": time.time()},
    )


def finish(error: str | None = None) -> None:
    if _target is not None:
        write_json_atomic(
            _target,
            {
                "stage": "error" if error else "done",
                "fraction": 1.0,
                "error": error,
                "at": time.time(),
            },
        )
    stop()


def overall(stage: str, fraction: float, skipped: set[str] | None = None) -> float:
    """Overall 0..1 completion given the current stage and its fraction."""
    stages = [s for s in STAGE_WEIGHTS if not skipped or s not in skipped]
    total = sum(STAGE_WEIGHTS[s] for s in stages)
    if stage not in stages:
        return 1.0 if stage == "done" else 0.0
    done = sum(STAGE_WEIGHTS[s] for s in stages[: stages.index(stage)])
    return (done + STAGE_WEIGHTS[stage] * fraction) / total


def read(path: Path) -> dict | None:
    try:
        return read_json(path)
    except (OSError, ValueError):  # missing, or mid-replace on Windows
        return None
