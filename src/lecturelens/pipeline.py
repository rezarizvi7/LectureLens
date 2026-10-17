"""Stage runner: cached, resumable stages recorded in manifest.json."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lecturelens.paths import VideoPaths, read_json, write_json_atomic

log = logging.getLogger(__name__)


def load_manifest(paths: VideoPaths) -> dict[str, Any]:
    if paths.manifest.exists():
        return read_json(paths.manifest)
    return {"video_id": paths.video_id, "stages": {}}


def save_manifest(paths: VideoPaths, manifest: dict[str, Any]) -> None:
    write_json_atomic(paths.manifest, manifest)


def run_stage(
    name: str,
    paths: VideoPaths,
    output: Path,
    fn: Callable[[], Any],
    *,
    force: bool = False,
) -> bool:
    """Run `fn` unless `output` already exists. Returns True if the stage ran.

    `fn` is responsible for writing `output` (atomically). A stage that crashes
    leaves no output, so the next run resumes from it.
    """
    if output.exists() and not force:
        log.info("%-12s skipped (cached: %s)", name, output.name)
        return False

    log.info("%-12s running", name)
    started = time.perf_counter()
    info = fn() or {}
    elapsed = time.perf_counter() - started
    if not output.exists():
        raise RuntimeError(f"stage {name!r} finished without writing {output}")

    manifest = load_manifest(paths)
    manifest["stages"][name] = {
        "output": output.name,
        "seconds": round(elapsed, 2),
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        **info,
    }
    save_manifest(paths, manifest)
    log.info("%-12s done in %.1fs", name, elapsed)
    return True
