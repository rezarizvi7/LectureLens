"""Stage runner: cached, resumable stages recorded in manifest.json."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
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


def _mtime(path: Path) -> int:
    """Directories (e.g. frames/) count as their newest entry."""
    if path.is_dir():
        return max((p.stat().st_mtime_ns for p in path.iterdir()), default=path.stat().st_mtime_ns)
    return path.stat().st_mtime_ns


def run_stage(
    name: str,
    paths: VideoPaths,
    output: Path,
    fn: Callable[[], Any],
    *,
    force: bool = False,
    inputs: Iterable[Path] = (),
    fingerprint: str | None = None,
) -> bool:
    """Run `fn` unless `output` already exists and is newer than its `inputs`.

    Returns True if the stage ran. `fn` is responsible for writing `output`
    (atomically). A stage that crashes leaves no output, so the next run resumes
    from it. An input newer than the output (e.g. diarization added later) makes
    the stage stale, and that cascades to every stage downstream.
    """
    if output.exists() and not force:
        stale = [p.name for p in inputs if p.exists() and _mtime(p) > _mtime(output)]
        recorded = load_manifest(paths)["stages"].get(name, {}).get("fingerprint")
        if fingerprint is not None and recorded is not None and recorded != fingerprint:
            stale.append("settings changed")
        if not stale:
            log.info("%-12s skipped (cached: %s)", name, output.name)
            return False
        log.info("%-12s stale (%s)", name, ", ".join(stale))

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
        **({"fingerprint": fingerprint} if fingerprint else {}),
        **info,
    }
    save_manifest(paths, manifest)
    log.info("%-12s done in %.1fs", name, elapsed)
    return True
