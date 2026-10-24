"""Stage runner: cached, resumable stages recorded in manifest.json."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lecturelens import progress as report
from lecturelens.paths import VideoPaths, read_json, write_json_atomic

log = logging.getLogger(__name__)


def load_manifest(paths: VideoPaths) -> dict[str, Any]:
    if paths.manifest.exists():
        return read_json(paths.manifest)
    return {"video_id": paths.video_id, "stages": {}}


def save_manifest(paths: VideoPaths, manifest: dict[str, Any]) -> None:
    write_json_atomic(paths.manifest, manifest)


def stage_seq(paths: VideoPaths, name: str) -> int | None:
    return load_manifest(paths)["stages"].get(name, {}).get("seq")


def stale_reasons(
    paths: VideoPaths, name: str, after: Iterable[str], fingerprint: str | None
) -> list[str]:
    """Why a cached stage must re-run: an upstream stage finished after it, or its
    settings changed. Uses completion sequence numbers stored in manifest.json, not file
    mtimes, so copying or moving the data folder never triggers needless re-runs."""
    stages = load_manifest(paths)["stages"]
    own = stages.get(name, {})
    reasons = []
    own_seq = own.get("seq")
    for up in after:
        up_seq = stages.get(up, {}).get("seq")
        # A record without a seq (made by an older version) can't prove it is newer than
        # its upstream, so treat it as stale rather than silently keep stale results.
        if up_seq is not None and (own_seq is None or up_seq > own_seq):
            reasons.append(f"{up} is newer")
    recorded = own.get("fingerprint")
    if fingerprint is not None and recorded is not None and recorded != fingerprint:
        reasons.append("settings changed")
    return reasons


def run_stage(
    name: str,
    paths: VideoPaths,
    output: Path,
    fn: Callable[[], Any],
    *,
    force: bool = False,
    after: Iterable[str] = (),
    fingerprint: str | None = None,
) -> bool:
    """Run `fn` unless `output` exists and is up to date. Returns True if the stage ran.

    `fn` is responsible for writing `output` (atomically). A stage that crashes leaves
    no output, so the next run resumes from it. `after` names upstream stages: if one of
    them re-ran (e.g. diarization added later), this stage is stale, and that cascades
    to every stage downstream.
    """
    if output.exists() and not force:
        stale = stale_reasons(paths, name, after, fingerprint)
        if not stale:
            log.info("%-12s skipped (cached: %s)", name, output.name)
            return False
        log.info("%-12s stale (%s)", name, ", ".join(stale))

    log.info("%-12s running", name)
    report.update(name, 0.0, force=True)
    started = time.perf_counter()
    result = fn()
    info = result if isinstance(result, dict) else {}
    elapsed = time.perf_counter() - started
    if not output.exists():
        raise RuntimeError(f"stage {name!r} finished without writing {output}")

    manifest = load_manifest(paths)
    manifest["seq"] = manifest.get("seq", 0) + 1
    manifest["stages"][name] = {
        "seq": manifest["seq"],
        "output": output.name,
        "seconds": round(elapsed, 2),
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        **({"fingerprint": fingerprint} if fingerprint else {}),
        **info,
    }
    save_manifest(paths, manifest)
    log.info("%-12s done in %.1fs", name, elapsed)
    return True
