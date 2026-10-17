"""Ingest orchestration: runs each stage in order, each cached and resumable."""

from __future__ import annotations

import logging
from pathlib import Path

from lecturelens.config import Settings
from lecturelens.paths import VideoPaths, compute_video_id
from lecturelens.pipeline import load_manifest, run_stage, save_manifest
from lecturelens.stages import audio

log = logging.getLogger(__name__)


def ingest(video: Path, settings: Settings, *, force: bool = False) -> VideoPaths:
    video = video.resolve()
    if not video.exists():
        raise FileNotFoundError(video)

    log.info("hashing %s", video.name)
    video_id = compute_video_id(video)
    paths = VideoPaths.for_video(settings.data_dir, video_id).ensure()
    log.info("video_id=%s -> %s", video_id, paths.root)

    manifest = load_manifest(paths)
    manifest["source"] = str(video)
    manifest["source_name"] = video.name
    save_manifest(paths, manifest)

    def _audio():
        duration = audio.extract_audio(video, paths.audio, settings.audio)
        return {"duration_s": round(duration, 3)}

    run_stage("audio", paths, paths.audio, _audio, force=force)
    return paths
