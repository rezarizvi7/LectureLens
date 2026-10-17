"""Ingest orchestration: runs each stage in order, each cached and resumable."""

from __future__ import annotations

import logging
from pathlib import Path

from lecturelens.config import Settings
from lecturelens.paths import VideoPaths, compute_video_id, read_json, write_json_atomic
from lecturelens.pipeline import load_manifest, run_stage, save_manifest
from lecturelens.stages import audio, chunk, diarize, merge, transcribe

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

    # --- audio -------------------------------------------------------------
    def _audio():
        duration = audio.extract_audio(video, paths.audio, settings.audio)
        return {"duration_s": round(duration, 3)}

    run_stage("audio", paths, paths.audio, _audio, force=force)
    duration = audio.wav_duration(paths.audio)

    # --- transcribe ----------------------------------------------------------
    def _transcribe():
        result = transcribe.transcribe(paths.audio, settings.transcribe, duration)
        write_json_atomic(paths.transcript, result)
        return {
            "model": result["model"],
            "device": result["device"],
            "segments": len(result["segments"]),
        }

    run_stage("transcribe", paths, paths.transcript, _transcribe, force=force, inputs=[paths.audio])

    # --- diarize (optional) ----------------------------------------------------
    if settings.diarize.enabled:
        token = settings.hf_token.get_secret_value() if settings.hf_token else None

        def _diarize():
            result = diarize.diarize(paths.audio, settings.diarize, token, duration)
            write_json_atomic(paths.diarization, result)
            return {"model": result["model"], "speakers": len(result["speakers"])}

        run_stage("diarize", paths, paths.diarization, _diarize, force=force, inputs=[paths.audio])
    elif not paths.diarization.exists():
        log.info("diarize      off (enable with --diarize); all words -> %s", merge.DEFAULT_SPEAKER)

    # --- merge ---------------------------------------------------------------
    def _merge():
        dia = read_json(paths.diarization) if paths.diarization.exists() else None
        result = merge.merge(read_json(paths.transcript), dia)
        write_json_atomic(paths.merged, result)
        return {"diarized": result["diarized"], "utterances": len(result["utterances"])}

    run_stage(
        "merge",
        paths,
        paths.merged,
        _merge,
        force=force,
        inputs=[paths.transcript, paths.diarization],
    )

    # --- chunk ---------------------------------------------------------------
    def _chunk():
        result = chunk.chunk(read_json(paths.merged), settings.chunk)
        write_json_atomic(paths.chunks, result)
        return {"chunks": len(result["chunks"])}

    run_stage("chunk", paths, paths.chunks, _chunk, force=force, inputs=[paths.merged])
    return paths
