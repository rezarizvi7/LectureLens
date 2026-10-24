"""Ingest orchestration: runs each stage in order, each cached and resumable."""

from __future__ import annotations

import logging
from pathlib import Path

from lecturelens import embed
from lecturelens import progress as report
from lecturelens.config import Settings
from lecturelens.paths import (
    VideoPaths,
    compute_video_id,
    fingerprint,
    read_json,
    write_json_atomic,
)
from lecturelens.pipeline import load_manifest, run_stage, save_manifest, stage_seq
from lecturelens.stages import alerts, audio, chunk, diarize, merge, slides, transcribe
from lecturelens.stages import index as index_stage

log = logging.getLogger(__name__)


def ingest(video: Path, settings: Settings, *, force: bool = False) -> VideoPaths:
    """Run every stage for `video`; progress is mirrored to <video>/progress.json."""
    video = video.resolve()
    if not video.exists():
        raise FileNotFoundError(video)
    log.info("hashing %s", video.name)
    video_id = compute_video_id(video)
    paths = VideoPaths.for_video(settings.data_dir, video_id).ensure()
    report.start(paths.progress)
    try:
        _run_stages(video, video_id, paths, settings, force=force)
    except BaseException as e:
        report.finish(error=str(e).splitlines()[0] if str(e) else type(e).__name__)
        raise
    report.finish()
    return paths


def _run_stages(
    video: Path, video_id: str, paths: VideoPaths, settings: Settings, *, force: bool
) -> None:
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

    run_stage(
        "transcribe",
        paths,
        paths.transcript,
        _transcribe,
        force=force,
        after=["audio"],
        # Device/threads don't change the text, so they don't invalidate the cache.
        fingerprint=fingerprint(
            settings.transcribe.model_dump(exclude={"device", "compute_type", "cpu_threads"})
        ),
    )

    # --- diarize (optional) ----------------------------------------------------
    if settings.diarize.enabled:
        token = settings.hf_token.get_secret_value() if settings.hf_token else None

        def _diarize():
            result = diarize.diarize(paths.audio, settings.diarize, token, duration)
            write_json_atomic(paths.diarization, result)
            return {"model": result["model"], "speakers": len(result["speakers"])}

        run_stage(
            "diarize",
            paths,
            paths.diarization,
            _diarize,
            force=force,
            after=["audio"],
            fingerprint=fingerprint(
                settings.diarize.model_dump(
                    exclude={
                        "enabled",
                        "cpu_realtime_factor",
                        "sherpa_realtime_factor",
                        "num_threads",
                    }
                )
            ),
        )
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
        after=["transcribe", "diarize"],
    )

    # --- chunk ---------------------------------------------------------------
    def _chunk():
        result = chunk.chunk(read_json(paths.merged), settings.chunk)
        write_json_atomic(paths.chunks, result)
        return {"chunks": len(result["chunks"])}

    run_stage(
        "chunk",
        paths,
        paths.chunks,
        _chunk,
        force=force,
        after=["merge"],
        fingerprint=fingerprint(settings.chunk.model_dump()),
    )

    def _chunks() -> list[dict]:
        return read_json(paths.chunks)["chunks"]

    # --- index ---------------------------------------------------------------
    def _index():
        chunks = _chunks()
        try:
            result = index_stage.index_video(video_id, chunks, settings.data_dir, settings.index)
        finally:
            embed.release()
        write_json_atomic(paths.index_marker, result)
        return {"rows": result["rows"], "embedding_model": result["embedding_model"]}

    if (
        paths.index_marker.exists()
        and index_stage.open_table(settings.data_dir, settings.index) is None
    ):
        paths.index_marker.unlink()  # the shared DB was deleted; re-index this video
    run_stage(
        "index",
        paths,
        paths.index_marker,
        _index,
        force=force,
        after=["chunk"],
        fingerprint=fingerprint("fastembed", settings.index.embedding_model),
    )

    # --- slides --------------------------------------------------------------
    if settings.slides.enabled:

        def _slides():
            result = slides.extract_slides(video, paths.frames, settings.slides, duration)
            result["slides"] = slides.link_chunks(result["slides"], _chunks())
            write_json_atomic(paths.slides, result)
            return {"slides": len(result["slides"]), "linked_chunk_seq": stage_seq(paths, "chunk")}

        ran = run_stage(
            "slides",
            paths,
            paths.slides,
            _slides,
            force=force,
            fingerprint=fingerprint(settings.slides.model_dump(exclude={"enabled"})),
        )
        manifest = load_manifest(paths)
        record = manifest["stages"].get("slides", {})
        chunk_seq = stage_seq(paths, "chunk")
        if not ran and chunk_seq is not None and chunk_seq != record.get("linked_chunk_seq"):
            # Chunks changed since detection: re-link cheaply, no re-detection.
            data = read_json(paths.slides)
            data["slides"] = slides.link_chunks(data["slides"], _chunks())
            write_json_atomic(paths.slides, data)
            record["linked_chunk_seq"] = chunk_seq
            save_manifest(paths, manifest)
            log.info("slides       re-linked to new chunks")
    else:
        log.info("slides       off")

    # --- exam alerts ---------------------------------------------------------
    def _alerts():
        key = settings.anthropic_api_key
        result = alerts.detect(
            read_json(paths.merged),
            _chunks(),
            settings.alerts,
            api_key=key.get_secret_value() if key else None,
        )
        write_json_atomic(paths.alerts, result)
        return {"alerts": len(result["alerts"]), "llm": result["llm"]}

    run_stage(
        "alerts",
        paths,
        paths.alerts,
        _alerts,
        force=force,
        after=["merge", "chunk"],
        fingerprint=fingerprint(settings.alerts.model_dump()),
    )
