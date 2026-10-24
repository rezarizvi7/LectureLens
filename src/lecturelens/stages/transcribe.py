"""faster-whisper transcription with word timestamps, VAD, and CUDA->CPU fallback."""

from __future__ import annotations

import gc
import logging
import re
from pathlib import Path
from typing import Any

from lecturelens import progress as report
from lecturelens.config import TranscribeSettings
from lecturelens.logging_setup import make_progress

log = logging.getLogger(__name__)

# Substrings that mean the CUDA runtime (cuDNN/cuBLAS) is missing or mismatched.
CUDA_ERROR_MARKERS = ("cuda", "cudnn", "cublas", "libcu", "cudart")


def resolve_device(cfg: TranscribeSettings) -> tuple[str, str]:
    """Pick (device, compute_type). CUDA -> float16, CPU -> int8 unless overridden."""
    device = cfg.device
    if device == "auto":
        device = "cuda" if _cuda_device_count() > 0 else "cpu"
    compute_type = cfg.compute_type
    if compute_type == "auto":
        compute_type = "float16" if device == "cuda" else "int8"
    return device, compute_type


def _cuda_device_count() -> int:
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count()
    except Exception:  # noqa: BLE001 - any failure here just means "no usable GPU"
        return 0


def _is_cuda_error(err: BaseException) -> bool:
    msg = str(err).lower()
    return any(m in msg for m in CUDA_ERROR_MARKERS)


def _load_model(model: str, device: str, compute_type: str, cpu_threads: int):
    """Model construction is isolated so tests can monkeypatch it (no downloads in CI)."""
    from faster_whisper import WhisperModel

    return WhisperModel(model, device=device, compute_type=compute_type, cpu_threads=cpu_threads)


def _normalize(text: str) -> str:
    return re.sub(r"[^\w\s]", "", text.lower()).strip()


def drop_repeated_segments(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop segments whose text repeats the previous kept segment (a Whisper hallucination loop)."""
    kept: list[dict[str, Any]] = []
    for seg in segments:
        norm = _normalize(seg["text"])
        if not norm:
            continue
        if kept and norm == _normalize(kept[-1]["text"]):
            log.debug("dropping repeated segment at %.1fs: %r", seg["start"], seg["text"])
            continue
        kept.append(seg)
    return kept


def _segment_to_dict(seg, duration: float) -> dict[str, Any]:
    def clamp(t: float) -> float:
        return round(min(max(t, 0.0), duration), 3)

    words: list[dict[str, Any]] = []
    for w in seg.words or []:
        text = w.word.strip()
        if not text:
            continue
        # Whisper marks a new word with a leading space; a piece without one (e.g. "'s")
        # continues the previous word.
        if words and not w.word[:1].isspace():
            prev = words[-1]
            prev["word"] += text
            prev["end"] = clamp(w.end)
            prev["probability"] = round(min(prev["probability"], w.probability), 4)
            continue
        words.append(
            {
                "start": clamp(w.start),
                "end": clamp(w.end),
                "word": text,
                "probability": round(w.probability, 4),
            }
        )
    return {
        "id": seg.id,
        "start": clamp(seg.start),
        "end": clamp(seg.end),
        "text": seg.text.strip(),
        "avg_logprob": round(seg.avg_logprob, 4),
        "no_speech_prob": round(seg.no_speech_prob, 4),
        "words": words,
    }


def _run(model, wav: Path, cfg: TranscribeSettings, duration: float) -> tuple[list, Any]:
    segments_iter, info = model.transcribe(
        str(wav),
        language=cfg.language,
        beam_size=cfg.beam_size,
        word_timestamps=True,
        vad_filter=cfg.vad_filter,
        vad_parameters={"min_silence_duration_ms": cfg.vad_min_silence_ms},
        condition_on_previous_text=cfg.condition_on_previous_text,
    )
    out: list[dict[str, Any]] = []
    with make_progress() as progress:
        task = progress.add_task("transcribing", total=max(duration, 1e-6))
        for seg in segments_iter:  # segments are generated lazily as decoding runs
            out.append(_segment_to_dict(seg, duration))
            progress.update(task, completed=min(seg.end, duration))
            report.update("transcribe", seg.end / max(duration, 1e-6))
        progress.update(task, completed=duration)
    return out, info


def transcribe(wav: Path, cfg: TranscribeSettings, duration: float) -> dict[str, Any]:
    device, compute_type = resolve_device(cfg)
    log.info("whisper model=%s device=%s compute_type=%s", cfg.model, device, compute_type)

    model = None
    try:
        try:
            model = _load_model(cfg.model, device, compute_type, cfg.cpu_threads)
            segments, info = _run(model, wav, cfg, duration)
        except (RuntimeError, OSError, ValueError) as e:
            # cuDNN/cuBLAS problems often surface on the first decode, not on load.
            if device != "cuda" or not _is_cuda_error(e):
                raise
            log.warning(
                "CUDA backend failed (%s). Falling back to CPU int8. Check that your "
                "CUDA/cuDNN versions match the installed ctranslate2 build.",
                str(e).splitlines()[0],
            )
            model = None
            gc.collect()
            device, compute_type = "cpu", "int8"
            model = _load_model(cfg.model, device, compute_type, cfg.cpu_threads)
            segments, info = _run(model, wav, cfg, duration)
    finally:
        del model
        gc.collect()

    raw_count = len(segments)
    if cfg.drop_repeated_segments:
        segments = drop_repeated_segments(segments)
    if raw_count != len(segments):
        log.info("dropped %d repeated/empty segments", raw_count - len(segments))

    return {
        "model": cfg.model,
        "device": device,
        "compute_type": compute_type,
        "language": getattr(info, "language", cfg.language),
        "duration": round(duration, 3),
        "segments": segments,
    }
