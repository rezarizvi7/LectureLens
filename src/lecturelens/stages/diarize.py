"""pyannote speaker diarization (optional extra: `uv sync --extra diarize`)."""

from __future__ import annotations

import gc
import logging
import wave
from pathlib import Path
from typing import Any

import numpy as np

from lecturelens.config import DiarizeSettings

log = logging.getLogger(__name__)

TOKEN_PAGE = "https://hf.co/settings/tokens"


class DiarizationError(RuntimeError):
    pass


def _model_pages(model: str) -> list[str]:
    pages = [f"https://hf.co/{model}"]
    if model.endswith("speaker-diarization-3.1"):
        # 3.x pipelines pull a separate gated segmentation model.
        pages.append("https://hf.co/pyannote/segmentation-3.0")
    return pages


def auth_help(model: str) -> str:
    pages = "\n".join(
        f"  - {p}  (log in, then click 'Agree and access repository')" for p in _model_pages(model)
    )
    return (
        f"Could not download the diarization model '{model}' from Hugging Face (401/403/gated).\n"
        f"1. Accept the model terms on:\n{pages}\n"
        f"2. Create a READ token at {TOKEN_PAGE}\n"
        "3. Put it in .env as HF_TOKEN=hf_...\n"
        "Or skip speaker labels with --no-diarize."
    )


def _is_auth_error(err: BaseException) -> bool:
    try:
        from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

        if isinstance(err, GatedRepoError):
            return True
        if isinstance(err, HfHubHTTPError):
            status = getattr(getattr(err, "response", None), "status_code", None)
            if status in (401, 403):
                return True
    except ImportError:
        pass
    msg = str(err).lower()
    return any(m in msg for m in ("401", "403", "gated", "unauthorized", "access to model"))


def _load_pipeline(model: str, token: str):
    """Isolated so tests can monkeypatch it (no downloads in CI)."""
    try:
        from pyannote.audio import Pipeline
    except ImportError as e:
        raise DiarizationError(
            "pyannote.audio is not installed. Install the optional extra:\n"
            "  uv sync --extra diarize"
        ) from e
    pipeline = Pipeline.from_pretrained(model, token=token)
    if pipeline is None:
        raise DiarizationError(auth_help(model))
    return pipeline


def _progress_hook():
    try:
        from pyannote.audio.pipelines.utils.hook import ProgressHook

        return ProgressHook()
    except ImportError:
        return None


def load_waveform(wav: Path):
    """16-bit PCM WAV -> (1, n) float32 torch tensor. Avoids torchcodec/FFmpeg-DLL issues."""
    import torch

    with wave.open(str(wav), "rb") as w:
        sr = w.getframerate()
        channels = w.getnchannels()
        raw = w.readframes(w.getnframes())
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return torch.from_numpy(audio).unsqueeze(0), sr


def estimate_seconds(duration: float, cfg: DiarizeSettings) -> float:
    return duration * cfg.cpu_realtime_factor


def annotation_to_turns(output: Any) -> list[dict[str, Any]]:
    """Accept pyannote 4 DiarizeOutput (prefer exclusive, i.e. no overlaps) or a bare Annotation."""
    annotation = getattr(output, "exclusive_speaker_diarization", None)
    if annotation is None:
        annotation = getattr(output, "speaker_diarization", output)
    turns = [
        {"start": round(seg.start, 3), "end": round(seg.end, 3), "speaker": str(label)}
        for seg, _, label in annotation.itertracks(yield_label=True)
    ]
    turns.sort(key=lambda t: (t["start"], t["end"]))
    return turns


def diarize(wav: Path, cfg: DiarizeSettings, token: str | None, duration: float) -> dict[str, Any]:
    if not token:
        raise DiarizationError(
            "HF_TOKEN is not set, so the diarization model can't be downloaded.\n"
            + auth_help(cfg.model)
        )

    eta = estimate_seconds(duration, cfg)
    log.warning(
        "Diarization on CPU is slow: ~%.0f min estimated for %.0f min of audio. "
        "It also needs ~1-2 GB RAM. Use --no-diarize to skip.",
        eta / 60,
        duration / 60,
    )

    pipeline = None
    try:
        try:
            pipeline = _load_pipeline(cfg.model, token)
        except DiarizationError:
            raise
        except Exception as e:
            if _is_auth_error(e):
                raise DiarizationError(auth_help(cfg.model)) from e
            raise

        waveform, sr = load_waveform(wav)
        hints = {
            k: v
            for k, v in {
                "num_speakers": cfg.num_speakers,
                "min_speakers": cfg.min_speakers,
                "max_speakers": cfg.max_speakers,
            }.items()
            if v is not None
        }
        hook = _progress_hook()
        file = {"waveform": waveform, "sample_rate": sr}
        if hook is not None:
            with hook:
                output = pipeline(file, hook=hook, **hints)
        else:
            output = pipeline(file, **hints)
        del waveform, file
    finally:
        del pipeline
        gc.collect()

    turns = annotation_to_turns(output)
    speakers = sorted({t["speaker"] for t in turns})
    log.info("diarization: %d turns, %d speakers", len(turns), len(speakers))
    return {"model": cfg.model, "hints": hints, "speakers": speakers, "turns": turns}
