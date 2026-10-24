"""Speaker diarization: who spoke when.

Two backends:
- "sherpa" (default): sherpa-onnx running the pyannote segmentation-3.0 model plus a
  WeSpeaker voice-embedding model through ONNX Runtime. No account or token, ~35 MB of
  models downloaded on first use, light enough for a 4 GB laptop.
- "pyannote": the full pyannote.audio pipeline (optional extra, needs HF_TOKEN).

Either way, speakers are renumbered by total talk time, so SPEAKER_00 is always the
person who talks most (normally the lecturer). Names given with `rename-speaker` stay
attached to the right person across re-runs and lectures.
"""

from __future__ import annotations

import gc
import logging
import wave
from pathlib import Path
from typing import Any

import numpy as np

from lecturelens import progress as report
from lecturelens.config import DiarizeSettings
from lecturelens.logging_setup import make_progress

log = logging.getLogger(__name__)

TOKEN_PAGE = "https://hf.co/settings/tokens"


class DiarizationError(RuntimeError):
    pass


# --- shared helpers ---------------------------------------------------------------------


def read_wav(wav: Path) -> tuple[np.ndarray, int]:
    """16-bit PCM WAV -> mono float32 samples in [-1, 1]."""
    with wave.open(str(wav), "rb") as w:
        sr = w.getframerate()
        channels = w.getnchannels()
        raw = w.readframes(w.getnframes())
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, sr


def canonicalize(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort turns by time and rename speakers by talk time: most talk -> SPEAKER_00."""
    talk: dict[str, float] = {}
    for t in turns:
        talk[t["speaker"]] = talk.get(t["speaker"], 0.0) + (t["end"] - t["start"])
    order = sorted(talk, key=lambda s: (-talk[s], s))
    mapping = {old: f"SPEAKER_{i:02d}" for i, old in enumerate(order)}
    out = [
        {"start": round(t["start"], 3), "end": round(t["end"], 3), "speaker": mapping[t["speaker"]]}
        for t in turns
        if t["end"] > t["start"]
    ]
    out.sort(key=lambda t: (t["start"], t["end"]))
    return out


def estimate_seconds(duration: float, cfg: DiarizeSettings) -> float:
    factor = cfg.cpu_realtime_factor if cfg.backend == "pyannote" else cfg.sherpa_realtime_factor
    return duration * factor


# --- sherpa-onnx backend (default) ---------------------------------------------------------


def _sherpa_models(cfg: DiarizeSettings) -> tuple[Path, Path]:
    from lecturelens.models import ensure_archive, ensure_file

    seg = ensure_archive(cfg.sherpa_segmentation_url, "diarization", cfg.sherpa_segmentation_file)
    emb = ensure_file(cfg.sherpa_embedding_url, "diarization")
    return seg, emb


def _make_sherpa(cfg: DiarizeSettings, num_clusters: int):
    """Isolated so tests can monkeypatch it (no downloads in CI)."""
    import sherpa_onnx

    seg, emb = _sherpa_models(cfg)
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(seg)),
            num_threads=cfg.num_threads,
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(emb), num_threads=cfg.num_threads
        ),
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=num_clusters, threshold=cfg.cluster_threshold
        ),
        min_duration_on=cfg.min_duration_on,
        min_duration_off=cfg.min_duration_off,
    )
    if not config.validate():
        raise DiarizationError("speaker-diarization model files are missing or invalid")
    return sherpa_onnx.OfflineSpeakerDiarization(config)


def _run_sherpa(audio: np.ndarray, cfg: DiarizeSettings, num_clusters: int) -> list[dict]:
    engine = _make_sherpa(cfg, num_clusters)
    with make_progress() as progress:
        task = progress.add_task("speakers", total=None)

        def callback(done: int, total: int) -> int:
            progress.update(task, completed=done, total=total)
            report.update("diarize", done / max(total, 1))
            return 0  # 0 = keep going

        result = engine.process(audio, callback=callback).sort_by_start_time()
    turns = [{"start": r.start, "end": r.end, "speaker": f"S{r.speaker}"} for r in result]
    del engine
    return turns


def _diarize_sherpa(wav: Path, cfg: DiarizeSettings) -> list[dict]:
    audio, sr = read_wav(wav)
    if sr != 16000:
        raise DiarizationError(f"expected 16 kHz audio, got {sr} Hz")
    if cfg.num_speakers:
        return _run_sherpa(audio, cfg, cfg.num_speakers)
    turns = _run_sherpa(audio, cfg, -1)  # -1 = choose the count automatically
    found = len({t["speaker"] for t in turns})
    # Honour min/max hints by re-clustering with a fixed count when the guess is outside.
    if cfg.max_speakers and found > cfg.max_speakers:
        turns = _run_sherpa(audio, cfg, cfg.max_speakers)
    elif cfg.min_speakers and found < cfg.min_speakers:
        turns = _run_sherpa(audio, cfg, cfg.min_speakers)
    return turns


# --- pyannote backend (optional extra) ------------------------------------------------------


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
        "Or use the default token-free backend (diarize.backend: sherpa)."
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
            "  uv sync --extra diarize\n"
            "or use the default token-free backend (diarize.backend: sherpa)."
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
    """(1, n) float32 torch tensor for pyannote. Avoids torchcodec/FFmpeg-DLL issues."""
    import torch

    audio, sr = read_wav(wav)
    return torch.from_numpy(audio).unsqueeze(0), sr


def annotation_to_turns(output: Any) -> list[dict[str, Any]]:
    """Accept pyannote 4 DiarizeOutput (prefer exclusive, i.e. no overlaps) or a bare Annotation."""
    annotation = getattr(output, "exclusive_speaker_diarization", None)
    if annotation is None:
        annotation = getattr(output, "speaker_diarization", output)
    turns = [
        {"start": seg.start, "end": seg.end, "speaker": str(label)}
        for seg, _, label in annotation.itertracks(yield_label=True)
    ]
    turns.sort(key=lambda t: (t["start"], t["end"]))
    return turns


def _diarize_pyannote(wav: Path, cfg: DiarizeSettings, token: str | None) -> list[dict]:
    if not token:
        raise DiarizationError(
            "HF_TOKEN is not set, so the pyannote model can't be downloaded.\n"
            + auth_help(cfg.model)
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
        hints = _hints(cfg)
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
    return annotation_to_turns(output)


# --- entry point ---------------------------------------------------------------------------


def _hints(cfg: DiarizeSettings) -> dict[str, int]:
    return {
        k: v
        for k, v in {
            "num_speakers": cfg.num_speakers,
            "min_speakers": cfg.min_speakers,
            "max_speakers": cfg.max_speakers,
        }.items()
        if v is not None
    }


def diarize(wav: Path, cfg: DiarizeSettings, token: str | None, duration: float) -> dict[str, Any]:
    eta = estimate_seconds(duration, cfg)
    log.info(
        "speaker detection (%s): ~%.0f min estimated for %.0f min of audio",
        cfg.backend,
        eta / 60,
        duration / 60,
    )
    try:
        if cfg.backend == "pyannote":
            raw = _diarize_pyannote(wav, cfg, token)
            model = cfg.model
        else:
            raw = _diarize_sherpa(wav, cfg)
            model = f"sherpa-onnx:{cfg.sherpa_embedding_url.rsplit('/', 1)[-1]}"
    finally:
        gc.collect()

    turns = canonicalize(raw)
    speakers = sorted({t["speaker"] for t in turns})
    log.info("diarization: %d turns, %d speakers", len(turns), len(speakers))
    return {
        "backend": cfg.backend,
        "model": model,
        "hints": _hints(cfg),
        "speakers": speakers,
        "turns": turns,
    }
