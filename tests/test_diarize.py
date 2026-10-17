import wave

import numpy as np
import pytest

from fakes import FakeDiarizationPipeline
from lecturelens.stages import diarize

pytest.importorskip("torch", reason="diarize extra not installed")


def _wav(path, seconds=2.0, sr=16000):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(np.zeros(int(seconds * sr), dtype=np.int16).tobytes())
    return path


def test_missing_token_explains_where_to_go(settings, tmp_path):
    with pytest.raises(diarize.DiarizationError) as e:
        diarize.diarize(_wav(tmp_path / "a.wav"), settings.diarize, None, 2.0)
    msg = str(e.value)
    assert "HF_TOKEN" in msg
    assert f"https://hf.co/{settings.diarize.model}" in msg
    assert "https://hf.co/settings/tokens" in msg


def test_gated_model_error_lists_pages(settings, tmp_path, monkeypatch):
    def _boom(model, token):
        raise RuntimeError("401 Client Error: Unauthorized. Access to model is restricted")

    monkeypatch.setattr(diarize, "_load_pipeline", _boom)
    cfg = settings.diarize.model_copy(update={"model": "pyannote/speaker-diarization-3.1"})
    with pytest.raises(diarize.DiarizationError) as e:
        diarize.diarize(_wav(tmp_path / "a.wav"), cfg, "hf_x", 2.0)
    assert "https://hf.co/pyannote/speaker-diarization-3.1" in str(e.value)
    assert "https://hf.co/pyannote/segmentation-3.0" in str(e.value)


def test_other_errors_propagate(settings, tmp_path, monkeypatch):
    def _boom(model, token):
        raise KeyError("unexpected")

    monkeypatch.setattr(diarize, "_load_pipeline", _boom)
    with pytest.raises(KeyError):
        diarize.diarize(_wav(tmp_path / "a.wav"), settings.diarize, "hf_x", 2.0)


def test_diarize_passes_hints_and_waveform(settings, tmp_path, monkeypatch):
    fake = FakeDiarizationPipeline()
    monkeypatch.setattr(diarize, "_load_pipeline", lambda m, t: fake)
    monkeypatch.setattr(diarize, "_progress_hook", lambda: None)
    cfg = settings.diarize.model_copy(update={"min_speakers": 1, "max_speakers": 3})
    result = diarize.diarize(_wav(tmp_path / "a.wav"), cfg, "hf_x", 2.0)

    call = fake.calls[0]
    assert call["min_speakers"] == 1 and call["max_speakers"] == 3
    assert "num_speakers" not in call
    assert call["file"]["sample_rate"] == 16000
    assert tuple(call["file"]["waveform"].shape) == (1, 32000)
    assert result["speakers"] == ["SPEAKER_00", "SPEAKER_01"]
    assert result["turns"][0] == {"start": 0.0, "end": 19.8, "speaker": "SPEAKER_00"}


def test_eta_scales_with_duration(settings):
    assert diarize.estimate_seconds(3600, settings.diarize) == pytest.approx(
        3600 * settings.diarize.cpu_realtime_factor
    )
