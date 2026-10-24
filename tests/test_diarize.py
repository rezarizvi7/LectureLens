import wave

import numpy as np
import pytest

from fakes import FakeDiarizationPipeline
from lecturelens import speakers
from lecturelens.stages import diarize


def _wav(path, seconds=2.0, sr=16000):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(np.zeros(int(seconds * sr), dtype=np.int16).tobytes())
    return path


# --- speaker ordering and names (backend independent) ----------------------------------------


def test_canonicalize_orders_speakers_by_talk_time():
    # The student ("B") speaks first but briefly; the lecturer ("A") talks most.
    raw = [
        {"start": 0.0, "end": 3.0, "speaker": "B"},
        {"start": 3.5, "end": 40.0, "speaker": "A"},
        {"start": 41.0, "end": 44.0, "speaker": "B"},
        {"start": 45.0, "end": 90.0, "speaker": "A"},
    ]
    turns = diarize.canonicalize(raw)
    assert [t["speaker"] for t in turns] == ["SPEAKER_01", "SPEAKER_00", "SPEAKER_01", "SPEAKER_00"]


def test_canonicalize_drops_empty_turns_and_sorts():
    raw = [{"start": 5, "end": 6, "speaker": "x"}, {"start": 1, "end": 1, "speaker": "y"}]
    assert diarize.canonicalize(raw) == [{"start": 5, "end": 6, "speaker": "SPEAKER_00"}]


def test_default_names_lecturer_and_speakers():
    assert speakers.default_names({"SPEAKER_00": 60.0, "SPEAKER_01": 6.0}) == {
        "SPEAKER_00": "Lecturer",
        "SPEAKER_01": "Speaker 2",
    }
    assert speakers.default_names({"SPEAKER_00": 10.0}) == {"SPEAKER_00": "Lecturer"}
    # Nobody dominates (a panel or seminar): no one is called "Lecturer".
    names = speakers.default_names({"SPEAKER_00": 30.0, "SPEAKER_01": 30.0, "SPEAKER_02": 30.0})
    assert set(names.values()) == {"Speaker 1", "Speaker 2", "Speaker 3"}


# --- sherpa-onnx backend (default) ---------------------------------------------------------


def test_sherpa_is_default_and_needs_no_token(settings, tmp_path, fake_sherpa):
    assert settings.diarize.enabled is True and settings.diarize.backend == "sherpa"
    result = diarize.diarize(_wav(tmp_path / "a.wav"), settings.diarize, None, 2.0)
    assert result["backend"] == "sherpa"
    assert result["speakers"] == ["SPEAKER_00", "SPEAKER_01"]
    assert result["turns"][0] == {"start": 0.0, "end": 19.8, "speaker": "SPEAKER_00"}
    assert fake_sherpa == [-1]  # automatic speaker count


def test_sherpa_exact_count_hint(settings, tmp_path, fake_sherpa):
    cfg = settings.diarize.model_copy(update={"num_speakers": 3})
    diarize.diarize(_wav(tmp_path / "a.wav"), cfg, None, 2.0)
    assert fake_sherpa == [3]


def test_sherpa_reclusters_to_respect_max(settings, tmp_path, fake_sherpa):
    cfg = settings.diarize.model_copy(update={"max_speakers": 1})
    diarize.diarize(_wav(tmp_path / "a.wav"), cfg, None, 2.0)
    assert fake_sherpa == [-1, 1]  # found 2 > max 1 -> re-run with exactly 1


def test_sherpa_reclusters_to_respect_min(settings, tmp_path, fake_sherpa):
    cfg = settings.diarize.model_copy(update={"min_speakers": 3})
    diarize.diarize(_wav(tmp_path / "a.wav"), cfg, None, 2.0)
    assert fake_sherpa == [-1, 3]


def test_sherpa_rejects_wrong_sample_rate(settings, tmp_path, monkeypatch):
    with pytest.raises(diarize.DiarizationError, match="16 kHz"):
        diarize.diarize(_wav(tmp_path / "a.wav", sr=8000), settings.diarize, None, 2.0)


def test_eta_uses_backend_factor(settings):
    sherpa = settings.diarize
    pyannote = sherpa.model_copy(update={"backend": "pyannote"})
    assert diarize.estimate_seconds(3600, sherpa) == pytest.approx(
        3600 * sherpa.sherpa_realtime_factor
    )
    assert diarize.estimate_seconds(3600, pyannote) == pytest.approx(
        3600 * pyannote.cpu_realtime_factor
    )


# --- pyannote backend (optional extra) -----------------------------------------------------


@pytest.fixture
def pyannote_cfg(settings):
    return settings.diarize.model_copy(update={"backend": "pyannote"})


def test_pyannote_missing_token_explains_where_to_go(pyannote_cfg, tmp_path):
    with pytest.raises(diarize.DiarizationError) as e:
        diarize.diarize(_wav(tmp_path / "a.wav"), pyannote_cfg, None, 2.0)
    msg = str(e.value)
    assert "HF_TOKEN" in msg
    assert f"https://hf.co/{pyannote_cfg.model}" in msg
    assert "https://hf.co/settings/tokens" in msg


def test_pyannote_gated_model_error_lists_pages(pyannote_cfg, tmp_path, monkeypatch):
    def _boom(model, token):
        raise RuntimeError("401 Client Error: Unauthorized. Access to model is restricted")

    monkeypatch.setattr(diarize, "_load_pipeline", _boom)
    cfg = pyannote_cfg.model_copy(update={"model": "pyannote/speaker-diarization-3.1"})
    with pytest.raises(diarize.DiarizationError) as e:
        diarize.diarize(_wav(tmp_path / "a.wav"), cfg, "hf_x", 2.0)
    assert "https://hf.co/pyannote/speaker-diarization-3.1" in str(e.value)
    assert "https://hf.co/pyannote/segmentation-3.0" in str(e.value)


def test_pyannote_other_errors_propagate(pyannote_cfg, tmp_path, monkeypatch):
    def _boom(model, token):
        raise KeyError("unexpected")

    monkeypatch.setattr(diarize, "_load_pipeline", _boom)
    with pytest.raises(KeyError):
        diarize.diarize(_wav(tmp_path / "a.wav"), pyannote_cfg, "hf_x", 2.0)


def test_pyannote_passes_hints_and_waveform(pyannote_cfg, tmp_path, monkeypatch):
    pytest.importorskip("torch", reason="diarize extra not installed")
    fake = FakeDiarizationPipeline()
    monkeypatch.setattr(diarize, "_load_pipeline", lambda m, t: fake)
    monkeypatch.setattr(diarize, "_progress_hook", lambda: None)
    cfg = pyannote_cfg.model_copy(update={"min_speakers": 1, "max_speakers": 3})
    result = diarize.diarize(_wav(tmp_path / "a.wav"), cfg, "hf_x", 2.0)

    call = fake.calls[0]
    assert call["min_speakers"] == 1 and call["max_speakers"] == 3
    assert "num_speakers" not in call
    assert call["file"]["sample_rate"] == 16000
    assert tuple(call["file"]["waveform"].shape) == (1, 32000)
    assert result["speakers"] == ["SPEAKER_00", "SPEAKER_01"]
