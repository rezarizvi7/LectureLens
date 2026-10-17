import pytest

from fakes import FakeWhisperModel
from lecturelens.paths import read_json
from lecturelens.stages import transcribe


def test_resolve_device_cpu_int8(settings, monkeypatch):
    monkeypatch.setattr(transcribe, "_cuda_device_count", lambda: 0)
    assert transcribe.resolve_device(settings.transcribe) == ("cpu", "int8")


def test_resolve_device_cuda_float16(settings, monkeypatch):
    monkeypatch.setattr(transcribe, "_cuda_device_count", lambda: 1)
    assert transcribe.resolve_device(settings.transcribe) == ("cuda", "float16")


def test_explicit_compute_type_wins(settings, monkeypatch):
    monkeypatch.setattr(transcribe, "_cuda_device_count", lambda: 0)
    cfg = settings.transcribe.model_copy(update={"compute_type": "float32"})
    assert transcribe.resolve_device(cfg) == ("cpu", "float32")


def test_drop_repeated_segments():
    segs = [
        {"start": 0, "text": "Hello there."},
        {"start": 1, "text": "hello there"},
        {"start": 2, "text": "  "},
        {"start": 3, "text": "Something new."},
        {"start": 4, "text": "Hello there."},
    ]
    kept = transcribe.drop_repeated_segments(segs)
    assert [s["start"] for s in kept] == [0, 3, 4]


def test_continuation_pieces_join_previous_word():
    from types import SimpleNamespace as NS

    seg = NS(
        id=0, start=0.0, end=2.0, text=" the Na'i way", avg_logprob=-0.1, no_speech_prob=0.0,
        words=[
            NS(start=0.0, end=0.3, word=" the", probability=0.9),
            NS(start=0.3, end=0.6, word=" Na", probability=0.8),
            NS(start=0.6, end=0.8, word="'i", probability=0.5),
            NS(start=0.9, end=1.2, word=" way", probability=0.9),
        ],
    )  # fmt: skip
    words = transcribe._segment_to_dict(seg, duration=10.0)["words"]
    assert [w["word"] for w in words] == ["the", "Na'i", "way"]
    assert words[1]["end"] == 0.8 and words[1]["probability"] == 0.5


def test_transcribe_word_timestamps_and_options(settings, tmp_path, monkeypatch, fake_whisper):
    monkeypatch.setattr(transcribe, "_cuda_device_count", lambda: 0)
    result = transcribe.transcribe(tmp_path / "a.wav", settings.transcribe, duration=24.0)

    call = fake_whisper[0].calls[0]
    assert call["word_timestamps"] is True
    assert call["vad_filter"] is True
    assert result["device"] == "cpu" and result["compute_type"] == "int8"
    segs = result["segments"]
    assert len(segs) == 5  # the repeated line is dropped
    for seg in segs:
        assert seg["words"], "every segment carries word timestamps"
        for w in seg["words"]:
            assert seg["start"] <= w["start"] <= w["end"] <= 24.0
            assert w["word"] == w["word"].strip()


def test_cuda_failure_falls_back_to_cpu(settings, tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(transcribe, "_cuda_device_count", lambda: 1)
    made = []

    def _load(model, device, compute_type, cpu_threads):
        err = RuntimeError("Library cudnn_ops64_9.dll is not found") if device == "cuda" else None
        m = FakeWhisperModel(fail_with=err)
        made.append((device, compute_type))
        return m

    monkeypatch.setattr(transcribe, "_load_model", _load)
    caplog.set_level("WARNING")
    result = transcribe.transcribe(tmp_path / "a.wav", settings.transcribe, duration=24.0)
    assert made == [("cuda", "float16"), ("cpu", "int8")]
    assert result["device"] == "cpu"
    assert "Falling back to CPU" in caplog.text


def test_non_cuda_errors_propagate(settings, tmp_path, monkeypatch):
    monkeypatch.setattr(transcribe, "_cuda_device_count", lambda: 0)
    monkeypatch.setattr(
        transcribe, "_load_model", lambda *a: FakeWhisperModel(fail_with=ValueError("bad audio"))
    )
    with pytest.raises(ValueError, match="bad audio"):
        transcribe.transcribe(tmp_path / "a.wav", settings.transcribe, duration=24.0)


@pytest.mark.ffmpeg
def test_ingest_writes_transcript(sample_video, settings):
    from lecturelens.ingest import ingest

    paths = ingest(sample_video, settings)
    data = read_json(paths.transcript)
    assert data["segments"][0]["words"][0]["word"] == "Welcome"
    assert read_json(paths.manifest)["stages"]["transcribe"]["segments"] == 5
