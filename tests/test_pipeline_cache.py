import os

import pytest
from pydantic import SecretStr

from fakes import FakeDiarizationPipeline
from lecturelens.ingest import ingest
from lecturelens.paths import VideoPaths, read_json
from lecturelens.pipeline import run_stage


def _shift_mtime(path, seconds):
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + int(seconds * 1e9)))


def test_newer_input_makes_stage_stale(tmp_path):
    paths = VideoPaths(tmp_path).ensure()
    src, out = tmp_path / "in.txt", tmp_path / "out.txt"
    src.write_text("a")
    runs = []

    def fn():
        runs.append(1)
        out.write_text(src.read_text())

    assert run_stage("s", paths, out, fn, inputs=[src]) is True
    assert run_stage("s", paths, out, fn, inputs=[src]) is False
    src.write_text("b")
    _shift_mtime(src, 5)
    assert run_stage("s", paths, out, fn, inputs=[src]) is True
    assert out.read_text() == "b" and len(runs) == 2


def test_missing_output_after_stage_is_an_error(tmp_path):
    paths = VideoPaths(tmp_path).ensure()
    with pytest.raises(RuntimeError, match="without writing"):
        run_stage("s", paths, tmp_path / "never.txt", lambda: None)


@pytest.mark.ffmpeg
def test_enabling_diarization_later_rebuilds_merge(sample_video, settings, monkeypatch):
    pytest.importorskip("torch", reason="diarize extra not installed")
    from lecturelens.stages import diarize

    paths = ingest(sample_video, settings)
    merged = read_json(paths.merged)
    assert merged["diarized"] is False and merged["speakers"] == ["SPEAKER_00"]

    monkeypatch.setattr(diarize, "_load_pipeline", lambda m, t: FakeDiarizationPipeline())
    monkeypatch.setattr(diarize, "_progress_hook", lambda: None)
    s2 = settings.model_copy(
        update={
            "diarize": settings.diarize.model_copy(update={"enabled": True}),
            "hf_token": SecretStr("hf_fake"),
        }
    )
    _shift_mtime(paths.merged, -10)  # coarse filesystem clocks: make the ordering unambiguous
    ingest(sample_video, s2)
    merged = read_json(paths.merged)
    assert merged["diarized"] is True
    assert merged["speakers"] == ["SPEAKER_00", "SPEAKER_01"]
    last = merged["utterances"][-1]
    assert last["speaker"] == "SPEAKER_01" and last["text"].startswith("Any questions")
