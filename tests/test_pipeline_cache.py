import os

import pytest
from pydantic import SecretStr

from fakes import FakeDiarizationPipeline
from lecturelens.ingest import ingest
from lecturelens.paths import VideoPaths, read_json
from lecturelens.pipeline import run_stage


def test_upstream_rerun_makes_stage_stale(tmp_path):
    paths = VideoPaths(tmp_path).ensure()
    up, down = tmp_path / "up.txt", tmp_path / "down.txt"
    runs = []

    def up_fn():
        up.write_text(str(len(runs)))

    def down_fn():
        runs.append(1)
        down.write_text(up.read_text())

    run_stage("up", paths, up, up_fn)
    assert run_stage("down", paths, down, down_fn, after=["up"]) is True
    assert run_stage("down", paths, down, down_fn, after=["up"]) is False
    run_stage("up", paths, up, up_fn, force=True)
    assert run_stage("down", paths, down, down_fn, after=["up"]) is True
    assert len(runs) == 2


def test_copied_data_folder_is_not_stale(tmp_path):
    """mtimes change on copy; completion order is kept in manifest.json, so nothing re-runs."""
    import shutil

    src = VideoPaths(tmp_path / "a").ensure()
    run_stage("up", src, src.root / "up.txt", lambda: (src.root / "up.txt").write_text("x"))
    run_stage(
        "down", src, src.root / "down.txt", lambda: (src.root / "down.txt").write_text("y"),
        after=["up"],
    )  # fmt: skip
    dst = VideoPaths(tmp_path / "b")
    shutil.copytree(src.root, dst.root)  # copytree preserves mtimes; make them hostile:
    os.utime(dst.root / "up.txt", (2e9, 2e9))
    assert run_stage("down", dst, dst.root / "down.txt", lambda: None, after=["up"]) is False


def test_settings_change_makes_stage_stale(tmp_path):
    paths = VideoPaths(tmp_path).ensure()
    out = tmp_path / "o.txt"

    def fn():
        out.write_text("x")

    assert run_stage("s", paths, out, fn, fingerprint="aaa") is True
    assert run_stage("s", paths, out, fn, fingerprint="aaa") is False
    assert run_stage("s", paths, out, fn, fingerprint="bbb") is True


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
    ingest(sample_video, s2)
    merged = read_json(paths.merged)
    assert merged["diarized"] is True
    assert merged["speakers"] == ["SPEAKER_00", "SPEAKER_01"]
    last = merged["utterances"][-1]
    assert last["speaker"] == "SPEAKER_01" and last["text"].startswith("Any questions")
