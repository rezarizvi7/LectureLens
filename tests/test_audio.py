import wave
from pathlib import Path

import pytest

from lecturelens.ingest import ingest
from lecturelens.paths import compute_video_id, read_json
from lecturelens.stages import audio


def test_video_id_is_content_hash(tmp_path):
    a, b, c = tmp_path / "a.bin", tmp_path / "b.bin", tmp_path / "c.bin"
    a.write_bytes(b"lecture")
    b.write_bytes(b"lecture")
    c.write_bytes(b"lecture2")
    assert compute_video_id(a) == compute_video_id(b)
    assert compute_video_id(a) != compute_video_id(c)
    assert len(compute_video_id(a)) == 16


def test_missing_ffmpeg_gives_install_hint(tmp_path, settings):
    src = tmp_path / "x.mp4"
    src.write_bytes(b"\x00")
    cfg = settings.audio.model_copy(update={"ffmpeg_bin": "definitely-not-ffmpeg-xyz"})
    with pytest.raises(audio.FFmpegNotFoundError, match="winget install"):
        audio.extract_audio(src, tmp_path / "out.wav", cfg)


def test_cut_clip_seeks_before_input():
    cmd = audio.cut_clip_cmd("ffmpeg", Path("in.mp4"), Path("out.mp4"), 12.5, 20.0)
    assert cmd.index("-ss") < cmd.index("-i")
    assert cmd[cmd.index("-t") + 1] == "7.500"


@pytest.mark.ffmpeg
def test_extract_audio_16k_mono(sample_video, clip_seconds, tmp_path, settings):
    out = tmp_path / "audio.wav"
    duration = audio.extract_audio(sample_video, out, settings.audio)
    with wave.open(str(out), "rb") as w:
        assert w.getframerate() == 16000
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
    assert duration == pytest.approx(clip_seconds, abs=0.5)
    assert not out.with_name("audio.partial.wav").exists()


@pytest.mark.ffmpeg
def test_ffmpeg_failure_is_reported(tmp_path, settings):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(audio.FFmpegError, match="ffmpeg failed"):
        audio.extract_audio(bad, tmp_path / "out.wav", settings.audio)


@pytest.mark.ffmpeg
def test_ingest_caches_and_force_reruns(sample_video, clip_seconds, settings, caplog):
    paths = ingest(sample_video, settings)
    first = paths.audio.stat().st_mtime_ns
    manifest = read_json(paths.manifest)
    assert manifest["stages"]["audio"]["duration_s"] == pytest.approx(clip_seconds, abs=0.5)

    caplog.set_level("INFO")
    ingest(sample_video, settings)
    assert paths.audio.stat().st_mtime_ns == first
    assert "skipped (cached" in caplog.text

    ingest(sample_video, settings, force=True)
    assert paths.audio.stat().st_mtime_ns != first
