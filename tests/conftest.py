"""Shared fixtures. The sample clip is generated with FFmpeg, so no real lectures are needed."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from lecturelens.config import Settings, load_settings

HAS_FFMPEG = shutil.which("ffmpeg") is not None

# Three structurally different "slides" over a 440 Hz tone. Solid colors are not enough:
# red and green are almost the same in grayscale. drawbox/drawgrid need no fonts (CI-safe).
SLIDE_FILTERS = (
    "drawbox=x=20:y=20:w=120:h=80:color=black:t=fill",
    "drawbox=x=180:y=140:w=120:h=80:color=navy:t=fill",
    "drawgrid=w=40:h=40:t=4:c=black",
)
SLIDE_SECONDS = 8
CLIP_SECONDS = SLIDE_SECONDS * len(SLIDE_FILTERS)


def pytest_collection_modifyitems(config, items):
    if HAS_FFMPEG:
        return
    skip = pytest.mark.skip(reason="ffmpeg not on PATH")
    for item in items:
        if "ffmpeg" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def slide_seconds() -> int:
    return SLIDE_SECONDS


@pytest.fixture(scope="session")
def clip_seconds() -> int:
    return CLIP_SECONDS


@pytest.fixture(scope="session")
def sample_video(tmp_path_factory) -> Path:
    if not HAS_FFMPEG:
        pytest.skip("ffmpeg not on PATH")
    out = tmp_path_factory.mktemp("fixtures") / "sample.mp4"
    inputs: list[str] = []
    for draw in SLIDE_FILTERS:
        src = f"color=c=white:s=320x240:r=10:d={SLIDE_SECONDS},{draw}"
        inputs += ["-f", "lavfi", "-i", src]
    inputs += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={CLIP_SECONDS}"]
    n = len(SLIDE_FILTERS)
    concat = "".join(f"[{i}:v]" for i in range(n)) + f"concat=n={n}:v=1:a=0[v]"
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        *inputs,
        "-filter_complex", concat,
        "-map", "[v]", "-map", f"{n}:a",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
        str(out),
    ]  # fmt: skip
    subprocess.run(cmd, check=True, capture_output=True)
    return out


@pytest.fixture
def settings(tmp_path, monkeypatch) -> Settings:
    """Repo defaults with data_dir pointed at a temp folder and env isolated."""
    for key in ("LECTURELENS_DATA_DIR", "LECTURELENS_CONFIG", "HF_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    repo_config = Path(__file__).resolve().parents[1] / "config.yaml"
    return load_settings(repo_config, data_dir=tmp_path / "data")


@pytest.fixture(autouse=True)
def fake_whisper(monkeypatch):
    """Every test gets a fake Whisper model; nothing downloads weights."""
    from fakes import FakeWhisperModel
    from lecturelens.stages import transcribe

    created: list[FakeWhisperModel] = []

    def _load(model, device, compute_type, cpu_threads):
        m = FakeWhisperModel(model, device=device, compute_type=compute_type)
        created.append(m)
        return m

    monkeypatch.setattr(transcribe, "_load_model", _load)
    return created


@pytest.fixture(autouse=True)
def fake_embedder(monkeypatch):
    """Every test gets a fake fastembed model; nothing downloads weights."""
    from fakes import FakeEmbedder
    from lecturelens import embed

    model = FakeEmbedder()
    embed.get_embedder.cache_clear()
    monkeypatch.setattr(embed, "_load_embedder", lambda name: model)
    yield model
    embed.get_embedder.cache_clear()


@pytest.fixture(autouse=True)
def fake_sherpa(monkeypatch):
    """Every test gets a fake sherpa-onnx diarizer; nothing downloads models."""
    from fakes import FAKE_TURNS
    from lecturelens.stages import diarize

    calls: list[int] = []

    def _run(audio, cfg, num_clusters):
        calls.append(num_clusters)
        return [{"start": s, "end": e, "speaker": "S" + label[-1]} for s, e, label in FAKE_TURNS]

    monkeypatch.setattr(diarize, "_run_sherpa", _run)
    return calls
