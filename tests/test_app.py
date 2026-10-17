"""Headless UI smoke tests with Streamlit's AppTest (fake models, no browser)."""

from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP = str(Path(__file__).resolve().parents[1] / "src" / "lecturelens" / "app.py")


@pytest.fixture
def data_env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setenv("LECTURELENS_DATA_DIR", str(data))
    return data


def test_empty_library_shows_welcome(data_env):
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("Welcome" in h.value for h in at.header)


@pytest.mark.ffmpeg
def test_ingested_video_renders_and_searches(sample_video, settings, data_env):
    from lecturelens.ingest import ingest

    ingest(sample_video, settings.model_copy(update={"data_dir": data_env}))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert at.subheader[0].value == "sample.mp4"
    assert len(at.tabs) == 5

    at.text_input(key="query").input("recurrence exam").run()
    assert not at.exception
    assert any("exam" in m.value.lower() for m in at.markdown)

    jump = next(b for b in at.button if b.label.startswith("▶"))
    jump.click().run()
    assert at.session_state.seek_t > 0 or at.session_state.seek_t == 0.0
    assert not at.exception
