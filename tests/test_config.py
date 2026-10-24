import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from lecturelens.config import load_settings

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch, tmp_path):
    # Keep the developer's real .env and LECTURELENS_* vars out of tests.
    monkeypatch.chdir(tmp_path)
    for key in list(os.environ):
        if key.startswith("LECTURELENS_") or key == "HF_TOKEN":
            monkeypatch.delenv(key)


def test_repo_config_loads():
    s = load_settings(REPO_CONFIG)
    assert s.transcribe.model == "base.en"
    assert s.diarize.enabled is True and s.diarize.backend == "sherpa"
    assert s.chunk.min_seconds < s.chunk.max_seconds
    assert "on the exam" in s.alerts.phrases


def test_missing_file_falls_back_to_defaults(tmp_path):
    s = load_settings(tmp_path / "nope.yaml")
    assert s.index.rrf_k == 60


def test_env_overrides_yaml(monkeypatch):
    monkeypatch.setenv("LECTURELENS_TRANSCRIBE__MODEL", "tiny.en")
    monkeypatch.setenv("HF_TOKEN", "hf_dummy")
    s = load_settings(REPO_CONFIG)
    assert s.transcribe.model == "tiny.en"
    assert s.hf_token.get_secret_value() == "hf_dummy"


def test_bad_crop_rejected(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("slides:\n  crop: [0.5, 0.0, 0.8, 1.0]\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_settings(cfg)
