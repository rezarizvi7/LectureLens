import json

from typer.testing import CliRunner

from lecturelens import __version__
from lecturelens.cli import app

runner = CliRunner()


def test_version():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_show_config_masks_token(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret_value")
    result = runner.invoke(app, ["show-config"])
    assert result.exit_code == 0, result.output
    assert "hf_secret_value" not in result.output
    assert "hf_token: set" in result.output


def test_rename_speaker_roundtrip(tmp_path, monkeypatch):
    data = tmp_path / "data"
    vid = data / "abc123def4567890"
    vid.mkdir(parents=True)
    (vid / "manifest.json").write_text("{}")
    merged = {
        "speakers": ["SPEAKER_00"],
        "utterances": [{"speaker": "SPEAKER_00", "words": [{}, {}]}],
    }
    (vid / "merged.json").write_text(json.dumps(merged))
    monkeypatch.setenv("LECTURELENS_DATA_DIR", str(data))

    r = runner.invoke(app, ["rename-speaker", "abc1", "SPEAKER_00", "Professor"])
    assert r.exit_code == 0, r.output
    r = runner.invoke(app, ["speakers", "abc1"])
    assert "SPEAKER_00\tProfessor\t2 words" in r.output


def test_unknown_video_id_fails_cleanly(tmp_path, monkeypatch):
    monkeypatch.setenv("LECTURELENS_DATA_DIR", str(tmp_path))
    r = runner.invoke(app, ["speakers", "nope"])
    assert r.exit_code == 1
