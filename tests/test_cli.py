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
