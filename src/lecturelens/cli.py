"""Typer CLI entry point: `lecturelens ...`."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import typer
import yaml

from lecturelens import __version__
from lecturelens.config import Settings, load_settings
from lecturelens.logging_setup import setup_logging

log = logging.getLogger("lecturelens")

app = typer.Typer(help="Turn lecture recordings into a searchable, timestamped index.")


class State:
    settings: Settings | None = None


state = State()


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"lecturelens {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    config: Annotated[
        Path | None, typer.Option("--config", "-c", help="Path to config.yaml.")
    ] = None,
    log_level: Annotated[str | None, typer.Option(help="Override log level.")] = None,
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version_callback, is_eager=True),
    ] = False,
) -> None:
    overrides = {"log_level": log_level} if log_level else {}
    state.settings = load_settings(config, **overrides)
    setup_logging(state.settings.log_level)


@app.command()
def ingest(
    video: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Recording file.")],
    force: Annotated[bool, typer.Option("--force", help="Re-run stages even if cached.")] = False,
) -> None:
    """Process a recording into data/<video_id>/."""
    from lecturelens.ingest import ingest as run_ingest
    from lecturelens.stages.audio import FFmpegError, FFmpegNotFoundError

    try:
        paths = run_ingest(video, state.settings, force=force)
    except (FFmpegNotFoundError, FFmpegError) as e:
        log.error("%s", e)
        raise typer.Exit(code=1) from e
    typer.echo(paths.video_id)


@app.command("show-config")
def show_config() -> None:
    """Print the effective configuration (secrets masked)."""
    data = state.settings.model_dump(mode="json", exclude={"hf_token"})
    data["hf_token"] = "set" if state.settings.hf_token else "not set"
    typer.echo(yaml.safe_dump(data, sort_keys=False))
