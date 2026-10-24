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

app = typer.Typer(
    help="Turn lecture recordings into a searchable, timestamped index.",
    no_args_is_help=True,
)


class State:
    settings: Settings | None = None


state = State()


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"lecturelens {__version__}")
        raise typer.Exit()


def _fail(err: Exception) -> typer.Exit:
    log.error("%s", err)
    return typer.Exit(code=1)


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
    diarize: Annotated[
        bool | None,
        typer.Option("--diarize/--no-diarize", help="Detect who is speaking (on by default)."),
    ] = None,
    num_speakers: Annotated[int | None, typer.Option(help="Exact speaker count hint.")] = None,
    min_speakers: Annotated[int | None, typer.Option(help="Minimum speakers hint.")] = None,
    max_speakers: Annotated[int | None, typer.Option(help="Maximum speakers hint.")] = None,
    slides: Annotated[
        bool | None, typer.Option("--slides/--no-slides", help="Slide snapshots (default on).")
    ] = None,
    whisper_model: Annotated[
        str | None, typer.Option(help="Override transcribe.model, e.g. tiny.en.")
    ] = None,
) -> None:
    """Process a recording into data/<video_id>/."""
    from lecturelens.ingest import ingest as run_ingest
    from lecturelens.stages.audio import FFmpegError, FFmpegNotFoundError
    from lecturelens.stages.diarize import DiarizationError

    s = state.settings
    dia = s.diarize.model_copy(
        update={
            k: v
            for k, v in {
                "enabled": diarize,
                "num_speakers": num_speakers,
                "min_speakers": min_speakers,
                "max_speakers": max_speakers,
            }.items()
            if v is not None
        }
    )
    tr = s.transcribe.model_copy(update={"model": whisper_model} if whisper_model else {})
    sl = s.slides.model_copy(update={"enabled": slides} if slides is not None else {})
    settings = s.model_copy(update={"diarize": dia, "transcribe": tr, "slides": sl})

    try:
        paths = run_ingest(video, settings, force=force)
    except (FFmpegNotFoundError, FFmpegError, DiarizationError) as e:
        raise _fail(e) from e
    typer.echo(paths.video_id)


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="What to look for.")],
    video: Annotated[
        str | None, typer.Option("--video", "-v", help="Limit to one video id/prefix.")
    ] = None,
    top_k: Annotated[int | None, typer.Option("--top-k", "-k", help="Number of results.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Hybrid (semantic + keyword) search across ingested lectures."""
    import json

    from rich.console import Console
    from rich.table import Table

    from lecturelens.paths import resolve_video
    from lecturelens.search import search as run_search
    from lecturelens.timefmt import hms

    s = state.settings
    try:
        video_id = resolve_video(s.data_dir, video).video_id if video else None
        results = run_search(query, s, video_id=video_id, top_k=top_k)
    except (FileNotFoundError, ValueError) as e:
        raise _fail(e) from e

    if as_json:
        typer.echo(json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2))
        return
    if not results:
        typer.echo("No results.")
        return
    table = Table(show_lines=True)
    for col in ("#", "time", "video", "speaker", "snippet", "score"):
        table.add_column(col, overflow="fold")
    for i, r in enumerate(results, 1):
        table.add_row(
            str(i),
            f"{hms(r.start)}-{hms(r.end)}",
            r.video_id[:8],
            ", ".join(r.speakers),
            r.snippet,
            f"{r.score:.4f}",
        )
    Console().print(table)  # stdout; logs go to stderr


@app.command()
def speakers(video_id: Annotated[str, typer.Argument(help="Video id (or unique prefix).")]) -> None:
    """List speaker labels and their display names."""
    from lecturelens import speakers as spk
    from lecturelens.paths import read_json, resolve_video

    try:
        paths = resolve_video(state.settings.data_dir, video_id)
    except (FileNotFoundError, ValueError) as e:
        raise _fail(e) from e
    if not paths.merged.exists():
        raise _fail(FileNotFoundError(f"{paths.video_id} has no merged.json yet; run ingest."))
    merged = read_json(paths.merged)
    names = spk.load_names(paths)
    counts: dict[str, int] = {}
    for u in merged["utterances"]:
        counts[u["speaker"]] = counts.get(u["speaker"], 0) + len(u["words"])
    for label in merged["speakers"]:
        typer.echo(f"{label}\t{spk.display(label, names)}\t{counts.get(label, 0)} words")


@app.command("rename-speaker")
def rename_speaker(
    video_id: Annotated[str, typer.Argument(help="Video id (or unique prefix).")],
    label: Annotated[str, typer.Argument(help="Speaker label, e.g. SPEAKER_00.")],
    name: Annotated[str, typer.Argument(help='Display name, e.g. "Professor". Empty resets.')],
) -> None:
    """Give a speaker label a display name (no re-processing needed)."""
    from lecturelens import speakers as spk
    from lecturelens.paths import resolve_video

    try:
        paths = resolve_video(state.settings.data_dir, video_id)
    except (FileNotFoundError, ValueError) as e:
        raise _fail(e) from e
    spk.rename(paths, label, name)
    typer.echo(f"{label} -> {name or label}")


@app.command()
def ui(
    port: Annotated[int, typer.Option(help="Port for the web UI.")] = 8501,
    open_browser: Annotated[
        bool, typer.Option("--open/--no-open", help="Open the browser when ready.")
    ] = True,
) -> None:
    """Open the web UI (localhost only)."""
    import threading
    import urllib.request
    import webbrowser

    import uvicorn

    from lecturelens.web.api import create_app

    url = f"http://127.0.0.1:{port}"

    def _open_when_ready() -> None:
        for _ in range(120):  # up to ~60 s on a slow first start
            try:
                urllib.request.urlopen(f"{url}/api/config", timeout=1)
            except OSError:
                threading.Event().wait(0.5)
                continue
            webbrowser.open(url)
            return

    log.info("LectureLens is running at %s  (close this window to stop)", url)
    if open_browser:
        threading.Thread(target=_open_when_ready, daemon=True).start()
    uvicorn.run(create_app(state.settings), host="127.0.0.1", port=port, log_level="warning")


@app.command("show-config")
def show_config() -> None:
    """Print the effective configuration (secrets masked)."""
    secrets = ("hf_token", "anthropic_api_key")
    data = state.settings.model_dump(mode="json", exclude=set(secrets))
    for key in secrets:
        data[key] = "set" if getattr(state.settings, key) else "not set"
    typer.echo(yaml.safe_dump(data, sort_keys=False))
