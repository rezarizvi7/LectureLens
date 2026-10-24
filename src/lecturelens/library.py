"""Read-side helpers for ingested videos (used by the web API)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lecturelens import speakers
from lecturelens.paths import VideoPaths, list_videos, read_json
from lecturelens.timefmt import hms


def _read(path: Path, default: Any) -> Any:
    return read_json(path) if path.exists() else default


@dataclass
class VideoInfo:
    paths: VideoPaths
    name: str
    source: Path | None
    duration: float | None
    stages: dict[str, Any]

    @property
    def video_id(self) -> str:
        return self.paths.video_id

    @property
    def label(self) -> str:
        dur = f" ({hms(self.duration)})" if self.duration else ""
        return f"{self.name}{dur}"

    @property
    def playable(self) -> bool:
        return self.source is not None and self.source.exists()

    @property
    def complete(self) -> bool:
        return self.paths.merged.exists() and self.paths.chunks.exists()

    def names(self) -> dict[str, str]:
        return speakers.load_names(self.paths)

    def utterances(self) -> list[dict[str, Any]]:
        return _read(self.paths.merged, {"utterances": []})["utterances"]

    def speaker_labels(self) -> list[str]:
        return _read(self.paths.merged, {"speakers": []})["speakers"]

    def slides(self) -> list[dict[str, Any]]:
        return _read(self.paths.slides, {"slides": []})["slides"]

    def alerts(self) -> dict[str, Any]:
        return _read(self.paths.alerts, {"alerts": [], "dismissed": [], "llm": None})

    def chunks(self) -> list[dict[str, Any]]:
        return _read(self.paths.chunks, {"chunks": []})["chunks"]


def load_info(paths: VideoPaths) -> VideoInfo:
    manifest = _read(paths.manifest, {})
    stages = manifest.get("stages", {})
    source = manifest.get("source")
    return VideoInfo(
        paths=paths,
        name=manifest.get("source_name", paths.video_id),
        source=Path(source) if source else None,
        duration=stages.get("audio", {}).get("duration_s"),
        stages=stages,
    )


def library(data_dir: Path) -> list[VideoInfo]:
    return [load_info(p) for p in list_videos(data_dir)]
