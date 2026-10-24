"""video_id hashing and the data/<video_id>/ layout."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HASH_CHUNK_BYTES = 1 << 20
VIDEO_ID_LENGTH = 16
REPLACE_RETRIES = 20
REPLACE_BACKOFF_SECONDS = 0.02


def compute_video_id(path: Path) -> str:
    """Content hash of the file (streamed, so large recordings never sit in memory)."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(HASH_CHUNK_BYTES):
            h.update(block)
    return h.hexdigest()[:VIDEO_ID_LENGTH]


@dataclass(frozen=True)
class VideoPaths:
    root: Path

    @classmethod
    def for_video(cls, data_dir: Path, video_id: str) -> VideoPaths:
        return cls(data_dir / video_id)

    @property
    def video_id(self) -> str:
        return self.root.name

    @property
    def manifest(self) -> Path:
        return self.root / "manifest.json"

    @property
    def audio(self) -> Path:
        return self.root / "audio.wav"

    @property
    def transcript(self) -> Path:
        return self.root / "transcript.json"

    @property
    def diarization(self) -> Path:
        return self.root / "diarization.json"

    @property
    def merged(self) -> Path:
        return self.root / "merged.json"

    @property
    def speakers(self) -> Path:
        return self.root / "speakers.json"

    @property
    def chunks(self) -> Path:
        return self.root / "chunks.json"

    @property
    def progress(self) -> Path:
        return self.root / "progress.json"

    @property
    def meta(self) -> Path:
        """User-editable metadata (title, course); never written by the pipeline."""
        return self.root / "meta.json"

    @property
    def index_marker(self) -> Path:
        return self.root / "index.json"

    @property
    def frames(self) -> Path:
        return self.root / "frames"

    @property
    def slides(self) -> Path:
        return self.root / "slides.json"

    @property
    def alerts(self) -> Path:
        return self.root / "alerts.json"

    def ensure(self) -> VideoPaths:
        self.root.mkdir(parents=True, exist_ok=True)
        return self


def fingerprint(*parts: Any) -> str:
    """Stable short hash of stage settings, so a config change re-runs that stage."""
    blob = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def write_json_atomic(path: Path, data: Any) -> None:
    """Write via a temp file + rename so an interrupted stage never leaves a half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    replace_with_retry(tmp, path)


def replace_with_retry(src: Path, dst: Path) -> None:
    """os.replace, retrying briefly on Windows when another process has `dst` open.

    Windows refuses to replace a file someone is reading (the web UI polls these JSON
    files while an ingest writes them). Readers hold files for milliseconds, so a short
    retry always gets through.
    """
    for attempt in range(REPLACE_RETRIES):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == REPLACE_RETRIES - 1:
                raise
            time.sleep(REPLACE_BACKOFF_SECONDS * (attempt + 1))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_video(data_dir: Path, ref: str) -> VideoPaths:
    """Find an ingested video by full id or unique id prefix."""
    if not data_dir.exists():
        raise FileNotFoundError(f"no data directory at {data_dir}")
    matches = [d for d in data_dir.iterdir() if d.is_dir() and d.name.startswith(ref)]
    if not matches:
        raise FileNotFoundError(f"no ingested video matches {ref!r} in {data_dir}")
    if len(matches) > 1:
        raise ValueError(f"{ref!r} is ambiguous: {', '.join(sorted(m.name for m in matches))}")
    return VideoPaths(matches[0])


def list_videos(data_dir: Path) -> list[VideoPaths]:
    if not data_dir.exists():
        return []
    return sorted(
        (VideoPaths(d) for d in data_dir.iterdir() if (d / "manifest.json").exists()),
        key=lambda p: p.root.stat().st_mtime,
        reverse=True,
    )
