"""Download-once model files (used by the token-free sherpa-onnx diarizer)."""

from __future__ import annotations

import logging
import shutil
import tarfile
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)

MODELS_DIR = Path.home() / ".cache" / "lecturelens"
CHUNK_BYTES = 1 << 16


class ModelDownloadError(RuntimeError):
    pass


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".partial")
    log.info("downloading %s", url.rsplit("/", 1)[-1])
    try:
        with urllib.request.urlopen(url, timeout=60) as r, tmp.open("wb") as out:
            shutil.copyfileobj(r, out, CHUNK_BYTES)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"Could not download {url}\n({e}).\n"
            "Check your internet connection (needed once), or turn speaker labels off "
            "with --no-diarize."
        ) from e
    tmp.replace(dest)


def ensure_file(url: str, subdir: str) -> Path:
    """Return the local path of `url`, downloading it on first use."""
    dest = MODELS_DIR / subdir / url.rsplit("/", 1)[-1]
    if not dest.exists():
        _download(url, dest)
    return dest


def ensure_archive(url: str, subdir: str, member: str) -> Path:
    """Download and extract a .tar.bz2 once; return the path of `member` inside it."""
    root = MODELS_DIR / subdir
    target = root / member
    if target.exists():
        return target
    archive = ensure_file(url, subdir)
    with tarfile.open(archive, "r:bz2") as tar:
        tar.extractall(root, filter="data")  # "data" filter blocks path traversal
    archive.unlink(missing_ok=True)
    if not target.exists():
        raise ModelDownloadError(f"{member} not found inside {url}")
    return target
