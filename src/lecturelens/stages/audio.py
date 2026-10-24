"""FFmpeg: extract 16 kHz mono WAV, cut clips, read WAV duration."""

from __future__ import annotations

import logging
import shutil
import subprocess
import wave
from pathlib import Path

from lecturelens.config import AudioSettings
from lecturelens.paths import replace_with_retry

log = logging.getLogger(__name__)

FFMPEG_INSTALL_HINT = (
    "FFmpeg was not found. Install it and open a new terminal:\n"
    "  Windows: winget install --id Gyan.FFmpeg -e\n"
    "  macOS:   brew install ffmpeg\n"
    "  Linux:   sudo apt install ffmpeg\n"
    "Or set audio.ffmpeg_bin in config.yaml to the full path of ffmpeg."
)


class FFmpegNotFoundError(RuntimeError):
    pass


class FFmpegError(RuntimeError):
    pass


def find_ffmpeg(ffmpeg_bin: str = "ffmpeg") -> str:
    resolved = shutil.which(ffmpeg_bin)
    if resolved is None:
        raise FFmpegNotFoundError(FFMPEG_INSTALL_HINT)
    return resolved


def _run(cmd: list[str]) -> None:
    log.debug("ffmpeg: %s", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-15:])
        raise FFmpegError(f"ffmpeg failed (exit {proc.returncode}):\n{tail}")


def extract_audio_cmd(ffmpeg: str, src: Path, dst: Path, cfg: AudioSettings) -> list[str]:
    return [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src),
        "-vn", "-ac", str(cfg.channels), "-ar", str(cfg.sample_rate),
        "-c:a", "pcm_s16le",
        str(dst),
    ]  # fmt: skip


def extract_audio(src: Path, dst: Path, cfg: AudioSettings) -> float:
    """Extract audio to WAV atomically. Returns the WAV duration in seconds."""
    if not src.exists():
        raise FileNotFoundError(src)
    ffmpeg = find_ffmpeg(cfg.ffmpeg_bin)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".partial.wav")
    _run(extract_audio_cmd(ffmpeg, src, tmp, cfg))
    replace_with_retry(tmp, dst)
    return wav_duration(dst)


def wav_duration(path: Path) -> float:
    """Duration from the WAV header. All pipeline times are derived from this file."""
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def cut_clip_cmd(ffmpeg: str, src: Path, dst: Path, start: float, end: float) -> list[str]:
    # -ss before -i = fast input seek; -t (duration) is unambiguous with input seeking.
    return [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{start:.3f}",
        "-i", str(src),
        "-t", f"{max(end - start, 0.0):.3f}",
        str(dst),
    ]  # fmt: skip


def cut_clip(src: Path, dst: Path, start: float, end: float, cfg: AudioSettings) -> Path:
    if end <= start:
        raise ValueError(f"end ({end}) must be after start ({start})")
    _run(cut_clip_cmd(find_ffmpeg(cfg.ffmpeg_bin), src, dst, start, end))
    return dst
