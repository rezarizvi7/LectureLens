"""Slide / whiteboard snapshots.

Frames are streamed (never the whole video in memory) and sampled at ~sample_fps using
CAP_PROP_POS_MSEC, which is correct for variable-frame-rate Zoom recordings. Each sample
is cropped (optional), grayscaled, downscaled, and compared with SSIM to the last SAVED
frame, so slow drift still triggers. A change must be stable for one more sample (skips
mid-transition frames), respect a min gap (debounce), and not be a perceptual-hash
duplicate of an earlier slide (a revisit is recorded as another appearance instead).
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from lecturelens import progress as report
from lecturelens.config import SlideSettings
from lecturelens.logging_setup import make_progress

log = logging.getLogger(__name__)

PHASH_SIZE = 32
PHASH_BITS = 8
SSIM_C1 = (0.01 * 255) ** 2
SSIM_C2 = (0.03 * 255) ** 2
SNAPSHOT_MAX_WIDTH = 1280
JPEG_QUALITY = 85


# --- image math (pure, unit-tested) -------------------------------------------------


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Mean SSIM (Wang et al. 2004) of two equal-size grayscale uint8 images, Gaussian window."""
    x = a.astype(np.float64)
    y = b.astype(np.float64)

    def blur(img):
        return cv2.GaussianBlur(img, (11, 11), 1.5)  # same window as skimage (truncate=3.5)

    mu_x, mu_y = blur(x), blur(y)
    sigma_x = blur(x * x) - mu_x * mu_x
    sigma_y = blur(y * y) - mu_y * mu_y
    sigma_xy = blur(x * y) - mu_x * mu_y
    num = (2 * mu_x * mu_y + SSIM_C1) * (2 * sigma_xy + SSIM_C2)
    den = (mu_x**2 + mu_y**2 + SSIM_C1) * (sigma_x + sigma_y + SSIM_C2)
    return float(np.mean(num / den))


def phash(gray: np.ndarray) -> int:
    """64-bit DCT perceptual hash."""
    small = cv2.resize(gray, (PHASH_SIZE, PHASH_SIZE), interpolation=cv2.INTER_AREA)
    block = cv2.dct(small.astype(np.float32))[:PHASH_BITS, :PHASH_BITS].ravel()
    bits = block > np.median(block[1:])  # median excludes the DC term
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def crop_frame(frame: np.ndarray, crop: tuple[float, float, float, float] | None) -> np.ndarray:
    if crop is None:
        return frame
    h, w = frame.shape[:2]
    x, y, cw, ch = crop
    x0, y0 = int(x * w), int(y * h)
    x1, y1 = max(x0 + 1, int((x + cw) * w)), max(y0 + 1, int((y + ch) * h))
    return frame[y0:y1, x0:x1]


def prepare(frame: np.ndarray, cfg: SlideSettings) -> np.ndarray:
    """Crop -> grayscale -> downscale to cfg.downscale_width (aspect kept)."""
    region = crop_frame(frame, cfg.crop)
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY) if region.ndim == 3 else region
    h, w = gray.shape[:2]
    if w > cfg.downscale_width:
        new_h = max(1, round(h * cfg.downscale_width / w))
        gray = cv2.resize(gray, (cfg.downscale_width, new_h), interpolation=cv2.INTER_AREA)
    return gray


# --- detection (pure over a stream of samples) ------------------------------------------


@dataclass
class Slide:
    index: int
    time: float
    phash: int
    frame: np.ndarray | None = None  # full-res BGR frame, dropped after it is written
    appearances: list[float] = field(default_factory=list)


def detect_slides(
    samples: Iterator[tuple[float, np.ndarray]], cfg: SlideSettings
) -> Iterator[Slide | tuple[Slide, float]]:
    """Yield a new Slide when content changes, or (slide, t) when an old slide reappears.

    `samples` yields (seconds, BGR frame). Generator-based so frames stream through.
    """
    saved: list[Slide] = []
    ref: np.ndarray | None = None  # small gray of the last SAVED (or revisited) slide
    last_t = -1e9
    pending: tuple[float, np.ndarray, np.ndarray] | None = None  # (t, frame, small)

    def accept(t: float, frame: np.ndarray, small: np.ndarray):
        nonlocal ref, last_t
        h = phash(small)
        ref, last_t = small, t
        for s in saved:
            if hamming(h, s.phash) <= cfg.phash_max_distance:
                s.appearances.append(round(t, 3))
                return (s, t)
        slide = Slide(index=len(saved), time=round(t, 3), phash=h, frame=frame)
        slide.appearances.append(slide.time)
        saved.append(slide)
        return slide

    for t, frame in samples:
        small = prepare(frame, cfg)
        if ref is None:
            yield accept(t, frame, small)
            continue
        if pending is not None:
            p_t, p_frame, p_small = pending
            pending = None
            if ssim(p_small, small) >= cfg.ssim_threshold:  # stable -> keep the change
                yield accept(p_t, p_frame, p_small)
                continue
            # Still moving (mid-transition); fall through and treat this sample as a candidate.
        if t - last_t < cfg.min_gap_seconds:
            continue
        if ssim(ref, small) < cfg.ssim_threshold:
            if cfg.require_stable:
                pending = (t, frame, small)
            else:
                yield accept(t, frame, small)
    if pending is not None:  # change at the very end of the video
        yield accept(*pending)


# --- video IO -----------------------------------------------------------------------------


def iter_samples(
    video: Path, cfg: SlideSettings, duration: float | None = None
) -> Iterator[tuple[float, np.ndarray]]:
    """Stream ~sample_fps frames with timestamps from CAP_PROP_POS_MSEC (VFR-safe)."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise NoVideoStreamError(f"no readable video stream in {video.name}")
    step = 1.0 / cfg.sample_fps
    next_t = 0.0
    try:
        with make_progress() as progress:
            task = progress.add_task("slides", total=duration or None)
            while cap.grab():
                t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if t + 1e-6 < next_t:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    continue
                next_t = t + step
                if duration:
                    progress.update(task, completed=min(t, duration))
                    report.update("slides", t / duration)
                yield t, frame
    finally:
        cap.release()


class NoVideoStreamError(RuntimeError):
    pass


def nearest_chunk(t: float, chunks: list[dict[str, Any]]) -> int | None:
    """Chunk containing t (closest center if overlapping), else the nearest chunk."""
    if not chunks:
        return None
    containing = [c for c in chunks if c["start"] <= t <= c["end"]]
    pool = containing or chunks

    def dist(c):
        if containing:
            return abs((c["start"] + c["end"]) / 2 - t)
        return max(c["start"] - t, t - c["end"], 0)

    return int(min(pool, key=dist)["chunk_id"])


def link_chunks(slides: list[dict[str, Any]], chunks: list[dict[str, Any]]) -> list[dict]:
    return [{**s, "chunk_id": nearest_chunk(s["time"], chunks)} for s in slides]


def _write_snapshot(frame: np.ndarray, path: Path) -> None:
    h, w = frame.shape[:2]
    if w > SNAPSHOT_MAX_WIDTH:
        frame = cv2.resize(frame, (SNAPSHOT_MAX_WIDTH, round(h * SNAPSHOT_MAX_WIDTH / w)))
    # cv2.imwrite can't handle non-ASCII paths on Windows; encode in memory instead.
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError(f"could not encode snapshot {path.name}")
    path.write_bytes(buf.tobytes())


def extract_slides(
    video: Path, frames_dir: Path, cfg: SlideSettings, duration: float | None = None
) -> dict[str, Any]:
    tmp_dir = frames_dir.with_name(frames_dir.name + ".partial")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True)

    slides: dict[int, dict[str, Any]] = {}
    try:
        for event in detect_slides(iter_samples(video, cfg, duration), cfg):
            if isinstance(event, tuple):
                continue  # revisit; appearances already appended on the Slide
            name = f"slide_{event.index:04d}_{int(event.time):06d}s.jpg"
            _write_snapshot(event.frame, tmp_dir / name)
            event.frame = None
            slides[event.index] = {"file": name, "slide": event}
    except NoVideoStreamError as e:
        log.info("slides: %s (audio-only recording?); skipping", e)

    out = [
        {
            "index": i,
            "time": rec["slide"].time,
            "file": rec["file"],
            "phash": f"{rec['slide'].phash:016x}",
            "appearances": rec["slide"].appearances,
        }
        for i, rec in sorted(slides.items())
    ]
    shutil.rmtree(frames_dir, ignore_errors=True)
    tmp_dir.rename(frames_dir)
    log.info("slides: %d unique snapshots", len(out))
    return {"settings": cfg.model_dump(), "slides": out}
