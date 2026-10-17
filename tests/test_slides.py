import cv2
import numpy as np
import pytest

from lecturelens.config import SlideSettings
from lecturelens.stages.slides import (
    Slide,
    detect_slides,
    extract_slides,
    hamming,
    link_chunks,
    nearest_chunk,
    phash,
    prepare,
    ssim,
)

H, W = 240, 320
CFG = SlideSettings(downscale_width=160, min_gap_seconds=5.0, require_stable=True)


def slide(box=(20, 20, 140, 100), color=(0, 0, 0), stripes=False):
    img = np.full((H, W, 3), 255, np.uint8)
    x0, y0, x1, y1 = box
    cv2.rectangle(img, (x0, y0), (x1, y1), color, thickness=-1)
    if stripes:
        img[::20] = 0
    return img


A = slide((20, 20, 140, 100))
B = slide((170, 130, 300, 220), color=(128, 0, 0))
C = slide((0, 0, 1, 1), stripes=True)


def stream(*segments, fps=1.0):
    """segments: (frame, seconds) or (callable(t) -> frame, seconds)."""
    t = 0.0
    for frame, seconds in segments:
        for _ in range(int(seconds * fps)):
            yield t, frame(t) if callable(frame) else frame
            t += 1.0 / fps


def new_slides(events):
    return [e for e in events if isinstance(e, Slide)]


# --- image math ---------------------------------------------------------------


def test_ssim_properties():
    ga, gb = prepare(A, CFG), prepare(B, CFG)
    assert ssim(ga, ga) == pytest.approx(1.0)
    assert ssim(ga, gb) < CFG.ssim_threshold
    noise = np.clip(ga.astype(int) + np.random.default_rng(0).integers(-3, 4, ga.shape), 0, 255)
    assert ssim(ga, noise.astype(np.uint8)) > 0.9


def test_phash_distances():
    ga, gb = prepare(A, CFG), prepare(B, CFG)
    assert hamming(phash(ga), phash(ga)) == 0
    noisy = np.clip(ga.astype(int) + np.random.default_rng(1).integers(-4, 5, ga.shape), 0, 255)
    assert hamming(phash(ga), phash(noisy.astype(np.uint8))) <= CFG.phash_max_distance
    assert hamming(phash(ga), phash(gb)) > CFG.phash_max_distance


def test_prepare_crops_grays_and_downscales():
    cfg = CFG.model_copy(update={"crop": (0.0, 0.0, 0.5, 1.0)})
    out = prepare(A, cfg)
    assert out.ndim == 2
    assert out.shape == (240, 160)  # cropped to 160 px wide, already <= downscale_width


# --- detection ------------------------------------------------------------------


def test_static_video_saves_one_slide():
    events = list(detect_slides(stream((A, 30)), CFG))
    assert len(new_slides(events)) == 1


def test_three_slides_detected_at_change_times():
    events = new_slides(detect_slides(stream((A, 10), (B, 10), (C, 10)), CFG))
    assert [e.time for e in events] == [0.0, 10.0, 20.0]
    assert all(e.frame is not None for e in events)


def test_slow_drift_triggers_against_last_saved_frame():
    # A box creeps 3 px/s; any two consecutive frames are nearly identical.
    def drifting(t):
        x = 20 + int(3 * t)
        return slide((x, 60, x + 80, 160))

    frames = [prepare(drifting(t), CFG) for t in range(60)]
    consecutive = min(ssim(a, b) for a, b in zip(frames, frames[1:], strict=False))
    assert consecutive >= CFG.ssim_threshold, "frame-to-frame diff alone would never trigger"
    saved = new_slides(detect_slides(stream((drifting, 60)), CFG))
    assert len(saved) >= 2


def test_debounce_respects_min_gap():
    def flicker(t):
        return A if int(t) // 2 % 2 == 0 else B

    cfg = CFG.model_copy(update={"require_stable": False})
    events = list(detect_slides(stream((flicker, 40)), cfg))
    times = [e.time if isinstance(e, Slide) else e[1] for e in events]
    assert all(b - a >= cfg.min_gap_seconds for a, b in zip(times, times[1:], strict=False))


def test_revisit_is_deduped_and_recorded():
    events = list(detect_slides(stream((A, 10), (B, 10), (A, 10)), CFG))
    saved = new_slides(events)
    assert len(saved) == 2
    assert saved[0].appearances == [0.0, 20.0]
    assert [e for e in events if isinstance(e, tuple)][0][1] == 20.0


def test_crop_ignores_webcam_region():
    rng = np.random.default_rng(2)

    def zoom_layout(t):
        img = A.copy()
        img[:, 240:] = rng.integers(0, 256, (H, 80, 3), dtype=np.uint8)  # moving webcam tile
        return img

    # Without a crop the webcam noise keeps triggering change events (pHash then folds them
    # into "revisits" of the same slide); with the crop nothing fires after the first save.
    no_crop = list(detect_slides(stream((zoom_layout, 40)), CFG))
    cropped_cfg = CFG.model_copy(update={"crop": (0.0, 0.0, 0.75, 1.0)})
    cropped = list(detect_slides(stream((zoom_layout, 40)), cropped_cfg))
    assert len(no_crop) > 1
    assert len(cropped) == 1 and isinstance(cropped[0], Slide)


def test_mid_transition_frame_is_not_saved():
    blend = cv2.addWeighted(A, 0.5, B, 0.5, 0)
    saved = new_slides(detect_slides(stream((A, 6), (blend, 1), (B, 8)), CFG))
    assert len(saved) == 2
    assert saved[1].time == 7.0
    assert np.array_equal(saved[1].frame, B)


def test_change_on_last_sample_is_kept():
    saved = new_slides(detect_slides(stream((A, 8), (B, 1)), CFG))
    assert len(saved) == 2


# --- chunk linking ----------------------------------------------------------------

CHUNKS = [
    {"chunk_id": 0, "start": 0.0, "end": 50.0},
    {"chunk_id": 1, "start": 45.0, "end": 100.0},
    {"chunk_id": 2, "start": 120.0, "end": 170.0},
]


@pytest.mark.parametrize(
    ("t", "expected"),
    [(10, 0), (47, 0), (49, 1), (110, 1), (115, 2), (500, 2)],
)
def test_nearest_chunk(t, expected):
    assert nearest_chunk(t, CHUNKS) == expected


def test_link_chunks_and_empty():
    assert link_chunks([{"time": 130.0}], CHUNKS)[0]["chunk_id"] == 2
    assert nearest_chunk(5.0, []) is None


# --- real video -------------------------------------------------------------------


@pytest.mark.ffmpeg
def test_extract_slides_from_video(sample_video, slide_seconds, tmp_path, settings):
    frames = tmp_path / "frames"
    result = extract_slides(sample_video, frames, settings.slides, duration=24.0)
    times = [s["time"] for s in result["slides"]]
    assert len(times) == 3
    for got, want in zip(times, (0, slide_seconds, 2 * slide_seconds), strict=True):
        assert abs(got - want) <= 1.1
    for s in result["slides"]:
        img = cv2.imdecode(np.fromfile(frames / s["file"], np.uint8), cv2.IMREAD_COLOR)
        assert img is not None and img.shape[1] == 320
    assert not frames.with_name("frames.partial").exists()


@pytest.mark.ffmpeg
def test_audio_only_file_yields_no_slides(tmp_path, settings):
    import subprocess

    wav = tmp_path / "tone.wav"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=d=2", str(wav)],
        check=True,
    )
    result = extract_slides(wav, tmp_path / "frames", settings.slides)
    assert result["slides"] == []
    assert (tmp_path / "frames").is_dir()
