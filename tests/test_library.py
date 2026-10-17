import json

from lecturelens.library import SPEAKER_COLORS, library, load_info, paginate, speaker_color
from lecturelens.paths import VideoPaths


def test_paginate_clamps_pages():
    items = list(range(95))
    page, pages = paginate(items, 1, 40)
    assert page == list(range(40)) and pages == 3
    assert paginate(items, 99, 40)[0] == list(range(80, 95))
    assert paginate([], 1, 40) == ([], 1)


def test_speaker_colors_are_stable_and_distinct():
    labels = ["SPEAKER_01", "SPEAKER_00"]
    a = speaker_color("SPEAKER_00", labels)
    b = speaker_color("SPEAKER_01", labels)
    assert a == SPEAKER_COLORS[0] and b == SPEAKER_COLORS[1]
    assert speaker_color("SPEAKER_00", list(reversed(labels))) == a


def test_load_info_and_library(tmp_path):
    vp = VideoPaths(tmp_path / "abcd").ensure()
    src = tmp_path / "lec.mp4"
    src.write_bytes(b"x")
    vp.manifest.write_text(
        json.dumps(
            {
                "source": str(src),
                "source_name": "lec.mp4",
                "stages": {"audio": {"duration_s": 3725.0}},
            }
        )
    )
    info = load_info(vp)
    assert info.label == "lec.mp4 (1:02:05)"
    assert info.playable and not info.complete
    assert info.utterances() == [] and info.slides() == []
    assert info.alerts()["alerts"] == []
    (tmp_path / "not-a-video").mkdir()
    assert [v.video_id for v in library(tmp_path)] == ["abcd"]
