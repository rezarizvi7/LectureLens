import json

from lecturelens.library import library, load_info
from lecturelens.paths import VideoPaths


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
