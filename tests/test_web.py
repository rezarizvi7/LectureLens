"""Web API tests (FastAPI TestClient, fake models, no browser)."""

import sys
import time

import pytest
from fastapi.testclient import TestClient

from lecturelens import progress
from lecturelens.ingest import ingest
from lecturelens.web import api as web_api
from lecturelens.web.api import create_app
from lecturelens.web.jobs import JobManager


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


@pytest.fixture
def lecture(sample_video, settings):
    return ingest(sample_video, settings).video_id


def test_frontend_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "LectureLens" in r.text
    for path in ("/static/css/theme.css", "/static/css/app.css", "/static/js/app.js",
                 "/static/vendor/lucide.min.js"):  # fmt: skip
        assert client.get(path).status_code == 200, path


def test_empty_library(client):
    assert client.get("/api/lectures").json() == {"lectures": []}


@pytest.mark.ffmpeg
def test_library_card(client, lecture):
    (card,) = client.get("/api/lectures").json()["lectures"]
    assert card["id"] == lecture and card["status"] == "ready"
    assert card["title"] == "sample"
    assert card["counts"] == {"exam": 1, "speakers": 2, "slides": 3}
    assert card["thumbnail"].endswith(".jpg")
    assert card["duration"] == pytest.approx(24, abs=0.5)


@pytest.mark.ffmpeg
def test_lecture_detail_flags_exam_segments_and_names_speakers(client, lecture):
    d = client.get(f"/api/lectures/{lecture}").json()
    assert [s["name"] for s in d["speakers"]] == ["Lecturer", "Speaker 2"]
    exam = [s for s in d["segments"] if s["exam"]]
    assert len(exam) == 1 and "on the exam" in exam[0]["text"]
    assert d["segments"][-1]["speaker"] == "SPEAKER_01"  # the student's question
    assert len(d["slides"]) == 3 and d["media_url"]


@pytest.mark.ffmpeg
def test_media_supports_range_and_slides_are_served(client, lecture):
    d = client.get(f"/api/lectures/{lecture}").json()
    r = client.get(d["media_url"], headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and len(r.content) == 100
    img = client.get(d["slides"][0]["url"])
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"


@pytest.mark.ffmpeg
def test_rename_speaker_and_course_tag(client, lecture):
    r = client.put(f"/api/lectures/{lecture}/speakers/SPEAKER_00", json={"name": "Prof. Ada"})
    assert r.json()["speakers"][0]["name"] == "Prof. Ada"
    r = client.put(f"/api/lectures/{lecture}/speakers/SPEAKER_00", json={"name": ""})
    assert r.json()["speakers"][0]["name"] == "Lecturer"  # empty resets to the default
    assert client.patch(f"/api/lectures/{lecture}", json={"course": "CS 161"}).json() == {
        "course": "CS 161"
    }
    assert client.get("/api/lectures").json()["lectures"][0]["course"] == "CS 161"


@pytest.mark.ffmpeg
def test_search_groups_by_lecture_with_relevance(client, lecture):
    r = client.get("/api/search", params={"q": "what is the recurrence on the exam"}).json()
    assert "recurrence" in r["terms"] and "the" not in r["terms"]
    (group,) = r["groups"]
    assert group["lecture"] == {"id": lecture, "title": "sample"}
    top = group["results"][0]
    assert top["relevance"] in ("strong", "good", "related")
    assert set(top) == {"start", "end", "speakers", "snippet", "relevance"}


@pytest.mark.ffmpeg
def test_export_formats(client, lecture):
    txt = client.get(f"/api/lectures/{lecture}/export", params={"format": "txt"})
    assert txt.text.startswith("[0:00] Lecturer: Welcome back everyone.")
    assert "attachment" in txt.headers["content-disposition"]
    srt = client.get(f"/api/lectures/{lecture}/export", params={"format": "srt"}).text
    assert srt.startswith("1\n00:00:00,500 --> ")
    md = client.get(f"/api/lectures/{lecture}/export", params={"format": "md"}).text
    assert md.startswith("# sample")
    assert (
        client.get(f"/api/lectures/{lecture}/export", params={"format": "pdf"}).status_code == 400
    )


@pytest.mark.ffmpeg
def test_bad_ids_and_paths_are_rejected(client, lecture):
    assert client.get("/api/lectures/nope").status_code == 404
    assert client.get("/api/lectures/0123456789abcdef").status_code == 404
    assert client.get(f"/api/lectures/{lecture}/slides/..%2Fmanifest.json").status_code == 404
    assert client.get(f"/api/lectures/{lecture}/slides/slide_9999_000000s.jpg").status_code == 404
    bad = client.put(f"/api/lectures/{lecture}/speakers/../../x", json={"name": "x"})
    assert bad.status_code in (400, 404, 405)  # the client normalizes ../ into another route
    assert client.get("/api/search", params={"q": "x", "lecture": "x' OR 1"}).status_code == 400


def _quick_jobs(monkeypatch, code="print('ok')"):
    monkeypatch.setattr(JobManager, "_command", lambda self, job: [sys.executable, "-c", code])


def _wait(client, job_id, timeout=20):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "error"):
            return job
        time.sleep(0.1)
    raise AssertionError("job did not finish")


def test_ingest_path_job_lifecycle(client, tmp_path, monkeypatch):
    _quick_jobs(monkeypatch)
    video = tmp_path / "lec.mp4"
    video.write_bytes(b"fake video")
    job_id = client.post("/api/ingest/path", json={"path": f'"{video}"', "course": "BIO 1"}).json()[
        "job_id"
    ]
    job = _wait(client, job_id)
    assert job["status"] == "done" and job["percent"] == 100 and job["video_id"]


def test_failed_job_reports_a_readable_error(client, tmp_path, monkeypatch):
    _quick_jobs(monkeypatch, "import sys; print('ERROR   ffmpeg failed: bad input'); sys.exit(1)")
    video = tmp_path / "lec.mp4"
    video.write_bytes(b"x")
    job = _wait(client, client.post("/api/ingest/path", json={"path": str(video)}).json()["job_id"])
    assert job["status"] == "error" and "ffmpeg failed" in job["error"]


def test_ingest_path_missing_file(client, tmp_path):
    r = client.post("/api/ingest/path", json={"path": str(tmp_path / "nope.mp4")})
    assert r.status_code == 400 and "File not found" in r.json()["detail"]


def test_upload_streams_to_disk_and_starts_job(client, settings, monkeypatch):
    _quick_jobs(monkeypatch)
    files = {"file": ("week 3.mp4", b"0123456789", "video/mp4")}
    r = client.post("/api/ingest/upload", files=files, data={"diarize": "false"})
    assert r.status_code == 200
    saved = settings.data_dir / "uploads" / "week 3.mp4"
    assert saved.read_bytes() == b"0123456789"
    job = _wait(client, r.json()["job_id"])
    assert job["status"] == "done"
    bad = client.post("/api/ingest/upload", files={"file": ("notes.exe", b"x", "x/y")})
    assert bad.status_code == 400


def test_relevance_labels():
    assert web_api._relevance(1, 2) == "strong"
    assert web_api._relevance(2, None) == "good"
    assert web_api._relevance(None, 9) == "related"


def test_progress_overall_weights():
    assert progress.overall("audio", 0.0) == 0.0
    assert progress.overall("done", 1.0) == 1.0
    mid = progress.overall("transcribe", 0.5)
    assert 0 < mid < progress.overall("diarize", 0.0)
    # Skipping a stage re-normalizes the rest: without diarization, slides start at 55/75.
    assert progress.overall("slides", 0.0, {"diarize"}) == pytest.approx(55 / 75)
    assert progress.overall("alerts", 1.0, {"diarize", "slides"}) == pytest.approx(1.0)


def test_error_summary_prefers_the_exception_line():
    from lecturelens.web.jobs import summarize_error

    log = [
        "INFO     audio        running",
        "| > 106 |   os.replace(tmp, path)",
        "PermissionError: [WinError 5] Access is denied: 'alerts.json.tmp' ->",
    ]
    assert summarize_error(log, 1).startswith("PermissionError: [WinError 5]")
    assert (
        summarize_error(["ERROR    ffmpeg failed (exit 1)"], 1) == "ERROR    ffmpeg failed (exit 1)"
    )
    assert summarize_error(["all quiet"], 3) == "processing stopped (exit code 3)"


def test_atomic_write_retries_while_a_reader_holds_the_file(tmp_path, monkeypatch):
    import os

    from lecturelens import paths

    calls = {"n": 0}
    real_replace = os.replace

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError("[WinError 5] Access is denied")
        real_replace(src, dst)

    monkeypatch.setattr(paths.os, "replace", flaky)
    monkeypatch.setattr(paths, "REPLACE_BACKOFF_SECONDS", 0)
    paths.write_json_atomic(tmp_path / "x.json", {"ok": True})
    assert paths.read_json(tmp_path / "x.json") == {"ok": True} and calls["n"] == 3
