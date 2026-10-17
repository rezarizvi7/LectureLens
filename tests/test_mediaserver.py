import urllib.error
import urllib.request

import pytest

from lecturelens.mediaserver import MediaServer, parse_range


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("bytes=0-9", (0, 9)),
        ("bytes=10-", (10, 99)),
        ("bytes=-10", (90, 99)),
        ("bytes=50-500", (50, 99)),
        ("bytes=200-300", None),
        ("bytes=-", None),
        ("items=0-1", None),
        (None, None),
    ],
)
def test_parse_range(header, expected):
    assert parse_range(header, 100) == expected


@pytest.fixture
def server():
    s = MediaServer()
    yield s
    s.close()


def _get(url, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=5) as r:
        return r.status, dict(r.headers), r.read()


def test_serves_full_file_and_ranges(server, tmp_path):
    f = tmp_path / "lecture.mp4"
    f.write_bytes(bytes(range(256)) * 4)
    url = server.register(f)
    assert url.startswith("http://127.0.0.1:") and url.endswith(".mp4")

    status, headers, body = _get(url)
    assert status == 200 and len(body) == 1024
    assert headers["Accept-Ranges"] == "bytes"
    assert headers["Content-Type"] == "video/mp4"

    status, headers, body = _get(url, {"Range": "bytes=256-511"})
    assert status == 206
    assert headers["Content-Range"] == "bytes 256-511/1024"
    assert body == bytes(range(256))


def test_unregistered_and_unsatisfiable(server, tmp_path):
    f = tmp_path / "a.mp4"
    f.write_bytes(b"x" * 10)
    url = server.register(f)
    base = url.rsplit("/", 1)[0]
    with pytest.raises(urllib.error.HTTPError) as e:
        _get(base + "/0123456789abcdef0123.mp4")
    assert e.value.code == 404
    with pytest.raises(urllib.error.HTTPError) as e:
        _get(base + "/../../etc/passwd")
    assert e.value.code == 404
    with pytest.raises(urllib.error.HTTPError) as e:
        _get(url, {"Range": "bytes=50-60"})
    assert e.value.code == 416
