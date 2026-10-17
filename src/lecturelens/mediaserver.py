"""Tiny localhost video server with HTTP Range support.

Streamlit's st.video(path) reads the entire file into memory, which a 1-2 GB lecture
can't afford on a 4 GB laptop. Instead we serve registered files from 127.0.0.1 and
give st.video a URL; Range requests let the browser seek without downloading it all.
Only files explicitly registered are served (opaque ids, no path traversal).
"""

from __future__ import annotations

import hashlib
import logging
import mimetypes
import re
import shutil
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

log = logging.getLogger(__name__)

COPY_CHUNK = 1 << 16
RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)$")


class MediaServer:
    def __init__(self, host: str = "127.0.0.1", port: int = 0):
        self._files: dict[str, Path] = {}
        self._lock = threading.Lock()
        handler = _make_handler(self)
        self.httpd = ThreadingHTTPServer((host, port), handler)
        self.httpd.daemon_threads = True
        self.host, self.port = self.httpd.server_address[:2]
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()
        log.info("media server on http://%s:%d", self.host, self.port)

    def register(self, path: Path) -> str:
        path = Path(path).resolve()
        file_id = hashlib.sha256(str(path).encode()).hexdigest()[:20]
        with self._lock:
            self._files[file_id] = path
        return f"http://{self.host}:{self.port}/media/{file_id}{path.suffix.lower()}"

    def lookup(self, file_id: str) -> Path | None:
        with self._lock:
            return self._files.get(file_id)

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def parse_range(header: str | None, size: int) -> tuple[int, int] | None:
    """'bytes=a-b' -> inclusive (start, end) clamped to the file, or None if unusable."""
    if not header:
        return None
    m = RANGE_RE.match(header.strip())
    if not m or (not m.group(1) and not m.group(2)):
        return None
    if m.group(1):
        start = int(m.group(1))
        end = int(m.group(2)) if m.group(2) else size - 1
    else:  # suffix range: last N bytes
        start = max(size - int(m.group(2)), 0)
        end = size - 1
    end = min(end, size - 1)
    if start > end or start >= size:
        return None
    return start, end


def _make_handler(server: MediaServer):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # route to logging, not stderr
            log.debug("media: " + fmt, *args)

        def do_HEAD(self):  # noqa: N802 - http.server naming
            self._serve(head=True)

        def do_GET(self):  # noqa: N802
            self._serve(head=False)

        def _serve(self, head: bool):
            m = re.match(r"^/media/([0-9a-f]{20})(\.[\w]+)?$", self.path.split("?")[0])
            path = server.lookup(m.group(1)) if m else None
            if path is None or not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            size = path.stat().st_size
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            rng = parse_range(self.headers.get("Range"), size)
            if self.headers.get("Range") and rng is None:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            start, end = rng if rng else (0, size - 1)
            length = end - start + 1
            self.send_response(HTTPStatus.PARTIAL_CONTENT if rng else HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            self.send_header("Access-Control-Allow-Origin", "*")
            if rng:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if head:
                return
            try:
                with path.open("rb") as f:
                    f.seek(start)
                    remaining = length
                    while remaining > 0:
                        block = f.read(min(COPY_CHUNK, remaining))
                        if not block:
                            break
                        self.wfile.write(block)
                        remaining -= len(block)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # the browser cancels range requests while seeking; that's normal

    return Handler


def copy_upload(fileobj, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".partial")
    with tmp.open("wb") as out:
        shutil.copyfileobj(fileobj, out, COPY_CHUNK)
    tmp.replace(dest)
    return dest
