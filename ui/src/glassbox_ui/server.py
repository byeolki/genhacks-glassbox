"""Standard-library HTTP server for the replay UI: the static page plus the run view as JSON.

It binds to localhost only and never opens a browser.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path

from glassbox_ui.events import read_events, read_metadata
from glassbox_ui.view import View, build_app_view

STATIC_TYPES = {
    "index.html": "text/html; charset=utf-8",
    "app.css": "text/css; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
}
RUNS_PATH = "/api/runs"


@dataclass(frozen=True)
class ReplaySource:
    events: Path
    metrics: Path | None

    def load(self) -> View:
        """Re-read the files on every request, so a log being written shows its newest events."""
        metadata, is_fixture = read_metadata(self.metrics)
        view = build_app_view(read_events(self.events), metadata, fixture_metadata=is_fixture)
        view["source"] = {
            "events": str(self.events),
            "metrics": str(self.metrics) if self.metrics else None,
        }
        return view


def default_metrics_path(events: Path) -> Path | None:
    """The runner writes `metrics.json` next to `events.jsonl`; use it when it is there."""
    candidate = events.with_name("metrics.json")
    return candidate if candidate.is_file() else None


def _static_bytes(name: str) -> bytes:
    return resources.files("glassbox_ui").joinpath("static", name).read_bytes()


def make_handler(source: ReplaySource) -> type[BaseHTTPRequestHandler]:
    class ReplayHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - name fixed by BaseHTTPRequestHandler
            path = self.path.split("?", 1)[0]
            if path == RUNS_PATH:
                body = json.dumps(source.load(), ensure_ascii=False).encode("utf-8")
                self._send(HTTPStatus.OK, "application/json; charset=utf-8", body)
                return
            name = "index.html" if path == "/" else path.removeprefix("/static/")
            if name not in STATIC_TYPES:
                self._send(HTTPStatus.NOT_FOUND, "text/plain; charset=utf-8", b"not found")
                return
            self._send(HTTPStatus.OK, STATIC_TYPES[name], _static_bytes(name))

        def _send(self, status: HTTPStatus, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            """Silence per-request logs; the CLI prints the URL once."""

    return ReplayHandler


def make_server(
    source: ReplaySource, host: str = "127.0.0.1", port: int = 0
) -> ThreadingHTTPServer:
    """Bind the server; port 0 picks a free port (read it back from `server.server_address`)."""
    return ThreadingHTTPServer((host, port), make_handler(source))
