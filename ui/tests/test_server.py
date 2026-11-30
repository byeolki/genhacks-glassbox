import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest

from glassbox_ui.server import ReplaySource, default_metrics_path, make_server

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def base_url() -> Iterator[str]:
    events = FIXTURES / "events.jsonl"
    server = make_server(ReplaySource(events, default_metrics_path(events)), port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _get(url: str) -> tuple[int, str, bytes]:
    with urllib.request.urlopen(url, timeout=5) as response:
        return response.status, response.headers["Content-Type"], response.read()


def test_serves_index_and_static_assets(base_url: str) -> None:
    status, content_type, body = _get(f"{base_url}/")
    assert status == 200 and content_type.startswith("text/html")
    assert b"/static/app.js" in body
    for name in ("app.js", "app.css"):
        assert _get(f"{base_url}/static/{name}")[0] == 200


def test_serves_the_run_view_as_json(base_url: str) -> None:
    status, content_type, body = _get(f"{base_url}/api/runs")
    assert status == 200 and content_type.startswith("application/json")
    app = json.loads(body)
    assert len(app["scenarios"]) == 3
    assert app["source"]["metrics"].endswith("metrics.json")


def test_unknown_paths_are_404(base_url: str) -> None:
    with pytest.raises(urllib.error.HTTPError) as error:
        _get(f"{base_url}/static/../pyproject.toml")
    assert error.value.code == 404


def test_default_metrics_path_is_none_without_sibling(tmp_path: Path) -> None:
    events = tmp_path / "events.jsonl"
    events.write_text("", encoding="utf-8")
    assert default_metrics_path(events) is None
