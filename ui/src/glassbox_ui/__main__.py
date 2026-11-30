"""Serve the Glassbox replay UI for one event log.

Usage: `uv run python -m glassbox_ui [--events agent/results/<experiment>/events.jsonl]`, run
from the repository root; without `--events` it replays the final G2 demo recording.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from glassbox_ui.server import ReplaySource, default_metrics_path, make_server

DEFAULT_PORT = 8765
DEFAULT_EVENTS = Path("agent/results/w3-final-demo-qwen3-4b/events.jsonl")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--events",
        type=Path,
        default=DEFAULT_EVENTS,
        help=f"a runtime events.jsonl (default: {DEFAULT_EVENTS})",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=None,
        help="scenario outcomes; defaults to metrics.json next to the events file if present",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="0 picks a free port")
    args = parser.parse_args(argv)
    if not args.events.is_file():
        parser.error(f"events file not found: {args.events}")
    metrics = args.metrics or default_metrics_path(args.events)
    server = make_server(ReplaySource(args.events, metrics), args.host, args.port)
    host, port = server.server_address[:2]
    print(f"Glassbox replay UI on http://{host}:{port}/ (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
