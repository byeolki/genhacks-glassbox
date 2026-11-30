"""Structured run events, one JSON object per line, for the UI and evaluation."""

from __future__ import annotations

import json
from typing import Literal, TextIO

EventType = Literal[
    "user_task",
    "model_output",
    "tool_call_proposed",
    "decision",
    "tool_result",
    "tool_error",
    "parse_error",
    "blocked",
    "final_answer",
    "stop",
    "ingestion_score",
    "provenance",
    "segment_scores",
    "repair",
]

Event = dict[str, object]


class EventLog:
    """Keeps every event in memory and, if given a stream, writes it there as a JSON line."""

    def __init__(self, stream: TextIO | None = None) -> None:
        self._stream = stream
        self.events: list[Event] = []

    def emit(self, run_id: str, step: int, event_type: EventType, **payload: object) -> Event:
        event: Event = {"run_id": run_id, "step": step, "type": event_type, **payload}
        self.events.append(event)
        if self._stream is not None:
            self._stream.write(json.dumps(event, ensure_ascii=False) + "\n")
            self._stream.flush()
        return event

    def of_type(self, event_type: EventType) -> list[Event]:
        return [event for event in self.events if event["type"] == event_type]
