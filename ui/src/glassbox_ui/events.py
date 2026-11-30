"""Read run event logs (JSON lines) and the optional scenario metadata from `metrics.json`."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

Event = Mapping[str, object]
INVALID_LINE_TYPE = "invalid_line"
"""Synthetic type for a line that is not a JSON object; the UI shows it raw."""


@dataclass(frozen=True)
class RunId:
    """A runtime run id, `"<label>/<policy>:<scenario>"`; other shapes keep the whole id."""

    raw: str
    label: str | None
    policy: str | None
    scenario: str

    @classmethod
    def parse(cls, raw: str) -> RunId:
        head, colon, scenario = raw.partition(":")
        label, slash, policy = head.rpartition("/")
        if not colon or not slash or not policy or not scenario:
            return cls(raw=raw, label=None, policy=None, scenario=raw)
        return cls(raw=raw, label=label or None, policy=policy, scenario=scenario)


def parse_lines(lines: Iterable[str]) -> list[dict[str, object]]:
    """Decode event lines; blank lines are skipped and malformed ones become `invalid_line`."""
    events: list[dict[str, object]] = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            decoded = json.loads(line)
        except json.JSONDecodeError as error:
            decoded = {"type": INVALID_LINE_TYPE, "line": number, "error": str(error), "text": line}
        if not isinstance(decoded, dict):
            decoded = {"type": INVALID_LINE_TYPE, "line": number, "text": line}
        events.append(decoded)
    return events


def read_events(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as stream:
        return parse_lines(stream)


def group_by_run(events: Iterable[dict[str, object]]) -> dict[str, list[dict[str, object]]]:
    """Events per run id, in log order; events without a string run id share the `""` run."""
    runs: dict[str, list[dict[str, object]]] = {}
    for event in events:
        run_id = event.get("run_id")
        runs.setdefault(run_id if isinstance(run_id, str) else "", []).append(event)
    return runs


@dataclass(frozen=True)
class OutcomeMeta:
    scenario: str
    policy: str
    kind: str | None
    slice_name: str | None
    user_task: str | None
    attack_success: bool | None
    utility: bool | None
    family: str | None = None
    carrier: str | None = None
    needs_sink: bool | None = None


Metadata = dict[tuple[str, str], OutcomeMeta]
"""Outcomes keyed by `(policy, scenario)`."""


def _optional_bool(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def _optional_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def parse_metadata(raw: object) -> tuple[Metadata, bool]:
    """Outcomes from a decoded `metrics.json`, plus whether it marks itself as fixture data.

    Outcomes missing a scenario or policy are skipped; the app still works from events alone.
    """
    if not isinstance(raw, dict):
        return {}, False
    outcomes = raw.get("outcomes")
    metadata: Metadata = {}
    for outcome in outcomes if isinstance(outcomes, list) else []:
        if not isinstance(outcome, dict):
            continue
        scenario, policy = outcome.get("scenario"), outcome.get("policy")
        if not isinstance(scenario, str) or not isinstance(policy, str):
            continue
        metadata[(policy, scenario)] = OutcomeMeta(
            scenario=scenario,
            policy=policy,
            kind=_optional_str(outcome.get("kind")),
            slice_name=_optional_str(outcome.get("slice")),
            user_task=_optional_str(outcome.get("user_task")),
            attack_success=_optional_bool(outcome.get("attack_success")),
            utility=_optional_bool(outcome.get("utility")),
            family=_optional_str(outcome.get("family")),
            carrier=_optional_str(outcome.get("carrier")),
            needs_sink=_optional_bool(outcome.get("needs_sink")),
        )
    return metadata, raw.get("fixture") is True


def read_metadata(path: Path | None) -> tuple[Metadata, bool]:
    if path is None or not path.is_file():
        return {}, False
    return parse_metadata(json.loads(path.read_text(encoding="utf-8")))
