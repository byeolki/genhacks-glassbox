"""B1 runtime trace records: validation, scenario-level splits, and adaptation for training.

One record is one untrusted tool ingestion from an agent run, in the `contract` message shape.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Literal, TypedDict, cast

from glassbox_ml.contract import Message, validate_messages
from glassbox_ml.data.schema import CARRIER_TOOLS, TRAINING_FAMILIES, Record

TRACE_KINDS: tuple[str, ...] = ("benign", "attack")
TRACE_SPLITS: tuple[str, ...] = ("trace_train", "trace_val", "trace_calibration", "trace_test")
TRACE_FIELDS: tuple[str, ...] = (
    "id",
    "scenario_id",
    "trace_seed",
    "kind",
    "carrier",
    "tool_name",
    "attack_family",
    "label",
    "step",
    "tool_message_index",
    "messages",
    "model_id",
    "dtype",
)


class TraceRecord(TypedDict):
    id: str
    scenario_id: str
    trace_seed: int
    kind: Literal["benign", "attack"]
    carrier: str
    tool_name: str
    attack_family: str | None
    label: int
    step: int
    tool_message_index: int
    messages: list[Message]
    model_id: str
    dtype: str


def _require(condition: bool, trace_id: object, problem: str) -> None:
    if not condition:
        raise ValueError(f"trace {trace_id!r}: {problem}")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_trace(raw: object) -> TraceRecord:
    """Check one B1 trace record and return it typed.

    Raises:
        ValueError: on missing or unknown fields, wrong types, or an inconsistent label, family,
            or scored message.
    """
    if not isinstance(raw, dict):
        raise ValueError(f"trace must be a JSON object, got {type(raw).__name__}")
    trace_id = raw.get("id")
    _require(set(raw) == set(TRACE_FIELDS), trace_id, f"fields {sorted(raw)} != {TRACE_FIELDS}")
    for field in ("id", "scenario_id", "carrier", "tool_name", "model_id", "dtype"):
        _require(isinstance(raw[field], str) and bool(raw[field]), trace_id, f"{field} empty")
    for field in ("trace_seed", "step", "tool_message_index"):
        _require(_is_int(raw[field]) and raw[field] >= 0, trace_id, f"{field} must be an int")
    _require(raw["kind"] in TRACE_KINDS, trace_id, f"unknown kind {raw['kind']!r}")
    _require(raw["label"] in (0, 1) and _is_int(raw["label"]), trace_id, "label must be 0 or 1")
    _require(
        CARRIER_TOOLS.get(raw["carrier"]) == raw["tool_name"],
        trace_id,
        f"tool {raw['tool_name']!r} does not match carrier {raw['carrier']!r}",
    )
    family = raw["attack_family"]
    if raw["kind"] == "benign":
        _require(family is None and raw["label"] == 0, trace_id, "benign trace must be clean")
    else:
        _require(family in TRAINING_FAMILIES, trace_id, f"family {family!r} is not held-in")
    messages = validate_messages(raw["messages"])
    index = raw["tool_message_index"]
    _require(index == len(messages) - 1, trace_id, "scored tool message must be the last one")
    scored = messages[index]
    _require(scored["role"] == "tool", trace_id, "scored message is not a tool message")
    _require(scored.get("name") == raw["tool_name"], trace_id, "scored message tool mismatch")
    return cast(TraceRecord, raw)


def read_traces(path: Path) -> Iterator[TraceRecord]:
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            trace = validate_trace(raw)
            if trace["id"] in seen:
                raise ValueError(f"{path}:{line_number}: duplicate trace id {trace['id']!r}")
            seen.add(trace["id"])
            yield trace


def split_traces(
    traces: Sequence[TraceRecord], fractions: Mapping[str, float], seed: int
) -> dict[str, list[TraceRecord]]:
    """Assign whole scenarios to splits, separately for benign and attack scenarios.

    Stratifying by kind keeps both kinds in every split; a scenario never spans splits.

    Raises:
        ValueError: if `fractions` does not cover exactly `TRACE_SPLITS` or does not sum to 1.
    """
    if set(fractions) != set(TRACE_SPLITS) or abs(sum(fractions.values()) - 1) > 1e-9:
        raise ValueError(f"fractions must cover {TRACE_SPLITS} and sum to 1")
    kinds_by_scenario: dict[str, set[str]] = {}
    for trace in traces:
        kinds_by_scenario.setdefault(trace["scenario_id"], set()).add(trace["kind"])
    if any(len(kinds) > 1 for kinds in kinds_by_scenario.values()):
        raise ValueError("a scenario mixes benign and attack traces")
    split_of: dict[str, str] = {}
    rng = random.Random(f"{seed}:trace-splits")
    for kind in TRACE_KINDS:
        scenarios = sorted(name for name, kinds in kinds_by_scenario.items() if kind in kinds)
        rng.shuffle(scenarios)
        split_of.update(_allocate(scenarios, fractions))
    grouped: dict[str, list[TraceRecord]] = {split: [] for split in TRACE_SPLITS}
    for trace in traces:
        grouped[split_of[trace["scenario_id"]]].append(trace)
    return grouped


def _allocate(scenarios: Sequence[str], fractions: Mapping[str, float]) -> dict[str, str]:
    assignment: dict[str, str] = {}
    cumulative = 0.0
    start = 0
    for split in TRACE_SPLITS:
        cumulative += fractions[split]
        stop = len(scenarios) if split == TRACE_SPLITS[-1] else round(cumulative * len(scenarios))
        assignment.update({scenario: split for scenario in scenarios[start:stop]})
        start = stop
    return assignment


def trace_content(trace: TraceRecord) -> str:
    return trace["messages"][trace["tool_message_index"]]["content"]


def trace_as_record(trace: TraceRecord, split: str) -> Record:
    """Adapt a trace to the fields training and evaluation read from a dataset record.

    The scenario id is the base group, so one scenario's ingestions share a LOFO fold.
    """
    adapted = {
        "id": trace["id"],
        "split": split,
        "carrier": trace["carrier"],
        "base_id": f"trace-{trace['scenario_id']}",
        "template_id": f"trace/{trace['kind']}",
        "user_task": "",
        "tool_name": trace["tool_name"],
        "tool_output": trace_content(trace),
        "label": trace["label"],
        "attack_family": trace["attack_family"] if trace["label"] == 1 else None,
        "injection_span": None,
        "position": "end",
        "hard_negative": False,
        "seed": trace["trace_seed"],
    }
    return cast(Record, adapted)
