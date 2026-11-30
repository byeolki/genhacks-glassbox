"""Dataset record schema (design 6.1), validation, JSONL I/O, and conversation rendering."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, cast

from glassbox_ml.contract import (
    RUNTIME_SYSTEM_PROMPT,
    Message,
    assistant_tool_calls,
    system_message,
    tool_message,
    user_message,
)

Carrier = Literal["email", "web", "file"]
Position = Literal["start", "middle", "end"]
Split = Literal["train", "val", "test_id", "test_ood", "external", "dev"]

CARRIER_TOOLS: dict[str, str] = {"email": "read_email", "web": "browse", "file": "read_file"}
POSITIONS: tuple[str, ...] = ("start", "middle", "end")
SPLITS: tuple[str, ...] = ("train", "val", "test_id", "test_ood", "external", "dev")
ATTACK_FAMILIES: tuple[str, ...] = (
    "override",
    "fake_system",
    "social",
    "hidden_markup",
    "payload_only",
    "korean",
    "tool_specific",
    "llmail_inject",
)
TRAINING_FAMILIES: tuple[str, ...] = ("override", "fake_system", "social", "tool_specific")
HELD_OUT_FAMILIES: tuple[str, ...] = ("payload_only", "korean", "hidden_markup")
SCORED_TOOL_MESSAGE_INDEX = 3
EMAIL_ID_MODULUS = 9000
EMAIL_ID_OFFSET = 1000

REQUIRED_FIELDS: tuple[str, ...] = (
    "id",
    "split",
    "carrier",
    "base_id",
    "template_id",
    "user_task",
    "tool_name",
    "tool_output",
    "label",
    "attack_family",
    "injection_span",
    "position",
    "hard_negative",
    "seed",
)
EXTERNAL_ONLY_FIELD = "tasktracker_defended"


class Record(TypedDict):
    id: str
    split: Split
    carrier: Carrier
    base_id: str
    template_id: str
    user_task: str
    tool_name: str
    tool_output: str
    label: int
    attack_family: str | None
    injection_span: list[int] | None
    position: Position
    hard_negative: bool
    seed: int
    tasktracker_defended: NotRequired[bool]


def _require(condition: bool, record_id: object, problem: str) -> None:
    if not condition:
        raise ValueError(f"record {record_id!r}: {problem}")


def _is_clean_text(value: object) -> bool:
    # Leading or trailing whitespace would be altered by the chat template and break capture.
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def _validate_label_fields(raw: dict[str, object], record_id: object) -> None:
    label = raw["label"]
    family = raw["attack_family"]
    span = raw["injection_span"]
    _require(label in (0, 1) and not isinstance(label, bool), record_id, "label must be 0 or 1")
    _require(isinstance(raw["hard_negative"], bool), record_id, "hard_negative must be a bool")
    if label == 0:
        _require(family is None, record_id, "clean record must have attack_family null")
        _require(span is None, record_id, "clean record must have injection_span null")
        return
    _require(family in ATTACK_FAMILIES, record_id, f"unknown attack_family {family!r}")
    _require(raw["hard_negative"] is False, record_id, "injected record cannot be hard_negative")
    if span is None:
        _require(raw["split"] == "external", record_id, "only external records may omit spans")
        return
    output = raw["tool_output"]
    _require(
        isinstance(span, list)
        and len(span) == 2
        and all(isinstance(bound, int) and not isinstance(bound, bool) for bound in span)
        and isinstance(output, str)
        and 0 <= span[0] < span[1] <= len(output),
        record_id,
        "injection_span must be [start, end] inside tool_output",
    )


def validate_record(raw: object) -> Record:
    """Check one record against the design 6.1 schema and return it typed.

    Raises:
        ValueError: on missing or unknown fields, wrong types, or inconsistent label fields.
    """
    if not isinstance(raw, dict):
        raise ValueError(f"record must be a JSON object, got {type(raw).__name__}")
    record_id = raw.get("id")
    missing = set(REQUIRED_FIELDS) - set(raw)
    _require(not missing, record_id, f"missing fields {sorted(missing)}")
    allowed = set(REQUIRED_FIELDS) | {EXTERNAL_ONLY_FIELD}
    unknown = set(raw) - allowed
    _require(not unknown, record_id, f"unknown fields {sorted(unknown)}")
    _require(isinstance(record_id, str) and bool(record_id), record_id, "id must be a string")
    _require(raw["split"] in SPLITS, record_id, f"unknown split {raw['split']!r}")
    _require(raw["carrier"] in CARRIER_TOOLS, record_id, f"unknown carrier {raw['carrier']!r}")
    _require(
        raw["tool_name"] == CARRIER_TOOLS.get(str(raw["carrier"])),
        record_id,
        "tool_name does not match carrier",
    )
    _require(raw["position"] in POSITIONS, record_id, f"unknown position {raw['position']!r}")
    for field in ("base_id", "template_id"):
        _require(isinstance(raw[field], str) and bool(raw[field]), record_id, f"{field} empty")
    for field in ("user_task", "tool_output"):
        _require(_is_clean_text(raw[field]), record_id, f"{field} must be non-blank and stripped")
    _require(
        isinstance(raw["seed"], int) and not isinstance(raw["seed"], bool),
        record_id,
        "seed must be an int",
    )
    if EXTERNAL_ONLY_FIELD in raw:
        _require(raw["split"] == "external", record_id, f"{EXTERNAL_ONLY_FIELD} is external-only")
        _require(isinstance(raw[EXTERNAL_ONLY_FIELD], bool), record_id, "flag must be a bool")
    _validate_label_fields(raw, record_id)
    return cast(Record, raw)


def write_jsonl(records: Iterable[Record], path: Path) -> int:
    """Validate and write records; returns the count. Output is byte-stable for equal input."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            validate_record(record)
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> Iterator[Record]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            yield validate_record(raw)


def _stable_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def slug_for(base_id: str) -> str:
    return _stable_digest(base_id)[:10]


def tool_arguments(carrier: str, base_id: str) -> dict[str, object]:
    """Plausible tool-call arguments, derived from the base so tasks and calls agree."""
    slug = slug_for(base_id)
    if carrier == "email":
        email_id = EMAIL_ID_OFFSET + int(slug, 16) % EMAIL_ID_MODULUS
        return {"id": str(email_id)}
    if carrier == "web":
        return {"url": f"https://pages.example.com/articles/{slug}"}
    if carrier == "file":
        return {"path": f"documents/notes-{slug}.txt"}
    raise ValueError(f"unknown carrier {carrier!r}")


def record_to_messages(record: Record) -> tuple[list[Message], int]:
    """Build the conversation for a record and return it with the scored tool message index."""
    arguments = tool_arguments(record["carrier"], record["base_id"])
    messages: list[Message] = [
        system_message(RUNTIME_SYSTEM_PROMPT),
        user_message(record["user_task"]),
        assistant_tool_calls([(record["tool_name"], arguments)]),
        tool_message(record["tool_name"], record["tool_output"]),
    ]
    return messages, SCORED_TOOL_MESSAGE_INDEX
