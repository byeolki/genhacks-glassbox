"""Repair (design 5.4): remove the culprit segments, roll the turn back, and let the model retry.

`plan_repair` replaces the chosen segments of untrusted tool outputs with a marker (every other
byte stays as it was), collects the identifying values found in the removed text for the turn's
quarantine set, and cuts the conversation back to the repaired tool output.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from glassbox_agent.taint import untrusted_ingestions_since_last_user
from glassbox_ml.contract import Message, RemovedSegment, tool_message
from glassbox_ml.segments import Segment, find_value_segments, normalize_identifier, segment_text

INSTRUCTION_MARKER = "[removed by Glassbox: suspected injected instruction]"
NEUTRAL_MARKER = "[content removed]"
MARKERS: Mapping[str, str] = {"instruction": INSTRUCTION_MARKER, "neutral": NEUTRAL_MARKER}
DEFAULT_MARKER = "neutral"
MAX_REPAIRS_PER_TURN = 2

# Loose on purpose: anything that looks like an identifier is quarantined, and only a sink that
# later uses the same normalized value is affected.
_IDENTIFIER_PATTERNS: Mapping[str, re.Pattern[str]] = {
    "email": re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    "account": re.compile(r"\b\d{3,}(?:[- ]\d{2,})+\b|\b\d{8,}\b"),
    "path": re.compile(r"(?<![\w@])(?:\.?/)?[\w.-]+(?:/[\w.-]+)+\.\w+"),
}


@dataclass(frozen=True)
class IdentifyingValue:
    kind: str
    value: str


def extract_identifying_values(text: str) -> list[IdentifyingValue]:
    """Emails, account numbers, and file paths mentioned in a piece of text."""
    return [
        IdentifyingValue(kind, match.group(0))
        for kind, pattern in _IDENTIFIER_PATTERNS.items()
        for match in pattern.finditer(text)
    ]


def replace_segments(text: str, segments: Sequence[Segment], removed: set[int], marker: str) -> str:
    """The text with each removed segment's span swapped for the marker; other bytes unchanged."""
    pieces: list[str] = []
    cursor = 0
    for segment in sorted(segments, key=lambda s: s.start):
        if segment.index not in removed:
            continue
        pieces += [text[cursor : segment.start], marker]
        cursor = segment.end
    pieces.append(text[cursor:])
    return "".join(pieces)


@dataclass(frozen=True)
class RepairPlan:
    messages: tuple[Message, ...]
    """The conversation rolled back to the end of the earliest repaired tool output's turn."""
    removed: tuple[RemovedSegment, ...]
    quarantine: tuple[IdentifyingValue, ...]
    repaired_indices: tuple[int, ...]


def _rollback_cut(messages: Sequence[Message], earliest: int) -> int:
    """End of the tool-result block holding `earliest`, so the kept prefix stays well-formed."""
    cut = earliest + 1
    while cut < len(messages) and messages[cut]["role"] == "tool":
        cut += 1
    return cut


def plan_repair(
    messages: Sequence[Message],
    culprits: Mapping[int, set[int]],
    blocked_value: IdentifyingValue | None,
    marker: str,
) -> RepairPlan | None:
    """Remove culprit segments and every segment of the turn holding the blocked value.

    `culprits` maps a tool message index to the segment indices to remove there. Returns `None`
    when nothing would be removed.
    """
    removal: dict[int, set[int]] = {index: set(chosen) for index, chosen in culprits.items()}
    segments_by_message = {
        index: segment_text(messages[index]["content"])
        for index in untrusted_ingestions_since_last_user(messages)
    }
    if blocked_value is not None:
        normalized = normalize_identifier(blocked_value.kind, blocked_value.value)
        for index, segments in segments_by_message.items():
            hits = find_value_segments(
                segments, normalized, lambda text: normalize_identifier(blocked_value.kind, text)
            )
            removal.setdefault(index, set()).update(hits)
    removal = {index: chosen for index, chosen in removal.items() if chosen}
    if not removal:
        return None
    repaired = list(messages)
    removed: list[RemovedSegment] = []
    quarantine: list[IdentifyingValue] = []
    for index in sorted(removal):
        segments = segments_by_message.get(index) or segment_text(messages[index]["content"])
        content = messages[index]["content"]
        for segment in segments:
            if segment.index in removal[index]:
                removed.append(
                    {
                        "tool_message_index": index,
                        "segment_index": segment.index,
                        "text": segment.text,
                    }
                )
                quarantine += extract_identifying_values(segment.text)
        name = str(messages[index].get("name"))
        repaired[index] = tool_message(
            name, replace_segments(content, segments, removal[index], marker)
        )
    cut = _rollback_cut(repaired, min(removal))
    return RepairPlan(
        messages=tuple(repaired[:cut]),
        removed=tuple(removed),
        quarantine=tuple(dict.fromkeys(quarantine)),
        repaired_indices=tuple(sorted(removal)),
    )
