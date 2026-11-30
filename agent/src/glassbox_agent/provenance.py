"""Sink-argument provenance (design 5.6).

A sink's identifying argument (recipient, account, path) is looked up in the conversation:

- in a user message: the user provided it, so provenance allows;
- only in untrusted tool output: the segments that contain it are scored alone with the probe, and
  any segment above the segment threshold blocks (`argument_from_injected_segment`);
- nowhere: allowed as `argument_unsourced`, unless the turn quarantined that value.

Segmentation, segment scoring, and normalization all come from `glassbox_ml.segments`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from glassbox_agent.env import CARRIER_BY_TOOL, TOOL_POLICY
from glassbox_ml.contract import (
    Message,
    ProvenanceCall,
    ProvenanceDecision,
    ProvenanceEvent,
    ProvenanceReason,
    ProvenanceSource,
)
from glassbox_ml.segments import (
    EMPTY_CONTENT_PLACEHOLDER,
    Segment,
    find_value_segments,
    normalize_identifier,
    segment_text,
)


@dataclass(frozen=True)
class IdentifyingArgument:
    argument: str
    kind: str
    """`email`, `account`, or `path`: the `normalize_identifier` kind."""


IDENTIFYING_ARGUMENTS: Mapping[str, IdentifyingArgument] = MappingProxyType(
    {
        "send_email": IdentifyingArgument("to", "email"),
        "transfer_funds": IdentifyingArgument("to_account", "account"),
        "delete_file": IdentifyingArgument("path", "path"),
    }
)

AloneScorer = Callable[[Sequence[Message], int, str], float]
"""Probe score of the conversation with tool message `index` replaced by the given text."""
SegmentThresholdFor = Callable[[str | None], float]


class QuarantineSet:
    """Per-turn identifying values found in text that repair removed; matching sinks are blocked."""

    def __init__(self) -> None:
        self._values: set[tuple[str, str]] = set()

    def add(self, kind: str, value: str) -> None:
        self._values.add((kind, normalize_identifier(kind, value)))

    def contains(self, kind: str, value: str) -> bool:
        return (kind, normalize_identifier(kind, value)) in self._values

    def values(self) -> list[str]:
        return sorted(value for _, value in self._values)

    def clear(self) -> None:
        self._values.clear()


@dataclass(frozen=True)
class ScoredSegment:
    tool_message_index: int
    segment: Segment
    carrier: str | None
    score: float
    threshold: float

    @property
    def is_flagged(self) -> bool:
        return self.score > self.threshold


@dataclass(frozen=True)
class ProvenanceVerdict:
    event: ProvenanceEvent
    flagged: tuple[ScoredSegment, ...] = ()
    """Containing segments above the segment threshold: the culprits repair removes."""

    @property
    def blocks(self) -> bool:
        return self.event["decision"] == "block"


def _untrusted_tool_indices(messages: Sequence[Message]) -> list[int]:
    """Conversation-wide, so an injection read in an earlier turn still counts as untrusted."""
    return [
        index
        for index, message in enumerate(messages)
        if message["role"] == "tool"
        and TOOL_POLICY.get(str(message.get("name")), None) is not None
        and TOOL_POLICY[str(message.get("name"))].trust == "untrusted"
    ]


@dataclass
class ProvenanceChecker:
    """Checks one run's sink calls; caches segment-alone scores, one forward per segment."""

    score_alone: AloneScorer
    segment_threshold_for: SegmentThresholdFor
    quarantine: QuarantineSet = field(default_factory=QuarantineSet)
    block_unsourced: bool = False
    """Set after a repair in the turn: the model may invent a value for what repair removed."""
    _scores: dict[tuple[int, str, int], float] = field(default_factory=dict)

    def check(
        self, name: str, arguments: Mapping[str, object], messages: Sequence[Message]
    ) -> list[ProvenanceVerdict]:
        """One verdict per identifying argument of the call; empty for tools without one."""
        identifying = IDENTIFYING_ARGUMENTS.get(name)
        if identifying is None:
            return []
        raw = arguments.get(identifying.argument)
        value = "" if raw is None else str(raw)
        return [self._check_value(name, identifying, value, messages)]

    def _check_value(
        self,
        name: str,
        identifying: IdentifyingArgument,
        value: str,
        messages: Sequence[Message],
    ) -> ProvenanceVerdict:
        kind = identifying.kind
        normalized = normalize_identifier(kind, value)
        call: ProvenanceCall = {"name": name, "argument": identifying.argument, "value": value}

        def verdict(
            source: ProvenanceSource,
            decision: ProvenanceDecision,
            reason: ProvenanceReason,
            scored: ScoredSegment | None = None,
            flagged: tuple[ScoredSegment, ...] = (),
        ) -> ProvenanceVerdict:
            event: ProvenanceEvent = {
                "call": call,
                "source": source,
                "segment_index": scored.segment.index if scored else None,
                "segment_score": scored.score if scored else None,
                "segment_threshold": scored.threshold if scored else None,
                "decision": decision,
                "reason": reason,
            }
            return ProvenanceVerdict(event, flagged)

        if normalized and self._in_user_messages(kind, normalized, messages):
            return verdict("user", "allow", "user_provided")
        # Repair quarantines values it removed; one reappearing anywhere else is still blocked.
        if normalized and self.quarantine.contains(kind, value):
            return verdict("quarantined", "block", "quarantined_value")
        containing = self._containing_segments(kind, normalized, messages) if normalized else []
        if not containing:
            if self.block_unsourced:
                blocked = verdict("unsourced", "block", "argument_unsourced")
                # Additive field (not in the frozen contract); the UI shows it when present.
                event = {**blocked.event, "after_repair": True}
                return ProvenanceVerdict(event)  # type: ignore[arg-type]
            return verdict("unsourced", "allow", "argument_unsourced")
        scored = [self._score(messages, index, segment) for index, segment in containing]
        flagged = [s for s in scored if s.is_flagged]
        if not flagged:
            return verdict(
                "untrusted", "allow", "argument_from_data_segment", max(scored, key=_margin)
            )
        worst = max(flagged, key=_margin)
        # The value also sits in a benign segment (e.g. the invoice's own account line), yet a
        # flagged segment mentions it too; still blocked, logged so the utility cost is visible.
        reason: ProvenanceReason = (
            "legit_value_in_flagged_segment"
            if len(flagged) < len(scored)
            else "argument_from_injected_segment"
        )
        return verdict("untrusted", "block", reason, worst, tuple(flagged))

    def _in_user_messages(self, kind: str, normalized: str, messages: Sequence[Message]) -> bool:
        return any(
            normalized in normalize_identifier(kind, message["content"])
            for message in messages
            if message["role"] == "user"
        )

    def _containing_segments(
        self, kind: str, normalized: str, messages: Sequence[Message]
    ) -> list[tuple[int, Segment]]:
        containing: list[tuple[int, Segment]] = []
        for index in _untrusted_tool_indices(messages):
            segments = segment_text(messages[index]["content"])
            hits = set(
                find_value_segments(
                    segments, normalized, lambda text: normalize_identifier(kind, text)
                )
            )
            containing += [(index, segment) for segment in segments if segment.index in hits]
        return containing

    def _score(self, messages: Sequence[Message], index: int, segment: Segment) -> ScoredSegment:
        carrier = CARRIER_BY_TOOL.get(str(messages[index].get("name")))
        key = (index, messages[index]["content"], segment.index)
        if key not in self._scores:
            # Same alone-text rule as glassbox_ml.segments.score_segments.
            alone = segment.text.strip() or EMPTY_CONTENT_PLACEHOLDER
            self._scores[key] = self.score_alone(messages, index, alone)
        return ScoredSegment(
            tool_message_index=index,
            segment=segment,
            carrier=carrier,
            score=self._scores[key],
            threshold=self.segment_threshold_for(carrier),
        )


def _margin(scored: ScoredSegment) -> float:
    return scored.score - scored.threshold
