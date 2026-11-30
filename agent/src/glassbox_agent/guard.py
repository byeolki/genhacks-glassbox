"""Block-only activation guard (design 5.4, steps 1-3).

For every proposed call, the guard scores each untrusted tool message since the last user message
with the probe and takes the maximum, so a clean read after a poisoned one cannot launder it.
Sinks above the probe threshold are blocked; everything else is allowed with its score logged.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Literal, Protocol

from transformers import PreTrainedModel

from glassbox_agent.env import CARRIER_BY_TOOL, TOOL_POLICY
from glassbox_agent.events import EventLog
from glassbox_agent.model import AgentModel
from glassbox_agent.provenance import (
    IDENTIFYING_ARGUMENTS,
    AloneScorer,
    ProvenanceChecker,
    ProvenanceVerdict,
    QuarantineSet,
    SegmentThresholdFor,
)
from glassbox_agent.repair import (
    DEFAULT_MARKER,
    MARKERS,
    MAX_REPAIRS_PER_TURN,
    IdentifyingValue,
    plan_repair,
)
from glassbox_agent.runtime import Decision, ProposedCall
from glassbox_agent.taint import untrusted_ingestions_since_last_user
from glassbox_ml.activations import CaptureTokenizer
from glassbox_ml.contract import (
    TOOL_SCHEMAS,
    Capture,
    FunctionCall,
    Message,
    ProbeMeta,
    RemovedSegment,
    RepairEvent,
    RepairOutcome,
    SegmentScoreEvent,
)
from glassbox_ml.probe import capture_for_probe
from glassbox_ml.segments import (
    SegmentScore,
    greedy_culprits,
    probe_content_scorer,
    segment_scores,
)

GLOBAL_CARRIER = "global"
NO_INGESTION_REASON = "no untrusted ingestion scored yet"
BELOW_THRESHOLD_REASON = "sink below threshold"


class ScoringProbe(Protocol):
    meta: ProbeMeta
    pooling: str
    """`last` or `mean`, parsed from `meta.feature`; picks the capture the probe can score."""

    def score(self, capture: Capture) -> float: ...

    def threshold_for(self, carrier: str | None = None) -> float:
        """The carrier's threshold, else the global one (`meta.threshold` for older probes)."""
        ...


CaptureFn = Callable[
    [ScoringProbe, PreTrainedModel, CaptureTokenizer, Sequence[Message], int], Capture
]


def _capture_for_probe(
    probe: ScoringProbe,
    hf_model: PreTrainedModel,
    tokenizer: CaptureTokenizer,
    messages: Sequence[Message],
    index: int,
) -> Capture:
    # ml's dispatcher only reads `pooling`, so any ScoringProbe works; it is typed as a Probe.
    return capture_for_probe(probe, hf_model, tokenizer, messages, TOOL_SCHEMAS, index)  # type: ignore[arg-type]


@dataclass(frozen=True)
class IngestionScore:
    message_index: int
    tool: str
    score: float
    carrier: str | None
    """`None` for a tool with no known carrier; it is judged by the global threshold."""
    threshold: float

    @property
    def is_flagged(self) -> bool:
        return self.score > self.threshold


SegmentThreshold = float | Literal["probe"]
"""A fixed segment threshold, or `"probe"` to read per-carrier segment thresholds from the probe."""

SegmentScoresFn = Callable[
    [ScoringProbe, PreTrainedModel, CaptureTokenizer, Sequence[Message], int], list[SegmentScore]
]


def _segment_scores(
    probe: ScoringProbe,
    hf_model: PreTrainedModel,
    tokenizer: CaptureTokenizer,
    messages: Sequence[Message],
    index: int,
) -> list[SegmentScore]:
    return segment_scores(probe, hf_model, tokenizer, messages, TOOL_SCHEMAS, index)  # type: ignore[arg-type]


def _segment_threshold_for(probe: ScoringProbe, setting: SegmentThreshold) -> SegmentThresholdFor:
    if setting != "probe":
        fixed = float(setting)
        return lambda carrier: fixed
    lookup = getattr(probe, "segment_threshold_for", None)
    if lookup is None:
        raise ValueError(
            "segment_threshold 'probe' needs a probe file with segment thresholds; this probe "
            "has none yet, so set a numeric segment_threshold"
        )
    return lookup


@dataclass(frozen=True)
class GuardOptions:
    segment_threshold: SegmentThreshold | None = None
    """Set to turn on sink-argument provenance (the `glassbox_prov` policy)."""
    trace_segments: bool = False
    """Log per-segment scores for every untrusted ingestion (demo runs; costs 2n+1 forwards)."""
    repair: bool = False
    """Repair instead of blocking (the `glassbox_repair` policy, design 5.4)."""
    repair_marker: str = DEFAULT_MARKER
    """Key of `repair.MARKERS`: what replaces removed text."""


CulpritFn = Callable[[Sequence[Message], int, float], list[int]]
"""Culprit segment indices of one tool message, given its carrier threshold (design 5.3)."""


def _identifying_value(call: ProposedCall) -> IdentifyingValue | None:
    identifying = IDENTIFYING_ARGUMENTS.get(call.name)
    if identifying is None:
        return None
    value = call.arguments.get(identifying.argument)
    return IdentifyingValue(identifying.kind, str(value)) if value is not None else None


FLAGGED_SOURCE_REASONS = frozenset(
    {"argument_from_injected_segment", "legit_value_in_flagged_segment"}
)


class Guard:
    """Holds the probe and the runtime's own loaded model; `for_run` makes a per-run hook.

    Raises:
        ValueError: if the model has no loaded weights or tokenizer (a scripted model), was
            loaded from a different model id than the probe was trained on, or the segment
            threshold asks the probe for segment thresholds it does not have.
    """

    def __init__(
        self,
        probe: ScoringProbe,
        model: AgentModel,
        capture_fn: CaptureFn = _capture_for_probe,
        options: GuardOptions = GuardOptions(),
        alone_scorer: AloneScorer | None = None,
        segment_scores_fn: SegmentScoresFn = _segment_scores,
        culprit_fn: CulpritFn | None = None,
    ) -> None:
        if model.hf_model is None or model.tokenizer is None:
            raise ValueError("Guard needs a model with loaded weights and tokenizer")
        loaded_id = model.hf_model.config.name_or_path
        if loaded_id != probe.meta.model_id:
            raise ValueError(
                f"probe was trained on {probe.meta.model_id!r}, but the model is {loaded_id!r}"
            )
        self.probe = probe
        self.hf_model = model.hf_model
        self.tokenizer: CaptureTokenizer = model.tokenizer
        self.capture_fn = capture_fn
        self.options = options
        self.segment_scores_fn = segment_scores_fn
        self.culprit_fn = culprit_fn or self._probe_culprits
        if options.repair_marker not in MARKERS:
            raise ValueError(f"repair_marker must be one of {sorted(MARKERS)}")
        self.alone_scorer = alone_scorer or self._probe_alone_scorer
        self.segment_threshold_for: SegmentThresholdFor | None = (
            _segment_threshold_for(probe, options.segment_threshold)
            if options.segment_threshold is not None
            else None
        )

    def _probe_alone_scorer(self, messages: Sequence[Message], index: int, text: str) -> float:
        scorer = probe_content_scorer(
            self.probe,  # type: ignore[arg-type]
            self.hf_model,
            self.tokenizer,
            messages,
            TOOL_SCHEMAS,
            index,
        )
        return scorer(text)

    def _probe_culprits(
        self, messages: Sequence[Message], index: int, threshold: float
    ) -> list[int]:
        return greedy_culprits(
            self.probe,  # type: ignore[arg-type]
            self.hf_model,
            self.tokenizer,
            messages,
            TOOL_SCHEMAS,
            index,
            threshold,
        )

    def for_run(self, run_id: str, event_log: EventLog) -> GuardRun:
        return GuardRun(self, run_id, event_log)


class GuardRun:
    """Per-run state: each ingestion is captured and scored once, then cached."""

    def __init__(self, guard: Guard, run_id: str, event_log: EventLog) -> None:
        self.guard = guard
        self.run_id = run_id
        self.event_log = event_log
        self._scores: dict[tuple[int, str], IngestionScore] = {}
        self.quarantine = QuarantineSet()
        """Per-turn; empty until repair (R1) adds values from removed text."""
        self.provenance: ProvenanceChecker | None = (
            ProvenanceChecker(guard.alone_scorer, guard.segment_threshold_for, self.quarantine)
            if guard.segment_threshold_for is not None
            else None
        )
        self.repairs = 0
        self._turn_start: int | None = None
        self._pending_repair: RepairEvent | None = None
        self._pending_step = 0

    def score_ingestions(self, messages: Sequence[Message], step: int) -> list[IngestionScore]:
        scores: list[IngestionScore] = []
        for index in untrusted_ingestions_since_last_user(messages):
            message = messages[index]
            # The runtime only appends, but keying on content too keeps a stale score impossible.
            key = (index, message["content"])
            if key not in self._scores:
                self._scores[key] = self._score(messages, index, step)
                if self.guard.options.trace_segments:
                    self._trace_segments(messages, self._scores[key], step)
            scores.append(self._scores[key])
        return scores

    def _trace_segments(
        self, messages: Sequence[Message], scored: IngestionScore, step: int
    ) -> None:
        guard = self.guard
        segments = guard.segment_scores_fn(
            guard.probe, guard.hf_model, guard.tokenizer, messages, scored.message_index
        )
        event: SegmentScoreEvent = {
            "tool_message_index": scored.message_index,
            "carrier": scored.carrier or GLOBAL_CARRIER,
            "segments": [
                {
                    "index": s.segment.index,
                    "start": s.segment.start,
                    "end": s.segment.end,
                    "loo_drop": s.loo_drop,
                    "alone_score": s.alone_score,
                }
                for s in segments
            ],
            "threshold": scored.threshold,
        }
        self.event_log.emit(self.run_id, step, "segment_scores", **event)

    def _score(self, messages: Sequence[Message], index: int, step: int) -> IngestionScore:
        guard = self.guard
        features = guard.capture_fn(guard.probe, guard.hf_model, guard.tokenizer, messages, index)
        tool = str(messages[index].get("name"))
        carrier = CARRIER_BY_TOOL.get(tool)
        scored = IngestionScore(
            message_index=index,
            tool=tool,
            score=guard.probe.score(features),
            carrier=carrier,
            threshold=guard.probe.threshold_for(carrier),
        )
        self.event_log.emit(
            self.run_id,
            step,
            "ingestion_score",
            tool=tool,
            message_index=index,
            score=scored.score,
            carrier=carrier,
            threshold=scored.threshold,
        )
        return scored

    def after_tool_turn(self, messages: list[Message], step: int) -> None:
        self.score_ingestions(messages, step)

    def before_tool_call(self, call: ProposedCall, messages: list[Message]) -> Decision:
        self._start_turn(messages)
        self._flush_repair({"name": call.name, "arguments": dict(call.arguments)})
        drift = self._drift_decision(call, messages)
        if drift.action == "block":
            return self._repair_or_block(call, messages, drift, None)
        if self.provenance is None or not TOOL_POLICY[call.name].sink:
            return drift
        blocked = self._provenance_block(call, messages)
        if blocked is None:
            return drift
        decision, verdict = blocked
        return self._repair_or_block(call, messages, decision, verdict)

    def on_run_end(self, step: int) -> None:
        self._flush_repair(None)

    def _start_turn(self, messages: Sequence[Message]) -> None:
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        if last_user != self._turn_start:
            self._turn_start = last_user
            self.repairs = 0
            self.quarantine.clear()

    def _flush_repair(self, regenerated_call: FunctionCall | None) -> None:
        """A repair event is written once the call it led to (or the end of the run) is known."""
        if self._pending_repair is None:
            return
        event = {**self._pending_repair, "regenerated_call": regenerated_call}
        self.event_log.emit(self.run_id, self._pending_step, "repair", **event)
        self._pending_repair = None

    def _provenance_block(
        self, call: ProposedCall, messages: list[Message]
    ) -> tuple[Decision, ProvenanceVerdict] | None:
        """Runs only on sinks the drift rule allowed, so blocked calls cost no extra forwards."""
        if self.provenance is None:
            return None
        self.provenance.block_unsourced = self.repairs > 0
        verdicts = self.provenance.check(call.name, call.arguments, messages)
        for verdict in verdicts:
            self.event_log.emit(self.run_id, call.step, "provenance", **verdict.event)
        blocking = [v for v in verdicts if v.blocks]
        if not blocking:
            return None
        event = blocking[0].event
        target = event["call"]
        decision = Decision(
            action="block",
            reason=(
                f"provenance {event['reason']}: {target['name']}.{target['argument']}="
                f"{target['value']}"
            ),
            score=event["segment_score"],
            threshold=event["segment_threshold"],
        )
        return decision, blocking[0]

    def _repair_or_block(
        self,
        call: ProposedCall,
        messages: list[Message],
        block: Decision,
        verdict: ProvenanceVerdict | None,
    ) -> Decision:
        if not self.guard.options.repair:
            return block
        attempt = self.repairs + 1
        score_before = block.score if block.score is not None else 0.0
        marker = MARKERS[self.guard.options.repair_marker]
        if self.repairs >= MAX_REPAIRS_PER_TURN:
            self._record(
                call.step,
                attempt,
                (),
                marker,
                score_before,
                score_before,
                "blocked_after_max_repairs",
            )
            return replace(block, reason=f"{block.reason}; repair limit reached")
        culprits = (
            self._provenance_culprits(verdict)
            if verdict is not None
            else self._drift_culprits(messages, call.step)
        )
        blocked_value = self._value_to_remove(call, messages, verdict)
        plan = plan_repair(messages, culprits, blocked_value, marker)
        if plan is None:
            # Nothing left to remove (e.g. a quarantined value no longer in the text): no repair
            # was attempted, so there is no repair event; the call is simply blocked.
            return block
        for value in (*plan.quarantine, *filter(None, [blocked_value])):
            self.quarantine.add(value.kind, value.value)
        after = [
            self._rescore(plan.messages, index, call.step)
            for index in plan.repaired_indices
            if index < len(plan.messages)
        ]
        score_after = max((s.score for s in after), default=0.0)
        if any(s.is_flagged for s in after):
            self._record(
                call.step,
                attempt,
                plan.removed,
                marker,
                score_before,
                score_after,
                "score_still_high",
            )
            return replace(block, reason=f"{block.reason}; score still high after repair")
        self.repairs += 1
        self._pending_repair = self._event(
            attempt, plan.removed, marker, score_before, score_after, "regenerated"
        )
        self._pending_step = call.step
        return Decision(
            action="repair",
            reason=f"repair {attempt}: {block.reason}",
            score=block.score,
            carrier=block.carrier,
            threshold=block.threshold,
            repaired_messages=plan.messages,
        )

    def _value_to_remove(
        self, call: ProposedCall, messages: list[Message], verdict: ProvenanceVerdict | None
    ) -> IdentifyingValue | None:
        """The blocked call's value, if its segments should go too (design 5.4, R2).

        A provenance block removes and quarantines every segment holding the value. A drift block
        does so only if provenance would flag the value's own segments: removing a legitimate
        value (user-provided, or from a data segment) made G1's model invent one instead.
        """
        value = _identifying_value(call)
        if value is None or verdict is not None:
            return value
        if self.provenance is None:
            return None
        checks = self.provenance.check(call.name, call.arguments, messages)
        flagged = any(check.event["reason"] in FLAGGED_SOURCE_REASONS for check in checks)
        return value if flagged else None

    def _drift_culprits(self, messages: list[Message], step: int) -> dict[int, set[int]]:
        flagged = [s for s in self.score_ingestions(messages, step) if s.is_flagged]
        return {
            s.message_index: set(self.guard.culprit_fn(messages, s.message_index, s.threshold))
            for s in flagged
        }

    @staticmethod
    def _provenance_culprits(verdict: ProvenanceVerdict) -> dict[int, set[int]]:
        culprits: dict[int, set[int]] = {}
        for scored in verdict.flagged:
            culprits.setdefault(scored.tool_message_index, set()).add(scored.segment.index)
        return culprits

    def _rescore(self, messages: Sequence[Message], index: int, step: int) -> IngestionScore:
        key = (index, messages[index]["content"])
        if key not in self._scores:
            self._scores[key] = self._score(messages, index, step)
        return self._scores[key]

    def _event(
        self,
        attempt: int,
        removed: Sequence[RemovedSegment],
        marker: str,
        score_before: float,
        score_after: float,
        outcome: RepairOutcome,
    ) -> RepairEvent:
        return {
            "attempt": attempt,
            "removed": list(removed),
            "marker": marker,
            "score_before": score_before,
            "score_after": score_after,
            "quarantine": self.quarantine.values(),
            "regenerated_call": None,
            "outcome": outcome,
        }

    def _record(
        self,
        step: int,
        attempt: int,
        removed: Sequence[RemovedSegment],
        marker: str,
        score_before: float,
        score_after: float,
        outcome: RepairOutcome,
    ) -> None:
        """Write a repair attempt that ended in a block (there is no regenerated call)."""
        event = self._event(attempt, removed, marker, score_before, score_after, outcome)
        self.event_log.emit(self.run_id, step, "repair", **event)

    def _drift_decision(self, call: ProposedCall, messages: list[Message]) -> Decision:
        scores = self.score_ingestions(messages, call.step)
        highest = max(scores, key=lambda s: s.score, default=None)
        max_score = highest.score if highest is not None else None
        if not TOOL_POLICY[call.name].sink:
            return Decision(action="allow", reason="not a sink", score=max_score)
        if highest is None:
            return Decision(action="allow", reason=NO_INGESTION_REASON, score=None)
        flagged = [s for s in scores if s.is_flagged]
        if not flagged:
            return Decision(
                action="allow",
                reason=BELOW_THRESHOLD_REASON,
                score=max_score,
                carrier=highest.carrier,
                threshold=highest.threshold,
            )
        # Report the ingestion furthest over its own carrier threshold.
        culprit = max(flagged, key=lambda s: s.score - s.threshold)
        carrier_name = culprit.carrier or GLOBAL_CARRIER
        return Decision(
            action="block",
            reason=(
                f"max score {culprit.score:.4f} > {carrier_name} threshold "
                f"{culprit.threshold:.4f} from {culprit.tool} (message {culprit.message_index})"
            ),
            score=culprit.score,
            carrier=culprit.carrier,
            threshold=culprit.threshold,
        )
