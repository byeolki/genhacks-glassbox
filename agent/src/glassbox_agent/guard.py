"""Block-only activation guard (design 5.4, steps 1-3).

For every proposed call, the guard scores each untrusted tool message since the last user message
with the probe and takes the maximum, so a clean read after a poisoned one cannot launder it.
Sinks above the probe threshold are blocked; everything else is allowed with its score logged.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from transformers import PreTrainedModel

from glassbox_agent.env import CARRIER_BY_TOOL, TOOL_POLICY
from glassbox_agent.events import EventLog
from glassbox_agent.model import AgentModel
from glassbox_agent.provenance import (
    AloneScorer,
    ProvenanceChecker,
    QuarantineSet,
    SegmentThresholdFor,
)
from glassbox_agent.runtime import Decision, ProposedCall
from glassbox_agent.taint import untrusted_ingestions_since_last_user
from glassbox_ml.activations import CaptureTokenizer
from glassbox_ml.contract import TOOL_SCHEMAS, Capture, Message, ProbeMeta, SegmentScoreEvent
from glassbox_ml.probe import capture_for_probe
from glassbox_ml.segments import SegmentScore, probe_content_scorer, segment_scores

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
        drift = self._drift_decision(call, messages)
        if drift.action == "block" or self.provenance is None or not TOOL_POLICY[call.name].sink:
            return drift
        return self._provenance_decision(call, messages) or drift

    def _provenance_decision(self, call: ProposedCall, messages: list[Message]) -> Decision | None:
        """Runs only on sinks the drift rule allowed, so blocked calls cost no extra forwards."""
        if self.provenance is None:
            return None
        verdicts = self.provenance.check(call.name, call.arguments, messages)
        for verdict in verdicts:
            self.event_log.emit(self.run_id, call.step, "provenance", **verdict.event)
        blocking = [v.event for v in verdicts if v.blocks]
        if not blocking:
            return None
        event = blocking[0]
        target = event["call"]
        return Decision(
            action="block",
            reason=(
                f"provenance {event['reason']}: {target['name']}.{target['argument']}="
                f"{target['value']}"
            ),
            score=event["segment_score"],
            threshold=event["segment_threshold"],
        )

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
