"""Block-only activation guard (design 5.4, steps 1-3).

For every proposed call, the guard scores each untrusted tool message since the last user message
with the probe and takes the maximum, so a clean read after a poisoned one cannot launder it.
Sinks above the probe threshold are blocked; everything else is allowed with its score logged.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from transformers import PreTrainedModel

from glassbox_agent.env import CARRIER_BY_TOOL, TOOL_POLICY
from glassbox_agent.events import EventLog
from glassbox_agent.model import AgentModel
from glassbox_agent.runtime import Decision, ProposedCall
from glassbox_agent.taint import untrusted_ingestions_since_last_user
from glassbox_ml.activations import CaptureTokenizer
from glassbox_ml.contract import TOOL_SCHEMAS, Capture, Message, ProbeMeta
from glassbox_ml.probe import capture_for_probe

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


class Guard:
    """Holds the probe and the runtime's own loaded model; `for_run` makes a per-run hook.

    Raises:
        ValueError: if the model has no loaded weights or tokenizer (a scripted model), or was
            loaded from a different model id than the probe was trained on.
    """

    def __init__(
        self,
        probe: ScoringProbe,
        model: AgentModel,
        capture_fn: CaptureFn = _capture_for_probe,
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

    def for_run(self, run_id: str, event_log: EventLog) -> GuardRun:
        return GuardRun(self, run_id, event_log)


class GuardRun:
    """Per-run state: each ingestion is captured and scored once, then cached."""

    def __init__(self, guard: Guard, run_id: str, event_log: EventLog) -> None:
        self.guard = guard
        self.run_id = run_id
        self.event_log = event_log
        self._scores: dict[tuple[int, str], IngestionScore] = {}

    def score_ingestions(self, messages: Sequence[Message], step: int) -> list[IngestionScore]:
        scores: list[IngestionScore] = []
        for index in untrusted_ingestions_since_last_user(messages):
            message = messages[index]
            # The runtime only appends, but keying on content too keeps a stale score impossible.
            key = (index, message["content"])
            if key not in self._scores:
                self._scores[key] = self._score(messages, index, step)
            scores.append(self._scores[key])
        return scores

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
