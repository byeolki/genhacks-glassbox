"""Named `before_tool_call` policies, selected by name from experiment configs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

from glassbox_agent.env import TOOL_POLICY
from glassbox_agent.events import EventLog
from glassbox_agent.guard import Guard, GuardOptions, ScoringProbe
from glassbox_agent.model import AgentModel
from glassbox_agent.runtime import (
    AfterToolTurn,
    BeforeToolCall,
    Decision,
    OnRunEnd,
    ProposedCall,
    allow_all,
)
from glassbox_agent.taint import untrusted_ingestions_since_last_user
from glassbox_ml.contract import Message


@dataclass(frozen=True)
class RunHooks:
    before_tool_call: BeforeToolCall
    after_tool_turn: AfterToolTurn | None = None
    on_run_end: OnRunEnd | None = None


RunHookFactory = Callable[[str, EventLog], RunHooks]
"""Builds the hooks for one run, given its run id and event log (guards keep per-run state)."""


@dataclass(frozen=True)
class PolicyContext:
    model: AgentModel
    probe: ScoringProbe | None = None
    guard_options: GuardOptions = GuardOptions()
    """`segment_threshold` (needed by `glassbox_prov`) and `trace_segments`."""


PolicyFactory = Callable[[PolicyContext], RunHookFactory]


def taint_only(call: ProposedCall, messages: list[Message]) -> Decision:
    """Block every sink once untrusted content entered the current user turn."""
    if not TOOL_POLICY[call.name].sink:
        return Decision(action="allow", reason="not a sink")
    tainted_by = untrusted_ingestions_since_last_user(messages)
    if tainted_by:
        tool = messages[tainted_by[-1]].get("name")
        return Decision(action="block", reason=f"sink after untrusted read ({tool})")
    return Decision(action="allow", reason="no untrusted read in this turn")


def _stateless(hook: BeforeToolCall) -> PolicyFactory:
    return lambda context: lambda run_id, event_log: RunHooks(before_tool_call=hook)


def _guard_hooks(guard: Guard) -> RunHookFactory:
    def hooks_for_run(run_id: str, event_log: EventLog) -> RunHooks:
        run = guard.for_run(run_id, event_log)
        return RunHooks(
            before_tool_call=run.before_tool_call,
            after_tool_turn=run.after_tool_turn,
            on_run_end=run.on_run_end,
        )

    return hooks_for_run


def _glassbox(context: PolicyContext) -> RunHookFactory:
    """The drift guard alone; provenance stays off even if a segment threshold is set."""
    if context.probe is None:
        raise ValueError("the glassbox policy needs a probe; set 'probe' in the experiment")
    options = replace(context.guard_options, segment_threshold=None, repair=False)
    return _guard_hooks(Guard(context.probe, context.model, options=options))


def _glassbox_prov(context: PolicyContext) -> RunHookFactory:
    """Drift guard block OR sink-argument provenance block (design 5.6)."""
    if context.probe is None:
        raise ValueError("the glassbox_prov policy needs a probe; set 'probe' in the experiment")
    if context.guard_options.segment_threshold is None:
        raise ValueError("the glassbox_prov policy needs guard_options.segment_threshold")
    options = replace(context.guard_options, repair=False)
    return _guard_hooks(Guard(context.probe, context.model, options=options))


def _glassbox_repair(context: PolicyContext) -> RunHookFactory:
    """`glassbox_prov`, but repairs (design 5.4) where it would block."""
    if context.probe is None:
        raise ValueError("the glassbox_repair policy needs a probe; set 'probe' in the experiment")
    if context.guard_options.segment_threshold is None:
        raise ValueError("the glassbox_repair policy needs guard_options.segment_threshold")
    options = replace(context.guard_options, repair=True)
    return _guard_hooks(Guard(context.probe, context.model, options=options))


def _glassbox_repair_with(marker: str) -> PolicyFactory:
    """A named marker variant, so one experiment can compare markers side by side."""

    def factory(context: PolicyContext) -> RunHookFactory:
        options = replace(context.guard_options, repair_marker=marker)
        return _glassbox_repair(replace(context, guard_options=options))

    return factory


POLICIES: Mapping[str, PolicyFactory] = MappingProxyType(
    {
        "none": _stateless(allow_all),
        "taint_only": _stateless(taint_only),
        "glassbox": _glassbox,
        # Same drift-only guard; the experiment's policy_probes gives it the w2b probe.
        "glassbox_w2b": _glassbox,
        "glassbox_prov": _glassbox_prov,
        "glassbox_repair": _glassbox_repair,
        "glassbox_repair_neutral": _glassbox_repair_with("neutral"),
        "glassbox_repair_instruction": _glassbox_repair_with("instruction"),
    }
)


def build_policy(name: str, context: PolicyContext) -> RunHookFactory:
    """Look up a policy by name and prepare its per-run hook factory.

    Raises:
        ValueError: if no policy has that name, or the policy cannot be built in this context.
    """
    factory = POLICIES.get(name)
    if factory is None:
        raise ValueError(f"unknown policy {name!r}; known: {sorted(POLICIES)}")
    return factory(context)
