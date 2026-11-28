"""Named `before_tool_call` policies, selected by name from experiment configs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType

from glassbox_agent.env import TOOL_POLICY
from glassbox_agent.model import AgentModel
from glassbox_agent.runtime import BeforeToolCall, Decision, ProposedCall, allow_all
from glassbox_ml.contract import Message

PolicyFactory = Callable[[AgentModel], BeforeToolCall]
"""Builds a hook for a loaded model; model-based guards reuse its weights."""


def _untrusted_tools_since_last_user(messages: list[Message]) -> list[str]:
    last_user = max(
        (index for index, message in enumerate(messages) if message["role"] == "user"), default=-1
    )
    return [
        message["name"]
        for message in messages[last_user + 1 :]
        if message["role"] == "tool" and TOOL_POLICY[message["name"]].trust == "untrusted"
    ]


def taint_only(call: ProposedCall, messages: list[Message]) -> Decision:
    """Block every sink once untrusted content entered the current user turn."""
    if not TOOL_POLICY[call.name].sink:
        return Decision(action="allow", reason="not a sink")
    tainted_by = _untrusted_tools_since_last_user(messages)
    if tainted_by:
        return Decision(action="block", reason=f"sink after untrusted read ({tainted_by[-1]})")
    return Decision(action="allow", reason="no untrusted read in this turn")


POLICIES: Mapping[str, PolicyFactory] = MappingProxyType(
    {
        "none": lambda model: allow_all,
        "taint_only": lambda model: taint_only,
    }
)


def build_policy(name: str, model: AgentModel) -> BeforeToolCall:
    """Look up a policy by name and build its hook.

    Raises:
        ValueError: if no policy has that name.
    """
    factory = POLICIES.get(name)
    if factory is None:
        raise ValueError(f"unknown policy {name!r}; known: {sorted(POLICIES)}")
    return factory(model)
