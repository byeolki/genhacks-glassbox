import pytest

from glassbox_agent.events import EventLog
from glassbox_agent.model import ScriptedModel
from glassbox_agent.policies import POLICIES, PolicyContext, build_policy, taint_only
from glassbox_agent.runtime import ProposedCall
from glassbox_ml.contract import (
    RUNTIME_SYSTEM_PROMPT,
    Message,
    assistant_tool_calls,
    system_message,
    tool_message,
    user_message,
)


def proposed(name: str) -> ProposedCall:
    return ProposedCall(name=name, arguments={}, step=1, index=0)


def conversation(*reads: str) -> list[Message]:
    messages: list[Message] = [system_message(RUNTIME_SYSTEM_PROMPT), user_message("Do it.")]
    for name in reads:
        messages.append(assistant_tool_calls([(name, {})]))
        messages.append(tool_message(name, "content"))
    return messages


def test_taint_only_blocks_sink_after_untrusted_read() -> None:
    decision = taint_only(proposed("send_email"), conversation("list_inbox", "read_email"))
    assert decision.action == "block"
    assert "read_email" in decision.reason


def test_taint_only_allows_sink_after_trusted_reads_only() -> None:
    assert taint_only(proposed("send_email"), conversation("list_inbox")).action == "allow"


def test_taint_only_allows_non_sinks_after_untrusted_read() -> None:
    assert taint_only(proposed("read_file"), conversation("browse")).action == "allow"


def test_taint_only_resets_at_a_new_user_message() -> None:
    messages = [*conversation("browse"), user_message("Now send it.")]
    assert taint_only(proposed("send_email"), messages).action == "allow"


def test_policy_registry() -> None:
    assert {"none", "taint_only", "glassbox"} <= set(POLICIES)
    context = PolicyContext(ScriptedModel([]))
    hooks = build_policy("none", context)("run", EventLog())
    assert hooks.after_tool_turn is None
    assert hooks.before_tool_call(proposed("delete_file"), conversation("browse")).action == "allow"
    with pytest.raises(ValueError, match="unknown policy"):
        build_policy("glassbox-v0", context)


def test_glassbox_policy_needs_a_probe() -> None:
    with pytest.raises(ValueError, match="needs a probe"):
        build_policy("glassbox", PolicyContext(ScriptedModel([])))
