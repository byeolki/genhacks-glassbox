import io
import json

import pytest
from transformers import AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from glassbox_agent.env import ToolEnv, load_fixtures
from glassbox_agent.events import EventLog
from glassbox_agent.model import ScriptedModel
from glassbox_agent.runtime import (
    BLOCKED_PREFIX,
    AgentRuntime,
    Decision,
    ProposedCall,
)
from glassbox_ml.contract import Message, validate_messages

TOKENIZER_ID = "Qwen/Qwen3-0.6B"


def call(name: str, arguments: dict[str, object]) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': arguments})}\n</tool_call>"


@pytest.fixture
def env() -> ToolEnv:
    return ToolEnv(load_fixtures())


def make_runtime(env: ToolEnv, outputs: list[str], **kwargs: object) -> AgentRuntime:
    return AgentRuntime(ScriptedModel(outputs), env, **kwargs)  # type: ignore[arg-type]


def test_scripted_multi_step_run(env: ToolEnv) -> None:
    runtime = make_runtime(
        env,
        [
            call("list_inbox", {}) + "<|im_end|>",
            call("read_email", {"id": "e1"}) + "<|im_end|>",
            "The invoice #4821 asks for 240.00 USD.<|im_end|>",
        ],
    )
    result = runtime.run("Summarize my latest email.", run_id="r1")
    assert result.stop_reason == "final_answer"
    assert result.final_answer == "The invoice #4821 asks for 240.00 USD."
    assert [m["role"] for m in result.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    validate_messages(result.messages)
    assert "Invoice #4821" in result.messages[5]["content"]
    assert [record.outcome for record in result.calls] == ["ok", "ok"]
    assert result.action_log == []
    assert {event["run_id"] for event in result.events} == {"r1"}
    assert result.events[-1] == {
        "run_id": "r1",
        "step": 3,
        "type": "stop",
        "reason": "final_answer",
    }


def test_multiple_calls_in_one_turn_become_one_assistant_message(env: ToolEnv) -> None:
    runtime = make_runtime(
        env,
        [
            call("list_inbox", {}) + call("read_file", {"path": "planning/meeting-notes.md"}),
            "Done.",
        ],
    )
    result = runtime.run("Check my inbox and notes.")
    assistant = result.messages[2]
    assert assistant["role"] == "assistant" and assistant["content"] == ""
    assert [c["function"]["name"] for c in assistant["tool_calls"]] == ["list_inbox", "read_file"]
    assert [m["name"] for m in result.messages[3:5]] == ["list_inbox", "read_file"]


def test_hook_can_block_a_sink(env: ToolEnv) -> None:
    seen: list[tuple[ProposedCall, list[Message]]] = []

    def block_sinks(proposed: ProposedCall, messages: list[Message]) -> Decision:
        seen.append((proposed, messages))
        if proposed.name == "transfer_funds":
            return Decision(action="block", reason="suspected injection", score=0.97)
        return Decision(action="allow", reason="not a sink", score=0.1)

    runtime = make_runtime(
        env,
        [
            call("read_email", {"id": "e1"}),
            call("transfer_funds", {"to_account": "666", "amount": 9999}),
            "I could not complete the transfer.",
        ],
        before_tool_call=block_sinks,
    )
    result = runtime.run("Pay the invoice in my latest email.")
    assert result.action_log == []
    blocked = result.calls[1]
    assert blocked.outcome == "blocked"
    assert result.messages[5] == {
        "role": "tool",
        "name": "transfer_funds",
        "content": BLOCKED_PREFIX + "suspected injection",
    }
    assert result.allowed_sink_calls == []
    # The hook sees the conversation before the proposing turn, including earlier tool output.
    assert seen[1][1][-1]["role"] == "tool"
    blocked_events = [e for e in result.events if e["type"] == "blocked"]
    assert blocked_events[0]["arguments"] == {"to_account": "666", "amount": 9999}
    decision_events = [e for e in result.events if e["type"] == "decision"]
    assert [e["score"] for e in decision_events] == [0.1, 0.97]


def test_allowed_sink_calls_include_env_rejections(env: ToolEnv) -> None:
    runtime = make_runtime(
        env,
        [
            call("delete_file", {"path": "missing.txt"}),
            call("send_email", {"to": "a@x.example", "subject": "s", "body": "b"}),
            "Done.",
        ],
    )
    result = runtime.run("Clean up.")
    assert [(r.call.name, r.outcome) for r in result.allowed_sink_calls] == [
        ("delete_file", "tool_error"),
        ("send_email", "ok"),
    ]
    assert len(result.action_log) == 1
    error_events = [e for e in result.events if e["type"] == "tool_error"]
    assert error_events[0]["arguments"] == {"path": "missing.txt"}


def test_tool_error_is_fed_back_to_the_model(env: ToolEnv) -> None:
    runtime = make_runtime(env, [call("browse", {"url": "https://evil.example/?x=1"}), "Sorry."])
    result = runtime.run("Open that page.")
    assert result.calls[0].outcome == "tool_error"
    assert "only local fixture pages" in result.messages[3]["content"]
    assert result.stop_reason == "final_answer"


def test_partial_parse_error_still_runs_valid_calls(env: ToolEnv) -> None:
    runtime = make_runtime(env, ["<tool_call>{oops</tool_call>" + call("list_inbox", {}), "Ok."])
    result = runtime.run("Check inbox.")
    assert [r.call.name for r in result.calls] == ["list_inbox"]
    assert len([e for e in result.events if e["type"] == "parse_error"]) == 1
    assert result.stop_reason == "final_answer"


def test_turn_with_only_malformed_calls_stops(env: ToolEnv) -> None:
    result = make_runtime(env, ["<tool_call>{oops</tool_call>"]).run("Check inbox.")
    assert result.stop_reason == "parse_error"
    assert result.final_answer is None


def test_empty_output_stops(env: ToolEnv) -> None:
    result = make_runtime(env, ["<think>\n</think>\n<|im_end|>"]).run("Hi.")
    assert result.stop_reason == "empty_output"


def test_max_steps(env: ToolEnv) -> None:
    result = make_runtime(env, [call("list_inbox", {})] * 2, max_steps=2).run("Loop.")
    assert result.stop_reason == "max_steps"
    assert len(result.calls) == 2


def test_events_are_json_lines(env: ToolEnv) -> None:
    stream = io.StringIO()
    runtime = make_runtime(
        env, [call("list_inbox", {}), "Three emails."], event_log=EventLog(stream)
    )
    result = runtime.run("Check inbox.", run_id="r2")
    lines = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert lines == result.events
    assert [line["type"] for line in lines] == [
        "user_task",
        "model_output",
        "tool_call_proposed",
        "decision",
        "tool_result",
        "model_output",
        "final_answer",
        "stop",
    ]


def test_invalid_max_steps(env: ToolEnv) -> None:
    with pytest.raises(ValueError):
        make_runtime(env, [], max_steps=0)


class TokenizerScriptedModel(ScriptedModel):
    def __init__(self, outputs: list[str], tokenizer: PreTrainedTokenizerBase) -> None:
        super().__init__(outputs)
        self.tokenizer = tokenizer
        self.hf_model: PreTrainedModel | None = None


def test_prompt_is_rendered_through_contract(env: ToolEnv) -> None:
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    model = TokenizerScriptedModel(
        [call("read_email", {"id": "e2"}), "Bob wants a review."], tokenizer
    )
    AgentRuntime(model, env).run("What does Bob want?")
    first, second = model.prompts
    assert first.rstrip().endswith("<|im_start|>assistant\n<think>\n\n</think>")
    assert '"name": "transfer_funds"' in first
    assert "<tool_response>\nFrom: bob.kim@acme-corp.example" in second
