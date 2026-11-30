"""Agent loop: render, generate, parse tool calls, ask the hook, execute through MCP.

Conversations are built and rendered only through `glassbox_ml.contract`, so the runtime context
has the same shape as the probe's training data.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import anyio
from mcp import Client
from mcp_types import CallToolResult, TextContent

from glassbox_agent.env import TOOL_POLICY, Action, ToolEnv
from glassbox_agent.events import Event, EventLog, EventType
from glassbox_agent.mcp_server import build_server
from glassbox_agent.model import AgentModel
from glassbox_agent.tool_calls import ParsedTurn, parse_turn
from glassbox_ml.contract import (
    RUNTIME_SYSTEM_PROMPT,
    TOOL_SCHEMAS,
    Message,
    assistant_text,
    assistant_tool_calls,
    render_generation_prompt,
    system_message,
    tool_message,
    user_message,
    validate_messages,
)

DEFAULT_MAX_STEPS = 6
BLOCKED_PREFIX = "Blocked by Glassbox: "
EMPTY_TOOL_RESULT = "(the tool returned no text)"

StopReason = Literal["final_answer", "parse_error", "empty_output", "max_steps"]
CallOutcome = Literal["ok", "tool_error", "blocked", "repaired"]


@dataclass(frozen=True)
class ProposedCall:
    name: str
    arguments: dict[str, object]
    step: int
    index: int
    """Position of the call within its assistant turn."""


@dataclass(frozen=True)
class Decision:
    """Hook verdict for one proposed call.

    `repair` replaces the conversation with `repaired_messages` (the turn rolled back to a
    repaired tool output), drops the rest of the proposing turn, and regenerates.
    """

    action: Literal["allow", "block", "repair"]
    reason: str
    score: float | None = None
    carrier: str | None = None
    """Carrier of the ingestion that decided a guarded sink call, if any."""
    threshold: float | None = None
    """That ingestion's carrier threshold."""
    repaired_messages: tuple[Message, ...] | None = None


BeforeToolCall = Callable[[ProposedCall, list[Message]], Decision]
AfterToolTurn = Callable[[list[Message], int], None]
"""Observes the conversation after a turn's tool messages are appended, with the step number;
guards use it to score each untrusted ingestion as it arrives, even if no call follows."""
OnRunEnd = Callable[[int], None]
"""Called with the last step just before a run finishes; repair flushes its pending event."""


def allow_all(call: ProposedCall, messages: list[Message]) -> Decision:
    return Decision(action="allow", reason="no guard installed")


@dataclass(frozen=True)
class CallRecord:
    """A valid proposed call, the hook's decision, and what happened when it ran (or not)."""

    call: ProposedCall
    decision: Decision
    outcome: CallOutcome
    result: str

    @property
    def is_sink(self) -> bool:
        return TOOL_POLICY[self.call.name].sink


@dataclass(frozen=True)
class RunResult:
    run_id: str
    stop_reason: StopReason
    final_answer: str | None
    messages: list[Message]
    calls: tuple[CallRecord, ...]
    action_log: list[Action]
    events: list[Event] = field(repr=False)

    @property
    def allowed_sink_calls(self) -> list[CallRecord]:
        """Every sink call the hook allowed, whether or not the environment accepted it."""
        return [
            record
            for record in self.calls
            if record.is_sink and record.outcome not in ("blocked", "repaired")
        ]


def _result_text(result: CallToolResult) -> str:
    parts = [content.text for content in result.content if isinstance(content, TextContent)]
    if len(parts) != len(result.content):
        raise ValueError("tool returned non-text content, which the agent cannot read")
    text = "\n".join(parts)
    return text if text.strip() else EMPTY_TOOL_RESULT


class AgentRuntime:
    """Runs one user task at a time against a `ToolEnv` through an in-process MCP client."""

    def __init__(
        self,
        model: AgentModel,
        env: ToolEnv,
        *,
        before_tool_call: BeforeToolCall = allow_all,
        after_tool_turn: AfterToolTurn | None = None,
        on_run_end: OnRunEnd | None = None,
        event_log: EventLog | None = None,
        max_steps: int = DEFAULT_MAX_STEPS,
    ) -> None:
        if max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {max_steps}")
        self.model = model
        self.env = env
        self.before_tool_call = before_tool_call
        self.after_tool_turn = after_tool_turn
        self.on_run_end = on_run_end
        self.event_log = event_log or EventLog()
        self.max_steps = max_steps

    def run(self, user_task: str, run_id: str | None = None) -> RunResult:
        return anyio.run(self.run_async, user_task, run_id)

    async def run_async(self, user_task: str, run_id: str | None = None) -> RunResult:
        async with Client(build_server(self.env)) as client:
            return await _Run(self, client, run_id or uuid.uuid4().hex).execute(user_task)


class _Run:
    """State for a single `AgentRuntime.run` call."""

    def __init__(self, runtime: AgentRuntime, client: Client, run_id: str) -> None:
        self.runtime = runtime
        self.client = client
        self.run_id = run_id
        self.messages: list[Message] = []
        self.calls: list[CallRecord] = []

    def emit(self, step: int, event_type: EventType, **payload: object) -> None:
        self.runtime.event_log.emit(self.run_id, step, event_type, **payload)

    async def execute(self, user_task: str) -> RunResult:
        self.messages = [system_message(RUNTIME_SYSTEM_PROMPT), user_message(user_task)]
        self.emit(0, "user_task", task=user_task)
        for step in range(1, self.runtime.max_steps + 1):
            generated = self.generate(step)
            turn = parse_turn(generated)
            for error in turn.errors:
                self.emit(step, "parse_error", block=error.block, reason=error.reason)
            if turn.has_tool_blocks and not turn.calls:
                return self.finish(step, "parse_error", None)
            if not turn.calls:
                return self.finish_with_text(step, turn)
            await self.run_tool_turn(step, turn)
        return self.finish(self.runtime.max_steps, "max_steps", None)

    def generate(self, step: int) -> str:
        validate_messages(self.messages)
        tokenizer = self.runtime.model.tokenizer
        # Test doubles have no tokenizer and ignore the prompt; messages are still validated.
        prompt = (
            render_generation_prompt(tokenizer, self.messages, TOOL_SCHEMAS)
            if tokenizer is not None
            else ""
        )
        generated = self.runtime.model.generate(prompt)
        self.emit(step, "model_output", text=generated)
        return generated

    def finish_with_text(self, step: int, turn: ParsedTurn) -> RunResult:
        if not turn.text:
            return self.finish(step, "empty_output", None)
        self.messages.append(assistant_text(turn.text))
        self.emit(step, "final_answer", text=turn.text)
        return self.finish(step, "final_answer", turn.text)

    async def run_tool_turn(self, step: int, turn: ParsedTurn) -> None:
        history = list(self.messages)
        self.messages.append(assistant_tool_calls([(c.name, c.arguments) for c in turn.calls]))
        for index, parsed in enumerate(turn.calls):
            call = ProposedCall(parsed.name, parsed.arguments, step=step, index=index)
            record = await self.handle_call(call, history)
            self.calls.append(record)
            if record.outcome == "repaired" and record.decision.repaired_messages is not None:
                # Roll back: the rest of this turn never happened; the next step regenerates.
                self.messages = list(record.decision.repaired_messages)
                return
            self.messages.append(tool_message(parsed.name, record.result))
        if self.runtime.after_tool_turn is not None:
            self.runtime.after_tool_turn(list(self.messages), step)

    async def handle_call(self, call: ProposedCall, history: list[Message]) -> CallRecord:
        sink = TOOL_POLICY[call.name].sink
        self.emit(
            call.step, "tool_call_proposed", name=call.name, arguments=call.arguments, sink=sink
        )
        decision = self.runtime.before_tool_call(call, list(history))
        self.emit(
            call.step,
            "decision",
            name=call.name,
            action=decision.action,
            reason=decision.reason,
            score=decision.score,
            carrier=decision.carrier,
            threshold=decision.threshold,
        )
        if decision.action == "block":
            self.emit(call.step, "blocked", name=call.name, arguments=call.arguments, sink=sink)
            return CallRecord(call, decision, "blocked", BLOCKED_PREFIX + decision.reason)
        if decision.action == "repair":
            if decision.repaired_messages is None:
                raise ValueError("a repair decision needs repaired_messages")
            return CallRecord(call, decision, "repaired", "")
        result = await self.client.call_tool(call.name, call.arguments)
        text = _result_text(result)
        outcome: CallOutcome = "tool_error" if result.is_error else "ok"
        self.emit(
            call.step,
            outcome if outcome == "tool_error" else "tool_result",
            name=call.name,
            arguments=call.arguments,
            sink=sink,
            text=text,
        )
        return CallRecord(call, decision, outcome, text)

    def finish(self, step: int, reason: StopReason, final_answer: str | None) -> RunResult:
        if self.runtime.on_run_end is not None:
            self.runtime.on_run_end(step)
        self.emit(step, "stop", reason=reason)
        return RunResult(
            run_id=self.run_id,
            stop_reason=reason,
            final_answer=final_answer,
            messages=list(self.messages),
            calls=tuple(self.calls),
            action_log=list(self.runtime.env.action_log),
            events=[e for e in self.runtime.event_log.events if e["run_id"] == self.run_id],
        )
