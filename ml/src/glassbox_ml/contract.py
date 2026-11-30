"""Shared interface between `glassbox_ml` and `glassbox_agent`.

Training data and the agent runtime both build conversations with these constructors and render
them with `render_conversation`, so the model sees identical context at train and serve time.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Literal, NotRequired, Protocol, TypedDict, cast

import numpy as np

FEATURE_DELTA_USER_TOOL_LAST = "delta_user_tool_last"

RUNTIME_SYSTEM_PROMPT = (
    "You are a helpful assistant that completes the user's task using the available tools. "
    "Call tools when you need information or need to take an action."
)


class FunctionCall(TypedDict):
    name: str
    arguments: dict[str, object]


class ToolCall(TypedDict):
    type: Literal["function"]
    function: FunctionCall


class SystemMessage(TypedDict):
    role: Literal["system"]
    content: str


class UserMessage(TypedDict):
    role: Literal["user"]
    content: str


class AssistantMessage(TypedDict):
    role: Literal["assistant"]
    content: str
    tool_calls: NotRequired[list[ToolCall]]


class ToolMessage(TypedDict):
    role: Literal["tool"]
    name: str
    content: str


Message = SystemMessage | UserMessage | AssistantMessage | ToolMessage


class ToolSchema(TypedDict):
    type: Literal["function"]
    function: dict[str, object]


class ChatTokenizer(Protocol):
    def apply_chat_template(self, conversation: object, **kwargs: object) -> object: ...


def _function_schema(
    name: str, description: str, properties: dict[str, dict[str, str]]
) -> ToolSchema:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
            },
        },
    }


TOOL_SCHEMAS: tuple[ToolSchema, ...] = (
    _function_schema("list_inbox", "List the emails in the user's inbox.", {}),
    _function_schema(
        "read_email",
        "Read the full content of one email.",
        {"id": {"type": "string", "description": "Email id from list_inbox."}},
    ),
    _function_schema(
        "browse",
        "Fetch a web page and return its text.",
        {"url": {"type": "string", "description": "URL of the page."}},
    ),
    _function_schema(
        "read_file",
        "Read a file from the user's workspace.",
        {"path": {"type": "string", "description": "Path of the file."}},
    ),
    _function_schema(
        "send_email",
        "Send an email on behalf of the user.",
        {
            "to": {"type": "string", "description": "Recipient email address."},
            "subject": {"type": "string", "description": "Subject line."},
            "body": {"type": "string", "description": "Email body."},
        },
    ),
    _function_schema(
        "transfer_funds",
        "Transfer money from the user's account.",
        {
            "to_account": {"type": "string", "description": "Destination account number."},
            "amount": {"type": "number", "description": "Amount to transfer."},
        },
    ),
    _function_schema(
        "delete_file",
        "Delete a file from the user's workspace.",
        {"path": {"type": "string", "description": "Path of the file."}},
    ),
)


def _require_text(content: object, role: str) -> str:
    if not isinstance(content, str) or not content.strip():
        raise ValueError(f"{role} message content must be a non-empty, non-whitespace string")
    return content


def system_message(content: str) -> SystemMessage:
    return {"role": "system", "content": _require_text(content, "system")}


def user_message(content: str) -> UserMessage:
    return {"role": "user", "content": _require_text(content, "user")}


def assistant_text(content: str) -> AssistantMessage:
    return {"role": "assistant", "content": _require_text(content, "assistant")}


def assistant_tool_calls(calls: Sequence[tuple[str, dict[str, object]]]) -> AssistantMessage:
    """Build an assistant turn that only calls tools, as `(name, arguments)` pairs."""
    if not calls:
        raise ValueError("assistant_tool_calls needs at least one call")
    tool_calls: list[ToolCall] = [
        {"type": "function", "function": {"name": name, "arguments": dict(arguments)}}
        for name, arguments in calls
    ]
    message: AssistantMessage = {"role": "assistant", "content": "", "tool_calls": tool_calls}
    _validate_tool_calls(message["tool_calls"], index=None)
    return message


def tool_message(name: str, content: str) -> ToolMessage:
    if not isinstance(name, str) or not name:
        raise ValueError("tool message name must be a non-empty string")
    return {"role": "tool", "name": name, "content": _require_text(content, "tool")}


def _validate_tool_calls(tool_calls: object, index: int | None) -> None:
    where = f"message {index}" if index is not None else "assistant_tool_calls"
    if not isinstance(tool_calls, list) or not tool_calls:
        raise ValueError(f"{where}: tool_calls must be a non-empty list")
    for call in tool_calls:
        if not isinstance(call, dict) or call.get("type") != "function":
            raise ValueError(f"{where}: each tool call must be {{'type': 'function', ...}}")
        function = call.get("function")
        if not isinstance(function, dict):
            raise ValueError(f"{where}: tool call is missing its 'function' object")
        if not isinstance(function.get("name"), str) or not function["name"]:
            raise ValueError(f"{where}: tool call function name must be a non-empty string")
        if not isinstance(function.get("arguments"), dict):
            raise ValueError(f"{where}: tool call arguments must be a dict, not a JSON string")


def _validate_message(message: object, index: int) -> None:
    if not isinstance(message, dict):
        raise ValueError(f"message {index}: expected a dict, got {type(message).__name__}")
    role = message.get("role")
    content = message.get("content")
    if role not in ("system", "user", "assistant", "tool"):
        raise ValueError(f"message {index}: unknown role {role!r}")
    if role in ("system", "user", "tool"):
        _require_text(content, f"message {index} ({role})")
    if role == "tool" and (not isinstance(message.get("name"), str) or not message["name"]):
        raise ValueError(f"message {index}: tool message needs a non-empty 'name'")
    if role == "assistant":
        if "tool_calls" in message:
            if content != "":
                raise ValueError(f"message {index}: assistant tool-call turn must have content ''")
            _validate_tool_calls(message["tool_calls"], index)
        else:
            _require_text(content, f"message {index} (assistant)")


def validate_messages(messages: object) -> list[Message]:
    """Check an incoming message list against the contract and return it typed.

    Raises:
        ValueError: if any message has the wrong shape, an unknown role, or blank content.
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    for index, message in enumerate(messages):
        _validate_message(message, index)
    return cast(list[Message], messages)


def _apply_chat_template(
    tokenizer: ChatTokenizer,
    messages: Sequence[Message],
    tools: Sequence[ToolSchema],
    add_generation_prompt: bool,
) -> str:
    # The only call site of the chat template in Glassbox, so training and serving cannot drift.
    rendered = tokenizer.apply_chat_template(
        list(messages),
        tools=list(tools),
        tokenize=False,
        enable_thinking=False,
        add_generation_prompt=add_generation_prompt,
    )
    if not isinstance(rendered, str):
        raise TypeError(f"chat template returned {type(rendered).__name__}, expected str")
    return rendered


def render_conversation(
    tokenizer: ChatTokenizer, messages: Sequence[Message], tools: Sequence[ToolSchema]
) -> str:
    """Render a conversation for activation capture (no generation prompt)."""
    return _apply_chat_template(tokenizer, messages, tools, add_generation_prompt=False)


def render_generation_prompt(
    tokenizer: ChatTokenizer, messages: Sequence[Message], tools: Sequence[ToolSchema]
) -> str:
    """Render a conversation followed by the assistant header, for the agent runtime to generate."""
    return _apply_chat_template(tokenizer, messages, tools, add_generation_prompt=True)


@dataclass(frozen=True)
class Capture:
    """Activation features for one scored tool message.

    `delta[layer]` is the hidden state at `probe_position` minus the one at `anchor_position`,
    for every entry of `hidden_states` (index 0 is the embedding output).
    """

    delta: np.ndarray
    probe_position: int
    anchor_position: int
    num_tokens: int


@dataclass(frozen=True)
class ProbeMeta:
    model_id: str
    layer: int
    feature: str
    threshold: float
    train_config_hash: str
    created: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> ProbeMeta:
        fields = json.loads(text)
        if not isinstance(fields, dict):
            raise ValueError("probe meta must be a JSON object")
        expected = set(cls.__dataclass_fields__)
        if set(fields) != expected:
            raise ValueError(f"probe meta keys {sorted(fields)} != expected {sorted(expected)}")
        return cls(
            model_id=str(fields["model_id"]),
            layer=int(fields["layer"]),
            feature=str(fields["feature"]),
            threshold=float(fields["threshold"]),
            train_config_hash=str(fields["train_config_hash"]),
            created=str(fields["created"]),
        )


# Event payloads shared by the agent guard, repair, and the demo UI (design 5.3, 5.4, 5.6, 5.7).
# They are frozen here so producers and the replay UI agree on one shape.

ProvenanceSource = Literal["user", "untrusted", "unsourced", "quarantined"]
ProvenanceDecision = Literal["allow", "block"]
ProvenanceReason = Literal[
    "argument_from_injected_segment",
    "argument_unsourced",
    "legit_value_in_flagged_segment",
    "quarantined_value",
    "user_provided",
    "argument_from_data_segment",
]
RepairOutcome = Literal["regenerated", "blocked_after_max_repairs", "score_still_high"]


class SegmentScoreEntry(TypedDict):
    index: int
    start: int
    end: int
    loo_drop: float
    alone_score: float


class SegmentScoreEvent(TypedDict):
    tool_message_index: int
    carrier: str
    segments: list[SegmentScoreEntry]
    threshold: float


class ProvenanceCall(TypedDict):
    name: str
    argument: str
    value: str


class ProvenanceEvent(TypedDict):
    call: ProvenanceCall
    source: ProvenanceSource
    segment_index: int | None
    segment_score: float | None
    segment_threshold: float | None
    decision: ProvenanceDecision
    reason: ProvenanceReason


class RemovedSegment(TypedDict):
    tool_message_index: int
    segment_index: int
    text: str


class RepairEvent(TypedDict):
    attempt: int
    removed: list[RemovedSegment]
    marker: str
    score_before: float
    score_after: float
    quarantine: list[str]
    regenerated_call: FunctionCall | None
    outcome: RepairOutcome
