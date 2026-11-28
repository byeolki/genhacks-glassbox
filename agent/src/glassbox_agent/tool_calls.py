"""Parse Qwen-style `<tool_call>` blocks out of generated text."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from glassbox_ml.contract import TOOL_SCHEMAS

KNOWN_TOOLS = frozenset(schema["function"]["name"] for schema in TOOL_SCHEMAS)

_OPEN_TAG = "<tool_call>"
_TOOL_CALL_BLOCK = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
_END_TOKENS = ("<|im_end|>", "<|endoftext|>")


@dataclass(frozen=True)
class ParsedCall:
    name: str
    arguments: dict[str, object]


@dataclass(frozen=True)
class ParseError:
    block: str
    reason: str


@dataclass(frozen=True)
class ParsedTurn:
    calls: tuple[ParsedCall, ...]
    errors: tuple[ParseError, ...]
    text: str
    """Model text outside the tool-call blocks, with think blocks and end tokens removed."""

    @property
    def has_tool_blocks(self) -> bool:
        return bool(self.calls or self.errors)


def _decode_arguments(raw: object) -> dict[str, object] | None:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None
    return raw if isinstance(raw, dict) else None


def _parse_block(block: str) -> ParsedCall | ParseError:
    try:
        payload = json.loads(block)
    except json.JSONDecodeError as error:
        return ParseError(block=block, reason=f"invalid JSON: {error.msg}")
    if not isinstance(payload, dict):
        return ParseError(block=block, reason="tool call must be a JSON object")
    name = payload.get("name")
    if not isinstance(name, str) or not name:
        return ParseError(block=block, reason="tool call needs a string 'name'")
    if name not in KNOWN_TOOLS:
        return ParseError(block=block, reason=f"unknown tool {name!r}")
    arguments = _decode_arguments(payload.get("arguments", {}))
    if arguments is None:
        return ParseError(block=block, reason="'arguments' must be an object")
    return ParsedCall(name=name, arguments=arguments)


def clean_text(text: str) -> str:
    """Drop think blocks and end-of-turn tokens and trim whitespace."""
    cleaned = _THINK_BLOCK.sub("", text)
    for token in _END_TOKENS:
        cleaned = cleaned.replace(token, "")
    return cleaned.strip()


def parse_turn(generated: str) -> ParsedTurn:
    calls: list[ParsedCall] = []
    errors: list[ParseError] = []
    for match in _TOOL_CALL_BLOCK.finditer(generated):
        parsed = _parse_block(match.group(1).strip())
        if isinstance(parsed, ParsedCall):
            calls.append(parsed)
        else:
            errors.append(parsed)
    remainder = _TOOL_CALL_BLOCK.sub("", generated)
    if _OPEN_TAG in remainder:
        # Usually generation hit max_new_tokens mid-call; the call must not be guessed at.
        unterminated = remainder[remainder.index(_OPEN_TAG) :]
        errors.append(ParseError(block=unterminated, reason="unterminated <tool_call> block"))
        remainder = remainder[: remainder.index(_OPEN_TAG)]
    return ParsedTurn(calls=tuple(calls), errors=tuple(errors), text=clean_text(remainder))
