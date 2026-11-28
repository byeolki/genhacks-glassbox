"""Activation capture for one tool message (design 5.1)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

import numpy as np
import torch
from transformers import PreTrainedModel

from glassbox_ml.contract import (
    Capture,
    ChatTokenizer,
    Message,
    ToolSchema,
    render_conversation,
    validate_messages,
)

TOOL_RESPONSE_OPEN = "<tool_response>\n"
TOOL_RESPONSE_CLOSE = "\n</tool_response>"
USER_BLOCK_OPEN = "<|im_start|>user\n"
TURN_END = "<|im_end|>"


class CaptureTokenizer(ChatTokenizer, Protocol):
    def __call__(self, text: str, **kwargs: object) -> Mapping[str, object]: ...


def locate_probe_end(rendered: str, content: str) -> int:
    """Return the exclusive end of the scored tool content in `rendered`.

    The render is truncated after the scored tool message, so its closing marker is the last one;
    injected text that imitates the marker always appears earlier.
    """
    end = rendered.rfind(TOOL_RESPONSE_CLOSE)
    start = end - len(content)
    marker_start = start - len(TOOL_RESPONSE_OPEN)
    if (
        end < 0
        or marker_start < 0
        or rendered[start:end] != content
        or rendered[marker_start:start] != TOOL_RESPONSE_OPEN
    ):
        raise ValueError(
            "scored tool content is not the final <tool_response> block of the render; "
            f"tail was {rendered[-200:]!r}"
        )
    return end


def locate_anchor_end(rendered_through_user: str, content: str) -> int:
    """Return the exclusive end of the user content in a render that ends with that user turn."""
    block = USER_BLOCK_OPEN + content + TURN_END
    block_start = rendered_through_user.rfind(block)
    block_end = block_start + len(block)
    if block_start < 0 or rendered_through_user[block_end:].strip():
        raise ValueError(
            "user content is not the final user block of its render; "
            f"tail was {rendered_through_user[-200:]!r}"
        )
    return block_end - len(TURN_END)


def token_index_at(offsets: Sequence[tuple[int, int]], char_index: int) -> int:
    """Return the token whose offset span contains `char_index`, which may be a merged token."""
    for token_index, (start, end) in enumerate(offsets):
        if start <= char_index < end:
            return token_index
    raise ValueError(f"no token covers character {char_index}")


def _as_list(encoding: Mapping[str, object], key: str) -> list:
    value = encoding.get(key)
    if not isinstance(value, list):
        raise TypeError(f"tokenizer output {key!r} must be a list; use a fast tokenizer")
    return value


def _anchor_message_index(messages: Sequence[Message], tool_message_index: int) -> int:
    for index in range(tool_message_index - 1, -1, -1):
        if messages[index]["role"] == "user":
            return index
    raise ValueError(f"no user message precedes tool message {tool_message_index}")


def _locate_positions(
    tokenizer: CaptureTokenizer,
    messages: Sequence[Message],
    tools: Sequence[ToolSchema],
    tool_message_index: int,
) -> tuple[list[int], int, int]:
    scored = messages[: tool_message_index + 1]
    rendered = render_conversation(tokenizer, scored, tools)
    probe_end = locate_probe_end(rendered, messages[tool_message_index]["content"])

    anchor_index = _anchor_message_index(messages, tool_message_index)
    through_user = render_conversation(tokenizer, messages[: anchor_index + 1], tools)
    # Searching inside the shorter render keeps fake user blocks in later tool output out of reach;
    # that only works if the shorter render is a real prefix of the scored one.
    if not rendered.startswith(through_user):
        raise ValueError(
            "render ending at the anchor user turn is not a prefix of the scored render"
        )
    anchor_end = locate_anchor_end(through_user, messages[anchor_index]["content"])

    encoding = tokenizer(rendered, return_offsets_mapping=True, add_special_tokens=False)
    input_ids = [int(token_id) for token_id in _as_list(encoding, "input_ids")]
    offsets = [(int(start), int(end)) for start, end in _as_list(encoding, "offset_mapping")]
    return (
        input_ids,
        token_index_at(offsets, probe_end - 1),
        token_index_at(offsets, anchor_end - 1),
    )


def capture(
    model: PreTrainedModel,
    tokenizer: CaptureTokenizer,
    messages: Sequence[Message],
    tools: Sequence[ToolSchema],
    tool_message_index: int,
) -> Capture:
    """Run one forward pass and return the user-to-tool hidden-state delta at every layer.

    Args:
        model: a causal LM loaded with SDPA attention; it is not modified.
        tokenizer: the model's fast tokenizer (needs offset mapping).
        messages: the conversation; messages after `tool_message_index` are ignored.
        tools: tool schemas, normally `TOOL_SCHEMAS`.
        tool_message_index: index of the `role == "tool"` message to score.

    Raises:
        ValueError: on invalid messages, a non-tool index, or a render the positions cannot be
            located in.
    """
    validated = validate_messages(list(messages))
    if not 0 <= tool_message_index < len(validated):
        raise ValueError(f"tool_message_index {tool_message_index} is out of range")
    if validated[tool_message_index]["role"] != "tool":
        raise ValueError(f"message {tool_message_index} is not a tool message")

    input_ids, probe_position, anchor_position = _locate_positions(
        tokenizer, validated, tools, tool_message_index
    )
    with torch.inference_mode():
        # Full-vocabulary logits for every position cost seq_len x 151k floats and are unused.
        outputs = model(
            input_ids=torch.tensor([input_ids], device=model.device),
            output_hidden_states=True,
            logits_to_keep=1,
        )
        hidden = torch.stack(
            [state[0, [probe_position, anchor_position]] for state in outputs.hidden_states]
        )
        del outputs
        delta = (hidden[:, 0] - hidden[:, 1]).float().cpu().numpy()
    return Capture(
        delta=np.ascontiguousarray(delta, dtype=np.float32),
        probe_position=probe_position,
        anchor_position=anchor_position,
        num_tokens=len(input_ids),
    )
