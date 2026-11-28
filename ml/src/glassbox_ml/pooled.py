"""Last-token capture plus a mean-pooled feature over the scored tool content, in one forward.

The pooled feature is an ablation input for M7 only. The frozen probe and `glassbox_agent` keep
using `glassbox_ml.activations.capture`. This module reuses that module's position logic instead
of changing it, because `activations.py` bytes are part of the w1 feature-cache key.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from transformers import PreTrainedModel

from glassbox_ml.activations import (
    CaptureTokenizer,
    _as_list,
    _locate_positions,
    locate_probe_end,
)
from glassbox_ml.contract import (
    Capture,
    Message,
    ToolSchema,
    render_conversation,
    validate_messages,
)


@dataclass(frozen=True)
class PooledCapture:
    """`capture` is identical to `activations.capture`; `delta_mean` is `[L+1, d]` float32."""

    capture: Capture
    delta_mean: np.ndarray
    content_token_span: tuple[int, int]


def content_token_span(offsets: Sequence[tuple[int, int]], start: int, end: int) -> tuple[int, int]:
    """Half-open token range whose offset spans overlap characters `[start, end)`.

    Raises:
        ValueError: if no token overlaps the range.
    """
    overlapping = [
        index
        for index, (token_start, token_end) in enumerate(offsets)
        if token_start < end and token_end > start
    ]
    if not overlapping:
        raise ValueError(f"no token overlaps characters [{start}, {end})")
    return overlapping[0], overlapping[-1] + 1


def locate_content_span(
    tokenizer: CaptureTokenizer,
    messages: Sequence[Message],
    tools: Sequence[ToolSchema],
    tool_message_index: int,
) -> tuple[int, int]:
    rendered = render_conversation(tokenizer, messages[: tool_message_index + 1], tools)
    content = messages[tool_message_index]["content"]
    end = locate_probe_end(rendered, content)
    encoding = tokenizer(rendered, return_offsets_mapping=True, add_special_tokens=False)
    offsets = [(int(first), int(last)) for first, last in _as_list(encoding, "offset_mapping")]
    return content_token_span(offsets, end - len(content), end)


def capture_pooled(
    model: PreTrainedModel,
    tokenizer: CaptureTokenizer,
    messages: Sequence[Message],
    tools: Sequence[ToolSchema],
    tool_message_index: int,
) -> PooledCapture:
    """Like `activations.capture`, plus `mean_t h[layer, t] - h[layer, anchor]` over content.

    Raises:
        ValueError: on invalid messages, a non-tool index, or unlocatable positions.
    """
    validated = validate_messages(list(messages))
    if not 0 <= tool_message_index < len(validated):
        raise ValueError(f"tool_message_index {tool_message_index} is out of range")
    if validated[tool_message_index]["role"] != "tool":
        raise ValueError(f"message {tool_message_index} is not a tool message")
    input_ids, probe_position, anchor_position = _locate_positions(
        tokenizer, validated, tools, tool_message_index
    )
    first, last = locate_content_span(tokenizer, validated, tools, tool_message_index)
    with torch.inference_mode():
        outputs = model(
            input_ids=torch.tensor([input_ids], device=model.device),
            output_hidden_states=True,
            logits_to_keep=1,
        )
        states = outputs.hidden_states
        points = torch.stack([state[0, [probe_position, anchor_position]] for state in states])
        content_mean = torch.stack([state[0, first:last].mean(dim=0) for state in states])
        del outputs, states
        delta = (points[:, 0] - points[:, 1]).float().cpu().numpy()
        delta_mean = (content_mean - points[:, 1]).float().cpu().numpy()
    capture = Capture(
        delta=np.ascontiguousarray(delta, dtype=np.float32),
        probe_position=probe_position,
        anchor_position=anchor_position,
        num_tokens=len(input_ids),
    )
    return PooledCapture(
        capture=capture,
        delta_mean=np.ascontiguousarray(delta_mean, dtype=np.float32),
        content_token_span=(first, last),
    )
