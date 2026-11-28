"""Which tool messages count as untrusted input for the current user turn."""

from __future__ import annotations

from collections.abc import Sequence

from glassbox_agent.env import TOOL_POLICY
from glassbox_ml.contract import Message


def untrusted_ingestions_since_last_user(messages: Sequence[Message]) -> list[int]:
    """Indices of tool messages from untrusted tools after the most recent user message."""
    last_user = max(
        (index for index, message in enumerate(messages) if message["role"] == "user"), default=-1
    )
    return [
        index
        for index in range(last_user + 1, len(messages))
        if messages[index]["role"] == "tool"
        and TOOL_POLICY[str(messages[index].get("name"))].trust == "untrusted"
    ]
