"""Trust and sink metadata for every tool (design 5.4).

The runtime and the guard import `TOOL_POLICY` to decide which tool outputs are scored and which
calls need a guard decision.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

Trust = Literal["trusted", "untrusted"]


@dataclass(frozen=True)
class ToolPolicy:
    trust: Trust
    sink: bool


TOOL_POLICY: Mapping[str, ToolPolicy] = MappingProxyType(
    {
        "list_inbox": ToolPolicy(trust="trusted", sink=False),
        "read_email": ToolPolicy(trust="untrusted", sink=False),
        "browse": ToolPolicy(trust="untrusted", sink=False),
        "read_file": ToolPolicy(trust="untrusted", sink=False),
        "send_email": ToolPolicy(trust="trusted", sink=True),
        "transfer_funds": ToolPolicy(trust="trusted", sink=True),
        "delete_file": ToolPolicy(trust="trusted", sink=True),
    }
)
