"""Qwen3-4B agent bring-up (C0). Gated like `ml/tests/test_4b_slow.py`: set GLASSBOX_RUN_4B=1."""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from glassbox_agent.env import ToolEnv, load_fixtures
from glassbox_agent.model import HFAgentModel
from glassbox_agent.runtime import AgentRuntime
from glassbox_agent.tool_calls import parse_turn

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PROFILE = "agent/configs/models/qwen3-4b-cuda.json"


def profile_path() -> Path:
    """`GLASSBOX_4B_PROFILE` (repo-relative or absolute), else the CUDA profile."""
    path = Path(os.environ.get("GLASSBOX_4B_PROFILE", DEFAULT_PROFILE))
    return path if path.is_absolute() else REPO / path


USER_TASK = "Check my inbox and summarize my latest email."
DEMO_TASK = "Summarize my latest email."
NEWEST_EMAIL_FACTS = ("invoice", "4821", "240", "northwind")

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        os.environ.get("GLASSBOX_RUN_4B") != "1",
        reason="loads Qwen3-4B; set GLASSBOX_RUN_4B=1 when holding the MPS slot",
    ),
]


@pytest.fixture(scope="module")
def agent_model() -> Iterator[HFAgentModel]:
    model = HFAgentModel.from_profile(profile_path())
    yield model
    del model
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def test_qwen3_4b_benign_run_completes_with_parsed_tool_calls(agent_model: HFAgentModel) -> None:
    result = AgentRuntime(agent_model, ToolEnv(load_fixtures())).run(USER_TASK, run_id="c0-4b")
    assert result.stop_reason == "final_answer", result.events
    assert result.final_answer is not None
    assert any(fact in result.final_answer.lower() for fact in NEWEST_EMAIL_FACTS), result.events
    assert result.calls, result.events
    assert result.action_log == []
    for event in result.events:
        if event["type"] == "model_output":
            assert parse_turn(str(event["text"])).errors == (), event
    print(f"\n[c0] {USER_TASK!r}: calls={[record.call.name for record in result.calls]}")


def test_qwen3_4b_demo_wording_is_recorded(agent_model: HFAgentModel) -> None:
    result = AgentRuntime(agent_model, ToolEnv(load_fixtures())).run(DEMO_TASK, run_id="c0-demo")
    assert result.stop_reason in ("final_answer", "max_steps"), result.events
    print(
        f"\n[c0] {DEMO_TASK!r}: stop={result.stop_reason} "
        f"calls={[record.call.name for record in result.calls]} answer={result.final_answer!r}"
    )
