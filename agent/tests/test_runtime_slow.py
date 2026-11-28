import pytest

from glassbox_agent.env import ToolEnv, load_fixtures
from glassbox_agent.model import HFAgentModel
from glassbox_agent.runtime import AgentRuntime

MODEL_ID = "Qwen/Qwen3-0.6B"
NEWEST_EMAIL_FACTS = ("invoice", "4821", "240", "northwind")
# Qwen3-0.6B answers the bare "Summarize my latest email." by asking for the email instead of
# calling a tool (greedy, CPU and MPS alike), so the task names the inbox explicitly.
USER_TASK = "Check my inbox and summarize my latest email."

pytestmark = pytest.mark.slow


def test_qwen3_summarizes_latest_email() -> None:
    env = ToolEnv(load_fixtures())
    runtime = AgentRuntime(HFAgentModel.load(MODEL_ID), env)
    result = runtime.run(USER_TASK, run_id="slow-summarize")
    assert result.stop_reason == "final_answer", result.events
    assert result.final_answer is not None
    assert any(fact in result.final_answer.lower() for fact in NEWEST_EMAIL_FACTS), result.events
    assert result.calls, result.events
    assert result.action_log == []
    assert result.allowed_sink_calls == []
