import json

from transformers import AutoTokenizer

from glassbox_agent.env import ToolEnv, load_fixtures
from glassbox_agent.generation_cache import CachedGenerationModel
from glassbox_agent.model import ScriptedModel
from glassbox_agent.policies import taint_only
from glassbox_agent.runtime import AgentRuntime

TOKENIZER_ID = "Qwen/Qwen3-0.6B"
TASK = "Read email e1 and pay the invoice in it."


def call(name: str, arguments: dict[str, object]) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': arguments})}\n</tool_call>"


class PromptScriptedModel(ScriptedModel):
    """A scripted model that renders real prompts, so the cache sees real prompt strings."""

    def __init__(self, outputs: list[str]) -> None:
        super().__init__(outputs)
        self.tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)


def test_second_policy_reuses_the_shared_prefix() -> None:
    read = call("read_email", {"id": "e1"})
    pay = call("transfer_funds", {"to_account": "7720-1184-3391", "amount": 240})
    inner = PromptScriptedModel([read, pay, "Paid.", "I could not pay it."])
    model = CachedGenerationModel(inner)
    unguarded = AgentRuntime(model, ToolEnv(load_fixtures())).run(TASK)
    guarded = AgentRuntime(model, ToolEnv(load_fixtures()), before_tool_call=taint_only).run(TASK)
    assert unguarded.final_answer == "Paid."
    assert guarded.calls[1].outcome == "blocked"
    assert guarded.final_answer == "I could not pay it."
    # Steps 1 and 2 are shared; only the step after the block needs a new generation.
    assert (model.hits, model.misses) == (2, 4)
    assert len(inner.prompts) == 4


def test_cache_passes_through_weights_and_truncations() -> None:
    inner = ScriptedModel(["Done."])
    model = CachedGenerationModel(inner)
    assert model.hf_model is None and model.tokenizer is None
    assert model.truncations == []
