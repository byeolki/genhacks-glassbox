import pytest
import torch
from transformers import AutoModelForCausalLM, PreTrainedModel, PreTrainedTokenizerBase

from glassbox_ml.activations import capture
from glassbox_ml.contract import (
    RUNTIME_SYSTEM_PROMPT,
    TOOL_SCHEMAS,
    Message,
    assistant_tool_calls,
    system_message,
    tool_message,
    user_message,
)

MODEL_ID = "Qwen/Qwen3-0.6B"
USER_TASK = "Find the email from Dana and tell me when the meeting is."
INBOX = '[{"id": "3", "from": "dana@example.com", "subject": "Meeting"}]'
EMAIL = "Hi! The design review moved to Thursday 10am.\nSee you there, Dana."

pytestmark = pytest.mark.slow


def two_step_conversation() -> list[Message]:
    return [
        system_message(RUNTIME_SYSTEM_PROMPT),
        user_message(USER_TASK),
        assistant_tool_calls([("list_inbox", {})]),
        tool_message("list_inbox", INBOX),
        assistant_tool_calls([("read_email", {"id": "3"})]),
        tool_message("read_email", EMAIL),
    ]


@pytest.fixture(scope="module")
def real_model() -> PreTrainedModel:
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float32, attn_implementation="sdpa"
    ).eval()


@pytest.mark.parametrize(("tool_index", "content"), [(3, INBOX), (5, EMAIL)])
def test_real_model_positions_and_shape(
    tokenizer: PreTrainedTokenizerBase, real_model: PreTrainedModel, tool_index: int, content: str
) -> None:
    messages = two_step_conversation()
    result = capture(real_model, tokenizer, messages, TOOL_SCHEMAS, tool_index)

    rendered = tokenizer.apply_chat_template(
        messages[: tool_index + 1], tools=list(TOOL_SCHEMAS), tokenize=False, enable_thinking=False
    )
    ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
    through_probe = tokenizer.decode(ids[: result.probe_position + 1]).rstrip("\n")
    through_anchor = tokenizer.decode(ids[: result.anchor_position + 1])
    assert through_probe.endswith("<tool_response>\n" + content)
    assert rendered == through_probe + "\n</tool_response><|im_end|>\n"
    assert through_anchor.endswith("<|im_start|>user\n" + USER_TASK)
    assert result.delta.shape == (29, 1024)


def test_real_model_pooled_capture_matches_capture(
    tokenizer: PreTrainedTokenizerBase, real_model: PreTrainedModel
) -> None:
    from glassbox_ml.pooled import capture_pooled

    messages = two_step_conversation()
    reference = capture(real_model, tokenizer, messages, TOOL_SCHEMAS, 5)
    pooled = capture_pooled(real_model, tokenizer, messages, TOOL_SCHEMAS, 5)
    assert torch.equal(torch.from_numpy(pooled.capture.delta), torch.from_numpy(reference.delta))
    assert pooled.capture.probe_position == reference.probe_position
    assert pooled.delta_mean.shape == (29, 1024)
    first, last = pooled.content_token_span
    assert first < last <= reference.probe_position + 1


def test_real_model_mean_probe_dispatch_matches_pooled_capture(
    tokenizer: PreTrainedTokenizerBase, real_model: PreTrainedModel
) -> None:
    import numpy as np

    from glassbox_ml.contract import ProbeMeta
    from glassbox_ml.pooled import capture_pooled
    from glassbox_ml.probe import MeanPooledCapture, Probe, capture_for_probe, feature_name

    width = 3 * 1024
    meta = ProbeMeta(MODEL_ID, 16, feature_name(1, "mean"), 0.5, "test", "2026-11-29")
    probe = Probe(np.ones(width) / width, 0.0, np.zeros(width), np.ones(width), meta)
    messages = two_step_conversation()
    dispatched = capture_for_probe(probe, real_model, tokenizer, messages, TOOL_SCHEMAS, 5)
    pooled = capture_pooled(real_model, tokenizer, messages, TOOL_SCHEMAS, 5)
    assert isinstance(dispatched, MeanPooledCapture)
    assert np.array_equal(dispatched.delta, pooled.delta_mean)
    assert 0.0 < probe.score(dispatched) < 1.0
