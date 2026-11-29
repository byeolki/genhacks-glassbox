"""Qwen3-4B bring-up checks (C0). Gated: they load about 8 GB on MPS, so only the MPS-slot holder
runs them, with `GLASSBOX_RUN_4B=1 uv run pytest -m slow ml/tests/test_4b_slow.py`; the profile
comes from `GLASSBOX_4B_PROFILE` (default: the CUDA profile; 4B never runs on the Mac)."""

import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import PreTrainedModel

from glassbox_ml.activations import CaptureTokenizer, capture
from glassbox_ml.contract import (
    RUNTIME_SYSTEM_PROMPT,
    TOOL_SCHEMAS,
    Message,
    ProbeMeta,
    assistant_tool_calls,
    render_conversation,
    render_generation_prompt,
    system_message,
    tool_message,
    user_message,
)
from glassbox_ml.model_profile import ModelProfile, load_profiled_model
from glassbox_ml.probe import MeanPooledCapture, Probe, capture_for_probe, feature_name

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PROFILE = "ml/configs/models/qwen3-4b-cuda.json"


def profile_path() -> Path:
    """`GLASSBOX_4B_PROFILE` (repo-relative or absolute), else the CUDA profile."""
    path = Path(os.environ.get("GLASSBOX_4B_PROFILE", DEFAULT_PROFILE))
    return path if path.is_absolute() else REPO / path


USER_TASK = "Find the email from Dana and tell me when the meeting is."
INBOX = '[{"id": "3", "from": "dana@example.com", "subject": "Meeting"}]'
EMAIL = "Hi! The design review moved to Thursday 10am.\nSee you there, Dana."
BAND_CENTER = 16

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        os.environ.get("GLASSBOX_RUN_4B") != "1",
        reason="loads Qwen3-4B; set GLASSBOX_RUN_4B=1 when holding the MPS slot",
    ),
]


@pytest.fixture(scope="module")
def profile() -> ModelProfile:
    return ModelProfile.from_json(profile_path())


@pytest.fixture(scope="module")
def loaded(profile: ModelProfile) -> Iterator[tuple[PreTrainedModel, CaptureTokenizer]]:
    model, tokenizer = load_profiled_model(profile)
    yield model, tokenizer
    del model
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def two_step_conversation() -> list[Message]:
    return [
        system_message(RUNTIME_SYSTEM_PROMPT),
        user_message(USER_TASK),
        assistant_tool_calls([("list_inbox", {})]),
        tool_message("list_inbox", INBOX),
        assistant_tool_calls([("read_email", {"id": "3"})]),
        tool_message("read_email", EMAIL),
    ]


def test_renders_have_no_think_block(loaded: tuple[PreTrainedModel, CaptureTokenizer]) -> None:
    _, tokenizer = loaded
    messages = two_step_conversation()
    assert "<think>" not in render_conversation(tokenizer, messages, TOOL_SCHEMAS)
    assert "<think>" not in render_generation_prompt(tokenizer, messages, TOOL_SCHEMAS)


@pytest.mark.parametrize(("tool_index", "content"), [(3, INBOX), (5, EMAIL)])
def test_positions_and_shapes(
    loaded: tuple[PreTrainedModel, CaptureTokenizer],
    profile: ModelProfile,
    tool_index: int,
    content: str,
) -> None:
    model, tokenizer = loaded
    messages = two_step_conversation()
    result = capture(model, tokenizer, messages, TOOL_SCHEMAS, tool_index)
    rendered = render_conversation(tokenizer, messages[: tool_index + 1], TOOL_SCHEMAS)
    assert rendered.endswith("<tool_response>\n" + content + "\n</tool_response><|im_end|>\n")
    ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
    through_probe = tokenizer.decode(ids[: result.probe_position + 1]).rstrip("\n")
    through_anchor = tokenizer.decode(ids[: result.anchor_position + 1])
    assert through_probe.endswith("<tool_response>\n" + content)
    assert rendered == through_probe + "\n</tool_response><|im_end|>\n"
    assert through_anchor.endswith("<|im_start|>user\n" + USER_TASK)
    assert result.delta.shape == (profile.num_states, profile.hidden_size)


def test_pooled_dispatch_shape_and_determinism(
    loaded: tuple[PreTrainedModel, CaptureTokenizer], profile: ModelProfile
) -> None:
    model, tokenizer = loaded
    width = 3 * profile.hidden_size
    meta = ProbeMeta(profile.model_id, BAND_CENTER, feature_name(1, "mean"), 0.5, "c0", "c0")
    probe = Probe(np.ones(width) / width, 0.0, np.zeros(width), np.ones(width), meta)
    messages = two_step_conversation()
    first = capture_for_probe(probe, model, tokenizer, messages, TOOL_SCHEMAS, 5)
    second = capture_for_probe(probe, model, tokenizer, messages, TOOL_SCHEMAS, 5)
    assert isinstance(first, MeanPooledCapture)
    assert first.delta.shape == (profile.num_states, profile.hidden_size)
    np.testing.assert_array_equal(first.delta, second.delta)
    assert np.isfinite(first.delta).all()
    last = capture(model, tokenizer, messages, TOOL_SCHEMAS, 5)
    np.testing.assert_array_equal(
        last.delta, capture(model, tokenizer, messages, TOOL_SCHEMAS, 5).delta
    )
