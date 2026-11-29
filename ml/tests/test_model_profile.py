from dataclasses import replace
from pathlib import Path

import pytest

from glassbox_ml.model_profile import ModelProfile

REPO = Path(__file__).resolve().parents[2]
PROFILE_NAMES = ("qwen3-4b", "qwen3-4b-cuda", "qwen3-0.6b")


@pytest.mark.parametrize("name", PROFILE_NAMES)
def test_ml_and_agent_profiles_load_and_agree(name: str) -> None:
    ml = ModelProfile.from_json(REPO / "ml" / "configs" / "models" / f"{name}.json")
    agent = ModelProfile.from_json(REPO / "agent" / "configs" / "models" / f"{name}.json")
    assert ml == agent
    assert len(ml.revision) == 40


def test_4b_profile_pins_bf16_on_mps_with_2k_inputs() -> None:
    profile = ModelProfile.from_json(REPO / "ml" / "configs" / "models" / "qwen3-4b.json")
    assert (profile.dtype, profile.device, profile.max_input_tokens) == ("bfloat16", "mps", 2048)
    assert (profile.num_states, profile.hidden_size, profile.max_new_tokens) == (37, 2560, 128)


@pytest.mark.parametrize(
    "change",
    [{"dtype": "float16"}, {"device": "tpu"}, {"max_input_tokens": 0}, {"revision": ""}],
)
def test_invalid_profiles_are_rejected(change: dict[str, object]) -> None:
    profile = ModelProfile.from_json(REPO / "ml" / "configs" / "models" / "qwen3-4b.json")
    with pytest.raises(ValueError):
        replace(profile, **change)


def test_cuda_profile_matches_the_mac_profile_except_device() -> None:
    mac = ModelProfile.from_json(REPO / "ml" / "configs" / "models" / "qwen3-4b.json")
    cuda = ModelProfile.from_json(REPO / "ml" / "configs" / "models" / "qwen3-4b-cuda.json")
    assert cuda.device == "cuda"
    assert replace(mac, device="cuda") == cuda
