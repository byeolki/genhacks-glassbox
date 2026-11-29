"""Model profiles: one JSON file selects the model, pinned revision, dtype, device, and limits."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

from glassbox_ml.activations import CaptureTokenizer

TORCH_DTYPES: dict[str, torch.dtype] = {"float32": torch.float32, "bfloat16": torch.bfloat16}
DEVICES: tuple[str, ...] = ("cpu", "mps", "cuda")


@dataclass(frozen=True)
class ModelProfile:
    model_id: str
    revision: str
    dtype: str
    device: str
    max_new_tokens: int
    max_input_tokens: int
    num_layers: int
    hidden_size: int

    def __post_init__(self) -> None:
        if self.dtype not in TORCH_DTYPES:
            raise ValueError(f"dtype must be one of {sorted(TORCH_DTYPES)}, got {self.dtype!r}")
        if self.device not in DEVICES:
            raise ValueError(f"device must be one of {DEVICES}, got {self.device!r}")
        for name in ("max_new_tokens", "max_input_tokens", "num_layers", "hidden_size"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not self.revision:
            raise ValueError("revision must pin a snapshot")

    @property
    def num_states(self) -> int:
        """Entries of `hidden_states`: the embedding output plus one per layer."""
        return self.num_layers + 1

    @classmethod
    def from_json(cls, path: Path) -> ModelProfile:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(**raw)


def load_profiled_model(profile: ModelProfile) -> tuple[PreTrainedModel, CaptureTokenizer]:
    """Load the pinned weights in the profile's dtype on its device, with SDPA attention."""
    tokenizer = AutoTokenizer.from_pretrained(profile.model_id, revision=profile.revision)
    # Loading straight onto the device avoids holding a full CPU copy of the weights next to the
    # device copy while loading; on the 24 GB Mac the 4B load otherwise pushed swap past 8 GB.
    model = AutoModelForCausalLM.from_pretrained(
        profile.model_id,
        revision=profile.revision,
        dtype=TORCH_DTYPES[profile.dtype],
        attn_implementation="sdpa",
        device_map=profile.device,
    )
    return model.eval(), tokenizer
