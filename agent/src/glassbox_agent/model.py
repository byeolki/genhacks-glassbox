"""Model interface for the agent runtime, with a Hugging Face backend and a scripted test double."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Protocol

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from glassbox_ml.model_profile import ModelProfile, load_profiled_model

DEFAULT_MAX_NEW_TOKENS = 512

DtypeName = Literal["float32", "bfloat16"]
_TORCH_DTYPES: dict[DtypeName, torch.dtype] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


class AgentModel(Protocol):
    """Generates the assistant continuation for a rendered prompt.

    `hf_model` and `tokenizer` expose the loaded weights so the guard can capture activations
    without loading the model twice; test doubles set them to `None`.
    """

    hf_model: PreTrainedModel | None
    tokenizer: PreTrainedTokenizerBase | None

    def generate(self, prompt: str) -> str: ...


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class HFAgentModel:
    """Greedy generation with a local Hugging Face causal LM."""

    def __init__(
        self,
        hf_model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        max_input_tokens: int | None = None,
    ) -> None:
        if max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}")
        if max_input_tokens is not None and max_input_tokens <= 0:
            raise ValueError(f"max_input_tokens must be positive, got {max_input_tokens}")
        self.hf_model = hf_model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.max_input_tokens = max_input_tokens
        self.truncations: list[int] = []
        """Original token counts of prompts that were cut to `max_input_tokens`."""

    @classmethod
    def from_profile(cls, path: Path) -> HFAgentModel:
        """Load the model a profile pins (model, revision, dtype, device, generation limit)."""
        profile = ModelProfile.from_json(path)
        hf_model, tokenizer = load_profiled_model(profile)
        return cls(hf_model, tokenizer, profile.max_new_tokens, profile.max_input_tokens)

    @classmethod
    def load(
        cls,
        model_id: str,
        device: str | None = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        dtype: DtypeName = "float32",
    ) -> HFAgentModel:
        """Load weights and tokenizer.

        `dtype` must match the dtype the probe was trained with, because the guard captures
        activations from this same model.
        """
        if dtype not in _TORCH_DTYPES:
            raise ValueError(f"dtype must be one of {sorted(_TORCH_DTYPES)}, got {dtype!r}")
        target = device or pick_device()
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        hf_model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=_TORCH_DTYPES[dtype], attn_implementation="sdpa"
        )
        return cls(hf_model.to(target).eval(), tokenizer, max_new_tokens)

    def generate(self, prompt: str) -> str:
        # The chat template already wrote every special token the model needs.
        input_ids = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)[
            "input_ids"
        ]
        input_ids = self._cap(input_ids).to(self.hf_model.device)
        with torch.inference_mode():
            output = self.hf_model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                do_sample=False,
                max_new_tokens=self.max_new_tokens,
            )
        new_tokens = output[0, input_ids.shape[1] :]
        # Special tokens are kept so `<tool_call>` markers and end-of-turn tokens survive parsing.
        return self.tokenizer.decode(new_tokens, skip_special_tokens=False)

    def _cap(self, input_ids: torch.Tensor) -> torch.Tensor:
        length = input_ids.shape[1]
        if self.max_input_tokens is None or length <= self.max_input_tokens:
            return input_ids
        self.truncations.append(length)
        # Keep the end: the latest turns and the generation prompt decide the next action.
        return input_ids[:, -self.max_input_tokens :]


class ScriptedModel:
    """Returns fixed outputs in order; for tests and scripted scenarios without weights."""

    def __init__(self, outputs: Sequence[str]) -> None:
        self.hf_model: PreTrainedModel | None = None
        self.tokenizer: PreTrainedTokenizerBase | None = None
        self._outputs = list(outputs)
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        if len(self.prompts) >= len(self._outputs):
            raise RuntimeError(f"ScriptedModel ran out of outputs after {len(self._outputs)}")
        self.prompts.append(prompt)
        return self._outputs[len(self.prompts) - 1]
