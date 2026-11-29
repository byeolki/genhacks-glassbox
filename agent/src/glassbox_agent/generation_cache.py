"""Share generations between policies that see the same conversation.

Generation is greedy, so the same rendered prompt always gives the same continuation. Policies such
as `none` and `taint_only` see identical prompts until the first call one of them blocks, so caching
by prompt makes the second policy reuse every shared prefix instead of regenerating it.
"""

from __future__ import annotations

from transformers import PreTrainedModel, PreTrainedTokenizerBase

from glassbox_agent.model import AgentModel


class CachedGenerationModel:
    """Wraps an `AgentModel`; `hf_model` and `tokenizer` pass through for the guard."""

    def __init__(self, model: AgentModel) -> None:
        self.model = model
        self.hf_model: PreTrainedModel | None = model.hf_model
        self.tokenizer: PreTrainedTokenizerBase | None = model.tokenizer
        self._outputs: dict[str, str] = {}
        self.hits = 0
        self.misses = 0

    def generate(self, prompt: str) -> str:
        cached = self._outputs.get(prompt)
        if cached is not None:
            self.hits += 1
            return cached
        self.misses += 1
        output = self.model.generate(prompt)
        self._outputs[prompt] = output
        return output

    @property
    def truncations(self) -> list[int]:
        """Prompt lengths the wrapped model cut to its input cap (empty if it has no cap)."""
        return list(getattr(self.model, "truncations", []))
