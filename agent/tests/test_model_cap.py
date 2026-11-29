import pytest
import torch

from glassbox_agent.model import HFAgentModel


def capped_model(max_input_tokens: int | None) -> HFAgentModel:
    # `_cap` needs no weights; the model and tokenizer are never touched.
    return HFAgentModel(None, None, max_input_tokens=max_input_tokens)  # type: ignore[arg-type]


def test_long_input_keeps_its_end_and_is_recorded() -> None:
    model = capped_model(4)
    capped = model._cap(torch.arange(10).unsqueeze(0))
    assert capped.tolist() == [[6, 7, 8, 9]]
    assert model.truncations == [10]


def test_short_input_is_untouched() -> None:
    model = capped_model(4)
    ids = torch.arange(3).unsqueeze(0)
    assert model._cap(ids) is ids
    assert model.truncations == []


def test_no_cap_means_no_truncation() -> None:
    model = capped_model(None)
    assert model._cap(torch.arange(5000).unsqueeze(0)).shape[1] == 5000


def test_invalid_cap_is_rejected() -> None:
    with pytest.raises(ValueError, match="max_input_tokens"):
        capped_model(0)
