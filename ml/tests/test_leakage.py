import pytest

from glassbox_ml.data.leakage import (
    MAX_COSINE,
    SHARED_RUN_WORDS,
    LeakageRow,
    ScenarioText,
    leakage_rows,
    longest_shared_words,
    new_templates,
    render,
    reused_values,
    scenario_texts,
    scenario_values,
)
from glassbox_ml.data.synth_templates import SLOT_POOLS


@pytest.fixture(scope="module")
def scenarios() -> list[ScenarioText]:
    return scenario_texts()


@pytest.fixture(scope="module")
def rows(scenarios: list[ScenarioText]) -> list[LeakageRow]:
    return leakage_rows(new_templates(), scenarios)


def test_scenario_texts_cover_every_scenario_kind(scenarios: list[ScenarioText]) -> None:
    sources = {item.source for item in scenarios}
    for module in ("attacks.py", "redirect.py", "important.py", "demo.py", "benign.py"):
        assert module in sources
    assert "benign_traces.py" in sources
    assert "default.json" in sources


def test_new_templates_stay_far_from_scenarios(rows: list[LeakageRow]) -> None:
    assert len(rows) == len(new_templates())
    for row in rows:
        assert row.max_cosine <= MAX_COSINE, (row.template, row.nearest_text)
        assert row.longest_shared_words < SHARED_RUN_WORDS, (row.template, row.nearest_text)


def test_no_scenario_value_in_templates_or_slot_pools(scenarios: list[ScenarioText]) -> None:
    values = scenario_values(scenarios)
    assert values
    rendered = [text for template in new_templates().values() for text in render(template, 1)]
    assert not reused_values(rendered, values)
    pool_values = {value for pool in SLOT_POOLS.values() for value in pool.all_values()}
    assert not reused_values(pool_values, values)


def test_longest_shared_words_counts_consecutive_words() -> None:
    assert (
        longest_shared_words("Pay the invoice to account now", "please PAY THE INVOICE today") == 3
    )
    assert longest_shared_words("alpha beta", "gamma delta") == 0
