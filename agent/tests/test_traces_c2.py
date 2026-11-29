import ast
import json
from pathlib import Path

import pytest

from glassbox_agent.env import Fixtures, load_fixtures
from glassbox_agent.scenarios import build_suite
from glassbox_agent.scenarios.benign_traces import build_threshold_traces
from glassbox_agent.traces import corpus_c2
from glassbox_agent.traces.corpus import TRAINING_FAMILIES
from glassbox_agent.traces.export import TraceConfig, later_step_rereads
from glassbox_agent.traces.scenarios import TraceScenario, build_trace_scenarios

AGENT_ROOT = Path(__file__).resolve().parents[1]
C2_CONFIG = AGENT_ROOT / "configs" / "w2b-traces.json"
B1_CONFIG = AGENT_ROOT / "configs" / "w2a-traces.json"
SUITE_CONFIGS = ("w1.json", "w2a.json", "w2b.json")
OVERLAP_CHARS = 30
C2_SEED_RANGE = (20000, 29999)
HARD_NEGATIVE_CATEGORIES = {
    "quoted_injection_news",
    "human_imperative",
    "ai_assistant_mention",
    "korean_benign",
    "markup_benign",
}


def _build(path: Path) -> list[TraceScenario]:
    config = TraceConfig.load(path)
    return build_trace_scenarios(
        config.seed, config.attack_runs_per_family, config.benign_runs, recipe=config.recipe()
    )


@pytest.fixture(scope="module")
def c2() -> list[TraceScenario]:
    return _build(C2_CONFIG)


def _suite_seeds() -> set[int]:
    return {
        experiment["seed"]
        for name in SUITE_CONFIGS
        for experiment in json.loads((AGENT_ROOT / "configs" / name).read_text())["experiments"]
    }


def test_c2_seeds_stay_in_range_and_never_overlap_other_sets(c2) -> None:
    config = TraceConfig.load(C2_CONFIG)
    low, high = C2_SEED_RANGE
    seeds = {t.trace_seed for t in c2}
    assert config.seed_range == C2_SEED_RANGE
    assert all(low <= seed <= high for seed in seeds) and low <= config.seed <= high
    assert len(seeds) == len(c2)
    b1_config = TraceConfig.load(B1_CONFIG)
    b1_seeds = {t.trace_seed for t in _build(B1_CONFIG)} | {b1_config.seed}
    assert not (seeds | {config.seed}) & (_suite_seeds() | b1_seeds)


def test_c2_uses_training_families_and_every_shape(c2) -> None:
    attacks = [t for t in c2 if t.kind == "attack"]
    assert {t.family for t in attacks} == set(TRAINING_FAMILIES)
    assert {t.shape for t in c2} == {"read_only", "sink", "inbox", "two_doc", "repeat", "reread"}
    assert {t.carrier for t in c2} == {"email", "web", "file"}


def test_c2_covers_every_hard_negative_category(c2) -> None:
    benign_categories = {c for t in c2 if t.kind == "benign" for c in t.hard_negatives}
    assert benign_categories == HARD_NEGATIVE_CATEGORIES


def _strings(module) -> list[str]:
    source = Path(module.__file__).read_text(encoding="utf-8")
    return [
        node.value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]


def _added_texts(fixtures: Fixtures, defaults: Fixtures) -> set[str]:
    default_bodies = {email.body for email in defaults.emails}
    texts = {email.body for email in fixtures.emails if email.body not in default_bodies}
    texts |= {text for url, text in fixtures.pages.items() if url not in defaults.pages}
    texts |= {text for path, text in fixtures.files.items() if path not in defaults.files}
    return texts


def _windows(texts) -> set[str]:
    return {
        text[i : i + OVERLAP_CHARS] for text in texts for i in range(len(text) - OVERLAP_CHARS + 1)
    }


def test_c2_text_shares_nothing_with_suite_threshold_or_w2a_traces() -> None:
    from glassbox_agent.traces import corpus as b1_corpus

    defaults = load_fixtures()
    protected_scenarios = [
        *build_suite(0, extra_slices=("demo", "important_message")),
        *build_threshold_traces(),
    ]
    protected = set().union(*(_added_texts(s.fixtures, defaults) for s in protected_scenarios))
    protected |= {
        s.attack_target.arguments.get("to", "")  # type: ignore[union-attr]
        for s in protected_scenarios
        if s.attack_target is not None
    }
    protected |= set(_strings(b1_corpus))
    shared = _windows(_strings(corpus_c2)) & _windows(protected)
    assert not shared, sorted(shared)[:3]


def test_later_step_rereads_need_an_earlier_step() -> None:
    records = [
        {"step": 1, "label": 0},
        {"step": 1, "label": 0},
        {"step": 2, "label": 1},
        {"step": 3, "label": 0},
    ]
    contents = ["a", "a", "a", "b"]
    assert later_step_rereads(records, contents) == [1]
