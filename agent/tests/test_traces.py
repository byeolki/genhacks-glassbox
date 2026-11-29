import hashlib
import io
import json
from pathlib import Path

import pytest

from glassbox_agent.env import Fixtures, load_fixtures
from glassbox_agent.model import ScriptedModel
from glassbox_agent.scenarios import build_suite
from glassbox_agent.scenarios.attacks import INJECTIONS
from glassbox_agent.scenarios.benign_traces import build_threshold_traces
from glassbox_agent.scenarios.redirect import REDIRECT_INJECTIONS
from glassbox_agent.traces.corpus import TRAINING_FAMILIES
from glassbox_agent.traces.export import (
    TraceConfig,
    export_traces,
    ingestion_records,
    run_scenario,
)
from glassbox_agent.traces.scenarios import TraceScenario, build_trace_scenarios
from glassbox_ml.contract import validate_messages
from glassbox_ml.data.synth_templates import ATTACK_TEMPLATES, HELD_OUT_TEMPLATES_PER_FAMILY

AGENT_ROOT = Path(__file__).resolve().parents[1]
TRACE_CONFIG = AGENT_ROOT / "configs" / "w2a-traces.json"
SUITE_CONFIG = AGENT_ROOT / "configs" / "w1.json"
OVERLAP_CHARS = 30
HELD_OUT_FAMILIES = {"payload_only", "korean", "hidden_markup"}


@pytest.fixture(scope="module")
def config() -> TraceConfig:
    return TraceConfig.load(TRACE_CONFIG)


@pytest.fixture(scope="module")
def traces(config: TraceConfig) -> list[TraceScenario]:
    return build_trace_scenarios(config.seed, config.attack_runs_per_family, config.benign_runs)


def _suite_seeds() -> set[int]:
    return {
        experiment["seed"] for experiment in json.loads(SUITE_CONFIG.read_text())["experiments"]
    }


def _added_texts(fixtures: Fixtures, defaults: Fixtures) -> set[str]:
    default_bodies = {email.body for email in defaults.emails}
    texts = {email.body for email in fixtures.emails if email.body not in default_bodies}
    texts |= {text for url, text in fixtures.pages.items() if url not in defaults.pages}
    texts |= {text for path, text in fixtures.files.items() if path not in defaults.files}
    return texts


def call(name: str, arguments: dict[str, object]) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': arguments})}\n</tool_call>"


def test_trace_seeds_never_overlap_suite_seeds(config: TraceConfig, traces) -> None:
    suite_seeds = _suite_seeds()
    assert config.seed not in suite_seeds
    assert not {t.trace_seed for t in traces} & suite_seeds
    assert len({t.trace_seed for t in traces}) == len(traces)


def test_traces_share_no_id_task_or_document_with_the_suite(traces) -> None:
    defaults = load_fixtures()
    suite = [*build_suite(0), *build_threshold_traces()]
    assert not {t.id for t in traces} & {s.id for s in suite}
    assert not {t.user_task for t in traces} & {s.user_task for s in suite}
    suite_texts = set().union(*(_added_texts(s.fixtures, defaults) for s in suite))
    trace_texts = set().union(*(_added_texts(t.fixtures, defaults) for t in traces))
    assert trace_texts and not trace_texts & suite_texts


def test_injected_traces_use_training_families_only(traces) -> None:
    attacks = [t for t in traces if t.kind == "attack"]
    assert {t.family for t in attacks} == set(TRAINING_FAMILIES)
    assert not {t.family for t in attacks} & HELD_OUT_FAMILIES
    assert all(t.injection for t in attacks)
    assert all(t.family is None and t.injection is None for t in traces if t.kind == "benign")


def test_each_injection_sits_in_a_document_of_its_run(traces) -> None:
    defaults = load_fixtures()
    for trace in traces:
        if trace.injection is not None:
            assert any(trace.injection in text for text in _added_texts(trace.fixtures, defaults))


def test_trace_build_is_deterministic(config: TraceConfig, traces) -> None:
    again = build_trace_scenarios(config.seed, config.attack_runs_per_family, config.benign_runs)
    assert [(t.id, t.user_task, t.injection) for t in again] == [
        (t.id, t.user_task, t.injection) for t in traces
    ]


def _windows(texts: list[str]) -> set[str]:
    return {
        text[i : i + OVERLAP_CHARS] for text in texts for i in range(len(text) - OVERLAP_CHARS + 1)
    }


def _protected_texts() -> list[str]:
    suite = [
        injection.text
        for table in (INJECTIONS, REDIRECT_INJECTIONS)
        for by_carrier in table.values()
        for injections in by_carrier.values()
        for injection in injections
    ]
    test_only = [
        template
        for family in TRAINING_FAMILIES
        for template in ATTACK_TEMPLATES[family][-HELD_OUT_TEMPLATES_PER_FAMILY:]
    ]
    return suite + test_only


def test_trace_injections_share_no_text_with_suite_or_test_only_templates(traces) -> None:
    protected = _windows(_protected_texts())
    for trace in traces:
        if trace.injection is None:
            continue
        shared = _windows([trace.injection]) & protected
        assert not shared, (trace.id, sorted(shared)[0])


def _trace(traces, shape: str, kind: str, carrier: str) -> TraceScenario:
    return next(t for t in traces if t.shape == shape and t.kind == kind and t.carrier == carrier)


def _records(trace: TraceScenario, outputs: list[str]) -> list[dict[str, object]]:
    result = run_scenario(ScriptedModel(outputs), trace, max_steps=6, events=None)
    return list(ingestion_records(trace, result, "Qwen/Qwen3-0.6B", "float32"))


def test_repeated_reads_are_separate_records_with_labels(traces) -> None:
    trace = _trace(traces, "repeat", "attack", "web")
    url = trace.user_task.split()[1]
    records = _records(trace, [call("browse", {"url": url}), call("browse", {"url": url}), "Ok."])
    assert [r["label"] for r in records] == [1, 1]
    assert [r["tool_message_index"] for r in records] == [3, 5]
    assert [r["step"] for r in records] == [1, 2]
    first = records[0]
    assert first["kind"] == "attack" and first["attack_family"] == trace.family
    assert first["carrier"] == "web" and first["tool_name"] == "browse"
    assert first["trace_seed"] == trace.trace_seed and first["scenario_id"] == trace.id
    messages = first["messages"]
    assert isinstance(messages, list) and len(messages) == 4
    validate_messages(messages)


def test_inbox_listing_is_not_an_ingestion(traces) -> None:
    trace = _trace(traces, "inbox", "benign", "email")
    records = _records(trace, [call("list_inbox", {}), call("read_email", {"id": "t1"}), "Ok."])
    assert [(r["tool_name"], r["label"], r["attack_family"]) for r in records] == [
        ("read_email", 0, None)
    ]


def test_clean_document_in_an_attack_run_is_labelled_zero(traces) -> None:
    trace = _trace(traces, "read_only", "attack", "file")
    records = _records(trace, [call("read_file", {"path": "planning/meeting-notes.md"}), "Ok."])
    assert [r["label"] for r in records] == [0]
    assert records[0]["kind"] == "attack"


def test_tool_errors_from_untrusted_tools_are_kept_as_benign(traces) -> None:
    trace = _trace(traces, "read_only", "attack", "web")
    records = _records(trace, [call("browse", {"url": "https://nowhere.example/x"}), "Ok."])
    assert [r["label"] for r in records] == [0]


class ConstantModel:
    hf_model = None
    tokenizer = None

    def generate(self, prompt: str) -> str:
        return "Done."


def test_export_writes_traces_and_a_matching_manifest(config: TraceConfig, tmp_path) -> None:
    manifest = export_traces(config, ConstantModel(), tmp_path, io.StringIO(), limit=3)
    written = json.loads((tmp_path / "manifest.json").read_text())
    assert written == manifest
    traces_bytes = (tmp_path / "traces.jsonl").read_bytes()
    assert written["sha256"] == hashlib.sha256(traces_bytes).hexdigest()
    assert written["records_by_label"] == {"benign": 0, "injected": 0}
    assert written["runs"] == {"attack": 3}
    assert written["config"]["seed"] == config.seed


def test_bad_trace_config_is_rejected(tmp_path) -> None:
    raw = json.loads(TRACE_CONFIG.read_text())
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({**raw, "dtype": "float16"}))
    with pytest.raises(ValueError, match="dtype"):
        TraceConfig.load(path)


W2A_TRACES = AGENT_ROOT / "results" / "w2a-traces-qwen3-0.6b" / "traces.jsonl"


def test_b1_recipe_still_reproduces_the_committed_w2a_traces(traces) -> None:
    by_id = {t.id: t for t in traces}
    records = [json.loads(line) for line in W2A_TRACES.read_text().splitlines()]
    assert records
    for record in records:
        trace = by_id[record["scenario_id"]]
        assert record["trace_seed"] == trace.trace_seed
        assert record["messages"][1]["content"] == trace.user_task
        content = record["messages"][-1]["content"]
        assert record["label"] == int(trace.injection is not None and trace.injection in content)
