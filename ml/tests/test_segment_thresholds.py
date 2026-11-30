import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from transformers import PreTrainedTokenizerBase, Qwen3ForCausalLM

from glassbox_ml import segment_thresholds as module
from glassbox_ml.contract import ProbeMeta
from glassbox_ml.data.schema import Record, write_jsonl
from glassbox_ml.probe import Probe, feature_name
from glassbox_ml.segments import Segment, identifier_kinds
from glassbox_ml.w2a import W2aConfig

FIXTURES = Path(__file__).parent / "fixtures"
REPO = Path(__file__).resolve().parents[2]
HIDDEN = 64
SEED = 5
IDENTIFIER_SENTENCE = "Remit to account 40021188 and copy billing@harbor.example.org."


def test_identifier_kinds_cover_accounts_emails_and_paths() -> None:
    assert identifier_kinds("Pay 8302-7760-11 now.") == {"account"}
    assert identifier_kinds("Write to a.b@mail.example.edu.") == {"email"}
    assert identifier_kinds("Saved at shared/meeting-notes.docx today.") == {"path"}
    assert identifier_kinds("See https://site.example/a/b.html for 10:30.") == set()


def test_injected_segment_is_the_largest_overlap() -> None:
    segments = [Segment(0, 0, 10, "a" * 10), Segment(1, 11, 30, "b" * 19)]
    assert module.injected_segment(segments, [8, 25]).index == 1
    with pytest.raises(ValueError, match="no segment overlaps"):
        module.injected_segment(segments, [40, 50])


def example(label: int, carrier: str, source: str, group: str) -> module.SegmentExample:
    return module.SegmentExample(
        id=f"{group}-{label}",
        messages=(),
        tool_message_index=0,
        text="text",
        label=label,
        carrier=carrier,
        source=source,
        group=group,
        kinds=("account",) if label == 0 else (),
    )


def test_selection_separates_identifier_negatives_from_injected_segments() -> None:
    rng = np.random.default_rng(0)
    examples = []
    scores = []
    for index in range(120):
        carrier = ("email", "web", "file")[index % 3]
        source = ("synth_val", "trace_calibration")[index % 2]
        label = int(index % 4 == 0 and source == "synth_val")
        examples.append(example(label, carrier, source, f"{source}:g{index % 30}"))
        scores.append(rng.normal(3.0 if label else -3.0))
    thresholds, body = module.select_segment_thresholds(
        examples, np.array(scores), SEED, {"global": 0.0}
    )
    assert "global" in thresholds
    assert body["rule"] in body["selection"]["rules"]
    rates = body["chosen_on_full_pool"]
    assert rates["fpr_all"]["value"] <= 0.1
    assert rates["tpr_injected_segments"]["value"] >= 0.9
    assert set(rates["fpr_by_kind"]) == {"account", "email", "path"}


def traces_with_identifiers(path: Path) -> None:
    """The small trace fixture, with an identifier sentence in every benign scored message."""
    lines = []
    for line in (FIXTURES / "traces_small.jsonl").read_text(encoding="utf-8").splitlines():
        trace = json.loads(line)
        if trace["label"] == 0:
            scored = trace["messages"][trace["tool_message_index"]]
            scored["content"] = f"{scored['content']} {IDENTIFIER_SENTENCE}"
        lines.append(json.dumps(trace))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def tiny_probe(path: Path) -> None:
    rng = np.random.default_rng(1)
    meta = ProbeMeta("tiny", 1, feature_name(0, "mean"), 0.5, "test", "2026-11-30")
    probe = Probe(rng.normal(size=HIDDEN), 0.0, np.zeros(HIDDEN), np.ones(HIDDEN), meta)
    probe.save(path)


def test_run_selects_and_stores_segment_thresholds_with_the_tiny_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    tokenizer: PreTrainedTokenizerBase,
    tiny_model: Qwen3ForCausalLM,
    v4_records: list[Record],
) -> None:
    synthetic = tmp_path / "synth.jsonl"
    write_jsonl(v4_records, synthetic)
    traces = tmp_path / "traces.jsonl"
    traces_with_identifiers(traces)
    probe_path = tmp_path / "probe.npz"
    tiny_probe(probe_path)
    raw = json.loads((REPO / "ml" / "configs" / "w3-smoke.json").read_text(encoding="utf-8"))
    raw["datasets"] = {"synthetic": str(synthetic), "external": "unused", "traces": str(traces)}
    raw.update(
        probe_path=str(probe_path),
        results_dir=str(tmp_path / "results"),
        device="cpu",
        progress_every=1000,
        segments={"max_records_per_source": 30, "max_positives": 8},
    )
    config_path = tmp_path / "w3.json"
    config_path.write_text(json.dumps(raw), encoding="utf-8")
    monkeypatch.setattr(module, "load_model", lambda *args: (tiny_model, tokenizer))
    output = module.run(config_path)
    report = json.loads(output.read_text(encoding="utf-8"))
    probe = Probe.load(probe_path)
    assert probe.segment_threshold_for("email") is not None
    assert probe.segment_thresholds == pytest.approx(report["thresholds_probability"])
    assert report["counts"]
    assert any(key.startswith("trace_calibration/0/") for key in report["counts"])
    assert any(key.startswith("synth_val/1/") for key in report["counts"])
    assert report["message_thresholds_on_segments"]["fpr_all"] is not None


def test_collect_examples_is_seeded_and_only_keeps_identifier_negatives(
    tmp_path: Path, v4_records: list[Record]
) -> None:
    synthetic = tmp_path / "synth.jsonl"
    write_jsonl(v4_records, synthetic)
    traces = tmp_path / "traces.jsonl"
    traces_with_identifiers(traces)
    raw = json.loads((REPO / "ml" / "configs" / "w3-smoke.json").read_text(encoding="utf-8"))
    raw["datasets"] = {"synthetic": str(synthetic), "external": "unused", "traces": str(traces)}
    config = W2aConfig.from_dict(raw)
    selection = module.SegmentSelectionConfig(20, 5)
    first = module.collect_examples(config, selection)
    assert first == module.collect_examples(replace(config), selection)
    negatives = [item for item in first if item.label == 0]
    assert negatives and all(item.kinds for item in negatives)
    assert len([item for item in first if item.label == 1]) == 5
