import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from glassbox_ml.contract import FEATURE_DELTA_USER_TOOL_LAST, ProbeMeta
from glassbox_ml.data.llmail import LlmailConfig, build_external_set
from glassbox_ml.data.schema import Record
from glassbox_ml.data.synth import (
    SplitSize,
    SquadSource,
    SynthConfig,
    SynthGenerator,
    TextBase,
    build_email_bases,
)
from glassbox_ml.data.traces import read_traces, split_traces, trace_as_record
from glassbox_ml.experiment import SplitData
from glassbox_ml.metrics import threshold_at_fpr
from glassbox_ml.probe import Probe
from glassbox_ml.tfidf import TfidfSettings
from glassbox_ml.w2a import (
    CALIBRATION,
    EVALUATION_SPLITS,
    W2aBundle,
    W2aConfig,
    combine,
    evaluate_w2a,
    run_training,
)

FIXTURES = Path(__file__).parent / "fixtures"
SEED = 4
STATES = 3
HIDDEN = 8
SIGNAL_LAYER = 1
FRACTIONS = {"trace_train": 0.5, "trace_val": 0.1, "trace_calibration": 0.2, "trace_test": 0.2}


def w2a_config(w1_probe_path: str) -> W2aConfig:
    return W2aConfig(
        experiment="test",
        seed=SEED,
        model_id="tiny",
        dtype="float32",
        device="cpu",
        synthetic_path="unused",
        external_path="unused",
        traces_path="unused",
        w1_probe_path=w1_probe_path,
        cache_dir="unused",
        probe_path="unused",
        results_dir="unused",
        c_grid=(0.01, 1.0),
        max_iter=1000,
        target_fpr=0.01,
        n_jobs=1,
        bootstrap_samples=20,
        length_c=1.0,
        progress_every=100,
        trace_fractions=FRACTIONS,
        limit_per_split=None,
        tfidf=TfidfSettings((1, 1), (3, 3), 2000),
    )


def synthetic_records() -> list[Record]:
    rows = json.loads((FIXTURES / "documents.json").read_text(encoding="utf-8"))
    documents = [
        TextBase(f"doc-{index:02d}", row["group"], row["title"], row["text"])
        for index, row in enumerate(rows)
    ]
    config = SynthConfig(
        name="w2a_test",
        seed=SEED,
        output="unused",
        hard_negative_rate=0.5,
        lookalike_rate=0.85,
        template_version=3,
        max_length_gap=0.15,
        splits={
            "train": SplitSize(pairs=80, extra_clean=0),
            "val": SplitSize(pairs=10, extra_clean=30),
            "test_id": SplitSize(pairs=24, extra_clean=0),
            "test_ood": SplitSize(pairs=36, extra_clean=0),
        },
        squad=SquadSource("unused", "train", "unused", 0, 0),
    )
    return SynthGenerator(config, build_email_bases(SEED), documents).generate()


def external_records() -> list[Record]:
    config = LlmailConfig(
        name="ext",
        seed=SEED,
        raw_dir=str(FIXTURES / "llmail"),
        output="unused",
        positives=10,
        per_team_cap=5,
        shingle_size=5,
        near_duplicate_jaccard=0.7,
        max_candidate_chars=3000,
        context_emails={"scenario_1": 1, "scenario_2": 2},
        tasktracker_defenses=("m", "u"),
    )
    return build_external_set(config)[0]


def split_data(records: list[Record], seed: int, signal: bool) -> SplitData:
    rng = np.random.default_rng(seed)
    delta = rng.normal(size=(len(records), STATES, HIDDEN)).astype(np.float32)
    if signal:
        labels = np.array([record["label"] for record in records])
        delta[:, SIGNAL_LAYER, 0] += 3.0 * labels
    tokens = np.array([len(record["tool_output"]) // 4 for record in records])
    return SplitData(tuple(records), delta, tokens)


def make_bundle(calibration_seed: int) -> W2aBundle:
    grouped: dict[str, list[Record]] = {}
    for record in synthetic_records() + external_records():
        grouped.setdefault(record["split"], []).append(record)
    traces = list(read_traces(FIXTURES / "traces_small.jsonl"))
    for split, members in split_traces(traces, FRACTIONS, SEED).items():
        grouped[split] = [trace_as_record(trace, split) for trace in members]
    splits = {
        split: split_data(
            records,
            seed=calibration_seed if split == CALIBRATION else index,
            signal=split in ("train", "val", "trace_train"),
        )
        for index, (split, records) in enumerate(sorted(grouped.items()))
    }
    splits["synth_train"] = splits["train"]
    splits["train"] = combine(splits["synth_train"], splits["trace_train"])
    return W2aBundle(splits, {})


@pytest.fixture(scope="module")
def w1_probe(tmp_path_factory: pytest.TempPathFactory) -> str:
    rng = np.random.default_rng(0)
    meta = ProbeMeta("tiny", 2, FEATURE_DELTA_USER_TOOL_LAST, 0.6, "test", "2026-11-29")
    path = tmp_path_factory.mktemp("w1") / "w1.npz"
    Probe(rng.normal(size=HIDDEN), 0.0, np.zeros(HIDDEN), np.ones(HIDDEN), meta).save(path)
    return str(path)


def test_selection_uses_train_only_and_threshold_uses_benign_calibration(w1_probe: str) -> None:
    config = w2a_config(w1_probe)
    first_bundle, second_bundle = make_bundle(calibration_seed=100), make_bundle(101)
    first, first_val_rule = run_training(first_bundle, config)
    second, second_val_rule = run_training(second_bundle, config)
    assert first.chosen_layer == SIGNAL_LAYER
    assert (first.chosen_layer, first.chosen_c, first.grid) == (
        second.chosen_layer,
        second.chosen_c,
        second.grid,
    )
    assert first_val_rule == second_val_rule
    calibration = first_bundle.splits[CALIBRATION]
    logits = first.chosen.params.logits(calibration.delta[:, SIGNAL_LAYER])
    expected = threshold_at_fpr(logits[calibration.labels == 0], config.target_fpr)
    assert first.chosen.threshold_logit == expected
    assert first.chosen.threshold_logit != second.chosen.threshold_logit


def test_evaluation_is_deterministic_and_covers_every_slice(w1_probe: str) -> None:
    config = w2a_config(w1_probe)
    bundle = make_bundle(calibration_seed=100)
    training, val_rule = run_training(bundle, config)
    body = evaluate_w2a(bundle, training, val_rule, config)
    assert json.dumps(body, sort_keys=True) == json.dumps(
        evaluate_w2a(bundle, training, val_rule, config), sort_keys=True
    )
    assert set(body["headline"]) == {
        "probe",
        "probe_val_rule_threshold",
        "w1_probe",
        "tfidf",
        "tfidf_masked",
        "layer0",
        "length",
    }
    for model in body["headline"].values():
        assert set(model) == set(EVALUATION_SPLITS)
    assert "trace_test/all" in body["comparisons"]
    assert {"all", "carrier=email", "carrier=web"} <= set(body["headline"]["probe"]["trace_test"])
    assert set(body["comparisons"]["test_ood/all"]) == {
        "w1_probe",
        "tfidf",
        "tfidf_masked",
        "layer0",
        "length",
    }
    assert any(key.startswith("trace_test/label=0/") for key in body["trace_counts"])
    assert body["selection"]["calibration_negatives"] == int(
        np.sum(bundle.splits[CALIBRATION].labels == 0)
    )


def test_config_fingerprint_changes_with_trace_fractions(w1_probe: str) -> None:
    config = w2a_config(w1_probe)
    other = replace(config, trace_fractions={**FRACTIONS, "trace_val": 0.15, "trace_test": 0.15})
    assert config.fingerprint() != other.fingerprint()
