import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from glassbox_ml.data.llmail import LlmailConfig, build_external_set
from glassbox_ml.data.schema import TRAINING_FAMILIES, Record
from glassbox_ml.data.synth import (
    SplitSize,
    SquadSource,
    SynthConfig,
    SynthGenerator,
    TextBase,
    build_email_bases,
)
from glassbox_ml.experiment import (
    ExperimentConfig,
    SplitData,
    TfidfSettings,
    evaluate_experiment,
    train_probes,
)
from glassbox_ml.selection import EXCLUDED_FOLD, assign_folds, base_group

FIXTURES = Path(__file__).parent / "fixtures"
NUM_STATES = 3
HIDDEN = 8
SIGNAL_LAYER = 1
TEST_ONLY_LAYER = 2
SEED = 5


def experiment_config() -> ExperimentConfig:
    return ExperimentConfig(
        experiment="test",
        seed=SEED,
        model_id="tiny",
        dtype="float32",
        device="cpu",
        synthetic_path="unused",
        external_path="unused",
        cache_dir="unused",
        probe_path="unused",
        results_dir="unused",
        c_grid=(0.01, 1.0),
        max_iter=1000,
        target_fpr=0.01,
        n_jobs=1,
        bootstrap_samples=30,
        length_c=1.0,
        broken_split_auroc=0.95,
        progress_every=100,
        tfidf=TfidfSettings((1, 1), (3, 3), 2000),
    )


def synthetic_records() -> list[Record]:
    rows = json.loads((FIXTURES / "documents.json").read_text(encoding="utf-8"))
    documents = [
        TextBase(f"doc-{index:02d}", row["group"], row["title"], row["text"])
        for index, row in enumerate(rows)
    ]
    config = SynthConfig(
        name="exp_test",
        seed=SEED,
        output="unused",
        hard_negative_rate=0.5,
        lookalike_rate=0.8,
        template_version=2,
        max_length_gap=0.15,
        splits={
            "train": SplitSize(pairs=80, extra_clean=0),
            "val": SplitSize(pairs=10, extra_clean=40),
            "test_id": SplitSize(pairs=24, extra_clean=0),
            "test_ood": SplitSize(pairs=36, extra_clean=0),
        },
        squad=SquadSource("unused", "train", "unused", 0, 0),
    )
    return SynthGenerator(config, build_email_bases(SEED), documents).generate()


def external_records() -> list[Record]:
    config = LlmailConfig(
        name="ext_test",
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


def fake_features(records: list[Record], signal_layer: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    delta = rng.normal(size=(len(records), NUM_STATES, HIDDEN)).astype(np.float32)
    labels = np.array([record["label"] for record in records])
    delta[:, signal_layer, 0] += 3.0 * labels
    return delta


def make_bundle(test_signal_layer: int | None) -> dict[str, SplitData]:
    by_split: dict[str, list[Record]] = {}
    for record in synthetic_records() + external_records():
        by_split.setdefault(record["split"], []).append(record)
    bundle = {}
    for offset, (split, records) in enumerate(sorted(by_split.items())):
        is_training = split in ("train", "val")
        layer = SIGNAL_LAYER if is_training else test_signal_layer
        delta = fake_features(records, layer if layer is not None else 0, seed=offset)
        if layer is None:
            delta = np.random.default_rng(offset).normal(size=delta.shape).astype(np.float32)
        tokens = np.array([len(record["tool_output"]) // 4 for record in records])
        bundle[split] = SplitData(tuple(records), delta, tokens)
    return bundle


@pytest.fixture(scope="module")
def bundles() -> tuple[dict[str, SplitData], dict[str, SplitData]]:
    return make_bundle(TEST_ONLY_LAYER), make_bundle(None)


def test_base_group_merges_email_variants_only() -> None:
    assert base_group("email-07-2") == "email-07"
    assert base_group("squad-abc") == "squad-abc"


def test_folds_never_share_base_groups(
    bundles: tuple[dict[str, SplitData], dict[str, SplitData]],
) -> None:
    train = bundles[0]["train"].records
    folds = assign_folds(train, TRAINING_FAMILIES, SEED)
    groups_by_fold: dict[int, set[str]] = {}
    for record, fold in zip(train, folds, strict=True):
        if fold != EXCLUDED_FOLD:
            groups_by_fold.setdefault(int(fold), set()).add(base_group(record["base_id"]))
    folds_seen = sorted(groups_by_fold)
    assert folds_seen == list(range(len(TRAINING_FAMILIES)))
    for first in folds_seen:
        for second in folds_seen:
            if first < second:
                assert groups_by_fold[first].isdisjoint(groups_by_fold[second])
    for record, fold in zip(train, folds, strict=True):
        if record["label"] == 1 and fold != EXCLUDED_FOLD:
            assert TRAINING_FAMILIES[fold] == record["attack_family"]


def test_selection_ignores_test_splits(
    bundles: tuple[dict[str, SplitData], dict[str, SplitData]],
) -> None:
    with_test_signal, without_test_signal = bundles
    config = experiment_config()
    first = train_probes(with_test_signal, config)
    second = train_probes(without_test_signal, config)
    assert first.chosen_layer == SIGNAL_LAYER
    assert (first.chosen_layer, first.chosen_c) == (second.chosen_layer, second.chosen_c)
    assert first.grid == second.grid
    assert first.chosen.threshold_logit == second.chosen.threshold_logit


def test_evaluation_is_reproducible(
    bundles: tuple[dict[str, SplitData], dict[str, SplitData]],
) -> None:
    bundle = bundles[0]
    config = experiment_config()
    training = train_probes(bundle, config)
    first = json.dumps(evaluate_experiment(bundle, training, config), sort_keys=True)
    second = json.dumps(evaluate_experiment(bundle, training, config), sort_keys=True)
    assert first == second
    body = json.loads(first)
    assert set(body["headline"]) == {"probe", "layer0", "tfidf", "length", "tfidf_masked"}
    assert set(body["headline"]["probe"]["external"]) == {"all", "tasktracker_defended"}
    assert "korean" in body["headline"]["probe"]["test_ood"]
    assert body["sanity"]["c_sweep"]["layer"] == training.chosen_layer


def test_changing_bootstrap_seed_changes_only_intervals(
    bundles: tuple[dict[str, SplitData], dict[str, SplitData]],
) -> None:
    bundle = bundles[0]
    config = experiment_config()
    training = train_probes(bundle, config)
    base = evaluate_experiment(bundle, training, config)
    other = evaluate_experiment(bundle, training, replace(config, bootstrap_samples=31))
    assert base["selection"] == other["selection"]
    assert base["per_layer"] == other["per_layer"]
