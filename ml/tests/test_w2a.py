import json
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from glassbox_ml.metrics import threshold_at_fpr
from glassbox_ml.w2a import (
    BASE_EVALUATION_SPLITS,
    CALIBRATION,
    W2aBundle,
    W2aConfig,
    evaluate_w2a,
    run_training,
)

SIGNAL_LAYER = 1
FRACTIONS = {"trace_train": 0.5, "trace_val": 0.1, "trace_calibration": 0.2, "trace_test": 0.2}
ConfigFactory = Callable[[str], W2aConfig]
BundleFactory = Callable[..., W2aBundle]


def test_selection_uses_train_only_and_threshold_uses_benign_calibration(
    w1_probe: str, w2a_config_factory: ConfigFactory, w2a_bundle_factory: BundleFactory
) -> None:
    config = w2a_config_factory(w1_probe)
    first_bundle, second_bundle = w2a_bundle_factory(calibration_seed=100), w2a_bundle_factory(101)
    first, first_alternatives = run_training(first_bundle, config)
    second, second_alternatives = run_training(second_bundle, config)
    assert first.chosen_layer == SIGNAL_LAYER
    assert (first.chosen_layer, first.chosen_c, first.grid) == (
        second.chosen_layer,
        second.chosen_c,
        second.grid,
    )
    assert first_alternatives["synth_val_1pct"] == second_alternatives["synth_val_1pct"]
    assert first_alternatives["calibration_1pct"] == first.chosen.threshold_logit
    calibration = first_bundle.splits[CALIBRATION]
    logits = first.chosen.params.logits(calibration.delta[:, SIGNAL_LAYER])
    expected = threshold_at_fpr(logits[calibration.labels == 0], config.target_fpr)
    assert first.chosen.threshold_logit == expected
    assert first.chosen.threshold_logit != second.chosen.threshold_logit


def test_evaluation_is_deterministic_and_covers_every_slice(
    w1_probe: str, w2a_config_factory: ConfigFactory, w2a_bundle_factory: BundleFactory
) -> None:
    config = w2a_config_factory(w1_probe)
    bundle = w2a_bundle_factory(calibration_seed=100)
    training, alternatives = run_training(bundle, config)
    body = evaluate_w2a(bundle, training, alternatives, config)
    assert json.dumps(body, sort_keys=True) == json.dumps(
        evaluate_w2a(bundle, training, alternatives, config), sort_keys=True
    )
    assert set(body["headline"]) == {
        "probe",
        "probe@calibration_1pct",
        "probe@calibration_val_5pct",
        "probe@synth_val_1pct",
        "w1_probe",
        "tfidf",
        "tfidf_masked",
        "layer0",
        "length",
    }
    for model in body["headline"].values():
        assert set(model) == set(BASE_EVALUATION_SPLITS)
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
    assert body["selection"]["threshold_negatives"] == int(
        np.sum(bundle.splits[CALIBRATION].labels == 0)
    )


def test_config_fingerprint_changes_with_trace_fractions(
    w1_probe: str, w2a_config_factory: ConfigFactory, w2a_bundle_factory: BundleFactory
) -> None:
    config = w2a_config_factory(w1_probe)
    other = replace(config, trace_fractions={**FRACTIONS, "trace_val": 0.15, "trace_test": 0.15})
    assert config.fingerprint() != other.fingerprint()


def test_calibration_plus_val_rule_uses_both_trace_splits(
    w1_probe: str, w2a_config_factory: ConfigFactory, w2a_bundle_factory: BundleFactory
) -> None:
    config = replace(w2a_config_factory(w1_probe), threshold_rule="calibration_val_5pct")
    bundle = w2a_bundle_factory(calibration_seed=100)
    training, alternatives = run_training(bundle, config)
    splits = bundle.splits
    params, layer = training.chosen.params, training.chosen_layer
    negatives = np.concatenate(
        [
            params.logits(splits[name].delta[:, layer])[splits[name].labels == 0]
            for name in ("trace_calibration", "trace_val")
        ]
    )
    assert training.chosen.threshold_logit == threshold_at_fpr(negatives, 0.05)
    assert alternatives["calibration_val_5pct"] == training.chosen.threshold_logit


def test_unknown_threshold_rule_is_rejected(
    w1_probe: str, w2a_config_factory: ConfigFactory, w2a_bundle_factory: BundleFactory
) -> None:
    with pytest.raises(ValueError, match="threshold_rule"):
        replace(w2a_config_factory(w1_probe), threshold_rule="median")
