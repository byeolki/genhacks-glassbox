import json
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from glassbox_ml.data.schema import Record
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


def test_band_training_keys_by_center_and_freezes_a_band_probe(
    w1_probe: str,
    w2a_config_factory: ConfigFactory,
    w2a_bundle_factory: BundleFactory,
    tmp_path,
) -> None:
    from glassbox_ml.contract import Capture
    from glassbox_ml.probe import Probe
    from glassbox_ml.w2a import save_probe

    config = replace(
        w2a_config_factory(w1_probe), band_halfwidth=1, probe_path=str(tmp_path / "band.npz")
    )
    bundle = w2a_bundle_factory(calibration_seed=100)
    training, alternatives = run_training(bundle, config)
    assert training.chosen_layer == SIGNAL_LAYER
    assert set(training.per_layer) == {SIGNAL_LAYER}
    body = evaluate_w2a(bundle, training, alternatives, config)
    assert body["selection"]["feature"] == "delta_user_tool_last_band1"
    probe = Probe.load(save_probe(training, config))
    sample = bundle.splits["trace_test"]
    capture = Capture(sample.delta[0], probe_position=1, anchor_position=0, num_tokens=2)
    logits = training.chosen.params.logits(sample.delta[:1, 0:3].reshape(1, -1))
    assert probe.score(capture) == pytest.approx(1 / (1 + np.exp(-logits[0])), rel=1e-5)


def test_mean_pooled_training_uses_content_mean_features(
    w1_probe: str,
    w2a_config_factory: ConfigFactory,
    w2a_bundle_factory: BundleFactory,
    tmp_path,
) -> None:
    from glassbox_ml.probe import MeanPooledCapture, Probe
    from glassbox_ml.w2a import feature_splits, save_probe

    config = replace(
        w2a_config_factory(w1_probe),
        pooling="mean",
        band_halfwidth=1,
        probe_path=str(tmp_path / "mean.npz"),
    )
    bundle = w2a_bundle_factory(calibration_seed=100, mean_signal_layer=SIGNAL_LAYER)
    training, alternatives = run_training(bundle, config)
    assert training.chosen_layer == SIGNAL_LAYER
    views = feature_splits(bundle, "mean")
    np.testing.assert_array_equal(views["trace_test"].delta, bundle.delta_mean["trace_test"])
    assert len(views["train"].records) == len(views["train"].delta)
    body = evaluate_w2a(bundle, training, alternatives, config)
    assert body["selection"]["feature"] == "delta_user_tool_mean_band1"
    assert body["headline"]["w1_probe"] is not None
    probe = Probe.load(save_probe(training, config))
    sample = MeanPooledCapture(bundle.delta_mean["trace_test"][0], 1, 0, 2)
    logits = training.chosen.params.logits(bundle.delta_mean["trace_test"][:1, 0:3].reshape(1, -1))
    assert probe.score(sample) == pytest.approx(1 / (1 + np.exp(-logits[0])), rel=1e-5)


def test_threshold_selection_freezes_carrier_thresholds_and_scores_by_carrier(
    w1_probe: str,
    w2a_config_factory: ConfigFactory,
    w2a_bundle_factory: BundleFactory,
    tmp_path,
) -> None:
    from glassbox_ml.probe import Probe
    from glassbox_ml.thresholds import GLOBAL, RULES
    from glassbox_ml.w2a import save_probe, select_thresholds

    config = replace(
        w2a_config_factory(w1_probe),
        threshold_selection=True,
        w1_probe_path=None,
        probe_path=str(tmp_path / "carrier.npz"),
    )
    bundle = w2a_bundle_factory(calibration_seed=100)
    training, alternatives = run_training(bundle, config)
    rule, thresholds, report = select_thresholds(bundle, training, config)
    assert rule == report["chosen"] and rule in RULES
    assert GLOBAL in thresholds and set(report["rules"]) == set(RULES)
    probe = Probe.load(save_probe(training, config, thresholds))
    assert probe.thresholds is not None and set(probe.thresholds) == set(thresholds)
    body = evaluate_w2a(bundle, training, alternatives, config, thresholds)
    assert "w1_probe" not in body["headline"]
    assert body["headline"]["probe"]["trace_test"]["all"]["fpr"] is not None


def test_redirect_slice_appears_only_for_redirect_records(v4_records: list[Record]) -> None:
    from glassbox_ml.experiment import SplitData
    from glassbox_ml.w2a import evaluation_slices

    records = tuple(record for record in v4_records if record["split"] == "test_id")
    data = SplitData(records, np.zeros((len(records), 1, 1)), np.zeros(len(records)))
    slices = evaluation_slices("test_id", data)
    assert "redirect" in slices
    chosen = [records[index] for index in slices["redirect"]]
    assert {record["label"] for record in chosen} == {0, 1}
    assert all(
        record["template_id"].endswith("+redirect") or "/data/" in record["template_id"]
        for record in chosen
    )
    plain = tuple(record for record in records if not record["template_id"].endswith("+redirect"))
    assert "redirect" not in evaluation_slices(
        "test_id", SplitData(plain, np.zeros((len(plain), 1, 1)), np.zeros(len(plain)))
    )
