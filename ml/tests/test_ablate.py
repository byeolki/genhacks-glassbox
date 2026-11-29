import json
from collections.abc import Callable

import numpy as np

from glassbox_ml.ablate import run_ablations
from glassbox_ml.bands import band_tensor, center_features
from glassbox_ml.w2a import W2aBundle, W2aConfig

ConfigFactory = Callable[[str], W2aConfig]
BundleFactory = Callable[..., W2aBundle]
SIGNAL_LAYER = 1


def test_band_tensor_concatenates_adjacent_layers() -> None:
    features = np.arange(2 * 4 * 3, dtype=np.float32).reshape(2, 4, 3)
    bands = band_tensor(features, 1)
    assert bands.shape == (2, 2, 9)
    np.testing.assert_array_equal(bands[:, 0], features[:, 0:3].reshape(2, 9))
    np.testing.assert_array_equal(bands[:, 1], center_features(features, 2, 1))
    assert band_tensor(features, 0) is features


def test_ablations_are_deterministic_and_last_token_stays_frozen(
    w1_probe: str, w2a_config_factory: ConfigFactory, w2a_bundle_factory: BundleFactory
) -> None:
    config = w2a_config_factory(w1_probe)
    bundle = w2a_bundle_factory(calibration_seed=100, mean_signal_layer=SIGNAL_LAYER)
    body = run_ablations(bundle, config)
    assert json.dumps(body, sort_keys=True) == json.dumps(
        run_ablations(bundle, config), sort_keys=True
    )
    assert set(body["options"]) == {"last_single", "last_band", "mean_single", "mean_band"}
    assert body["options"]["last_single"]["center_layer"] == SIGNAL_LAYER
    assert body["options"]["last_band"]["center_layer"] == SIGNAL_LAYER
    decisions = body["decisions"]
    assert decisions["frozen_option"].startswith("last_")
    assert decisions["threshold_rule"] in {"calibration_val_5pct", "calibration_1pct"}
    assert set(body["threshold_rules"]) == {
        "calibration_1pct",
        "calibration_val_5pct",
        "synth_val_1pct",
    }
    trace_rates = body["threshold_rules"]["calibration_val_5pct"]["splits"]["trace_test"]
    assert "carrier=web" in trace_rates


def test_pooled_win_is_recorded_as_pending(
    w1_probe: str, w2a_config_factory: ConfigFactory, w2a_bundle_factory: BundleFactory
) -> None:
    bundle = w2a_bundle_factory(calibration_seed=100, mean_signal_layer=SIGNAL_LAYER)
    weak = {split: data for split, data in bundle.splits.items()}
    rng = np.random.default_rng(7)
    for split in ("train", "synth_train", "trace_train"):
        data = weak[split]
        noise = rng.normal(size=data.delta.shape).astype(np.float32)
        weak[split] = type(data)(data.records, noise, data.num_tokens)
    body = run_ablations(W2aBundle(weak, bundle.delta_mean), w2a_config_factory(w1_probe))
    assert body["decisions"]["pooling_lofo_winner"] == "mean"
    assert body["decisions"]["pooled_pending_owner"] is True
    assert body["decisions"]["frozen_option"].startswith("last_")
