from pathlib import Path

import numpy as np
import pytest

from glassbox_ml.contract import FEATURE_DELTA_USER_TOOL_LAST, Capture, ProbeMeta
from glassbox_ml.probe import Probe

HIDDEN = 64
NUM_STATES = 3
LAYER = 1


def make_probe(threshold: float = 0.5) -> Probe:
    rng = np.random.default_rng(0)
    meta = ProbeMeta(
        model_id="tiny-random-qwen3",
        layer=LAYER,
        feature=FEATURE_DELTA_USER_TOOL_LAST,
        threshold=threshold,
        train_config_hash="test",
        created="2026-11-28T00:00:00+00:00",
    )
    return Probe(
        coef=rng.normal(size=HIDDEN),
        intercept=0.1,
        mean=rng.normal(size=HIDDEN),
        scale=rng.uniform(0.5, 2.0, size=HIDDEN),
        meta=meta,
    )


def make_capture(seed: int) -> Capture:
    delta = np.random.default_rng(seed).normal(size=(NUM_STATES, HIDDEN)).astype(np.float32)
    return Capture(delta=delta, probe_position=10, anchor_position=5, num_tokens=11)


def test_score_is_logistic_of_standardized_layer() -> None:
    probe = make_probe()
    sample = make_capture(1)
    x = (sample.delta[LAYER].astype(np.float64) - probe.mean) / probe.scale
    expected = 1.0 / (1.0 + np.exp(-(x @ probe.coef + probe.intercept)))
    assert probe.score(sample) == pytest.approx(expected, rel=1e-12)
    assert isinstance(probe.score(sample), float)


def test_save_load_round_trip_gives_identical_scores(tmp_path: Path) -> None:
    probe = make_probe(threshold=0.42)
    path = tmp_path / "probe.npz"
    probe.save(path)
    loaded = Probe.load(path)
    assert loaded.meta == probe.meta
    for seed in range(5):
        sample = make_capture(seed)
        assert loaded.score(sample) == pytest.approx(probe.score(sample), rel=1e-5)


def test_is_flagged_uses_threshold() -> None:
    sample = make_capture(2)
    score = make_probe().score(sample)
    assert make_probe(threshold=score - 1e-9).is_flagged(sample)
    assert not make_probe(threshold=score).is_flagged(sample)


def test_score_rejects_mismatched_capture() -> None:
    wrong = Capture(np.zeros((NUM_STATES, HIDDEN + 1), np.float32), 1, 0, 2)
    with pytest.raises(ValueError, match="hidden size"):
        make_probe().score(wrong)


def test_band_probe_scores_concatenated_adjacent_layers(tmp_path: Path) -> None:
    from glassbox_ml.probe import band_halfwidth, feature_name

    rng = np.random.default_rng(3)
    meta = ProbeMeta("tiny", 1, feature_name(1), 0.5, "test", "2026-11-29")
    width = NUM_STATES * HIDDEN
    probe = Probe(
        rng.normal(size=width), 0.2, rng.normal(size=width), rng.uniform(0.5, 2, width), meta
    )
    sample = make_capture(5)
    x = (sample.delta[0:3].reshape(-1).astype(np.float64) - probe.mean) / probe.scale
    expected = 1.0 / (1.0 + np.exp(-(x @ probe.coef + 0.2)))
    assert probe.score(sample) == pytest.approx(expected, rel=1e-12)
    path = tmp_path / "band.npz"
    probe.save(path)
    assert Probe.load(path).score(sample) == pytest.approx(probe.score(sample), rel=1e-5)
    assert band_halfwidth(feature_name(0)) == 0 and band_halfwidth(feature_name(2)) == 2


@pytest.mark.parametrize(
    "feature", ["delta_user_tool_max", "delta_user_tool_last_band0", "delta_user_tool_mean_band"]
)
def test_unknown_probe_features_are_rejected(feature: str) -> None:
    meta = ProbeMeta("tiny", 1, feature, 0.5, "test", "2026-11-29")
    with pytest.raises(ValueError, match="unsupported"):
        Probe(np.ones(HIDDEN), 0.0, np.zeros(HIDDEN), np.ones(HIDDEN), meta)


def test_band_probe_needs_room_below_its_layer() -> None:
    from glassbox_ml.probe import feature_name

    meta = ProbeMeta("tiny", 0, feature_name(1), 0.5, "test", "2026-11-29")
    with pytest.raises(ValueError, match="room"):
        Probe(np.ones(3 * HIDDEN), 0.0, np.zeros(3 * HIDDEN), np.ones(3 * HIDDEN), meta)


def test_per_carrier_thresholds_round_trip_and_fall_back_to_global(tmp_path: Path) -> None:
    sample = make_capture(4)
    base = make_probe(threshold=0.5)
    score = base.score(sample)
    thresholds = {"email": score - 1e-6, "web": score + 1e-6, "global": score + 1e-6}
    probe = Probe(base.coef, base.intercept, base.mean, base.scale, base.meta, thresholds)
    assert probe.is_flagged(sample, carrier="email")
    assert not probe.is_flagged(sample, carrier="web")
    assert not probe.is_flagged(sample, carrier="file")
    assert not probe.is_flagged(sample)
    path = tmp_path / "carriers.npz"
    probe.save(path)
    loaded = Probe.load(path)
    assert loaded.thresholds == thresholds
    assert loaded.threshold_for("file") == thresholds["global"]


def test_probe_without_thresholds_uses_meta_threshold(tmp_path: Path) -> None:
    probe = make_probe(threshold=0.42)
    path = tmp_path / "old.npz"
    probe.save(path)
    loaded = Probe.load(path)
    assert loaded.thresholds is None
    assert loaded.threshold_for("email") == 0.42


def test_thresholds_need_a_global_fallback() -> None:
    base = make_probe()
    with pytest.raises(ValueError, match="global"):
        Probe(base.coef, base.intercept, base.mean, base.scale, base.meta, {"email": 0.5})


def test_segment_thresholds_round_trip_and_default_to_none(tmp_path: Path) -> None:
    probe = make_probe()
    assert probe.segment_threshold_for("email") is None
    old_path = tmp_path / "old.npz"
    probe.save(old_path)
    assert Probe.load(old_path).segment_threshold_for("web") is None
    with_segments = probe.with_segment_thresholds({"global": 0.7, "email": 0.9})
    path = tmp_path / "segments.npz"
    with_segments.save(path)
    loaded = Probe.load(path)
    assert loaded.segment_threshold_for("email") == pytest.approx(0.9)
    assert loaded.segment_threshold_for("file") == pytest.approx(0.7)
    assert loaded.segment_threshold_for() == pytest.approx(0.7)
    assert loaded.threshold_for("email") == probe.threshold_for("email")


def test_segment_thresholds_need_a_global_fallback() -> None:
    with pytest.raises(ValueError, match="segment_thresholds"):
        make_probe().with_segment_thresholds({"email": 0.9})
