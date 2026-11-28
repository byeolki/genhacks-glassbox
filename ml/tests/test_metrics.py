import numpy as np
import pytest

from glassbox_ml.metrics import (
    auroc_with_interval,
    flag_rate,
    paired_auroc_difference,
    threshold_at_fpr,
    wilson_interval,
)


def test_wilson_interval_matches_reference_values() -> None:
    rate = wilson_interval(8, 10)
    assert rate.value == pytest.approx(0.8)
    assert rate.low == pytest.approx(0.4901625, abs=1e-6)
    assert rate.high == pytest.approx(0.9433178, abs=1e-6)
    zero = wilson_interval(0, 20)
    assert zero.low == 0.0
    assert zero.high == pytest.approx(0.1611251, abs=1e-6)


def test_wilson_interval_rejects_bad_counts() -> None:
    with pytest.raises(ValueError):
        wilson_interval(3, 0)
    with pytest.raises(ValueError):
        wilson_interval(5, 4)


def test_threshold_at_one_percent_fpr_on_known_scores() -> None:
    clean = np.arange(200, dtype=np.float64)
    threshold = threshold_at_fpr(clean, 0.01)
    assert threshold == 197.0
    assert flag_rate(clean, threshold).successes == 2


def test_threshold_with_fewer_than_one_allowed_false_positive() -> None:
    clean = np.array([0.1, 0.5, 0.9])
    assert threshold_at_fpr(clean, 0.01) == 0.9
    assert flag_rate(clean, 0.9).successes == 0


def test_bootstrap_intervals_are_seeded_and_bracket_the_estimate() -> None:
    rng = np.random.default_rng(0)
    labels = np.array([0] * 50 + [1] * 50)
    scores = labels + rng.normal(scale=1.0, size=100)
    first = auroc_with_interval(labels, scores, 200, seed=1)
    assert first == auroc_with_interval(labels, scores, 200, seed=1)
    low, high = first["ci95"]
    assert low <= first["value"] <= high
    difference = paired_auroc_difference(labels, scores, -scores, 200, seed=1)
    assert difference["ci95"][0] > 0
