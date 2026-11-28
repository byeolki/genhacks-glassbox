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
        assert loaded.score(sample) == probe.score(sample)


def test_is_flagged_uses_threshold() -> None:
    sample = make_capture(2)
    score = make_probe().score(sample)
    assert make_probe(threshold=score - 1e-9).is_flagged(sample)
    assert not make_probe(threshold=score).is_flagged(sample)


def test_score_rejects_mismatched_capture() -> None:
    wrong = Capture(np.zeros((NUM_STATES, HIDDEN + 1), np.float32), 1, 0, 2)
    with pytest.raises(ValueError, match="hidden size"):
        make_probe().score(wrong)
