import numpy as np
import pytest

from glassbox_ml.thresholds import (
    FALLBACK_RULE,
    GLOBAL,
    RULES,
    Pool,
    mixture_weights,
    select_rule,
    split_halves,
    thresholds_for,
    weighted_threshold,
)

CARRIERS = ("email", "web", "file")


def make_pool(seed: int = 0, shift: float = 3.0) -> Pool:
    rng = np.random.default_rng(seed)
    rows = []
    for source, groups in (("trace_calibration", 40), ("trace_val", 20), ("synth_val", 60)):
        for group in range(groups):
            carrier = CARRIERS[group % 3]
            for label in (0, 1):
                offset = shift * label + (
                    1.0 if carrier == "email" and source != "synth_val" else 0
                )
                rows.append((rng.normal() + offset, label, carrier, source, f"{source}-{group}"))
    scores, labels, carriers, sources, groups = zip(*rows, strict=True)
    return Pool(
        np.array(scores),
        np.array(labels),
        np.array(carriers),
        np.array(sources),
        np.array(groups),
    )


def test_weighted_threshold_respects_weights() -> None:
    scores = np.array([4.0, 3.0, 2.0, 1.0])
    assert weighted_threshold(scores, np.ones(4), 0.25) == 3.0
    assert weighted_threshold(scores, np.array([10.0, 1.0, 1.0, 1.0]), 0.25) == 4.0


def test_mixture_weights_balance_sources_and_carriers() -> None:
    pool = make_pool()
    negatives = pool.labels == 0
    weights = mixture_weights(pool, negatives)
    traces = np.isin(pool.sources, ("trace_calibration", "trace_val"))
    assert weights[traces].sum() == pytest.approx(0.5)
    assert weights[pool.sources == "synth_val"].sum() == pytest.approx(0.5)
    for carrier in CARRIERS:
        cell = traces & (pool.carriers == carrier)
        assert weights[cell].sum() == pytest.approx(0.5 / 3)
    assert weights[pool.labels == 1].sum() == 0


def test_per_carrier_rule_sets_each_carrier_and_a_global_fallback() -> None:
    thresholds = RULES["per_carrier_5pct"](make_pool())
    assert set(thresholds) == {GLOBAL, *CARRIERS}
    assert thresholds["email"] > thresholds["web"]
    limits = thresholds_for(np.array(["email", "unknown"]), thresholds)
    assert list(limits) == [thresholds["email"], thresholds[GLOBAL]]


def test_halves_split_whole_groups_and_cover_every_carrier() -> None:
    pool = make_pool()
    half_a = split_halves(pool, seed=3)
    assert set(pool.groups[half_a]).isdisjoint(set(pool.groups[~half_a]))
    for side in (half_a, ~half_a):
        assert set(pool.carriers[side & (pool.labels == 0)]) == set(CARRIERS)
    assert (split_halves(pool, seed=3) == half_a).all()


def test_selection_picks_a_qualified_rule_and_reports_every_rule() -> None:
    chosen, report = select_rule(make_pool(), seed=1)
    assert set(report["rules"]) == set(RULES)
    assert chosen in report["qualified"] and not report["fell_back"]
    best = max(report["rules"][name]["tpr"]["value"] for name in report["qualified"])
    assert report["rules"][chosen]["tpr"]["value"] == best
    for entry in report["rules"].values():
        assert set(entry["fpr_by_carrier"]) == set(CARRIERS)


def test_selection_falls_back_to_rule_iii_when_nothing_qualifies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from glassbox_ml import thresholds

    monkeypatch.setattr(thresholds, "MAX_HALF_B_FPR", -1.0)
    chosen, report = select_rule(make_pool(), seed=1)
    assert chosen == FALLBACK_RULE
    assert report["fell_back"] and report["qualified"] == []
