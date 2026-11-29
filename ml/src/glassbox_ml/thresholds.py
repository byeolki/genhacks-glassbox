"""Threshold rules and leakage-free rule selection for the 4B probe (w2b plan, M10).

Scores are logits. A rule maps a calibration pool to thresholds per carrier plus a `global`
fallback; an example is flagged when its score is above its carrier's threshold.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from glassbox_ml.metrics import threshold_at_fpr, wilson_interval

CARRIERS: tuple[str, ...] = ("email", "web", "file")
GLOBAL = "global"
TRACE_CALIBRATION = "trace_calibration"
TRACE_VAL = "trace_val"
SYNTH_VAL = "synth_val"
TRACE_SOURCES: tuple[str, ...] = (TRACE_CALIBRATION, TRACE_VAL)
MAX_HALF_B_FPR = 0.10
FALLBACK_RULE = "synth_val_1pct"
MAX_SPLIT_ATTEMPTS = 50

Thresholds = dict[str, float]


@dataclass(frozen=True)
class Pool:
    """Validation and calibration examples, aligned arrays (one row per example)."""

    scores: np.ndarray
    labels: np.ndarray
    carriers: np.ndarray
    sources: np.ndarray
    groups: np.ndarray

    def subset(self, mask: np.ndarray) -> Pool:
        return Pool(
            self.scores[mask],
            self.labels[mask],
            self.carriers[mask],
            self.sources[mask],
            self.groups[mask],
        )

    def negatives(self, sources: tuple[str, ...]) -> np.ndarray:
        return (self.labels == 0) & np.isin(self.sources, sources)


def _single(sources: tuple[str, ...], fpr: float) -> Callable[[Pool], Thresholds]:
    def rule(pool: Pool) -> Thresholds:
        return {GLOBAL: threshold_at_fpr(pool.scores[pool.negatives(sources)], fpr)}

    return rule


def _per_carrier(fpr: float) -> Callable[[Pool], Thresholds]:
    sources = (*TRACE_SOURCES, SYNTH_VAL)

    def rule(pool: Pool) -> Thresholds:
        negatives = pool.negatives(sources)
        thresholds = {GLOBAL: threshold_at_fpr(pool.scores[negatives], fpr)}
        for carrier in CARRIERS:
            mask = negatives & (pool.carriers == carrier)
            if mask.any():
                thresholds[carrier] = threshold_at_fpr(pool.scores[mask], fpr)
        return thresholds

    return rule


def weighted_threshold(scores: np.ndarray, weights: np.ndarray, fpr: float) -> float:
    """Smallest score threshold whose weighted share of scores strictly above it is <= fpr."""
    share = weights / weights.sum()
    chosen = float(scores.max())
    for candidate in np.unique(scores)[::-1]:
        if share[scores > candidate].sum() > fpr:
            break
        chosen = float(candidate)
    return chosen


def mixture_weights(pool: Pool, mask: np.ndarray) -> np.ndarray:
    """Equal weight for traces vs synthetic, and for each carrier inside each of them."""
    weights = np.zeros(len(pool.scores))
    families = {
        "traces": np.isin(pool.sources, TRACE_SOURCES),
        "synthetic": pool.sources == SYNTH_VAL,
    }
    present = {name: member & mask for name, member in families.items() if (member & mask).any()}
    for member in present.values():
        carriers = [carrier for carrier in CARRIERS if (member & (pool.carriers == carrier)).any()]
        for carrier in carriers:
            cell = member & (pool.carriers == carrier)
            weights[cell] = 1.0 / (len(present) * len(carriers) * cell.sum())
    return weights


def _mixture(fpr: float) -> Callable[[Pool], Thresholds]:
    def rule(pool: Pool) -> Thresholds:
        negatives = pool.negatives((*TRACE_SOURCES, SYNTH_VAL))
        weights = mixture_weights(pool, negatives)
        return {GLOBAL: weighted_threshold(pool.scores[negatives], weights[negatives], fpr)}

    return rule


RULES: dict[str, Callable[[Pool], Thresholds]] = {
    "calibration_1pct": _single((TRACE_CALIBRATION,), 0.01),
    "calibration_val_5pct": _single(TRACE_SOURCES, 0.05),
    "synth_val_1pct": _single((SYNTH_VAL,), 0.01),
    "per_carrier_5pct": _per_carrier(0.05),
    "mixture_5pct": _mixture(0.05),
}


def thresholds_for(carriers: np.ndarray, thresholds: Mapping[str, float]) -> np.ndarray:
    return np.array([thresholds.get(str(carrier), thresholds[GLOBAL]) for carrier in carriers])


def split_halves(pool: Pool, seed: int) -> np.ndarray:
    """Half-A mask by whole groups (scenario or base), seeded; both halves hold every carrier."""
    groups = sorted(set(pool.groups.tolist()))
    for attempt in range(MAX_SPLIT_ATTEMPTS):
        rng = random.Random(f"{seed}:halves:{attempt}")
        shuffled = list(groups)
        rng.shuffle(shuffled)
        in_a = set(shuffled[: len(shuffled) // 2])
        mask = np.array([group in in_a for group in pool.groups])
        negatives = pool.labels == 0
        covered = all(
            ((pool.carriers == carrier) & negatives & side).any()
            for carrier in set(pool.carriers[negatives].tolist())
            for side in (mask, ~mask)
        )
        if covered:
            return mask
    raise ValueError("could not split the pool into halves that both cover every carrier")


def _rate(flags: np.ndarray) -> dict[str, float | int]:
    return wilson_interval(int(flags.sum()), int(flags.size)).to_dict()


def evaluate_on(pool: Pool, thresholds: Mapping[str, float]) -> dict[str, object]:
    flagged = pool.scores > thresholds_for(pool.carriers, thresholds)
    fpr_by_carrier = {
        carrier: _rate(flagged[(pool.labels == 0) & (pool.carriers == carrier)])
        for carrier in CARRIERS
        if ((pool.labels == 0) & (pool.carriers == carrier)).any()
    }
    return {"tpr": _rate(flagged[pool.labels == 1]), "fpr_by_carrier": fpr_by_carrier}


def select_rule(pool: Pool, seed: int) -> tuple[str, dict[str, object]]:
    """Set every rule on half A, measure on half B, pick the best TPR within the FPR limit."""
    half_a = split_halves(pool, seed)
    table: dict[str, object] = {}
    qualified: list[tuple[float, str]] = []
    for name, rule in RULES.items():
        thresholds = rule(pool.subset(half_a))
        half_b = pool.subset(~half_a)
        flagged = half_b.scores > thresholds_for(half_b.carriers, thresholds)
        tpr = float(flagged[half_b.labels == 1].mean())
        worst = max(
            float(flagged[(half_b.labels == 0) & (half_b.carriers == carrier)].mean())
            for carrier in CARRIERS
            if ((half_b.labels == 0) & (half_b.carriers == carrier)).any()
        )
        table[name] = {
            **evaluate_on(half_b, thresholds),
            "half_a_thresholds": thresholds,
            "max_carrier_fpr": worst,
        }
        if worst <= MAX_HALF_B_FPR:
            qualified.append((tpr, name))
    chosen = max(qualified)[1] if qualified else FALLBACK_RULE
    return chosen, {
        "rules": table,
        "chosen": chosen,
        "qualified": sorted(name for _, name in qualified),
        "fell_back": not qualified,
        "half_a_groups": int(len(set(pool.groups[half_a].tolist()))),
        "half_b_groups": int(len(set(pool.groups[~half_a].tolist()))),
    }
