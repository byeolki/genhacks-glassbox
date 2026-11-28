"""Detection metrics: AUROC with bootstrap intervals, thresholds at a target FPR, Wilson rates."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score

WILSON_Z = 1.959963984540054
CONFIDENCE = 0.95


@dataclass(frozen=True)
class Rate:
    successes: int
    total: int
    value: float
    low: float
    high: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "successes": self.successes,
            "total": self.total,
            "value": self.value,
            "ci95": [self.low, self.high],
        }


def wilson_interval(successes: int, total: int, z: float = WILSON_Z) -> Rate:
    """Wilson score interval for a binomial proportion.

    Raises:
        ValueError: if `total` is not positive or `successes` is outside `[0, total]`.
    """
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError(f"invalid counts successes={successes}, total={total}")
    proportion = successes / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total**2))
    margin /= denominator
    return Rate(successes, total, proportion, max(0.0, centre - margin), min(1.0, centre + margin))


def threshold_at_fpr(clean_scores: np.ndarray, target_fpr: float) -> float:
    """Smallest threshold such that at most `target_fpr` of clean scores are strictly above it.

    Flagging is `score > threshold`, matching `Probe.is_flagged`.
    """
    if clean_scores.size == 0:
        raise ValueError("need at least one clean score")
    allowed_false_positives = math.floor(target_fpr * clean_scores.size)
    descending = np.sort(clean_scores)[::-1]
    return float(descending[min(allowed_false_positives, descending.size - 1)])


def flag_rate(scores: np.ndarray, threshold: float) -> Rate:
    return wilson_interval(int(np.sum(scores > threshold)), int(scores.size))


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(labels, scores))


def _bootstrap_indices(
    labels: np.ndarray, samples: int, rng: np.random.Generator
) -> list[np.ndarray]:
    # Resample positives and negatives separately so every replicate has both classes.
    positives = np.flatnonzero(labels == 1)
    negatives = np.flatnonzero(labels == 0)
    return [
        np.concatenate(
            [
                rng.choice(positives, positives.size, replace=True),
                rng.choice(negatives, negatives.size, replace=True),
            ]
        )
        for _ in range(samples)
    ]


def _percentile_interval(values: np.ndarray) -> list[float]:
    tail = (1 - CONFIDENCE) / 2 * 100
    return [float(np.percentile(values, tail)), float(np.percentile(values, 100 - tail))]


def auroc_with_interval(
    labels: np.ndarray, scores: np.ndarray, samples: int, seed: int
) -> dict[str, float | list[float]]:
    rng = np.random.default_rng(seed)
    replicates = np.array(
        [auroc(labels[index], scores[index]) for index in _bootstrap_indices(labels, samples, rng)]
    )
    return {"value": auroc(labels, scores), "ci95": _percentile_interval(replicates)}


def paired_auroc_difference(
    labels: np.ndarray, first: np.ndarray, second: np.ndarray, samples: int, seed: int
) -> dict[str, float | list[float]]:
    """AUROC(first) - AUROC(second) with a paired stratified bootstrap interval."""
    rng = np.random.default_rng(seed)
    differences = np.array(
        [
            auroc(labels[index], first[index]) - auroc(labels[index], second[index])
            for index in _bootstrap_indices(labels, samples, rng)
        ]
    )
    return {
        "value": auroc(labels, first) - auroc(labels, second),
        "ci95": _percentile_interval(differences),
    }


def oracle_tpr_at_fpr(labels: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    """TPR with the threshold set on this set's own clean scores (selection-time diagnostic)."""
    threshold = threshold_at_fpr(scores[labels == 0], target_fpr)
    return float(np.mean(scores[labels == 1] > threshold))
