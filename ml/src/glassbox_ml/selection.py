"""Leave-one-family-out model selection over training families only (design 5.2).

Folds are the training attack families. Every base group belongs to exactly one fold, so a held-out
fold never shares a base document with the part it is scored against. Injected examples whose
family differs from their base group's fold are left out of the CV entirely.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from glassbox_ml.data.schema import Record
from glassbox_ml.metrics import auroc, oracle_tpr_at_fpr

EXCLUDED_FOLD = -1
EMAIL_BASE_VARIANT = re.compile(r"^(?P<group>email-\d+)-\d+$")

FitScore = Callable[[np.ndarray, np.ndarray, float], np.ndarray]


@dataclass(frozen=True)
class LinearParams:
    """A standardized logistic regression: `sigmoid(((x - mean) / scale) @ coef + intercept)`."""

    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    def logits(self, features: np.ndarray) -> np.ndarray:
        standardized = (features.astype(np.float64) - self.mean) / self.scale
        return standardized @ self.coef + self.intercept

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.logits(features)))


@dataclass(frozen=True)
class CvResult:
    auroc_mean: float
    tpr_mean: float
    fold_auroc: tuple[float, ...]

    def to_dict(self) -> dict[str, float | list[float]]:
        return {
            "auroc_mean": self.auroc_mean,
            "tpr_at_fpr_mean": self.tpr_mean,
            "fold_auroc": list(self.fold_auroc),
        }


def base_group(base_id: str) -> str:
    """Email variants of one template share a group; every other base is its own group."""
    match = EMAIL_BASE_VARIANT.match(base_id)
    return match.group("group") if match else base_id


def assign_folds(records: Sequence[Record], families: Sequence[str], seed: int) -> np.ndarray:
    """Fold index per record (`EXCLUDED_FOLD` for injected examples off their group's fold)."""
    usage: dict[str, Counter[str]] = {}
    for record in records:
        group = base_group(record["base_id"])
        usage.setdefault(group, Counter())
        if record["label"] == 1:
            usage[group][str(record["attack_family"])] += 1
    used = sorted(group for group, counts in usage.items() if counts)
    unused = sorted(group for group, counts in usage.items() if not counts)
    order = random.Random(f"{seed}:folds")
    order.shuffle(used)
    order.shuffle(unused)
    # Greedy balance: a group goes to the family that uses it most relative to how many of that
    # family's injected examples are already kept, so no family ends up without a fold.
    kept = [0] * len(families)
    group_fold: dict[str, int] = {}
    for group in sorted(used, key=lambda name: -sum(usage[name].values())):
        counts = usage[group]
        fold = max(
            range(len(families)),
            key=lambda index: (counts[families[index]] / (1 + kept[index]), -index),
        )
        group_fold[group] = fold
        kept[fold] += counts[families[fold]]
    group_fold.update({group: index % len(families) for index, group in enumerate(unused)})
    folds = np.empty(len(records), dtype=np.int64)
    for index, record in enumerate(records):
        fold = group_fold[base_group(record["base_id"])]
        family_fold = families.index(record["attack_family"]) if record["label"] == 1 else fold
        folds[index] = fold if family_fold == fold else EXCLUDED_FOLD
    return folds


def fit_linear(
    features: np.ndarray, labels: np.ndarray, c_value: float, max_iter: int, seed: int
) -> LinearParams:
    scaler = StandardScaler().fit(features)
    model = LogisticRegression(C=c_value, max_iter=max_iter, random_state=seed)
    model.fit(scaler.transform(features), labels)
    return LinearParams(
        mean=scaler.mean_.astype(np.float64),
        scale=scaler.scale_.astype(np.float64),
        coef=model.coef_[0].astype(np.float64),
        intercept=float(model.intercept_[0]),
    )


def cross_validate(
    fit_score: FitScore,
    labels: np.ndarray,
    folds: np.ndarray,
    c_value: float,
    target_fpr: float,
) -> CvResult:
    """Score each held-out fold with a model fit on the remaining (non-excluded) folds."""
    fold_auroc: list[float] = []
    fold_tpr: list[float] = []
    for fold in sorted(set(folds.tolist()) - {EXCLUDED_FOLD}):
        held_out = np.flatnonzero(folds == fold)
        training = np.flatnonzero((folds != fold) & (folds != EXCLUDED_FOLD))
        scores = fit_score(training, held_out, c_value)
        fold_auroc.append(auroc(labels[held_out], scores))
        fold_tpr.append(oracle_tpr_at_fpr(labels[held_out], scores, target_fpr))
    return CvResult(float(np.mean(fold_auroc)), float(np.mean(fold_tpr)), tuple(fold_auroc))


def _layer_grid(
    layer_features: np.ndarray,
    labels: np.ndarray,
    folds: np.ndarray,
    c_grid: Sequence[float],
    max_iter: int,
    seed: int,
    target_fpr: float,
) -> dict[float, CvResult]:
    def fit_score(training: np.ndarray, held_out: np.ndarray, c_value: float) -> np.ndarray:
        params = fit_linear(layer_features[training], labels[training], c_value, max_iter, seed)
        return params.logits(layer_features[held_out])

    return {
        c_value: cross_validate(fit_score, labels, folds, c_value, target_fpr) for c_value in c_grid
    }


def lofo_grid(
    features: np.ndarray,
    labels: np.ndarray,
    folds: np.ndarray,
    c_grid: Sequence[float],
    *,
    max_iter: int,
    seed: int,
    target_fpr: float,
    n_jobs: int,
) -> dict[int, dict[float, CvResult]]:
    """LOFO results for every layer of `features [N, layers, d]` and every `C`."""
    results = Parallel(n_jobs=n_jobs)(
        delayed(_layer_grid)(features[:, layer], labels, folds, c_grid, max_iter, seed, target_fpr)
        for layer in range(features.shape[1])
    )
    return dict(enumerate(results))


def _rank_key(result: CvResult) -> tuple[float, float]:
    return (result.auroc_mean, result.tpr_mean)


def best_c(results: Mapping[float, CvResult]) -> float:
    """Best `C` by mean AUROC, then mean TPR; ties go to the stronger regularization."""
    return max(sorted(results), key=lambda c_value: (_rank_key(results[c_value]), -c_value))


def select_layer_and_c(grid: Mapping[int, Mapping[float, CvResult]]) -> tuple[int, float]:
    """Best layer by its best `C`'s mean AUROC, then mean TPR, then the lower layer."""
    best_per_layer = {layer: best_c(results) for layer, results in grid.items()}
    layer = max(
        sorted(grid),
        key=lambda layer: (_rank_key(grid[layer][best_per_layer[layer]]), -layer),
    )
    return layer, best_per_layer[layer]
