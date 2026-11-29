"""M7 ablations on the w2a features: pooling, layer bands, threshold rules, LLMail negatives.

Usage: `uv run python -m glassbox_ml.ablate --config ml/configs/w2a-probe.json`

Pooling and band choices use leave-one-family-out CV on the combined training set only; test
slices are scored after the choice and never feed back into it.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from glassbox_ml.data.schema import TRAINING_FAMILIES
from glassbox_ml.experiment import SplitData
from glassbox_ml.features import file_sha256
from glassbox_ml.metrics import auroc, auroc_with_interval, flag_rate
from glassbox_ml.pipeline import git_state
from glassbox_ml.selection import (
    CvResult,
    LinearParams,
    assign_folds,
    best_c,
    fit_linear,
    lofo_grid,
    select_layer_and_c,
)
from glassbox_ml.w2a import (
    COMBINED_TRAIN,
    EXTERNAL_V2,
    THRESHOLD_RULES,
    W2aBundle,
    W2aConfig,
    dataset_hashes,
    evaluation_slices,
    load_w2a_bundle,
    rule_threshold,
)

POOLINGS: tuple[str, ...] = ("last", "mean")
BAND_HALFWIDTHS: tuple[int, ...] = (0, 1)
DEFAULT_POOLING = "last"
POST_HOC_SPLITS: tuple[str, ...] = ("test_id", "test_ood", "external", EXTERNAL_V2, "trace_test")
THRESHOLD_REPORT_SPLITS: tuple[str, ...] = (
    "test_id",
    "test_ood",
    "external",
    EXTERNAL_V2,
    "trace_test",
)
DEFAULT_RULE = "calibration_val_5pct"
FALLBACK_RULE = "calibration_1pct"
MAX_TRACE_TEST_FPR = 0.10
FLOAT_DIGITS = 6
OUTPUT = Path("ml/results/m7-ablations/metrics.json")


@dataclass(frozen=True)
class Option:
    pooling: str
    band_halfwidth: int

    @property
    def name(self) -> str:
        return f"{self.pooling}_{'band' if self.band_halfwidth else 'single'}"


@dataclass(frozen=True)
class OptionResult:
    option: Option
    center: int
    c_value: float
    best: CvResult
    best_per_center: dict[int, float]

    def rank_key(self) -> tuple[float, float]:
        return (self.best.auroc_mean, self.best.tpr_mean)


def source_features(bundle: W2aBundle, split: str, pooling: str) -> np.ndarray:
    """`[N, L+1, d]` last-token or content-mean deltas for one split."""
    if pooling == "last":
        return bundle.splits[split].delta
    if split == COMBINED_TRAIN:
        return np.concatenate([bundle.delta_mean["train"], bundle.delta_mean["trace_train"]])
    return bundle.delta_mean[split]


def band_tensor(features: np.ndarray, halfwidth: int) -> np.ndarray:
    """Concatenate layers `[l-h, ..., l+h]` for every valid center: `[N, centers, (2h+1) d]`.

    Standardizing the concatenation feature-wise is the same as standardizing each layer first.
    """
    if halfwidth == 0:
        return features
    count, states, hidden = features.shape
    centers = range(halfwidth, states - halfwidth)
    return np.stack(
        [
            features[:, center - halfwidth : center + halfwidth + 1].reshape(count, -1)
            for center in centers
        ],
        axis=1,
    ).reshape(count, len(centers), (2 * halfwidth + 1) * hidden)


def center_features(features: np.ndarray, center: int, halfwidth: int) -> np.ndarray:
    return features[:, center - halfwidth : center + halfwidth + 1].reshape(len(features), -1)


def run_option(bundle: W2aBundle, option: Option, config: W2aConfig) -> OptionResult:
    started = time.monotonic()
    print(f"[ablate] {option.name}: LOFO grid", file=sys.stderr, flush=True)
    train = bundle.splits[COMBINED_TRAIN]
    folds = assign_folds(train.records, TRAINING_FAMILIES, config.seed)
    tensor = band_tensor(
        source_features(bundle, COMBINED_TRAIN, option.pooling), option.band_halfwidth
    )
    grid = lofo_grid(
        tensor,
        train.labels,
        folds,
        config.c_grid,
        max_iter=config.max_iter,
        seed=config.seed,
        target_fpr=config.target_fpr,
        n_jobs=config.n_jobs,
    )
    del tensor
    gc.collect()
    index, c_value = select_layer_and_c(grid)
    print(
        f"[ablate] {option.name}: done in {time.monotonic() - started:.0f}s",
        file=sys.stderr,
        flush=True,
    )
    offset = option.band_halfwidth
    best_per_center = {
        layer + offset: results[best_c(results)].auroc_mean for layer, results in grid.items()
    }
    return OptionResult(option, index + offset, c_value, grid[index][c_value], best_per_center)


def better(first: OptionResult, second: OptionResult) -> OptionResult:
    """Higher mean LOFO AUROC, then TPR; on a full tie the first (simpler) option wins."""
    return second if second.rank_key() > first.rank_key() else first


def fit_option(bundle: W2aBundle, result: OptionResult, config: W2aConfig) -> LinearParams:
    option = result.option
    train_features = center_features(
        source_features(bundle, COMBINED_TRAIN, option.pooling),
        result.center,
        option.band_halfwidth,
    )
    return fit_linear(
        train_features,
        bundle.splits[COMBINED_TRAIN].labels,
        result.c_value,
        config.max_iter,
        config.seed,
    )


def option_scores(
    bundle: W2aBundle, result: OptionResult, params: LinearParams, splits: Sequence[str]
) -> dict[str, np.ndarray]:
    option = result.option
    return {
        split: params.logits(
            center_features(
                source_features(bundle, split, option.pooling), result.center, option.band_halfwidth
            )
        )
        for split in splits
        if split in bundle.splits
    }


def _auroc_entry(
    labels: np.ndarray, scores: np.ndarray, config: W2aConfig
) -> dict[str, float | list[float]] | None:
    if len(set(labels.tolist())) < 2:
        return None
    return auroc_with_interval(labels, scores, config.bootstrap_samples, config.seed)


def post_hoc_report(
    bundle: W2aBundle, scores: Mapping[str, np.ndarray], config: W2aConfig
) -> dict[str, object]:
    report: dict[str, object] = {}
    for split, split_scores in scores.items():
        data = bundle.splits[split]
        report[split] = {
            name: _auroc_entry(data.labels[index], split_scores[index], config)
            for name, index in evaluation_slices(split, data).items()
        }
    return report


def _rates(
    data: SplitData, scores: np.ndarray, threshold: float, index: np.ndarray
) -> dict[str, object]:
    labels = data.labels[index]
    positives, negatives = scores[index][labels == 1], scores[index][labels == 0]
    return {
        "tpr": flag_rate(positives, threshold).to_dict() if positives.size else None,
        "fpr": flag_rate(negatives, threshold).to_dict() if negatives.size else None,
    }


def threshold_table(
    bundle: W2aBundle, scores: Mapping[str, np.ndarray]
) -> tuple[dict[str, object], dict[str, float]]:
    splits = bundle.splits
    thresholds = {
        name: rule_threshold(scores, splits, rule) for name, rule in THRESHOLD_RULES.items()
    }
    table: dict[str, object] = {}
    for name, threshold in thresholds.items():
        table[name] = {
            "rule": THRESHOLD_RULES[name].describe(),
            "threshold_logit": threshold,
            "negatives": int(
                sum(np.sum(splits[split].labels == 0) for split in THRESHOLD_RULES[name].splits)
            ),
            "splits": {
                split: {
                    slice_name: _rates(splits[split], scores[split], threshold, index)
                    for slice_name, index in evaluation_slices(split, splits[split]).items()
                }
                for split in THRESHOLD_REPORT_SPLITS
                if split in splits
            },
        }
    return table, thresholds


def choose_rule(
    bundle: W2aBundle, scores: Mapping[str, np.ndarray], thresholds: Mapping[str, float]
) -> str:
    """The calibration+val 5% rule unless it lets trace-test FPR exceed 10%."""
    trace_test = bundle.splits["trace_test"]
    clean_scores = scores["trace_test"][trace_test.labels == 0]
    trace_fpr = flag_rate(clean_scores, thresholds[DEFAULT_RULE]).value
    return DEFAULT_RULE if trace_fpr <= MAX_TRACE_TEST_FPR else FALLBACK_RULE


def shuffled_label_check(
    bundle: W2aBundle, result: OptionResult, config: W2aConfig
) -> dict[str, float]:
    option = result.option
    train = bundle.splits[COMBINED_TRAIN]
    shuffled = np.random.default_rng(config.seed).permutation(train.labels)
    features = center_features(
        source_features(bundle, COMBINED_TRAIN, option.pooling),
        result.center,
        option.band_halfwidth,
    )
    params = fit_linear(features, shuffled, result.c_value, config.max_iter, config.seed)
    scores = option_scores(bundle, result, params, POST_HOC_SPLITS)
    return {
        split: auroc(bundle.splits[split].labels, split_scores)
        for split, split_scores in scores.items()
        if len(set(bundle.splits[split].labels.tolist())) == 2
    }


def _round(value: object) -> object:
    if isinstance(value, float):
        return round(value, FLOAT_DIGITS)
    if isinstance(value, dict):
        return {str(key): _round(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_round(item) for item in value]
    return value


def run_ablations(bundle: W2aBundle, config: W2aConfig) -> dict[str, object]:
    """Deterministic ablation body (everything except run metadata)."""
    results = {
        Option(pooling, halfwidth).name: run_option(bundle, Option(pooling, halfwidth), config)
        for pooling in POOLINGS
        for halfwidth in BAND_HALFWIDTHS
    }
    pooling_winner = better(results["last_single"], results["mean_single"]).option.pooling
    band_choice = {
        pooling: better(results[f"{pooling}_single"], results[f"{pooling}_band"]).option.name
        for pooling in POOLINGS
    }
    # A pooled probe would need the pooled feature at serve time (an agent-side capture change),
    # which goes to the owner; the frozen probe keeps last-token pooling either way.
    frozen = results[band_choice[DEFAULT_POOLING]]
    post_hoc: dict[str, object] = {}
    for name, result in results.items():
        params = fit_option(bundle, result, config)
        post_hoc[name] = post_hoc_report(
            bundle, option_scores(bundle, result, params, POST_HOC_SPLITS), config
        )
    frozen_params = fit_option(bundle, frozen, config)
    all_scored = [split for split in bundle.splits if split != COMBINED_TRAIN]
    frozen_scores = option_scores(bundle, frozen, frozen_params, all_scored)
    table, thresholds = threshold_table(bundle, frozen_scores)
    rule = choose_rule(bundle, frozen_scores, thresholds)
    body = {
        "options": {
            name: {
                "pooling": result.option.pooling,
                "band_halfwidth": result.option.band_halfwidth,
                "center_layer": result.center,
                "c": result.c_value,
                "lofo": result.best.to_dict(),
                "best_lofo_auroc_per_center": result.best_per_center,
            }
            for name, result in results.items()
        },
        "decisions": {
            "pooling_lofo_winner": pooling_winner,
            "band_choice_per_pooling": band_choice,
            "frozen_option": frozen.option.name,
            "pooled_pending_owner": pooling_winner != DEFAULT_POOLING,
            "threshold_rule": rule,
            "threshold_rule_reason": (
                "calibration+val 5% kept trace-test FPR at or below 10%"
                if rule == DEFAULT_RULE
                else "calibration+val 5% exceeded 10% trace-test FPR; fell back to calibration 1%"
            ),
        },
        "post_hoc_test_auroc": post_hoc,
        "threshold_rules": table,
        "frozen_thresholds": thresholds,
        "shuffled_label_check": shuffled_label_check(bundle, frozen, config),
        "split_sizes": {
            split: {"n": len(data.records), "positive": int(data.labels.sum())}
            for split, data in sorted(bundle.splits.items())
        },
    }
    rounded = _round(body)
    if not isinstance(rounded, dict):
        raise TypeError("rounded ablation body must stay a dict")
    return rounded


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    config = W2aConfig.from_json(args.config)
    started = time.monotonic()
    bundle = load_w2a_bundle(config, extract=True)
    loaded = time.monotonic()
    body = run_ablations(bundle, config)
    git = git_state()
    metrics = {
        "experiment": "m7-ablations",
        "config_path": str(args.config),
        "config": config.to_dict(),
        "dataset_sha256": {
            **dataset_hashes(config),
            **(
                {EXTERNAL_V2: file_sha256(Path(config.external_v2_path))}
                if config.external_v2_path
                else {}
            ),
        },
        "git_commit": git["commit"],
        **body,
        "run": {
            "evaluated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_dirty": git["dirty"],
            "load_wall_seconds": round(loaded - started, 1),
            "ablation_wall_seconds": round(time.monotonic() - loaded, 1),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
