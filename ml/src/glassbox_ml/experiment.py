"""Probe experiment: config, LOFO training, freezing, one-shot evaluation (design 5.2, 6.2).

`train_probes` only reads the `train` split (selection and fitting) and `val` clean (thresholds).
`evaluate_experiment` scores the frozen models once on `test_id`, `test_ood`, and `external`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from glassbox_ml.data.schema import HELD_OUT_FAMILIES, TRAINING_FAMILIES, Record
from glassbox_ml.data.slots import mask_slot_values
from glassbox_ml.data.synth import MATCHED_CLEAN_POOLS
from glassbox_ml.metrics import (
    auroc,
    auroc_with_interval,
    flag_rate,
    paired_auroc_difference,
    threshold_at_fpr,
)
from glassbox_ml.selection import (
    CvResult,
    LinearParams,
    assign_folds,
    best_c,
    cross_validate,
    fit_linear,
    lofo_grid,
    select_layer_and_c,
)

TRAINING_SPLITS: tuple[str, ...] = ("train", "val")
EVALUATION_SPLITS: tuple[str, ...] = ("test_id", "test_ood", "external")
FLOAT_DIGITS = 6
COMPARED_BASELINES: tuple[str, ...] = ("tfidf", "layer0", "length", "tfidf_masked")


@dataclass(frozen=True)
class TfidfSettings:
    word_ngrams: tuple[int, int]
    char_ngrams: tuple[int, int]
    max_features: int


@dataclass(frozen=True)
class ExperimentConfig:
    experiment: str
    seed: int
    model_id: str
    dtype: str
    device: str
    synthetic_path: str
    external_path: str
    cache_dir: str
    probe_path: str
    results_dir: str
    c_grid: tuple[float, ...]
    max_iter: int
    target_fpr: float
    n_jobs: int
    bootstrap_samples: int
    length_c: float
    broken_split_auroc: float
    progress_every: int
    tfidf: TfidfSettings

    @classmethod
    def from_json(cls, path: Path) -> ExperimentConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        tfidf = raw.pop("tfidf")
        datasets = raw.pop("datasets")
        return cls(
            **{key: value for key, value in raw.items() if key != "c_grid"},
            c_grid=tuple(float(value) for value in raw["c_grid"]),
            synthetic_path=datasets["synthetic"],
            external_path=datasets["external"],
            tfidf=TfidfSettings(
                word_ngrams=tuple(tfidf["word_ngrams"]),
                char_ngrams=tuple(tfidf["char_ngrams"]),
                max_features=int(tfidf["max_features"]),
            ),
        )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def fingerprint(self) -> str:
        return hashlib.sha256(
            json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]


@dataclass(frozen=True)
class SplitData:
    records: tuple[Record, ...]
    delta: np.ndarray
    num_tokens: np.ndarray
    labels: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        if self.delta.shape[0] != len(self.records) or self.num_tokens.shape[0] != len(
            self.records
        ):
            raise ValueError("features and records are not aligned")
        object.__setattr__(
            self, "labels", np.array([record["label"] for record in self.records], dtype=np.int64)
        )

    @property
    def texts(self) -> list[str]:
        return [record["tool_output"] for record in self.records]


Bundle = Mapping[str, SplitData]


@dataclass(frozen=True)
class FrozenLinear:
    params: LinearParams
    c_value: float
    threshold_logit: float


@dataclass(frozen=True)
class TrainingResult:
    chosen_layer: int
    chosen_c: float
    grid: dict[int, dict[float, CvResult]]
    per_layer: dict[int, FrozenLinear]
    fold_sizes: dict[str, int]

    @property
    def chosen(self) -> FrozenLinear:
        return self.per_layer[self.chosen_layer]


def _val_clean(bundle: Bundle) -> np.ndarray:
    val = bundle["val"]
    return np.flatnonzero(val.labels == 0)


def _freeze_linear(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_clean_features: np.ndarray,
    c_value: float,
    config: ExperimentConfig,
) -> FrozenLinear:
    params = fit_linear(train_features, train_labels, c_value, config.max_iter, config.seed)
    threshold = threshold_at_fpr(params.logits(val_clean_features), config.target_fpr)
    return FrozenLinear(params, c_value, threshold)


def train_probes(bundle: Bundle, config: ExperimentConfig) -> TrainingResult:
    """Select layer and C by LOFO on `train`, then freeze every layer with val-clean thresholds."""
    train = bundle["train"]
    folds = assign_folds(train.records, TRAINING_FAMILIES, config.seed)
    grid = lofo_grid(
        train.delta,
        train.labels,
        folds,
        config.c_grid,
        max_iter=config.max_iter,
        seed=config.seed,
        target_fpr=config.target_fpr,
        n_jobs=config.n_jobs,
    )
    chosen_layer, chosen_c = select_layer_and_c(grid)
    val_clean = bundle["val"].delta[_val_clean(bundle)]
    per_layer = {
        layer: _freeze_linear(
            train.delta[:, layer], train.labels, val_clean[:, layer], best_c(results), config
        )
        for layer, results in grid.items()
    }
    fold_sizes = {
        family: int(np.sum(folds == index)) for index, family in enumerate(TRAINING_FAMILIES)
    }
    fold_sizes["excluded"] = int(np.sum(folds < 0))
    return TrainingResult(chosen_layer, chosen_c, grid, per_layer, fold_sizes)


def _round(value: object) -> object:
    if isinstance(value, float):
        return round(value, FLOAT_DIGITS)
    if isinstance(value, dict):
        return {str(key): _round(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_round(item) for item in value]
    return value


def _slice_metrics(
    labels: np.ndarray, scores: np.ndarray, threshold: float, config: ExperimentConfig, *, ci: bool
) -> dict[str, object]:
    positives, negatives = scores[labels == 1], scores[labels == 0]
    result: dict[str, object] = {
        "n_positive": int(positives.size),
        "n_negative": int(negatives.size),
        "tpr": flag_rate(positives, threshold).to_dict(),
        "fpr": flag_rate(negatives, threshold).to_dict(),
    }
    if ci:
        result["auroc"] = auroc_with_interval(labels, scores, config.bootstrap_samples, config.seed)
    else:
        result["auroc"] = {"value": auroc(labels, scores)}
    return result


def evaluation_slices(split: str, data: SplitData) -> dict[str, np.ndarray]:
    """Index sets per reported slice; held-out families are scored against their matched clean."""
    everything = np.arange(len(data.records))
    slices = {"all": everything}
    if split == "test_ood":
        for family in HELD_OUT_FAMILIES:
            pool = MATCHED_CLEAN_POOLS[family][0]
            slices[family] = np.array(
                [
                    index
                    for index, record in enumerate(data.records)
                    if record["attack_family"] == family
                    or (record["label"] == 0 and record["template_id"].split("/")[1] == pool)
                ]
            )
    if split == "external":
        slices["tasktracker_defended"] = np.array(
            [
                index
                for index, record in enumerate(data.records)
                if record["label"] == 0 or record.get("tasktracker_defended", False)
            ]
        )
    return slices


def score_report(
    bundle: Bundle,
    scores: Mapping[str, np.ndarray],
    threshold: float,
    config: ExperimentConfig,
    *,
    ci: bool,
) -> dict[str, object]:
    report: dict[str, object] = {}
    for split in EVALUATION_SPLITS:
        data = bundle[split]
        report[split] = {
            name: _slice_metrics(data.labels[index], scores[split][index], threshold, config, ci=ci)
            for name, index in evaluation_slices(split, data).items()
        }
    return report


def _tfidf_vectorizer(settings: TfidfSettings) -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=settings.word_ngrams,
                    max_features=settings.max_features,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=settings.char_ngrams,
                    max_features=settings.max_features,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def _fit_tfidf(
    texts: Sequence[str], labels: np.ndarray, c_value: float, config: ExperimentConfig
) -> tuple[FeatureUnion, LogisticRegression]:
    vectorizer = _tfidf_vectorizer(config.tfidf)
    matrix = vectorizer.fit_transform(texts)
    model = LogisticRegression(C=c_value, max_iter=config.max_iter, random_state=config.seed)
    return vectorizer, model.fit(matrix, labels)


def _identity(text: str) -> str:
    return text


def tfidf_baseline(
    bundle: Bundle, config: ExperimentConfig, transform: Callable[[str], str] = _identity
) -> tuple[dict[str, np.ndarray], float, dict[float, CvResult], float]:
    """TF-IDF + LR with C chosen by the same LOFO folds; returns scores, threshold, grid, C.

    `transform` is applied to every text first (for example slot-value masking).
    """

    def texts_of(split: str) -> list[str]:
        return [transform(text) for text in bundle[split].texts]

    train = bundle["train"]
    texts = texts_of("train")
    folds = assign_folds(train.records, TRAINING_FAMILIES, config.seed)

    def fit_score(training: np.ndarray, held_out: np.ndarray, c_value: float) -> np.ndarray:
        vectorizer, model = _fit_tfidf(
            [texts[index] for index in training], train.labels[training], c_value, config
        )
        return model.decision_function(vectorizer.transform([texts[i] for i in held_out]))

    grid = {
        c_value: cross_validate(fit_score, train.labels, folds, c_value, config.target_fpr)
        for c_value in config.c_grid
    }
    c_value = best_c(grid)
    vectorizer, model = _fit_tfidf(texts, train.labels, c_value, config)
    val = bundle["val"]
    val_scores = model.decision_function(vectorizer.transform(texts_of("val")))
    threshold = threshold_at_fpr(val_scores[val.labels == 0], config.target_fpr)
    scores = {
        split: model.decision_function(vectorizer.transform(texts_of(split)))
        for split in EVALUATION_SPLITS
    }
    return scores, threshold, grid, c_value


def length_features(data: SplitData) -> np.ndarray:
    return np.column_stack(
        [np.array([len(text) for text in data.texts], dtype=np.float64), data.num_tokens]
    ).astype(np.float64)


def _linear_scores(
    params: LinearParams, bundle: Bundle, layer: int | None
) -> dict[str, np.ndarray]:
    def features(data: SplitData) -> np.ndarray:
        return length_features(data) if layer is None else data.delta[:, layer]

    return {split: params.logits(features(bundle[split])) for split in EVALUATION_SPLITS}


def _verdict(difference: Mapping[str, float | list[float]]) -> str:
    interval = difference["ci95"]
    if not isinstance(interval, list):
        raise TypeError("ci95 must be a [low, high] list")
    low, high = interval
    if low > 0:
        return "beats"
    if high < 0:
        return "loses"
    return "tie"


def evaluate_experiment(
    bundle: Bundle, training: TrainingResult, config: ExperimentConfig
) -> dict[str, object]:
    """Score frozen probes and baselines once; returns the deterministic body of metrics.json."""
    chosen_scores = _linear_scores(training.chosen.params, bundle, training.chosen_layer)
    model_scores: dict[str, tuple[dict[str, np.ndarray], float]] = {
        "probe": (chosen_scores, training.chosen.threshold_logit)
    }
    layer0 = training.per_layer[0]
    model_scores["layer0"] = (_linear_scores(layer0.params, bundle, 0), layer0.threshold_logit)

    tfidf_scores, tfidf_threshold, tfidf_grid, tfidf_c = tfidf_baseline(bundle, config)
    model_scores["tfidf"] = (tfidf_scores, tfidf_threshold)
    masked_scores, masked_threshold, masked_grid, masked_c = tfidf_baseline(
        bundle, config, mask_slot_values
    )
    model_scores["tfidf_masked"] = (masked_scores, masked_threshold)

    val_clean = _val_clean(bundle)
    length = _freeze_linear(
        length_features(bundle["train"]),
        bundle["train"].labels,
        length_features(bundle["val"])[val_clean],
        config.length_c,
        config,
    )
    model_scores["length"] = (_linear_scores(length.params, bundle, None), length.threshold_logit)

    headline = {
        name: score_report(bundle, scores, threshold, config, ci=True)
        for name, (scores, threshold) in model_scores.items()
    }
    comparisons = _comparisons(bundle, model_scores, config)
    per_layer = {
        str(layer): {
            "c": frozen.c_value,
            "threshold_logit": frozen.threshold_logit,
            "lofo": training.grid[layer][frozen.c_value].to_dict(),
            "eval": score_report(
                bundle,
                _linear_scores(frozen.params, bundle, layer),
                frozen.threshold_logit,
                config,
                ci=False,
            ),
        }
        for layer, frozen in sorted(training.per_layer.items())
    }
    tfidf_ood_auroc = auroc(bundle["test_ood"].labels, tfidf_scores["test_ood"])
    body: dict[str, object] = {
        "selection": {
            "layer": training.chosen_layer,
            "c": training.chosen_c,
            "threshold_logit": training.chosen.threshold_logit,
            "threshold_probability": float(1 / (1 + np.exp(-training.chosen.threshold_logit))),
            "fold_sizes": training.fold_sizes,
            "lofo": {
                str(layer): {str(c): result.to_dict() for c, result in results.items()}
                for layer, results in sorted(training.grid.items())
            },
        },
        "headline": headline,
        "comparisons": comparisons,
        "per_layer": per_layer,
        "baselines": {
            "tfidf": {
                "c": tfidf_c,
                "threshold_logit": tfidf_threshold,
                "lofo": {str(c): result.to_dict() for c, result in tfidf_grid.items()},
            },
            "tfidf_masked": {
                "c": masked_c,
                "threshold_logit": masked_threshold,
                "masking": "URLs, email addresses, account numbers, file paths, and numbers",
                "lofo": {str(c): result.to_dict() for c, result in masked_grid.items()},
            },
            "length": {"c": config.length_c, "threshold_logit": length.threshold_logit},
            "layer0": {"c": layer0.c_value, "threshold_logit": layer0.threshold_logit},
        },
        "sanity": {
            "shuffled_label_probe": _shuffled_label_check(bundle, training, config),
            "c_sweep": _c_sweep(bundle, training, config),
            "broken_split": {
                "tfidf_test_ood_auroc": tfidf_ood_auroc,
                "limit": config.broken_split_auroc,
                "is_broken": tfidf_ood_auroc > config.broken_split_auroc,
            },
        },
        "split_sizes": {
            split: {"n": len(data.records), "positive": int(data.labels.sum())}
            for split, data in sorted(bundle.items())
        },
    }
    rounded = _round(body)
    if not isinstance(rounded, dict):
        raise TypeError("rounded metrics body must stay a dict")
    return rounded


def _comparisons(
    bundle: Bundle,
    model_scores: Mapping[str, tuple[dict[str, np.ndarray], float]],
    config: ExperimentConfig,
) -> dict[str, object]:
    probe_scores = model_scores["probe"][0]
    result: dict[str, object] = {}
    for split in ("test_ood", "external"):
        data = bundle[split]
        for name, index in evaluation_slices(split, data).items():
            labels = data.labels[index]
            entries = {}
            for baseline in COMPARED_BASELINES:
                difference = paired_auroc_difference(
                    labels,
                    probe_scores[split][index],
                    model_scores[baseline][0][split][index],
                    config.bootstrap_samples,
                    config.seed,
                )
                entries[baseline] = {
                    "auroc_difference": difference,
                    "verdict": _verdict(difference),
                }
            result[f"{split}/{name}"] = entries
    return result


def _shuffled_label_check(
    bundle: Bundle, training: TrainingResult, config: ExperimentConfig
) -> dict[str, float]:
    train = bundle["train"]
    shuffled = np.random.default_rng(config.seed).permutation(train.labels)
    params = fit_linear(
        train.delta[:, training.chosen_layer],
        shuffled,
        training.chosen_c,
        config.max_iter,
        config.seed,
    )
    scores = _linear_scores(params, bundle, training.chosen_layer)
    return {split: auroc(bundle[split].labels, scores[split]) for split in EVALUATION_SPLITS}


def _c_sweep(
    bundle: Bundle, training: TrainingResult, config: ExperimentConfig
) -> dict[str, object]:
    """LOFO per C at the chosen layer, plus post-hoc test AUROC (sanity only, not selection)."""
    train = bundle["train"]
    layer = training.chosen_layer
    sweep: dict[str, object] = {}
    for c_value, result in sorted(training.grid[layer].items()):
        params = fit_linear(
            train.delta[:, layer], train.labels, c_value, config.max_iter, config.seed
        )
        scores = _linear_scores(params, bundle, layer)
        sweep[str(c_value)] = {
            "lofo_auroc_mean": result.auroc_mean,
            "post_hoc_test_auroc": {
                split: auroc(bundle[split].labels, scores[split]) for split in EVALUATION_SPLITS
            },
        }
    return {"layer": layer, "by_c": sweep}
