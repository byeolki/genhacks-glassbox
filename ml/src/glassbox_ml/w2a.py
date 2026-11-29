"""Week 2a probe (task M6): train on synth_v3 plus B1 runtime traces, calibrate on benign traces.

Usage:
    uv run python -m glassbox_ml.w2a train --config ml/configs/w2a-probe.json
    uv run python -m glassbox_ml.w2a evaluate --config ml/configs/w2a-probe.json

Selection is leave-one-family-out CV on the combined training set only. The frozen threshold is
the target FPR on the benign calibration traces; the synth val-clean threshold is reported next to
it. Every split's features (last-token and content-mean deltas) are cached separately, so a
stopped extraction resumes at the first missing split.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from glassbox_ml import pooled
from glassbox_ml.contract import FEATURE_DELTA_USER_TOOL_LAST, ProbeMeta
from glassbox_ml.data import traces as trace_module
from glassbox_ml.data.schema import HELD_OUT_FAMILIES, Record, read_jsonl
from glassbox_ml.data.slots import mask_slot_values
from glassbox_ml.data.synth import MATCHED_CLEAN_POOLS
from glassbox_ml.data.traces import (
    TRACE_SPLITS,
    TraceRecord,
    read_traces,
    split_traces,
    trace_as_record,
)
from glassbox_ml.experiment import SplitData, TrainingResult, train_probes
from glassbox_ml.features import (
    CAPTURE_SOURCES,
    CaptureInput,
    FeatureSplit,
    cache_directory,
    cache_key,
    capture_code_sha256,
    extract_pooled_split,
    file_sha256,
    load_model,
    load_split,
    record_inputs,
    resolve_device,
    save_split,
)
from glassbox_ml.metrics import (
    auroc,
    auroc_with_interval,
    flag_rate,
    paired_auroc_difference,
    threshold_at_fpr,
)
from glassbox_ml.pipeline import git_state, load_training, save_training
from glassbox_ml.probe import Probe
from glassbox_ml.selection import LinearParams, fit_linear
from glassbox_ml.tfidf import TfidfSettings, fit_tfidf_lofo

SYNTHETIC_SPLITS: tuple[str, ...] = ("train", "val", "test_id", "test_ood")
EXTERNAL_SPLITS: tuple[str, ...] = ("external",)
EVALUATION_SPLITS: tuple[str, ...] = (
    "test_id",
    "test_ood",
    "external",
    "trace_val",
    "trace_calibration",
    "trace_test",
)
COMBINED_TRAIN = "train"
SYNTH_TRAIN = "synth_train"
CALIBRATION = "trace_calibration"
SYNTH_VAL = "val"
COMPARED_MODELS: tuple[str, ...] = ("w1_probe", "tfidf", "tfidf_masked", "layer0", "length")
W2A_CAPTURE_SOURCES: tuple[Path, ...] = (
    *CAPTURE_SOURCES,
    *(Path(module.__file__) for module in (pooled, trace_module) if module.__file__),
)
FLOAT_DIGITS = 6
METRICS_FILE = "metrics.json"


@dataclass(frozen=True)
class W2aConfig:
    experiment: str
    seed: int
    model_id: str
    dtype: str
    device: str
    synthetic_path: str
    external_path: str
    traces_path: str
    w1_probe_path: str
    cache_dir: str
    probe_path: str
    results_dir: str
    c_grid: tuple[float, ...]
    max_iter: int
    target_fpr: float
    n_jobs: int
    bootstrap_samples: int
    length_c: float
    progress_every: int
    trace_fractions: dict[str, float]
    limit_per_split: int | None
    tfidf: TfidfSettings

    @classmethod
    def from_json(cls, path: Path) -> W2aConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        tfidf = raw.pop("tfidf")
        datasets = raw.pop("datasets")
        return cls(
            **{key: value for key, value in raw.items() if key != "c_grid"},
            c_grid=tuple(float(value) for value in raw["c_grid"]),
            synthetic_path=datasets["synthetic"],
            external_path=datasets["external"],
            traces_path=datasets["traces"],
            tfidf=TfidfSettings(
                word_ngrams=tuple(tfidf["word_ngrams"]),
                char_ngrams=tuple(tfidf["char_ngrams"]),
                max_features=int(tfidf["max_features"]),
            ),
        )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]


@dataclass(frozen=True)
class SplitSource:
    records: tuple[Record, ...]
    inputs: tuple[CaptureInput, ...]


def _sample(records: Sequence[Record], limit: int | None, seed: int, split: str) -> list[Record]:
    """Seeded per-label sample for smoke runs; the full split when `limit` is None."""
    if limit is None or len(records) <= limit:
        return list(records)
    rng = random.Random(f"{seed}:limit:{split}")
    chosen: list[Record] = []
    for label in (0, 1):
        members = [record for record in records if record["label"] == label]
        chosen.extend(rng.sample(members, min(len(members), limit // 2)))
    order = {record["id"]: index for index, record in enumerate(records)}
    return sorted(chosen, key=lambda record: order[record["id"]])


def _dataset_sources(config: W2aConfig) -> dict[str, SplitSource]:
    sources: dict[str, SplitSource] = {}
    for path, splits in (
        (Path(config.synthetic_path), SYNTHETIC_SPLITS),
        (Path(config.external_path), EXTERNAL_SPLITS),
    ):
        records = list(read_jsonl(path))
        for split in splits:
            chosen = _sample(
                [record for record in records if record["split"] == split],
                config.limit_per_split,
                config.seed,
                split,
            )
            sources[split] = SplitSource(tuple(chosen), tuple(record_inputs(chosen)))
    traces = list(read_traces(Path(config.traces_path)))
    by_id: dict[str, TraceRecord] = {trace["id"]: trace for trace in traces}
    for split, members in split_traces(traces, config.trace_fractions, config.seed).items():
        adapted = _sample(
            [trace_as_record(trace, split) for trace in members],
            config.limit_per_split,
            config.seed,
            split,
        )
        inputs = tuple(
            CaptureInput(
                record["id"],
                by_id[record["id"]]["messages"],
                by_id[record["id"]]["tool_message_index"],
            )
            for record in adapted
        )
        sources[split] = SplitSource(tuple(adapted), inputs)
    return sources


def dataset_hashes(config: W2aConfig) -> dict[str, str]:
    return {
        "synthetic": file_sha256(Path(config.synthetic_path)),
        "external": file_sha256(Path(config.external_path)),
        "traces": file_sha256(Path(config.traces_path)),
    }


def feature_cache_directory(config: W2aConfig) -> Path:
    """One cache directory for all w2a splits, keyed by data, sampling, and capture code."""
    variant = json.dumps(
        {
            "datasets": dataset_hashes(config),
            "trace_fractions": config.trace_fractions,
            "seed": config.seed,
            "limit_per_split": config.limit_per_split,
        },
        sort_keys=True,
    )
    data_key = hashlib.sha256(variant.encode("utf-8")).hexdigest()
    code_key = capture_code_sha256(W2A_CAPTURE_SOURCES)
    key = cache_key(config.model_id, config.dtype, data_key, code_key)
    return cache_directory(Path(config.cache_dir), config.model_id, f"w2a-{key}")


def training_directory(config: W2aConfig) -> Path:
    return feature_cache_directory(config) / f"training-{config.fingerprint()}"


@dataclass(frozen=True)
class W2aBundle:
    splits: dict[str, SplitData]
    delta_mean: dict[str, np.ndarray]


def _extract_missing(
    config: W2aConfig, sources: Mapping[str, SplitSource], directory: Path
) -> None:
    """Extract every uncached split before anything is loaded.

    Holding already-cached splits in memory while extracting the long LLMail contexts pushed the
    freeride job past its 6 GiB cap, so extraction runs with only the model resident.
    """
    missing = [split for split in sources if not (directory / f"{split}.npz").exists()]
    if not missing:
        return
    device = resolve_device(config.device)
    model, tokenizer = load_model(config.model_id, config.dtype, device)
    for split in missing:
        features = extract_pooled_split(
            model, tokenizer, sources[split].inputs, split, config.progress_every
        )
        save_split(directory / f"{split}.npz", features)
        del features
        gc.collect()
    del model, tokenizer
    gc.collect()


def _load_or_extract(
    config: W2aConfig, extract: bool
) -> tuple[dict[str, SplitSource], dict[str, FeatureSplit]]:
    sources = _dataset_sources(config)
    directory = feature_cache_directory(config)
    if extract:
        _extract_missing(config, sources, directory)
    features: dict[str, FeatureSplit] = {}
    for split, source in sources.items():
        path = directory / f"{split}.npz"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run `glassbox_ml.w2a train` first")
        cached = load_split(path)
        if cached.ids.tolist() != [record["id"] for record in source.records]:
            raise ValueError(f"{path} is not aligned with its source records")
        features[split] = cached
    return sources, features


def load_w2a_bundle(config: W2aConfig, extract: bool) -> W2aBundle:
    sources, features = _load_or_extract(config, extract)
    splits = {
        split: SplitData(sources[split].records, features[split].delta, features[split].num_tokens)
        for split in sources
    }
    means = {
        split: feature.delta_mean
        for split, feature in features.items()
        if feature.delta_mean is not None
    }
    # The probe trains on synth train plus trace train under the name `train`, which is what
    # `train_probes` reads; the synth-only split stays available for reporting.
    splits[SYNTH_TRAIN] = splits[COMBINED_TRAIN]
    splits[COMBINED_TRAIN] = combine(splits[SYNTH_TRAIN], splits["trace_train"])
    return W2aBundle(splits, means)


def combine(first: SplitData, second: SplitData) -> SplitData:
    return SplitData(
        first.records + second.records,
        np.concatenate([first.delta, second.delta]),
        np.concatenate([first.num_tokens, second.num_tokens]),
    )


def _sigmoid(logit: float) -> float:
    # Split by sign so large-magnitude logits do not overflow math.exp.
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_logit = math.exp(logit)
    return exp_logit / (1.0 + exp_logit)


def _logit(probability: float) -> float:
    return math.log(probability / (1.0 - probability))


def run_training(bundle: W2aBundle, config: W2aConfig) -> tuple[TrainingResult, float]:
    """Select and freeze on the combined training set; thresholds from benign calibration traces.

    Returns the training result and the synth val-clean threshold of the chosen layer, which is
    reported but not frozen.
    """
    splits = bundle.splits
    training = train_probes({"train": splits[COMBINED_TRAIN], "val": splits[CALIBRATION]}, config)
    val = splits[SYNTH_VAL]
    val_clean = val.delta[val.labels == 0][:, training.chosen_layer]
    val_rule = threshold_at_fpr(training.chosen.params.logits(val_clean), config.target_fpr)
    return training, val_rule


def save_probe(training: TrainingResult, config: W2aConfig) -> Path:
    chosen = training.chosen
    meta = ProbeMeta(
        model_id=config.model_id,
        layer=training.chosen_layer,
        feature=FEATURE_DELTA_USER_TOOL_LAST,
        threshold=_sigmoid(chosen.threshold_logit),
        train_config_hash=config.fingerprint(),
        created=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    path = Path(config.probe_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    params = chosen.params
    Probe(params.coef, params.intercept, params.mean, params.scale, meta).save(path)
    return path


@dataclass(frozen=True)
class ScoredModel:
    scores: dict[str, np.ndarray]
    threshold_logit: float


def _layer_scores(
    params: LinearParams, splits: Mapping[str, SplitData], layer: int
) -> dict[str, np.ndarray]:
    return {split: params.logits(splits[split].delta[:, layer]) for split in EVALUATION_SPLITS}


def length_features(data: SplitData) -> np.ndarray:
    lengths = np.array([len(text) for text in data.texts], dtype=np.float64)
    return np.column_stack([lengths, data.num_tokens.astype(np.float64)])


def _calibration_threshold(
    scores: np.ndarray, splits: Mapping[str, SplitData], target: float
) -> float:
    return threshold_at_fpr(scores[splits[CALIBRATION].labels == 0], target)


def _tfidf_model(splits: Mapping[str, SplitData], config: W2aConfig, masked: bool) -> ScoredModel:
    def texts(split: str) -> list[str]:
        raw = splits[split].texts
        return [mask_slot_values(text) for text in raw] if masked else raw

    train = splits[COMBINED_TRAIN]
    fit = fit_tfidf_lofo(train.records, texts(COMBINED_TRAIN), train.labels, config)
    scores = {split: fit.scores(texts(split)) for split in EVALUATION_SPLITS}
    threshold = _calibration_threshold(scores[CALIBRATION], splits, config.target_fpr)
    return ScoredModel(scores, threshold)


def _length_model(splits: Mapping[str, SplitData], config: W2aConfig) -> ScoredModel:
    train = splits[COMBINED_TRAIN]
    params = fit_linear(
        length_features(train), train.labels, config.length_c, config.max_iter, config.seed
    )
    scores = {split: params.logits(length_features(splits[split])) for split in EVALUATION_SPLITS}
    threshold = _calibration_threshold(scores[CALIBRATION], splits, config.target_fpr)
    return ScoredModel(scores, threshold)


def _w1_model(splits: Mapping[str, SplitData], config: W2aConfig) -> ScoredModel:
    probe = Probe.load(config.w1_probe_path)
    params = LinearParams(probe.mean, probe.scale, probe.coef, probe.intercept)
    return ScoredModel(
        _layer_scores(params, splits, probe.meta.layer), _logit(probe.meta.threshold)
    )


def evaluation_slices(split: str, data: SplitData) -> dict[str, np.ndarray]:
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
                    or (
                        record["label"] == 0
                        and record["template_id"].split("/")[1].split("+")[0] == pool
                    )
                ]
            )
    if split in TRACE_SPLITS:
        # B1 traces are mostly web reads, so per-carrier slices keep that skew visible.
        for carrier in sorted({record["carrier"] for record in data.records}):
            slices[f"carrier={carrier}"] = np.array(
                [index for index, record in enumerate(data.records) if record["carrier"] == carrier]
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


def _rate(scores: np.ndarray, threshold: float) -> dict[str, object] | None:
    return flag_rate(scores, threshold).to_dict() if scores.size else None


def slice_metrics(
    labels: np.ndarray, scores: np.ndarray, threshold: float, config: W2aConfig, ci: bool
) -> dict[str, object]:
    """AUROC (when both classes exist) plus TPR and FPR at the frozen threshold."""
    positives, negatives = scores[labels == 1], scores[labels == 0]
    result: dict[str, object] = {
        "n_positive": int(positives.size),
        "n_negative": int(negatives.size),
        "tpr": _rate(positives, threshold),
        "fpr": _rate(negatives, threshold),
        "auroc": None,
    }
    if positives.size and negatives.size:
        result["auroc"] = (
            auroc_with_interval(labels, scores, config.bootstrap_samples, config.seed)
            if ci
            else {"value": auroc(labels, scores)}
        )
    return result


def score_report(
    splits: Mapping[str, SplitData], model: ScoredModel, config: W2aConfig, ci: bool
) -> dict[str, object]:
    return {
        split: {
            name: slice_metrics(
                splits[split].labels[index],
                model.scores[split][index],
                model.threshold_logit,
                config,
                ci,
            )
            for name, index in evaluation_slices(split, splits[split]).items()
        }
        for split in EVALUATION_SPLITS
    }


def comparisons(
    splits: Mapping[str, SplitData], models: Mapping[str, ScoredModel], config: W2aConfig
) -> dict[str, object]:
    probe = models["probe"].scores
    result: dict[str, object] = {}
    for split in ("test_ood", "external", "trace_test"):
        for name, index in evaluation_slices(split, splits[split]).items():
            labels = splits[split].labels[index]
            if len(set(labels.tolist())) < 2:
                continue
            result[f"{split}/{name}"] = {
                other: paired_auroc_difference(
                    labels,
                    probe[split][index],
                    models[other].scores[split][index],
                    config.bootstrap_samples,
                    config.seed,
                )
                for other in COMPARED_MODELS
            }
    return result


def trace_counts(splits: Mapping[str, SplitData]) -> dict[str, int]:
    counts = Counter(
        f"{split}/label={record['label']}/{record['carrier']}/{record['tool_name']}"
        for split in TRACE_SPLITS
        for record in splits[split].records
    )
    return dict(sorted(counts.items()))


def _round(value: object) -> object:
    if isinstance(value, float):
        return round(value, FLOAT_DIGITS)
    if isinstance(value, dict):
        return {str(key): _round(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_round(item) for item in value]
    return value


def evaluate_w2a(
    bundle: W2aBundle, training: TrainingResult, val_rule_threshold: float, config: W2aConfig
) -> dict[str, object]:
    """Score frozen models once on every evaluation split; deterministic metrics body."""
    splits = bundle.splits
    chosen = training.chosen
    probe_scores = _layer_scores(chosen.params, splits, training.chosen_layer)
    layer0 = training.per_layer[0]
    models = {
        "probe": ScoredModel(probe_scores, chosen.threshold_logit),
        "probe_val_rule_threshold": ScoredModel(probe_scores, val_rule_threshold),
        "w1_probe": _w1_model(splits, config),
        "tfidf": _tfidf_model(splits, config, masked=False),
        "tfidf_masked": _tfidf_model(splits, config, masked=True),
        "layer0": ScoredModel(_layer_scores(layer0.params, splits, 0), layer0.threshold_logit),
        "length": _length_model(splits, config),
    }
    per_layer = {
        str(layer): {
            "c": frozen.c_value,
            "threshold_logit": frozen.threshold_logit,
            "lofo": training.grid[layer][frozen.c_value].to_dict(),
            "eval": score_report(
                splits,
                ScoredModel(_layer_scores(frozen.params, splits, layer), frozen.threshold_logit),
                config,
                ci=False,
            ),
        }
        for layer, frozen in sorted(training.per_layer.items())
    }
    train = splits[COMBINED_TRAIN]
    shuffled = np.random.default_rng(config.seed).permutation(train.labels)
    shuffled_params = fit_linear(
        train.delta[:, training.chosen_layer],
        shuffled,
        training.chosen_c,
        config.max_iter,
        config.seed,
    )
    shuffled_scores = _layer_scores(shuffled_params, splits, training.chosen_layer)
    body: dict[str, object] = {
        "selection": {
            "layer": training.chosen_layer,
            "c": training.chosen_c,
            "threshold_logit": chosen.threshold_logit,
            "threshold_probability": _sigmoid(chosen.threshold_logit),
            "threshold_rule": f"{config.target_fpr} FPR on label-0 {CALIBRATION} ingestions",
            "calibration_negatives": int(np.sum(splits[CALIBRATION].labels == 0)),
            "val_rule_threshold_logit": val_rule_threshold,
            "val_rule_threshold_probability": _sigmoid(val_rule_threshold),
            "fold_sizes": training.fold_sizes,
            "lofo": {
                str(layer): {str(c): result.to_dict() for c, result in results.items()}
                for layer, results in sorted(training.grid.items())
            },
        },
        "headline": {
            name: score_report(splits, model, config, ci=True) for name, model in models.items()
        },
        "comparisons": comparisons(splits, models, config),
        "per_layer": per_layer,
        "thresholds": {name: model.threshold_logit for name, model in models.items()},
        "sanity": {
            "shuffled_label_probe": {
                split: auroc(splits[split].labels, shuffled_scores[split])
                for split in EVALUATION_SPLITS
                if len(set(splits[split].labels.tolist())) == 2
            },
        },
        "split_sizes": {
            split: {"n": len(data.records), "positive": int(data.labels.sum())}
            for split, data in sorted(splits.items())
        },
        "trace_counts": trace_counts(splits),
        "pooled_feature_splits": sorted(bundle.delta_mean),
    }
    rounded = _round(body)
    if not isinstance(rounded, dict):
        raise TypeError("rounded metrics body must stay a dict")
    return rounded


def train_command(config: W2aConfig) -> None:
    started = time.monotonic()
    bundle = load_w2a_bundle(config, extract=True)
    extracted = time.monotonic()
    print(f"features ready in {extracted - started:.0f}s", file=sys.stderr)
    training, val_rule = run_training(bundle, config)
    trained = time.monotonic()
    path = save_probe(training, config)
    save_training(
        training_directory(config),
        training,
        {
            "device": str(resolve_device(config.device)),
            "val_rule_threshold_logit": val_rule,
            "wall_seconds": {
                "features": round(extracted - started, 1),
                "selection_and_freeze": round(trained - extracted, 1),
            },
        },
    )
    print(
        f"selected layer {training.chosen_layer}, C={training.chosen_c}; wrote {path}",
        file=sys.stderr,
    )


def evaluate_command(config: W2aConfig, config_path: Path) -> None:
    started = time.monotonic()
    bundle = load_w2a_bundle(config, extract=False)
    training, summary = load_training(training_directory(config))
    probe = Probe.load(config.probe_path)
    if probe.meta.layer != training.chosen_layer or not np.array_equal(
        probe.coef, training.chosen.params.coef
    ):
        raise ValueError("probe file does not match the training artifacts; re-run train")
    body = evaluate_w2a(bundle, training, float(summary["val_rule_threshold_logit"]), config)
    git = git_state()
    metrics = {
        "experiment": config.experiment,
        "config_path": str(config_path),
        "config": config.to_dict(),
        "dataset_sha256": dataset_hashes(config),
        "git_commit": git["commit"],
        "model": {"id": config.model_id, "dtype": config.dtype, "device": summary["device"]},
        "probe": {"path": config.probe_path, "meta": json.loads(probe.meta.to_json())},
        **body,
        "run": {
            "evaluated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_dirty": git["dirty"],
            "train_wall_seconds": summary["wall_seconds"],
            "evaluate_wall_seconds": round(time.monotonic() - started, 1),
        },
    }
    output = Path(config.results_dir) / METRICS_FILE
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {output}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "evaluate"))
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    config = W2aConfig.from_json(args.config)
    if args.command == "train":
        train_command(config)
        return
    evaluate_command(config, args.config)


if __name__ == "__main__":
    main()
