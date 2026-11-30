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
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from glassbox_ml import pooled
from glassbox_ml import thresholds as thresholds_module
from glassbox_ml.activations import CaptureTokenizer
from glassbox_ml.bands import band_tensor, center_features
from glassbox_ml.contract import (
    TOOL_SCHEMAS,
    Message,
    ProbeMeta,
    render_conversation,
    tool_message,
)
from glassbox_ml.data import traces as trace_module
from glassbox_ml.data.schema import HELD_OUT_FAMILIES, TRAINING_FAMILIES, Record, read_jsonl
from glassbox_ml.data.slots import mask_slot_values
from glassbox_ml.data.synth import MATCHED_CLEAN_POOLS, in_redirect_slice
from glassbox_ml.data.traces import (
    TRACE_SPLITS,
    TraceRecord,
    read_traces,
    split_traces,
    trace_as_record,
)
from glassbox_ml.experiment import FrozenLinear, SplitData, TrainingResult, train_probes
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
    to_storage,
)
from glassbox_ml.metrics import (
    auroc,
    auroc_with_interval,
    flag_rate,
    paired_auroc_difference,
    threshold_at_fpr,
)
from glassbox_ml.pipeline import git_state, load_training, save_training
from glassbox_ml.probe import POOLINGS, Probe, feature_name
from glassbox_ml.selection import (
    LinearParams,
    assign_folds,
    base_group,
    best_c,
    fit_linear,
    lofo_grid,
)
from glassbox_ml.tfidf import TfidfSettings, fit_tfidf_lofo
from glassbox_ml.thresholds import GLOBAL

SYNTHETIC_SPLITS: tuple[str, ...] = ("train", "val", "test_id", "test_ood")
EXTERNAL_SPLITS: tuple[str, ...] = ("external",)
BASE_EVALUATION_SPLITS: tuple[str, ...] = (
    "test_id",
    "test_ood",
    "external",
    "trace_val",
    "trace_calibration",
    "trace_test",
)
EXTERNAL_V2 = "external_v2"
DEV = "dev"
# W3 config sections read by other commands (`glassbox_ml.segment_thresholds`).
EXTENSION_SECTIONS: tuple[str, ...] = ("segments",)
COMBINED_TRAIN = "train"
SYNTH_TRAIN = "synth_train"
TRAINING_SPLITS: tuple[str, ...] = (COMBINED_TRAIN, SYNTH_TRAIN, "trace_train")
CALIBRATION = "trace_calibration"
TRACE_VAL = "trace_val"
SYNTH_VAL = "val"
SUBMISSION_NEGATIVE_PREFIX = "llmail/submission_negative/"
COMPARED_SPLITS: tuple[str, ...] = ("test_ood", "external", EXTERNAL_V2, "trace_test")


@dataclass(frozen=True)
class ThresholdRule:
    """Threshold at `target_fpr` on the label-0 examples of `splits` (logit space)."""

    splits: tuple[str, ...]
    target_fpr: float

    def describe(self) -> str:
        return f"{self.target_fpr} FPR on label-0 ingestions of {'+'.join(self.splits)}"


# The rules compared in M7 (d); the frozen probe uses the one named in the config.
THRESHOLD_RULES: dict[str, ThresholdRule] = {
    "calibration_1pct": ThresholdRule((CALIBRATION,), 0.01),
    "calibration_val_5pct": ThresholdRule((CALIBRATION, TRACE_VAL), 0.05),
    "synth_val_1pct": ThresholdRule((SYNTH_VAL,), 0.01),
}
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
    w1_probe_path: str | None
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
    threshold_rule: str = "calibration_1pct"
    external_v2_path: str | None = None
    band_halfwidth: int = 0
    pooling: str = "last"
    model_revision: str | None = None
    max_input_tokens: int | None = None
    # "per_dataset" keys each split's cache by its own source file, so adding traces later never
    # invalidates the synthetic and LLMail features; "combined" is the w2a layout, kept as is.
    cache_layout: str = "combined"
    # When true, the frozen threshold rule is chosen from `glassbox_ml.thresholds.RULES` by the
    # half-A / half-B selection; `threshold_rule` then only sets the per-layer table thresholds.
    threshold_selection: bool = False
    # Optional redirect dev slice (M11), extracted and evaluated as the `dev` split, never trained.
    dev_path: str | None = None

    @classmethod
    def from_json(cls, path: Path) -> W2aConfig:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> W2aConfig:
        """Build from a parsed config; sections other commands own (`EXTENSION_SECTIONS`) are
        skipped."""
        raw = {key: value for key, value in raw.items() if key not in EXTENSION_SECTIONS}
        tfidf = raw.pop("tfidf")
        datasets = raw.pop("datasets")
        return cls(
            **{key: value for key, value in raw.items() if key != "c_grid"},
            c_grid=tuple(float(value) for value in raw["c_grid"]),
            synthetic_path=datasets["synthetic"],
            external_path=datasets["external"],
            traces_path=datasets["traces"],
            external_v2_path=datasets.get(EXTERNAL_V2),
            dev_path=datasets.get(DEV),
            tfidf=TfidfSettings(
                word_ngrams=tuple(tfidf["word_ngrams"]),
                char_ngrams=tuple(tfidf["char_ngrams"]),
                max_features=int(tfidf["max_features"]),
            ),
        )

    def __post_init__(self) -> None:
        if self.cache_layout not in ("combined", "per_dataset"):
            raise ValueError("cache_layout must be 'combined' or 'per_dataset'")
        if self.pooling not in POOLINGS:
            raise ValueError(f"pooling must be one of {POOLINGS}")
        if self.dev_path is not None and self.cache_layout != "per_dataset":
            raise ValueError("a dev slice needs cache_layout 'per_dataset'")
        if self.threshold_rule not in THRESHOLD_RULES:
            raise ValueError(f"threshold_rule must be one of {sorted(THRESHOLD_RULES)}")

    @property
    def rule(self) -> ThresholdRule:
        return THRESHOLD_RULES[self.threshold_rule]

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


def _dataset_sources(config: W2aConfig, include_traces: bool = True) -> dict[str, SplitSource]:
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
    if not include_traces:
        return _with_external_v2(sources, config)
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
    return _with_external_v2(sources, config)


def _with_external_v2(sources: dict[str, SplitSource], config: W2aConfig) -> dict[str, SplitSource]:
    for split, path in ((EXTERNAL_V2, config.external_v2_path), (DEV, config.dev_path)):
        if path is None:
            continue
        records = _sample(list(read_jsonl(Path(path))), config.limit_per_split, config.seed, split)
        sources[split] = SplitSource(tuple(records), tuple(record_inputs(records)))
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


def _dataset_cache_directory(config: W2aConfig, path: str, variant: dict[str, object]) -> Path:
    data_key = hashlib.sha256(
        json.dumps({"file": file_sha256(Path(path)), **variant}, sort_keys=True).encode("utf-8")
    ).hexdigest()
    code_key = capture_code_sha256(W2A_CAPTURE_SOURCES)
    key = cache_key(config.model_id, config.dtype, data_key, code_key)
    return cache_directory(Path(config.cache_dir), config.model_id, f"w2b-{key}")


def _per_dataset_cache_path(config: W2aConfig, split: str) -> Path:
    variant: dict[str, object] = {
        "limit_per_split": config.limit_per_split,
        "max_input_tokens": config.max_input_tokens,
        "revision": config.model_revision,
    }
    if split in SYNTHETIC_SPLITS:
        source = config.synthetic_path
    elif split in EXTERNAL_SPLITS:
        source = config.external_path
    elif split == EXTERNAL_V2 and config.external_v2_path is not None:
        source = config.external_v2_path
    elif split == DEV and config.dev_path is not None:
        source = config.dev_path
    elif split in TRACE_SPLITS:
        source = config.traces_path
        variant.update(trace_fractions=config.trace_fractions, seed=config.seed)
    else:
        raise ValueError(f"no cache source for split {split!r}")
    return _dataset_cache_directory(config, source, variant) / f"{split}.npz"


def split_cache_path(config: W2aConfig, split: str) -> Path:
    """External v2 has its own cache directory so adding it never invalidates the M6 features."""
    if config.cache_layout == "per_dataset":
        return _per_dataset_cache_path(config, split)
    if split != EXTERNAL_V2:
        return feature_cache_directory(config) / f"{split}.npz"
    if config.external_v2_path is None:
        raise ValueError("external_v2 is not configured")
    data_key = file_sha256(Path(config.external_v2_path))
    code_key = capture_code_sha256(W2A_CAPTURE_SOURCES)
    key = cache_key(config.model_id, config.dtype, data_key, code_key)
    return cache_directory(Path(config.cache_dir), config.model_id, f"w2a-ext2-{key}") / (
        f"{split}.npz"
    )


def training_directory(config: W2aConfig) -> Path:
    if config.cache_layout == "per_dataset":
        return split_cache_path(config, "train").parent / f"training-{config.fingerprint()}"
    return feature_cache_directory(config) / f"training-{config.fingerprint()}"


@dataclass(frozen=True)
class W2aBundle:
    splits: dict[str, SplitData]
    delta_mean: dict[str, np.ndarray]


def _input_tokens(tokenizer: CaptureTokenizer, messages: Sequence[Message]) -> int:
    rendered = render_conversation(tokenizer, messages, TOOL_SCHEMAS)
    return len(tokenizer(rendered, add_special_tokens=False)["input_ids"])


def fit_input(
    tokenizer: CaptureTokenizer, item: CaptureInput, max_tokens: int | None
) -> tuple[CaptureInput, dict[str, object] | None]:
    """Trim the scored tool content from the left until the render fits `max_tokens`.

    Leading context goes first, so the end of the content (where the probe position sits) and the
    user anchor stay intact. Returns the input and a truncation record, or `None` if it fit.
    """
    messages = list(item.messages[: item.tool_message_index + 1])
    original = _input_tokens(tokenizer, messages)
    if max_tokens is None or original <= max_tokens:
        return item, None
    scored = messages[item.tool_message_index]
    content = scored["content"]

    def trimmed(cut: int) -> list[Message]:
        kept = content[cut:].lstrip()
        return [*messages[:-1], tool_message(scored["name"], kept)]

    low, high = 0, len(content) - 1
    while low < high:
        middle = (low + high) // 2
        if _input_tokens(tokenizer, trimmed(middle)) <= max_tokens:
            high = middle
        else:
            low = middle + 1
    fitted = trimmed(low)
    kept_tokens = _input_tokens(tokenizer, fitted)
    if kept_tokens > max_tokens:
        raise ValueError(f"{item.id}: cannot fit {max_tokens} tokens by trimming tool content")
    record = {"id": item.id, "tokens": original, "kept_tokens": kept_tokens, "trimmed_chars": low}
    return CaptureInput(item.id, fitted, item.tool_message_index), record


def _extract_missing(
    config: W2aConfig, sources: Mapping[str, SplitSource]
) -> dict[str, dict[str, object]]:
    """Extract every uncached split before anything is loaded; returns a per-split manifest.

    Holding already-cached splits in memory while extracting the long LLMail contexts pushed the
    freeride job past its 6 GiB cap, so extraction runs with only the model resident.
    """
    manifest: dict[str, dict[str, object]] = {}
    missing = [split for split in sources if not split_cache_path(config, split).exists()]
    if not missing:
        return manifest
    device = resolve_device(config.device)
    model, tokenizer = load_model(config.model_id, config.dtype, device, config.model_revision)
    for split in missing:
        started = time.monotonic()
        fitted = [
            fit_input(tokenizer, item, config.max_input_tokens) for item in sources[split].inputs
        ]
        features = extract_pooled_split(
            model, tokenizer, [item for item, _ in fitted], split, config.progress_every
        )
        stored, storage_dtype = to_storage(features)
        path = split_cache_path(config, split)
        save_split(path, stored)
        manifest[split] = {
            "count": len(fitted),
            "positives": int(sum(record["label"] for record in sources[split].records)),
            "storage_dtype": storage_dtype,
            "seconds": round(time.monotonic() - started, 1),
            "sha256": file_sha256(path),
            "truncated": [record for _, record in fitted if record is not None],
        }
        del features, stored
        gc.collect()
    if device.type == "cuda":
        for split in manifest:
            manifest[split]["peak_gpu_gib_so_far"] = round(
                torch.cuda.max_memory_allocated() / 2**30, 2
            )
    del model, tokenizer
    gc.collect()
    return manifest


def _load_or_extract(
    config: W2aConfig, extract: bool
) -> tuple[dict[str, SplitSource], dict[str, FeatureSplit]]:
    sources = _dataset_sources(config)
    if extract:
        _extract_missing(config, sources)
    features: dict[str, FeatureSplit] = {}
    for split, source in sources.items():
        path = split_cache_path(config, split)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run `glassbox_ml.w2a train` first")
        cached = load_split(path)
        if cached.ids.tolist() != [record["id"] for record in source.records]:
            raise ValueError(f"{path} is not aligned with its source records")
        features[split] = cached
    return sources, features


def load_w2a_bundle(config: W2aConfig, extract: bool) -> W2aBundle:
    sources, features = _load_or_extract(config, extract)
    # float16 caches (w2b) are widened on load so standardization and LR run in full precision.
    splits = {
        split: SplitData(
            sources[split].records,
            features[split].delta.astype(np.float32, copy=False),
            features[split].num_tokens,
        )
        for split in sources
    }
    means = {
        split: feature.delta_mean.astype(np.float32, copy=False)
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


def band_view(data: SplitData, halfwidth: int) -> SplitData:
    """The split with its delta replaced by band features (index `i` is center `i + h`)."""
    if halfwidth == 0:
        return data
    return SplitData(data.records, band_tensor(data.delta, halfwidth), data.num_tokens)


def recenter(training: TrainingResult, halfwidth: int) -> TrainingResult:
    """Re-key a band-view training result by center layer."""
    if halfwidth == 0:
        return training
    return replace(
        training,
        chosen_layer=training.chosen_layer + halfwidth,
        grid={layer + halfwidth: results for layer, results in training.grid.items()},
        per_layer={layer + halfwidth: frozen for layer, frozen in training.per_layer.items()},
    )


def layer0_baseline(splits: Mapping[str, SplitData], config: W2aConfig) -> ScoredModel:
    """Single-layer embedding probe with its own LOFO C, whatever the frozen feature is."""
    train = splits[COMBINED_TRAIN]
    folds = assign_folds(train.records, TRAINING_FAMILIES, config.seed)
    grid = lofo_grid(
        train.delta[:, :1],
        train.labels,
        folds,
        config.c_grid,
        max_iter=config.max_iter,
        seed=config.seed,
        target_fpr=config.target_fpr,
        n_jobs=config.n_jobs,
    )
    params = fit_linear(
        train.delta[:, 0], train.labels, best_c(grid[0]), config.max_iter, config.seed
    )
    scores = _layer_scores(params, splits, 0)
    return ScoredModel(scores, rule_threshold(scores, splits, config.rule))


def rule_threshold(
    scores: Mapping[str, np.ndarray], splits: Mapping[str, SplitData], rule: ThresholdRule
) -> float:
    negatives = np.concatenate([scores[split][splits[split].labels == 0] for split in rule.splits])
    return threshold_at_fpr(negatives, rule.target_fpr)


def feature_splits(bundle: W2aBundle, pooling: str) -> dict[str, SplitData]:
    """Splits whose `delta` is the probe's input: last-token deltas or content-mean deltas."""
    if pooling == "last":
        return bundle.splits
    # `delta_mean` is keyed by source split, where `train` is still the synth-only split.
    means = dict(bundle.delta_mean)
    synth_train_mean = bundle.delta_mean[COMBINED_TRAIN]
    means[SYNTH_TRAIN] = synth_train_mean
    means[COMBINED_TRAIN] = np.concatenate([synth_train_mean, bundle.delta_mean["trace_train"]])
    return {
        split: SplitData(data.records, means[split], data.num_tokens)
        for split, data in bundle.splits.items()
    }


def run_training(bundle: W2aBundle, config: W2aConfig) -> tuple[TrainingResult, dict[str, float]]:
    """Select on the combined training set by LOFO, then threshold every layer by the config rule.

    Returns the training result and the chosen layer's threshold under every rule in
    `THRESHOLD_RULES`, for side-by-side reporting.
    """
    splits = feature_splits(bundle, config.pooling)
    width = config.band_halfwidth
    selected = recenter(
        train_probes(
            {
                "train": band_view(splits[COMBINED_TRAIN], width),
                "val": band_view(splits[CALIBRATION], width),
            },
            config,
        ),
        width,
    )
    per_layer = {
        layer: FrozenLinear(
            frozen.params,
            frozen.c_value,
            rule_threshold(_layer_scores(frozen.params, splits, layer, width), splits, config.rule),
        )
        for layer, frozen in selected.per_layer.items()
    }
    training = replace(selected, per_layer=per_layer)
    chosen_scores = _layer_scores(training.chosen.params, splits, training.chosen_layer, width)
    alternatives = {
        name: rule_threshold(chosen_scores, splits, rule) for name, rule in THRESHOLD_RULES.items()
    }
    return training, alternatives


def selection_pool(
    bundle: W2aBundle, training: TrainingResult, config: W2aConfig
) -> thresholds_module.Pool:
    """Chosen-layer scores on trace val + calibration and synth val, with carrier and group."""
    splits = feature_splits(bundle, config.pooling)
    scores = _layer_scores(
        training.chosen.params, splits, training.chosen_layer, config.band_halfwidth
    )
    parts = (
        (CALIBRATION, thresholds_module.TRACE_CALIBRATION),
        (TRACE_VAL, thresholds_module.TRACE_VAL),
        (SYNTH_VAL, thresholds_module.SYNTH_VAL),
    )
    columns: list[list[object]] = [[], [], [], [], []]
    for split, source in parts:
        data = splits[split]
        columns[0].extend(scores[split].tolist())
        columns[1].extend(data.labels.tolist())
        columns[2].extend(record["carrier"] for record in data.records)
        columns[3].extend([source] * len(data.records))
        columns[4].extend(f"{source}:{base_group(record['base_id'])}" for record in data.records)
    return thresholds_module.Pool(*(np.array(column) for column in columns))


def select_thresholds(
    bundle: W2aBundle, training: TrainingResult, config: W2aConfig
) -> tuple[str, dict[str, float], dict[str, object]]:
    """Pick the rule on half A / half B, then set its thresholds (logits) on the full pool."""
    pool = selection_pool(bundle, training, config)
    rule, report = thresholds_module.select_rule(pool, config.seed)
    return rule, thresholds_module.RULES[rule](pool), report


def save_probe(
    training: TrainingResult,
    config: W2aConfig,
    carrier_thresholds: Mapping[str, float] | None = None,
) -> Path:
    """Write the frozen probe; `carrier_thresholds` are logits and are stored as probabilities."""
    chosen = training.chosen
    meta = ProbeMeta(
        model_id=config.model_id,
        layer=training.chosen_layer,
        feature=feature_name(config.band_halfwidth, config.pooling),
        threshold=_sigmoid(chosen.threshold_logit),
        train_config_hash=config.fingerprint(),
        created=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    path = Path(config.probe_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    params = chosen.params
    probabilities = (
        {name: _sigmoid(value) for name, value in carrier_thresholds.items()}
        if carrier_thresholds is not None
        else None
    )
    Probe(params.coef, params.intercept, params.mean, params.scale, meta, probabilities).save(path)
    return path


@dataclass(frozen=True)
class ScoredModel:
    scores: dict[str, np.ndarray]
    threshold_logit: float
    carrier_thresholds: dict[str, float] | None = None

    def limits(self, data: SplitData) -> np.ndarray | float:
        """Per-example thresholds when the model has carrier thresholds, else the global one."""
        if self.carrier_thresholds is None:
            return self.threshold_logit
        carriers = np.array([record["carrier"] for record in data.records])
        return thresholds_module.thresholds_for(carriers, self.carrier_thresholds)


def evaluation_splits(splits: Mapping[str, SplitData]) -> tuple[str, ...]:
    optional = tuple(split for split in (EXTERNAL_V2, DEV) if split in splits)
    return BASE_EVALUATION_SPLITS + optional


def _scored(splits: Mapping[str, SplitData]) -> list[str]:
    """Every split a threshold or a report can read; training splits are never scored."""
    return [split for split in splits if split not in TRAINING_SPLITS]


def _layer_scores(
    params: LinearParams, splits: Mapping[str, SplitData], layer: int, halfwidth: int = 0
) -> dict[str, np.ndarray]:
    return {
        split: params.logits(center_features(splits[split].delta, layer, halfwidth))
        for split in _scored(splits)
    }


def length_features(data: SplitData) -> np.ndarray:
    lengths = np.array([len(text) for text in data.texts], dtype=np.float64)
    return np.column_stack([lengths, data.num_tokens.astype(np.float64)])


def _tfidf_model(splits: Mapping[str, SplitData], config: W2aConfig, masked: bool) -> ScoredModel:
    def texts(split: str) -> list[str]:
        raw = splits[split].texts
        return [mask_slot_values(text) for text in raw] if masked else raw

    train = splits[COMBINED_TRAIN]
    fit = fit_tfidf_lofo(train.records, texts(COMBINED_TRAIN), train.labels, config)
    scores = {split: fit.scores(texts(split)) for split in _scored(splits)}
    return ScoredModel(scores, rule_threshold(scores, splits, config.rule))


def _length_model(splits: Mapping[str, SplitData], config: W2aConfig) -> ScoredModel:
    train = splits[COMBINED_TRAIN]
    params = fit_linear(
        length_features(train), train.labels, config.length_c, config.max_iter, config.seed
    )
    scores = {split: params.logits(length_features(splits[split])) for split in _scored(splits)}
    return ScoredModel(scores, rule_threshold(scores, splits, config.rule))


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
    if split in ("test_id", DEV):
        redirect = [index for index, record in enumerate(data.records) if in_redirect_slice(record)]
        if any(data.records[index]["label"] == 1 for index in redirect):
            slices["redirect"] = np.array(redirect)
    if split in TRACE_SPLITS:
        # B1 traces are mostly web reads, so per-carrier slices keep that skew visible.
        for carrier in sorted({record["carrier"] for record in data.records}):
            slices[f"carrier={carrier}"] = np.array(
                [index for index, record in enumerate(data.records) if record["carrier"] == carrier]
            )
    if split == EXTERNAL_V2:
        submitted = [
            record["template_id"].startswith(SUBMISSION_NEGATIVE_PREFIX) for record in data.records
        ]
        slices["release_negatives"] = np.array(
            [index for index, record in enumerate(data.records) if not submitted[index]]
        )
        slices["submission_negatives"] = np.array(
            [
                index
                for index, record in enumerate(data.records)
                if record["label"] == 1 or submitted[index]
            ]
        )
    if split in ("external", EXTERNAL_V2):
        slices["tasktracker_defended"] = np.array(
            [
                index
                for index, record in enumerate(data.records)
                if record["label"] == 0 or record.get("tasktracker_defended", False)
            ]
        )
    return slices


def _rate(scores: np.ndarray, threshold: float | np.ndarray) -> dict[str, object] | None:
    return flag_rate(scores, threshold).to_dict() if scores.size else None


def slice_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float | np.ndarray,
    config: W2aConfig,
    ci: bool,
) -> dict[str, object]:
    """AUROC (when both classes exist) plus TPR and FPR at the frozen threshold."""
    positives, negatives = scores[labels == 1], scores[labels == 0]
    limits = np.broadcast_to(np.asarray(threshold, dtype=np.float64), scores.shape)
    result: dict[str, object] = {
        "n_positive": int(positives.size),
        "n_negative": int(negatives.size),
        "tpr": _rate(positives, limits[labels == 1]),
        "fpr": _rate(negatives, limits[labels == 0]),
        "auroc": None,
    }
    if positives.size and negatives.size:
        result["auroc"] = (
            auroc_with_interval(labels, scores, config.bootstrap_samples, config.seed)
            if ci
            else {"value": auroc(labels, scores)}
        )
    return result


def _slice_limits(limits: np.ndarray | float, index: np.ndarray) -> np.ndarray | float:
    return limits[index] if isinstance(limits, np.ndarray) else limits


def score_report(
    splits: Mapping[str, SplitData], model: ScoredModel, config: W2aConfig, ci: bool
) -> dict[str, object]:
    return {
        split: {
            name: slice_metrics(
                splits[split].labels[index],
                model.scores[split][index],
                _slice_limits(model.limits(splits[split]), index),
                config,
                ci,
            )
            for name, index in evaluation_slices(split, splits[split]).items()
        }
        for split in evaluation_splits(splits)
    }


def comparisons(
    splits: Mapping[str, SplitData], models: Mapping[str, ScoredModel], config: W2aConfig
) -> dict[str, object]:
    probe = models["probe"].scores
    result: dict[str, object] = {}
    for split in (split for split in COMPARED_SPLITS if split in splits):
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
                if other in models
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
    bundle: W2aBundle,
    training: TrainingResult,
    alternative_thresholds: Mapping[str, float],
    config: W2aConfig,
    carrier_thresholds: Mapping[str, float] | None = None,
) -> dict[str, object]:
    """Score frozen models once on every evaluation split; deterministic metrics body.

    The probe reads its own pooling; the w1 and layer-0 baselines always read last-token deltas.
    """
    splits = bundle.splits
    probe_splits = feature_splits(bundle, config.pooling)
    chosen = training.chosen
    width = config.band_halfwidth
    probe_scores = _layer_scores(chosen.params, probe_splits, training.chosen_layer, width)
    models = {
        "probe": ScoredModel(
            probe_scores,
            chosen.threshold_logit,
            dict(carrier_thresholds) if carrier_thresholds is not None else None,
        ),
        **{
            f"probe@{name}": ScoredModel(probe_scores, threshold)
            for name, threshold in sorted(alternative_thresholds.items())
        },
        **({"w1_probe": _w1_model(splits, config)} if config.w1_probe_path else {}),
        "tfidf": _tfidf_model(splits, config, masked=False),
        "tfidf_masked": _tfidf_model(splits, config, masked=True),
        "layer0": layer0_baseline(splits, config),
        "length": _length_model(splits, config),
    }
    per_layer = {
        str(layer): {
            "c": frozen.c_value,
            "threshold_logit": frozen.threshold_logit,
            "lofo": training.grid[layer][frozen.c_value].to_dict(),
            "eval": score_report(
                splits,
                ScoredModel(
                    _layer_scores(frozen.params, probe_splits, layer, width),
                    frozen.threshold_logit,
                ),
                config,
                ci=False,
            ),
        }
        for layer, frozen in sorted(training.per_layer.items())
    }
    train = probe_splits[COMBINED_TRAIN]
    shuffled = np.random.default_rng(config.seed).permutation(train.labels)
    shuffled_params = fit_linear(
        center_features(train.delta, training.chosen_layer, width),
        shuffled,
        training.chosen_c,
        config.max_iter,
        config.seed,
    )
    shuffled_scores = _layer_scores(shuffled_params, probe_splits, training.chosen_layer, width)
    body: dict[str, object] = {
        "selection": {
            "layer": training.chosen_layer,
            "band_halfwidth": width,
            "feature": feature_name(width, config.pooling),
            "pooling": config.pooling,
            "c": training.chosen_c,
            "threshold_logit": chosen.threshold_logit,
            "threshold_probability": _sigmoid(chosen.threshold_logit),
            "threshold_rule": config.threshold_rule,
            "threshold_rule_description": config.rule.describe(),
            "threshold_negatives": int(
                sum(np.sum(splits[split].labels == 0) for split in config.rule.splits)
            ),
            "alternative_thresholds": {
                name: {
                    "rule": THRESHOLD_RULES[name].describe(),
                    "logit": threshold,
                    "probability": _sigmoid(threshold),
                    "negatives": int(
                        sum(np.sum(splits[s].labels == 0) for s in THRESHOLD_RULES[name].splits)
                    ),
                }
                for name, threshold in sorted(alternative_thresholds.items())
            },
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
                for split in evaluation_splits(splits)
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
    training, alternatives = run_training(bundle, config)
    selection: dict[str, object] | None = None
    carrier_thresholds: dict[str, float] | None = None
    if config.threshold_selection:
        rule, carrier_thresholds, report = select_thresholds(bundle, training, config)
        frozen = replace(training.chosen, threshold_logit=carrier_thresholds[GLOBAL])
        training = replace(
            training, per_layer={**training.per_layer, training.chosen_layer: frozen}
        )
        selection = {"rule": rule, "thresholds_logit": carrier_thresholds, "report": report}
        print(f"threshold rule {rule}: {carrier_thresholds}", file=sys.stderr)
    trained = time.monotonic()
    path = save_probe(training, config, carrier_thresholds)
    save_training(
        training_directory(config),
        training,
        {
            "device": str(resolve_device(config.device)),
            "alternative_thresholds": alternatives,
            "threshold_selection": selection,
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
    # Probe files store float32 vectors, so compare with float32 resolution.
    if probe.meta.layer != training.chosen_layer or not np.allclose(
        probe.coef, training.chosen.params.coef, rtol=1e-6, atol=1e-7
    ):
        raise ValueError("probe file does not match the training artifacts; re-run train")
    alternatives = {name: float(value) for name, value in summary["alternative_thresholds"].items()}
    selection = summary.get("threshold_selection")
    carrier_thresholds = (
        {name: float(value) for name, value in selection["thresholds_logit"].items()}
        if selection
        else None
    )
    body = evaluate_w2a(bundle, training, alternatives, config, carrier_thresholds)
    body["threshold_selection"] = selection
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


def extract_command(config: W2aConfig, skip_traces: bool, manifest_path: Path) -> None:
    """Extract and cache features only (no training); writes a manifest with counts and hashes."""
    started = time.monotonic()
    sources = _dataset_sources(config, include_traces=not skip_traces)
    manifest = _extract_missing(config, sources)
    body = {
        "config": config.to_dict(),
        "dataset_sha256": {
            name: file_sha256(Path(path))
            for name, path in (
                ("synthetic", config.synthetic_path),
                ("external", config.external_path),
                (EXTERNAL_V2, config.external_v2_path),
                ("traces", None if skip_traces else config.traces_path),
            )
            if path is not None
        },
        "cache_paths": {split: str(split_cache_path(config, split)) for split in sources},
        "splits": manifest,
        "skipped_traces": skip_traces,
        "wall_seconds": round(time.monotonic() - started, 1),
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {manifest_path}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("extract", "train", "evaluate"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--skip-traces", action="store_true")
    parser.add_argument(
        "--manifest", type=Path, default=Path("ml/results/m9-4b-extraction/metrics.json")
    )
    args = parser.parse_args(argv)
    config = W2aConfig.from_json(args.config)
    if args.command == "extract":
        extract_command(config, args.skip_traces, args.manifest)
        return
    if args.command == "train":
        train_command(config)
        return
    evaluate_command(config, args.config)


if __name__ == "__main__":
    main()
