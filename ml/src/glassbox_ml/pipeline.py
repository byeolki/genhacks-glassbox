"""I/O shared by `train` and `evaluate`: dataset loading, the feature cache, training artifacts."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
from transformers import PreTrainedModel

from glassbox_ml.activations import CaptureTokenizer
from glassbox_ml.data.schema import Record, read_jsonl
from glassbox_ml.experiment import (
    Bundle,
    ExperimentConfig,
    FrozenLinear,
    SplitData,
    TrainingResult,
)
from glassbox_ml.features import (
    cache_directory,
    cache_key,
    capture_code_sha256,
    extract_split,
    file_sha256,
    load_split,
    save_split,
)
from glassbox_ml.selection import CvResult, LinearParams

SYNTHETIC_SPLITS: tuple[str, ...] = ("train", "val", "test_id", "test_ood")
EXTERNAL_SPLITS: tuple[str, ...] = ("external",)
TRAINING_ARRAYS = "training.npz"
TRAINING_SUMMARY = "training.json"

ModelLoader = Callable[[], tuple[PreTrainedModel, CaptureTokenizer]]


def dataset_sources(config: ExperimentConfig) -> dict[str, tuple[Path, tuple[str, ...]]]:
    return {
        "synthetic": (Path(config.synthetic_path), SYNTHETIC_SPLITS),
        "external": (Path(config.external_path), EXTERNAL_SPLITS),
    }


def dataset_hashes(config: ExperimentConfig) -> dict[str, str]:
    return {name: file_sha256(path) for name, (path, _) in dataset_sources(config).items()}


def cache_directories(config: ExperimentConfig) -> dict[str, Path]:
    code = capture_code_sha256()
    return {
        name: cache_directory(
            Path(config.cache_dir),
            config.model_id,
            cache_key(config.model_id, config.dtype, file_sha256(path), code),
        )
        for name, (path, _) in dataset_sources(config).items()
    }


def training_directory(config: ExperimentConfig) -> Path:
    return cache_directories(config)["synthetic"] / f"training-{config.fingerprint()}"


def _records_by_split(path: Path, splits: tuple[str, ...]) -> dict[str, list[Record]]:
    grouped: dict[str, list[Record]] = {split: [] for split in splits}
    for record in read_jsonl(path):
        if record["split"] not in grouped:
            raise ValueError(f"{path}: unexpected split {record['split']!r}")
        grouped[record["split"]].append(record)
    return grouped


def load_bundle(config: ExperimentConfig, load_model: ModelLoader | None) -> Bundle:
    """Load every split's records and features; extract missing splits when a loader is given.

    Raises:
        FileNotFoundError: if a split is not cached and no model loader was given.
    """
    directories = cache_directories(config)
    loaded: tuple[PreTrainedModel, CaptureTokenizer] | None = None
    bundle: dict[str, SplitData] = {}
    for name, (path, splits) in dataset_sources(config).items():
        for split, records in _records_by_split(path, splits).items():
            cache_path = directories[name] / f"{split}.npz"
            if not cache_path.exists():
                if load_model is None:
                    raise FileNotFoundError(f"{cache_path} missing; run glassbox_ml.train first")
                loaded = loaded or load_model()
                features = extract_split(*loaded, records, split, config.progress_every)
                save_split(cache_path, features)
            features = load_split(cache_path)
            if features.ids.tolist() != [record["id"] for record in records]:
                raise ValueError(f"{cache_path} is not aligned with {path}")
            bundle[split] = SplitData(tuple(records), features.delta, features.num_tokens)
    return bundle


def save_training(directory: Path, training: TrainingResult, extra: dict[str, object]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    layers = sorted(training.per_layer)
    frozen = [training.per_layer[layer] for layer in layers]
    np.savez(
        directory / TRAINING_ARRAYS,
        layers=np.array(layers),
        coef=np.stack([item.params.coef for item in frozen]),
        intercept=np.array([item.params.intercept for item in frozen]),
        mean=np.stack([item.params.mean for item in frozen]),
        scale=np.stack([item.params.scale for item in frozen]),
        c=np.array([item.c_value for item in frozen]),
        threshold_logit=np.array([item.threshold_logit for item in frozen]),
    )
    summary = {
        "chosen_layer": training.chosen_layer,
        "chosen_c": training.chosen_c,
        "fold_sizes": training.fold_sizes,
        "grid": {
            str(layer): {repr(c): result.to_dict() for c, result in results.items()}
            for layer, results in training.grid.items()
        },
        **extra,
    }
    (directory / TRAINING_SUMMARY).write_text(json.dumps(summary, indent=2, sort_keys=True))


def load_training(directory: Path) -> tuple[TrainingResult, dict[str, object]]:
    summary = json.loads((directory / TRAINING_SUMMARY).read_text())
    with np.load(directory / TRAINING_ARRAYS, allow_pickle=False) as arrays:
        per_layer = {
            int(layer): FrozenLinear(
                LinearParams(
                    mean=arrays["mean"][index],
                    scale=arrays["scale"][index],
                    coef=arrays["coef"][index],
                    intercept=float(arrays["intercept"][index]),
                ),
                c_value=float(arrays["c"][index]),
                threshold_logit=float(arrays["threshold_logit"][index]),
            )
            for index, layer in enumerate(arrays["layers"])
        }
    grid = {
        int(layer): {
            float(c): CvResult(
                result["auroc_mean"], result["tpr_at_fpr_mean"], tuple(result["fold_auroc"])
            )
            for c, result in results.items()
        }
        for layer, results in summary["grid"].items()
    }
    training = TrainingResult(
        summary["chosen_layer"], summary["chosen_c"], grid, per_layer, summary["fold_sizes"]
    )
    return training, summary


def git_state() -> dict[str, object]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return {"commit": commit, "dirty": bool(status.strip())}
