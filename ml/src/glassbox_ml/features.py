"""Delta extraction over dataset splits, cached as `.npz` under `activations/` (never committed)."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

from glassbox_ml import activations, contract
from glassbox_ml.activations import CaptureTokenizer, capture
from glassbox_ml.contract import TOOL_SCHEMAS, Message
from glassbox_ml.data import schema
from glassbox_ml.data.schema import Record, record_to_messages
from glassbox_ml.pooled import capture_pooled

# Any change to how conversations are built or captured must invalidate cached features.
CAPTURE_SOURCES: tuple[Path, ...] = tuple(
    Path(module.__file__) for module in (activations, contract, schema) if module.__file__
)
TORCH_DTYPES: dict[str, torch.dtype] = {"float32": torch.float32, "bfloat16": torch.bfloat16}


@dataclass(frozen=True)
class FeatureSplit:
    """Cached capture outputs for one split, aligned with `ids`."""

    ids: np.ndarray
    delta: np.ndarray
    num_tokens: np.ndarray
    delta_mean: np.ndarray | None = None


@dataclass(frozen=True)
class CaptureInput:
    """One conversation to capture: its id and the index of the scored tool message."""

    id: str
    messages: Sequence[Message]
    tool_message_index: int


CaptureStep = Callable[[CaptureInput], tuple[np.ndarray, np.ndarray | None, int]]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def capture_code_sha256(sources: Sequence[Path] = CAPTURE_SOURCES) -> str:
    digest = hashlib.sha256()
    for source in sources:
        digest.update(source.read_bytes())
    return digest.hexdigest()


def cache_key(model_id: str, dtype: str, data_sha256: str, code_sha256: str) -> str:
    payload = json.dumps(
        {"model_id": model_id, "dtype": dtype, "data": data_sha256, "code": code_sha256},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def model_slug(model_id: str) -> str:
    return model_id.split("/")[-1].lower()


def cache_directory(root: Path, model_id: str, key: str) -> Path:
    return root / model_slug(model_id) / key


def save_split(path: Path, features: FeatureSplit) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial.npz")
    arrays = {"ids": features.ids, "delta": features.delta, "num_tokens": features.num_tokens}
    if features.delta_mean is not None:
        arrays["delta_mean"] = features.delta_mean
    np.savez(partial, **arrays)
    partial.replace(path)


def load_split(path: Path) -> FeatureSplit:
    with np.load(path, allow_pickle=False) as archive:
        delta_mean = archive["delta_mean"] if "delta_mean" in archive.files else None
        return FeatureSplit(archive["ids"], archive["delta"], archive["num_tokens"], delta_mean)


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_model(
    model_id: str, dtype: str, device: torch.device, revision: str | None = None
) -> tuple[PreTrainedModel, CaptureTokenizer]:
    if dtype not in TORCH_DTYPES:
        raise ValueError(f"unsupported dtype {dtype!r}; expected one of {sorted(TORCH_DTYPES)}")
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        dtype=TORCH_DTYPES[dtype],
        attn_implementation="sdpa",
        device_map=str(device),
    )
    return model.eval(), tokenizer


def release_device_cache(model: PreTrainedModel) -> None:
    # The MPS allocator keeps a cached block per sequence length; varying lengths grew the
    # process past 24 GB and into swap without this. CUDA is cleared the same way.
    if model.device.type == "mps":
        torch.mps.empty_cache()
    if model.device.type == "cuda":
        torch.cuda.empty_cache()


def to_storage(features: FeatureSplit) -> tuple[FeatureSplit, str]:
    """float16 copies for disk, or float32 when the cast would create inf or nan."""
    arrays = [features.delta] + ([features.delta_mean] if features.delta_mean is not None else [])
    halves = [array.astype(np.float16) for array in arrays]
    if not all(np.isfinite(half).all() for half in halves):
        return features, "float32"
    delta_mean = halves[1] if features.delta_mean is not None else None
    return replace(features, delta=halves[0], delta_mean=delta_mean), "float16"


def _extract(
    model: PreTrainedModel,
    inputs: Sequence[CaptureInput],
    label: str,
    progress_every: int,
    step: CaptureStep,
) -> FeatureSplit:
    """Capture every input once; prints a progress line with rate and ETA."""
    if not inputs:
        raise ValueError(f"split {label} has no examples")
    deltas: list[np.ndarray] = []
    means: list[np.ndarray] = []
    num_tokens: list[int] = []
    started = time.monotonic()
    for index, item in enumerate(inputs, start=1):
        delta, delta_mean, token_count = step(item)
        deltas.append(delta)
        if delta_mean is not None:
            means.append(delta_mean)
        num_tokens.append(token_count)
        release_device_cache(model)
        if index % progress_every == 0 or index == len(inputs):
            elapsed = time.monotonic() - started
            rate = index / elapsed
            eta = (len(inputs) - index) / rate
            print(
                f"[{label}] {index}/{len(inputs)} {rate:.1f} ex/s ETA {eta:.0f}s",
                file=sys.stderr,
                flush=True,
            )
    return FeatureSplit(
        ids=np.array([item.id for item in inputs]),
        delta=np.stack(deltas).astype(np.float32),
        num_tokens=np.array(num_tokens, dtype=np.int64),
        delta_mean=np.stack(means).astype(np.float32) if means else None,
    )


def record_inputs(records: Sequence[Record]) -> list[CaptureInput]:
    inputs = []
    for record in records:
        messages, tool_index = record_to_messages(record)
        inputs.append(CaptureInput(record["id"], messages, tool_index))
    return inputs


def extract_split(
    model: PreTrainedModel,
    tokenizer: CaptureTokenizer,
    records: Sequence[Record],
    label: str,
    progress_every: int,
) -> FeatureSplit:
    """Last-token deltas for every record (the w1 feature)."""

    def step(item: CaptureInput) -> tuple[np.ndarray, None, int]:
        result = capture(model, tokenizer, item.messages, TOOL_SCHEMAS, item.tool_message_index)
        return result.delta, None, result.num_tokens

    return _extract(model, record_inputs(records), label, progress_every, step)


def extract_pooled_split(
    model: PreTrainedModel,
    tokenizer: CaptureTokenizer,
    inputs: Sequence[CaptureInput],
    label: str,
    progress_every: int,
) -> FeatureSplit:
    """Last-token and content-mean deltas from the same forward, for every input."""

    def step(item: CaptureInput) -> tuple[np.ndarray, np.ndarray, int]:
        result = capture_pooled(
            model, tokenizer, item.messages, TOOL_SCHEMAS, item.tool_message_index
        )
        return result.capture.delta, result.delta_mean, result.capture.num_tokens

    return _extract(model, inputs, label, progress_every, step)
