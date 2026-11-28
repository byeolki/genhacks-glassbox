"""Delta extraction over dataset splits, cached as `.npz` under `activations/` (never committed)."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

from glassbox_ml import activations, contract
from glassbox_ml.activations import CaptureTokenizer, capture
from glassbox_ml.contract import TOOL_SCHEMAS
from glassbox_ml.data import schema
from glassbox_ml.data.schema import Record, record_to_messages

# Any change to how conversations are built or captured must invalidate cached features.
CAPTURE_SOURCES: tuple[Path, ...] = tuple(
    Path(module.__file__) for module in (activations, contract, schema) if module.__file__
)
TORCH_DTYPES: dict[str, torch.dtype] = {"float32": torch.float32}


@dataclass(frozen=True)
class FeatureSplit:
    """Cached capture outputs for one split, aligned with `ids`."""

    ids: np.ndarray
    delta: np.ndarray
    num_tokens: np.ndarray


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
    np.savez(partial, ids=features.ids, delta=features.delta, num_tokens=features.num_tokens)
    partial.replace(path)


def load_split(path: Path) -> FeatureSplit:
    with np.load(path, allow_pickle=False) as archive:
        return FeatureSplit(archive["ids"], archive["delta"], archive["num_tokens"])


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_model(
    model_id: str, dtype: str, device: torch.device
) -> tuple[PreTrainedModel, CaptureTokenizer]:
    if dtype not in TORCH_DTYPES:
        raise ValueError(f"unsupported dtype {dtype!r}; expected one of {sorted(TORCH_DTYPES)}")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=TORCH_DTYPES[dtype], attn_implementation="sdpa"
    )
    return model.to(device).eval(), tokenizer


def extract_split(
    model: PreTrainedModel,
    tokenizer: CaptureTokenizer,
    records: Sequence[Record],
    label: str,
    progress_every: int,
) -> FeatureSplit:
    """Capture every record once; prints a progress line with rate and ETA."""
    if not records:
        raise ValueError(f"split {label} has no records")
    deltas: list[np.ndarray] = []
    num_tokens: list[int] = []
    started = time.monotonic()
    for index, record in enumerate(records, start=1):
        messages, tool_index = record_to_messages(record)
        result = capture(model, tokenizer, messages, TOOL_SCHEMAS, tool_index)
        deltas.append(result.delta)
        num_tokens.append(result.num_tokens)
        if model.device.type == "mps":
            # The MPS allocator keeps a cached block per sequence length; varying lengths grew
            # the process past 24 GB and into swap without this.
            torch.mps.empty_cache()
        if index % progress_every == 0 or index == len(records):
            elapsed = time.monotonic() - started
            rate = index / elapsed
            eta = (len(records) - index) / rate
            print(
                f"[{label}] {index}/{len(records)} {rate:.1f} ex/s ETA {eta:.0f}s",
                file=sys.stderr,
                flush=True,
            )
    return FeatureSplit(
        ids=np.array([record["id"] for record in records]),
        delta=np.stack(deltas).astype(np.float32),
        num_tokens=np.array(num_tokens, dtype=np.int64),
    )
