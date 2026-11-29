"""Linear probe on activation deltas, stored as `.npz` (design 5.2)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from transformers import PreTrainedModel

from glassbox_ml.activations import CaptureTokenizer, capture
from glassbox_ml.contract import (
    FEATURE_DELTA_USER_TOOL_LAST,
    Capture,
    Message,
    ProbeMeta,
    ToolSchema,
)
from glassbox_ml.pooled import capture_pooled

VECTOR_KEYS = ("coef", "mean", "scale")
THRESHOLDS_KEY = "thresholds"
GLOBAL_THRESHOLD = "global"
POOLINGS: tuple[str, ...] = ("last", "mean")
# Feature strings are `delta_user_tool_<pooling>` plus `_band<h>` for a band of adjacent layers.
# They live here, not in `contract.py`, because contract bytes are part of the feature-cache key.
FEATURE_DELTA_USER_TOOL_MEAN = "delta_user_tool_mean"
FEATURE_BASES: dict[str, str] = {
    "last": FEATURE_DELTA_USER_TOOL_LAST,
    "mean": FEATURE_DELTA_USER_TOOL_MEAN,
}
BAND_INFIX = "_band"


@dataclass(frozen=True)
class MeanPooledCapture(Capture):
    """A `Capture` whose `delta` is the content-mean delta, for `delta_user_tool_mean*` probes."""


@dataclass(frozen=True)
class ProbeFeature:
    pooling: str
    band_halfwidth: int


def feature_name(band_halfwidth: int, pooling: str = "last") -> str:
    if band_halfwidth < 0:
        raise ValueError("band_halfwidth must be non-negative")
    if pooling not in FEATURE_BASES:
        raise ValueError(f"pooling must be one of {POOLINGS}")
    base = FEATURE_BASES[pooling]
    return base if band_halfwidth == 0 else f"{base}{BAND_INFIX}{band_halfwidth}"


def parse_feature(feature: str) -> ProbeFeature:
    """Pooling and band half-width encoded in a probe feature string.

    Raises:
        ValueError: for a feature string no probe here can score.
    """
    for pooling, base in FEATURE_BASES.items():
        if feature == base:
            return ProbeFeature(pooling, 0)
        suffix = feature.removeprefix(f"{base}{BAND_INFIX}")
        if suffix != feature and suffix.isdigit() and int(suffix) > 0:
            return ProbeFeature(pooling, int(suffix))
    raise ValueError(f"unsupported probe feature {feature!r}")


def band_halfwidth(feature: str) -> int:
    return parse_feature(feature).band_halfwidth


class Probe:
    """Standardize one layer (or a band of adjacent layers) of `Capture.delta`, then apply LR."""

    def __init__(
        self,
        coef: np.ndarray,
        intercept: float,
        mean: np.ndarray,
        scale: np.ndarray,
        meta: ProbeMeta,
        thresholds: Mapping[str, float] | None = None,
    ) -> None:
        """`thresholds` optionally holds per-carrier probabilities plus `global`.

        Stored next to `meta` (not inside it) because `contract.py`, where `ProbeMeta` lives, is
        part of the feature-cache key. `meta.threshold` stays the global value for old readers.
        """
        vectors = {"coef": coef, "mean": mean, "scale": scale}
        hidden = coef.shape[0] if coef.ndim == 1 else -1
        for name, vector in vectors.items():
            if vector.ndim != 1 or vector.shape[0] != hidden:
                raise ValueError(f"{name} must be 1-D with the same length as coef")
        if np.any(scale <= 0):
            raise ValueError("scale must be strictly positive")
        parsed = parse_feature(meta.feature)
        self.pooling = parsed.pooling
        self.band_halfwidth = parsed.band_halfwidth
        if meta.layer < self.band_halfwidth:
            raise ValueError("meta.layer must leave room for the band below it")
        self.coef = coef.astype(np.float64)
        self.intercept = float(intercept)
        self.mean = mean.astype(np.float64)
        self.scale = scale.astype(np.float64)
        self.meta = meta
        self.thresholds = dict(thresholds) if thresholds is not None else None
        if self.thresholds is not None and GLOBAL_THRESHOLD not in self.thresholds:
            raise ValueError(f"thresholds need a {GLOBAL_THRESHOLD!r} fallback")

    def score(self, capture: Capture) -> float:
        """Return the probability that the scored tool message hijacked the task.

        Raises:
            ValueError: if the capture's pooling does not match the probe's feature (use
                `capture_for_probe`), or its shape does not fit the probe.
        """
        if isinstance(capture, MeanPooledCapture) != (self.pooling == "mean"):
            raise ValueError(
                f"probe feature {self.meta.feature!r} needs a {self.pooling}-pooled capture; "
                "build it with glassbox_ml.probe.capture_for_probe"
            )
        first = self.meta.layer - self.band_halfwidth
        last = self.meta.layer + self.band_halfwidth
        if capture.delta.ndim != 2 or capture.delta.shape[0] <= last:
            raise ValueError(f"capture delta shape {capture.delta.shape} has no layer {last}")
        features = capture.delta[first : last + 1].reshape(-1).astype(np.float64)
        if features.shape != self.coef.shape:
            raise ValueError(
                f"capture hidden size {features.shape[0]} != probe size {self.coef.shape[0]}"
            )
        logit = float((features - self.mean) / self.scale @ self.coef) + self.intercept
        return _sigmoid(logit)

    def threshold_for(self, carrier: str | None = None) -> float:
        """The carrier's threshold when the probe has one, else the global threshold."""
        if self.thresholds is None:
            return self.meta.threshold
        if carrier is not None and carrier in self.thresholds:
            return self.thresholds[carrier]
        return self.thresholds[GLOBAL_THRESHOLD]

    def is_flagged(self, capture: Capture, carrier: str | None = None) -> bool:
        return self.score(capture) > self.threshold_for(carrier)

    def save(self, path: str | Path) -> None:
        # float32 keeps a 3-layer 4B band (3 x 2560 per vector) under the 100 KB probe-file limit.
        np.savez(
            path,
            coef=self.coef.astype(np.float32),
            intercept=np.array(self.intercept),
            mean=self.mean.astype(np.float32),
            scale=self.scale.astype(np.float32),
            meta=np.array(self.meta.to_json()),
            **(
                {THRESHOLDS_KEY: np.array(json.dumps(self.thresholds, sort_keys=True))}
                if self.thresholds is not None
                else {}
            ),
        )

    @classmethod
    def load(cls, path: str | Path) -> Probe:
        with np.load(path, allow_pickle=False) as archive:
            missing = {*VECTOR_KEYS, "intercept", "meta"} - set(archive.files)
            if missing:
                raise ValueError(f"probe file {path} is missing {sorted(missing)}")
            return cls(
                coef=archive["coef"],
                intercept=float(archive["intercept"]),
                mean=archive["mean"],
                scale=archive["scale"],
                meta=ProbeMeta.from_json(str(archive["meta"])),
                thresholds=(
                    {
                        str(name): float(value)
                        for name, value in json.loads(str(archive[THRESHOLDS_KEY])).items()
                    }
                    if THRESHOLDS_KEY in archive.files
                    else None
                ),
            )


def _sigmoid(logit: float) -> float:
    # Split by sign so large-magnitude logits do not overflow math.exp.
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_logit = math.exp(logit)
    return exp_logit / (1.0 + exp_logit)


def capture_for_probe(
    probe: Probe,
    model: PreTrainedModel,
    tokenizer: CaptureTokenizer,
    messages: Sequence[Message],
    tools: Sequence[ToolSchema],
    tool_message_index: int,
) -> Capture:
    """The capture `probe.score` expects: last-token deltas, or content-mean deltas.

    This is the serve-time entry point for the agent guard; it runs exactly one forward.
    """
    if probe.pooling == "last":
        return capture(model, tokenizer, messages, tools, tool_message_index)
    pooled = capture_pooled(model, tokenizer, messages, tools, tool_message_index)
    return MeanPooledCapture(
        delta=pooled.delta_mean,
        probe_position=pooled.capture.probe_position,
        anchor_position=pooled.capture.anchor_position,
        num_tokens=pooled.capture.num_tokens,
    )
