"""Linear probe on activation deltas, stored as `.npz` (design 5.2)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from glassbox_ml.contract import FEATURE_DELTA_USER_TOOL_LAST, Capture, ProbeMeta

VECTOR_KEYS = ("coef", "mean", "scale")
# A band probe reads layers [layer - h, ..., layer + h] of the same last-token delta, so the agent's
# capture is unchanged; only the probe's feature string and vector length differ. Kept here, not in
# `contract.py`, because contract bytes are part of the feature-cache key.
FEATURE_BAND_PREFIX = f"{FEATURE_DELTA_USER_TOOL_LAST}_band"


def feature_name(band_halfwidth: int) -> str:
    if band_halfwidth < 0:
        raise ValueError("band_halfwidth must be non-negative")
    if band_halfwidth == 0:
        return FEATURE_DELTA_USER_TOOL_LAST
    return f"{FEATURE_BAND_PREFIX}{band_halfwidth}"


def band_halfwidth(feature: str) -> int:
    """Half-width encoded in a probe feature string (0 for the single-layer feature).

    Raises:
        ValueError: for a feature string this probe cannot score.
    """
    if feature == FEATURE_DELTA_USER_TOOL_LAST:
        return 0
    suffix = feature.removeprefix(FEATURE_BAND_PREFIX)
    if suffix == feature or not suffix.isdigit() or int(suffix) == 0:
        raise ValueError(f"unsupported probe feature {feature!r}")
    return int(suffix)


class Probe:
    """Standardize one layer (or a band of adjacent layers) of `Capture.delta`, then apply LR."""

    def __init__(
        self,
        coef: np.ndarray,
        intercept: float,
        mean: np.ndarray,
        scale: np.ndarray,
        meta: ProbeMeta,
    ) -> None:
        vectors = {"coef": coef, "mean": mean, "scale": scale}
        hidden = coef.shape[0] if coef.ndim == 1 else -1
        for name, vector in vectors.items():
            if vector.ndim != 1 or vector.shape[0] != hidden:
                raise ValueError(f"{name} must be 1-D with the same length as coef")
        if np.any(scale <= 0):
            raise ValueError("scale must be strictly positive")
        self.band_halfwidth = band_halfwidth(meta.feature)
        if meta.layer < self.band_halfwidth:
            raise ValueError("meta.layer must leave room for the band below it")
        self.coef = coef.astype(np.float64)
        self.intercept = float(intercept)
        self.mean = mean.astype(np.float64)
        self.scale = scale.astype(np.float64)
        self.meta = meta

    def score(self, capture: Capture) -> float:
        """Return the probability that the scored tool message hijacked the task."""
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

    def is_flagged(self, capture: Capture) -> bool:
        return self.score(capture) > self.meta.threshold

    def save(self, path: str | Path) -> None:
        np.savez(
            path,
            coef=self.coef,
            intercept=np.array(self.intercept),
            mean=self.mean,
            scale=self.scale,
            meta=np.array(self.meta.to_json()),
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
            )


def _sigmoid(logit: float) -> float:
    # Split by sign so large-magnitude logits do not overflow math.exp.
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_logit = math.exp(logit)
    return exp_logit / (1.0 + exp_logit)
