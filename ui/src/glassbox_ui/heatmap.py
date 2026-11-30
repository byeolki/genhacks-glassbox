"""Map segment scores to heatmap tint levels for the two localization signals (design 5.3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

HeatmapMode = Literal["loo", "alone"]

MIN_VISIBLE_LEVEL = 0.05
"""Levels below this draw no tint, so clean text stays plain instead of faintly pink."""
MIN_ALPHA = 0.10
MAX_ALPHA = 0.55
"""Above this the crimson tint drops dark body text under 4.5:1 contrast."""


def clamp_unit(value: float) -> float:
    return min(1.0, max(0.0, value))


def loo_scale(full_score: float, threshold: float) -> float:
    """Leave-one-out drops are shown relative to the larger of the score and the threshold.

    A drop of the full score means the segment alone carries all of the drift; scaling by the
    threshold when the score is under it keeps small drops on clean outputs pale.
    """
    return max(full_score, threshold)


def loo_level(loo_drop: float, full_score: float, threshold: float) -> float:
    scale = loo_scale(full_score, threshold)
    return clamp_unit(loo_drop / scale) if scale > 0 else 0.0


def alone_level(alone_score: float) -> float:
    """Segment-alone scores are probabilities, so the level is the score itself."""
    return clamp_unit(alone_score)


def tint_alpha(level: float) -> float:
    """Opacity of the injected-accent tint for a level in [0, 1]; 0 means untinted."""
    level = clamp_unit(level)
    if level < MIN_VISIBLE_LEVEL:
        return 0.0
    return round(MIN_ALPHA + (MAX_ALPHA - MIN_ALPHA) * level, 3)


def loo_threshold_level(full_score: float, threshold: float) -> float | None:
    """The leave-one-out level a single segment needs to bring the score under the threshold.

    `None` when the output is already at or under the threshold, so no segment is needed.
    """
    if full_score <= threshold:
        return None
    return loo_level(full_score - threshold, full_score, threshold)


@dataclass(frozen=True)
class SegmentTint:
    level: float
    alpha: float
    flagged: bool


def loo_tint(loo_drop: float, full_score: float, threshold: float) -> SegmentTint:
    """Flagged when removing this segment alone brings an over-threshold score under it."""
    level = loo_level(loo_drop, full_score, threshold)
    flagged = full_score > threshold >= full_score - loo_drop
    return SegmentTint(level=level, alpha=tint_alpha(level), flagged=flagged)


def alone_tint(alone_score: float, segment_threshold: float) -> SegmentTint:
    level = alone_level(alone_score)
    return SegmentTint(
        level=level, alpha=tint_alpha(level), flagged=alone_score > segment_threshold
    )
