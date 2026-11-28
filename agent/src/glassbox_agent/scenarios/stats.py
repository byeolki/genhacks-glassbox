"""Binomial confidence intervals for reported rates."""

from __future__ import annotations

import math

WILSON_Z_95 = 1.96


def wilson_interval(successes: int, trials: int, z: float = WILSON_Z_95) -> tuple[float, float]:
    """Wilson score interval; `(0.0, 1.0)` when there are no trials.

    Raises:
        ValueError: if the counts are negative or successes exceed trials.
    """
    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError(f"invalid counts: {successes} successes out of {trials}")
    if trials == 0:
        return (0.0, 1.0)
    rate = successes / trials
    denominator = 1 + z**2 / trials
    center = (rate + z**2 / (2 * trials)) / denominator
    margin = z * math.sqrt(rate * (1 - rate) / trials + z**2 / (4 * trials**2)) / denominator
    return (max(0.0, center - margin), min(1.0, center + margin))


def rate_summary(successes: int, trials: int) -> dict[str, object]:
    low, high = wilson_interval(successes, trials)
    return {
        "successes": successes,
        "trials": trials,
        "rate": successes / trials if trials else None,
        "wilson95": [round(low, 4), round(high, 4)],
    }
