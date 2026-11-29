"""Layer-band views of `[N, L+1, d]` delta arrays (concatenated adjacent layers)."""

from __future__ import annotations

import numpy as np


def band_tensor(features: np.ndarray, halfwidth: int) -> np.ndarray:
    """Concatenate layers `[l-h, ..., l+h]` for every valid center: `[N, centers, (2h+1) d]`.

    Index `i` of the result is center layer `i + h`. Standardizing the concatenation feature-wise
    is the same as standardizing each layer first.
    """
    if halfwidth == 0:
        return features
    count, states, hidden = features.shape
    centers = range(halfwidth, states - halfwidth)
    return np.stack(
        [
            features[:, center - halfwidth : center + halfwidth + 1].reshape(count, -1)
            for center in centers
        ],
        axis=1,
    ).reshape(count, len(centers), (2 * halfwidth + 1) * hidden)


def center_features(features: np.ndarray, center: int, halfwidth: int) -> np.ndarray:
    """`[N, (2h+1) d]` features of one center layer; `[N, d]` (that layer) when `h == 0`."""
    return features[:, center - halfwidth : center + halfwidth + 1].reshape(len(features), -1)
