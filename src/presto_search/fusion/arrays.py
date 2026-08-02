"""Row-wise array primitives shared by every fusion-stack feature and stage."""

from __future__ import annotations

from typing import cast

import numpy as np
from numpy.typing import NDArray


def minmax_rows(values: NDArray[np.float32]) -> NDArray[np.float32]:
    """Scale each row to [0, 1] independently; constant rows map to all zeros."""

    lo = values.min(axis=1, keepdims=True)
    hi = values.max(axis=1, keepdims=True)
    span = hi - lo
    scaled = np.divide(
        values - lo,
        span,
        out=np.zeros_like(values, dtype=np.float32),
        where=span > 0,
    )
    return cast(NDArray[np.float32], scaled)


def top_indices(score: NDArray[np.float32], depth: int) -> NDArray[np.intp]:
    """Return a deterministic descending ranking, truncated to ``depth``.

    Equal scores preserve ascending input-column order. The earlier
    ``argpartition`` implementation left ties unspecified, which made
    agreement gates (and therefore final scores) depend on the host CPU even
    with byte-identical input caches.
    """

    if score.ndim != 2:
        raise ValueError("score must be a two-dimensional array")
    if depth <= 0 or depth > score.shape[1]:
        raise ValueError(f"depth must be in [1, {score.shape[1]}], found {depth}")
    return np.argsort(-score, axis=1, kind="stable")[:, :depth]


def top1_agreement(ranking_a: NDArray[np.intp], ranking_b: NDArray[np.intp]) -> NDArray[np.float32]:
    """Return 1.0 per row where both rankings pick the same top-1 candidate index, else 0.0."""

    return cast(NDArray[np.float32], (ranking_a[:, 0] == ranking_b[:, 0]).astype(np.float32))
