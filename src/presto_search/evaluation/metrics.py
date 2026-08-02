"""Exact graded retrieval metrics matching the official benchmark semantics."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

_ALLOWED_RELEVANCE = frozenset({-1, 0, 1, 2, 3})


class MetricInputError(ValueError):
    """Raised when a metric receives invalid ranking or relevance inputs."""


def ndcg_at_k(ranked_ids: Sequence[str], relevance: Mapping[str, int], k: int) -> float:
    """Compute exponential-gain nDCG while clipping non-positive grades to zero."""

    _validate_inputs(ranked_ids, relevance, k)
    observed = [max(relevance.get(product_id, 0), 0) for product_id in ranked_ids[:k]]
    ideal = sorted((max(grade, 0) for grade in relevance.values()), reverse=True)
    ideal_dcg = _dcg(ideal, k)
    return _dcg(observed, k) / ideal_dcg if ideal_dcg else 0.0


def recall_at_k(
    ranked_ids: Sequence[str],
    relevance: Mapping[str, int],
    k: int,
    *,
    minimum_relevance: int = 1,
) -> float:
    """Return relevant-item recall; return zero when no item meets the threshold."""

    _validate_inputs(ranked_ids, relevance, k)
    _validate_minimum_relevance(minimum_relevance)
    relevant = {product_id for product_id, grade in relevance.items() if grade >= minimum_relevance}
    if not relevant:
        return 0.0
    return len(relevant & set(ranked_ids[:k])) / len(relevant)


def hit_at_k(
    ranked_ids: Sequence[str],
    relevance: Mapping[str, int],
    k: int,
    *,
    minimum_relevance: int = 1,
) -> float:
    """Return one when at least one threshold-relevant item appears in the top k."""

    _validate_inputs(ranked_ids, relevance, k)
    _validate_minimum_relevance(minimum_relevance)
    return float(
        any(relevance.get(product_id, 0) >= minimum_relevance for product_id in ranked_ids[:k])
    )


def oracle_ndcg_at_k(candidate_ids: Sequence[str], relevance: Mapping[str, int], k: int) -> float:
    """Return the global nDCG ceiling after ideal reranking of only supplied candidates."""

    _validate_inputs(candidate_ids, relevance, k)
    candidate_grades = sorted(
        (max(relevance.get(product_id, 0), 0) for product_id in candidate_ids),
        reverse=True,
    )
    global_ideal = sorted((max(grade, 0) for grade in relevance.values()), reverse=True)
    ideal_dcg = _dcg(global_ideal, k)
    return _dcg(candidate_grades, k) / ideal_dcg if ideal_dcg else 0.0


def has_relevant_item(relevance: Mapping[str, int], *, minimum_relevance: int) -> bool:
    """Return whether a query has at least one label meeting a threshold."""

    _validate_relevance(relevance)
    _validate_minimum_relevance(minimum_relevance)
    return any(grade >= minimum_relevance for grade in relevance.values())


def _dcg(relevances: Sequence[int], k: int) -> float:
    return sum(
        (2.0**grade - 1.0) / math.log2(rank + 1)
        for rank, grade in enumerate(relevances[:k], start=1)
        if grade > 0
    )


def _validate_inputs(ranked_ids: Sequence[str], relevance: Mapping[str, int], k: int) -> None:
    if k <= 0:
        raise MetricInputError("k must be positive")
    if len(ranked_ids) != len(set(ranked_ids)):
        raise MetricInputError("ranked product IDs must be unique")
    _validate_relevance(relevance)


def _validate_relevance(relevance: Mapping[str, int]) -> None:
    invalid = sorted(set(relevance.values()) - _ALLOWED_RELEVANCE)
    if invalid:
        raise MetricInputError(
            f"relevance grades must be in {sorted(_ALLOWED_RELEVANCE)}, found {invalid}"
        )


def _validate_minimum_relevance(minimum_relevance: int) -> None:
    if minimum_relevance not in {1, 2, 3}:
        raise MetricInputError("minimum_relevance must be 1, 2, or 3")
