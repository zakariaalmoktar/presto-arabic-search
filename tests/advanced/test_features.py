from __future__ import annotations

import numpy as np

from presto_search.advanced.features import (
    build_intent_cluster_features,
    build_rank_coherence_features,
    build_tfidf_seeds,
    quartiles,
)


def _toy_pool() -> tuple[list[str], list[list[str]], list[list[str]]]:
    # One one-token query ("شاحن") with two more-specific superqueries that
    # both agree on P1 outranking P2 -- the exact shape every stage's tests
    # exercise: a single-token row borrowing votes from its superqueries.
    queries = ["شاحن", "شاحن ايفون", "شاحن سامسونج"]
    candidate_ids = [["P1", "P2", "P3"]] * 3
    ranked_ids = [
        ["P2", "P1", "P3"],
        ["P1", "P2", "P3"],
        ["P1", "P3", "P2"],
    ]
    return queries, candidate_ids, ranked_ids


def test_build_tfidf_seeds_is_deterministic_and_favors_superquery_consensus() -> None:
    queries, candidate_ids, ranked_ids = _toy_pool()
    first = build_tfidf_seeds(queries=queries, candidate_ids=candidate_ids, ranked_ids=ranked_ids)
    second = build_tfidf_seeds(queries=queries, candidate_ids=candidate_ids, ranked_ids=ranked_ids)
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])
    # Both superqueries rank P1 above P2 -- the one-token query's seed should agree.
    assert first["raw"][0, 0] > first["raw"][0, 1]
    # The multi-token superqueries themselves get no seed (only row 0 is one-token).
    assert first["raw"][1].sum() == 0.0
    assert first["raw"][2].sum() == 0.0


def test_build_intent_cluster_features_is_deterministic() -> None:
    queries, candidate_ids, ranked_ids = _toy_pool()
    features, neighbor_count = build_intent_cluster_features(
        queries=queries, candidate_ids=candidate_ids, ranked_ids=ranked_ids
    )
    assert neighbor_count[0] == 2  # two superqueries support the one-token row
    assert neighbor_count[1] == 0
    for name, values in build_intent_cluster_features(
        queries=queries, candidate_ids=candidate_ids, ranked_ids=ranked_ids
    )[0].items():
        np.testing.assert_array_equal(values, features[name])


def test_build_rank_coherence_features_is_deterministic() -> None:
    queries, candidate_ids, ranked_ids = _toy_pool()
    features, neighbor_count = build_rank_coherence_features(
        queries=queries, candidate_ids=candidate_ids, source_ranked_ids=ranked_ids
    )
    assert neighbor_count[0] == 2
    repeat, _ = build_rank_coherence_features(
        queries=queries, candidate_ids=candidate_ids, source_ranked_ids=ranked_ids
    )
    np.testing.assert_array_equal(features["rbo"], repeat["rbo"])


def test_quartiles_bins_within_range() -> None:
    values = np.arange(100, dtype=np.float32)
    valid = np.ones(100, dtype=bool)
    bins = quartiles(values, valid)
    assert bins.min() >= 0
    assert bins.max() <= 3
    # Monotonic: higher raw value never lands in a lower bin.
    assert np.all(np.diff(bins) >= 0)
