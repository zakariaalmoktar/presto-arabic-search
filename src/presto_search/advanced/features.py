"""Feature builders for related-query ranking refinement."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from presto_search.fusion.arrays import minmax_rows
from presto_search.fusion.features import _norm_text


def quartiles(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Bin `values[valid]` into quartiles (0..3); everything outside `valid`
    still gets a bin via `searchsorted`, but callers only trust it where
    `valid` is True. If nothing is valid (a small demo/deployment can
    legitimately have zero supported rows for a given stage), every bin is
    0 -- callers always combine this with `valid`, so it's a no-op gate."""

    if not valid.any():
        return np.zeros_like(values, dtype=np.int8)
    thresholds = np.quantile(values[valid], (0.25, 0.50, 0.75))
    return np.searchsorted(thresholds, values, side="right").astype(np.int8)


def _token_neighbors(
    queries: list[str],
) -> tuple[list[frozenset[str]], dict[str, set[int]]]:
    token_sets = [frozenset(_norm_text(query).split()) for query in queries]
    token_rows: dict[str, set[int]] = defaultdict(set)
    for row, tokens in enumerate(token_sets):
        for token in tokens:
            token_rows[token].add(row)
    return token_sets, token_rows


def build_tfidf_seeds(
    *,
    queries: list[str],
    candidate_ids: list[list[str]],
    ranked_ids: list[list[str]],
) -> dict[str, np.ndarray]:
    """Pool IDF-weighted product evidence from more-specific related queries."""

    query_count = len(queries)
    df100: Counter[str] = Counter()
    df10: Counter[str] = Counter()
    for ranking in ranked_ids:
        df100.update(set(ranking))
        df10.update(set(ranking[:10]))
    idf100 = {
        item_id: np.log((query_count + 1.0) / (frequency + 1.0))
        for item_id, frequency in df100.items()
    }
    idf10 = {
        item_id: np.log((query_count + 1.0) / (frequency + 1.0))
        for item_id, frequency in df10.items()
    }

    token_sets, token_rows = _token_neighbors(queries)
    shape = (query_count, len(candidate_ids[0]))
    raw = np.zeros(shape, dtype=np.float32)
    weighted100 = np.zeros(shape, dtype=np.float32)
    weighted10 = np.zeros(shape, dtype=np.float32)
    distinct = np.zeros(shape, dtype=np.float32)
    for row, tokens in enumerate(token_sets):
        if len(tokens) != 1:
            continue
        neighbors = [
            neighbor
            for neighbor in token_rows[next(iter(tokens))]
            if token_sets[neighbor] > tokens
        ]
        if not neighbors:
            continue
        raw_stats: dict[str, float] = defaultdict(float)
        weighted100_stats: dict[str, float] = defaultdict(float)
        weighted10_stats: dict[str, float] = defaultdict(float)
        distinct_stats: Counter[str] = Counter()
        for neighbor in neighbors:
            specificity = 1.0 / float(len(token_sets[neighbor]) - 1)
            seen: set[str] = set()
            for rank, item_id in enumerate(ranked_ids[neighbor]):
                discount = specificity / np.log2(rank + 2.0)
                raw_stats[item_id] += discount
                weighted100_stats[item_id] += discount * idf100[item_id]
                if rank < 10:
                    weighted10_stats[item_id] += discount * idf10[item_id]
                seen.add(item_id)
            distinct_stats.update(seen)
        for column, item_id in enumerate(candidate_ids[row]):
            raw[row, column] = raw_stats.get(item_id, 0.0)
            weighted100[row, column] = weighted100_stats.get(item_id, 0.0)
            weighted10[row, column] = weighted10_stats.get(item_id, 0.0)
            distinct[row, column] = distinct_stats.get(item_id, 0) * idf100.get(
                item_id, 0.0
            )
    return {
        "raw": minmax_rows(raw),
        "idf100": minmax_rows(weighted100),
        "idf10": minmax_rows(weighted10),
        "distinct_idf": minmax_rows(distinct),
        "raw_idf100": minmax_rows(raw + weighted100),
    }


def build_intent_cluster_features(
    *,
    queries: list[str],
    candidate_ids: list[list[str]],
    ranked_ids: list[list[str]],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Cluster related queries by the additional aspect each one introduces."""

    query_count = len(queries)
    product_df: Counter[str] = Counter()
    for ranking in ranked_ids:
        product_df.update(set(ranking))
    product_idf = {
        item_id: np.log((query_count + 1.0) / (frequency + 1.0))
        for item_id, frequency in product_df.items()
    }
    token_sets, token_rows = _token_neighbors(queries)

    shape = (query_count, len(candidate_ids[0]))
    dominant = np.zeros(shape, dtype=np.float32)
    top2 = np.zeros(shape, dtype=np.float32)
    max_aspect = np.zeros(shape, dtype=np.float32)
    consensus = np.zeros(shape, dtype=np.float32)
    neighbor_count = np.zeros(query_count, dtype=np.float32)

    for row, tokens in enumerate(token_sets):
        if len(tokens) != 1:
            continue
        anchor = next(iter(tokens))
        neighbors = [
            neighbor for neighbor in token_rows[anchor] if token_sets[neighbor] > tokens
        ]
        neighbor_count[row] = len(neighbors)
        if not neighbors:
            continue

        aspect_neighbors: dict[str, set[int]] = defaultdict(set)
        for neighbor in neighbors:
            for aspect in token_sets[neighbor] - tokens:
                aspect_neighbors[aspect].add(neighbor)
        aspects = sorted(
            aspect_neighbors, key=lambda aspect: (-len(aspect_neighbors[aspect]), aspect)
        )
        aspect_scores: list[dict[str, float]] = []
        aspect_sizes: list[int] = []
        for aspect in aspects:
            votes: dict[str, float] = defaultdict(float)
            members = aspect_neighbors[aspect]
            for neighbor in members:
                extra_count = max(len(token_sets[neighbor] - tokens), 1)
                specificity = 1.0 / float(extra_count)
                for rank, item_id in enumerate(ranked_ids[neighbor]):
                    votes[item_id] += specificity * product_idf[item_id] / np.log2(
                        rank + 2.0
                    )
            aspect_scores.append(votes)
            aspect_sizes.append(len(members))

        for column, item_id in enumerate(candidate_ids[row]):
            values = np.asarray(
                [votes.get(item_id, 0.0) for votes in aspect_scores], dtype=np.float32
            )
            if not len(values):
                continue
            dominant[row, column] = values[0]
            top2[row, column] = values[:2].sum()
            weighted = values * np.log1p(np.asarray(aspect_sizes, dtype=np.float32))
            max_aspect[row, column] = float(weighted.max())
            supported_aspects = np.asarray(aspect_sizes, dtype=np.float32) > 1
            if supported_aspects.any():
                consensus[row, column] = float(
                    np.sqrt(np.maximum(values[supported_aspects], 0.0)).sum()
                )

    return (
        {
            "dominant": minmax_rows(dominant),
            "top2": minmax_rows(top2),
            "max_aspect": minmax_rows(max_aspect),
            "consensus": minmax_rows(consensus),
        },
        neighbor_count,
    )


def build_rank_coherence_features(
    *,
    queries: list[str],
    candidate_ids: list[list[str]],
    source_ranked_ids: list[list[str]],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Measure top-weighted agreement between related candidate rankings."""

    query_count = len(queries)
    product_df: Counter[str] = Counter()
    for ranking in source_ranked_ids:
        product_df.update(set(ranking))
    product_idf = {
        item_id: np.log((query_count + 1.0) / (frequency + 1.0))
        for item_id, frequency in product_df.items()
    }
    token_sets, token_rows = _token_neighbors(queries)

    shape = (query_count, len(candidate_ids[0]))
    feature_arrays = {
        name: np.zeros(shape, dtype=np.float32)
        for name in ("rbo", "rbo_square", "top10", "hybrid")
    }
    neighbor_count = np.zeros(query_count, dtype=np.float32)

    for row, tokens in enumerate(token_sets):
        if len(tokens) != 1:
            continue
        neighbors = [
            neighbor
            for neighbor in token_rows[next(iter(tokens))]
            if token_sets[neighbor] > tokens
        ]
        neighbor_count[row] = len(neighbors)
        if not neighbors:
            continue
        anchor_ranks = {
            item_id: rank for rank, item_id in enumerate(source_ranked_ids[row])
        }
        coherence_rows: list[tuple[int, float, float]] = []
        for neighbor in neighbors:
            neighbor_ranking = source_ranked_ids[neighbor]
            rbo = 0.0
            top10 = 0.0
            for neighbor_rank, item_id in enumerate(neighbor_ranking):
                anchor_rank = anchor_ranks.get(item_id)
                if anchor_rank is None:
                    continue
                rbo += 1.0 / np.sqrt(float((anchor_rank + 1) * (neighbor_rank + 1)))
                if anchor_rank < 10 and neighbor_rank < 10:
                    top10 += 1.0 / np.sqrt(
                        float((anchor_rank + 1) * (neighbor_rank + 1))
                    )
            coherence_rows.append((neighbor, rbo, top10))
        max_rbo = max((value[1] for value in coherence_rows), default=0.0)
        max_top10 = max((value[2] for value in coherence_rows), default=0.0)
        vote_maps = {name: defaultdict(float) for name in feature_arrays}
        for neighbor, raw_rbo, raw_top10 in coherence_rows:
            rbo = raw_rbo / max(max_rbo, 1e-9)
            top10 = raw_top10 / max(max_top10, 1e-9)
            weights = {
                "rbo": rbo,
                "rbo_square": rbo * rbo,
                "top10": top10,
                "hybrid": 0.75 * rbo + 0.25 * top10,
            }
            specificity = 1.0 / max(len(token_sets[neighbor]) - 1, 1)
            for rank, item_id in enumerate(source_ranked_ids[neighbor]):
                base_vote = specificity * product_idf[item_id] / np.log2(rank + 2.0)
                for name, weight in weights.items():
                    vote_maps[name][item_id] += weight * base_vote
        for column, item_id in enumerate(candidate_ids[row]):
            for name, values in feature_arrays.items():
                values[row, column] = vote_maps[name].get(item_id, 0.0)

    return (
        {name: minmax_rows(values) for name, values in feature_arrays.items()},
        neighbor_count,
    )
