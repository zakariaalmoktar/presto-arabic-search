"""Text, retrieval, and catalog features used by candidate-aware fusion."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from presto_search.text import normalize_arabic
from presto_search.training_labels import PositivePair
from presto_search.fusion.arrays import minmax_rows, top_indices

_DIGIT_RE = re.compile(r"\d+")
_STRUCTURED_TOKEN_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
_TITLE_PUNCTUATION_RE = re.compile(r"""[ـ\-_/,.:;!؟?()[\]{}"'«»]+""")
_TITLE_TRANSLATION = str.maketrans(
    {"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"}  # noqa: RUF001
)

_STRIPPED_CATEGORIES = frozenset({"Mn", "Me", "Cf"})


def _strip_format(text: str) -> str:
    """Drop combining, enclosing, formatting, and Arabic tatweel characters."""

    kept = [
        char
        for char in text
        if unicodedata.category(char) not in _STRIPPED_CATEGORIES and char != "ـ"
    ]
    return " ".join("".join(kept).split())


def _norm_text(text: str) -> str:
    return normalize_arabic(_strip_format(text))


def _title_key(text: str) -> str:
    return " ".join(
        _TITLE_PUNCTUATION_RE.sub(" ", text.lower().translate(_TITLE_TRANSLATION)).split()
    )


_GENERIC_QUERY_TOKENS = frozenset(
    {
        "ابي",
        "ابغا",
        "اريد",
        "عطيني",
        "للبيت",
        "للدار",
        "للصغار",
        "للمنزل",
        "محتاج",
        "ندور",
        "نبي",
        "نبيها",
        "نحب",
        "هاتلي",
    }
)


def _query_core(text: str) -> tuple[str, ...]:
    return tuple(token for token in _norm_text(text).split() if token not in _GENERIC_QUERY_TOKENS)


def _structured_tokens(text: str) -> tuple[str, ...]:
    """Tokenize alphanumeric spans after Arabic normalization.

    Unlike whitespace splitting, this makes model/spec tokens inside
    punctuation visible: ``(025)`` -> ``025`` and
    ``Dermo-Cleanser`` -> ``Dermo``, ``Cleanser``.
    """

    return tuple(_STRUCTURED_TOKEN_RE.findall(_norm_text(text)))


def query_type_detail_feature(
    queries: Sequence[str],
    candidate_ids: Sequence[Sequence[str]],
    corpus: Mapping[str, str],
) -> NDArray[np.float32]:
    """Reward a discriminative query detail only when the product type also matches.

    The least catalog-frequent non-generic query token is the detail term.
    Exact title coverage of that term is multiplied by coverage of the
    remaining query core (the product type/context). A 0.25 floor retains a
    smaller detail-only signal when the remaining text differs lexically:

    ``detail_match * (0.25 + 0.75 * remaining_core_coverage)``.

    For one-token query cores the feature is simply detail coverage.
    """

    if len(queries) != len(candidate_ids):
        raise ValueError("queries and candidate_ids must have the same row count")
    if not candidate_ids:
        return np.empty((0, 0), dtype=np.float32)
    width = len(candidate_ids[0])
    if width == 0 or any(len(row) != width for row in candidate_ids):
        raise ValueError("candidate_ids must be a non-empty rectangular matrix")

    title_tokens = {
        item_id: frozenset(_structured_tokens(title)) for item_id, title in corpus.items()
    }
    document_frequency: Counter[str] = Counter()
    for tokens in title_tokens.values():
        document_frequency.update(tokens)

    feature = np.zeros((len(queries), width), dtype=np.float32)
    for row, (query, ids) in enumerate(zip(queries, candidate_ids, strict=True)):
        core = tuple(
            dict.fromkeys(
                token
                for token in _structured_tokens(query)
                if token not in _GENERIC_QUERY_TOKENS
            )
        )
        if not core:
            continue
        detail_index = min(
            range(len(core)),
            key=lambda index: document_frequency[core[index]],
        )
        detail = core[detail_index]
        remaining = tuple(
            token for index, token in enumerate(core) if index != detail_index
        )
        for col, item_id in enumerate(ids):
            try:
                candidate_tokens = title_tokens[item_id]
            except KeyError as error:
                raise ValueError(f"candidate is missing from corpus: {item_id}") from error
            if detail not in candidate_tokens:
                continue
            if not remaining:
                feature[row, col] = 1.0
                continue
            remaining_coverage = sum(
                token in candidate_tokens for token in remaining
            ) / len(remaining)
            feature[row, col] = 0.25 + 0.75 * remaining_coverage
    return feature


def demand_feature(
    queries: Sequence[str],
    candidate_ids: Sequence[Sequence[str]],
    corpus: Mapping[str, str],
) -> NDArray[np.float32]:
    """Score each candidate by how strongly *other* queries' cores predict its title.

    A candidate gets more demand mass when several query cores (their
    non-generic token sets) are proper subsets of tokens appearing in its
    title, weighted by how specific each such query core is and how often it
    recurs across the query set. Row-minmax-normalized after log1p.
    """

    core_counts: Counter[frozenset[str]] = Counter(
        frozenset(core) for query in queries if len(core := _query_core(query)) >= 2
    )
    cores = list(core_counts)
    postings: dict[str, list[int]] = {}
    for core_index, core_tokens in enumerate(cores):
        for token in core_tokens:
            postings.setdefault(token, []).append(core_index)

    title_matches: dict[str, tuple[int, ...]] = {}
    for item_id, title in corpus.items():
        title_tokens = set(_norm_text(title).split())
        possible: set[int] = set()
        for token in title_tokens:
            possible.update(postings.get(token, ()))
        title_matches[item_id] = tuple(index for index in possible if cores[index] <= title_tokens)

    n_queries = len(queries)
    n_candidates = len(candidate_ids[0]) if candidate_ids else 0
    raw = np.zeros((n_queries, n_candidates), dtype=np.float32)
    for row, (query, ids) in enumerate(zip(queries, candidate_ids, strict=True)):
        query_core_set = frozenset(_query_core(query))
        for col, item_id in enumerate(ids):
            extensions = [
                core_index
                for core_index in title_matches.get(item_id, ())
                if query_core_set < cores[core_index]
            ]
            if extensions:
                raw[row, col] = max(
                    (len(cores[i]) - len(query_core_set)) * len(cores[i]) * core_counts[cores[i]]
                    for i in extensions
                )
    return minmax_rows(np.log1p(raw))


def breadth_feature(
    basis_ranking: NDArray[np.intp],
    candidate_ids: Sequence[Sequence[str]],
    pool_depth: int,
) -> NDArray[np.float32]:
    """Penalize candidates that appear in many other queries' top-`pool_depth` results.

    `basis_ranking` is each query's candidate columns sorted by descending
    score from some independent basis ranking (see
    `weights.BreadthBasisWeights`); this function only pools and counts.
    Row-minmax-normalized after log1p.
    """

    pool_counts: Counter[str] = Counter()
    for row, ids in enumerate(candidate_ids):
        top_columns = basis_ranking[row, :pool_depth]
        pool_counts.update({ids[int(col)] for col in top_columns})

    counts = np.asarray(
        [[pool_counts[item_id] for item_id in ids] for ids in candidate_ids],
        dtype=np.float32,
    )
    return minmax_rows(np.log1p(counts))


def _digit_tokens(text: str) -> frozenset[str]:
    return frozenset(_DIGIT_RE.findall(text))


def digit_jaccard_feature(
    queries: Sequence[str],
    candidate_ids: Sequence[Sequence[str]],
    corpus: Mapping[str, str],
) -> NDArray[np.float32]:
    """Jaccard overlap between a query's digit sequences and a title's digit sequences.

    Distinguishes candidates by numeric specs/model numbers/capacities (e.g.
    "شاحن 65 واط" vs "شاحن 45 واط") that generic token-overlap features treat
    no differently from any other token. Already bounded in [0, 1]; rows with
    no digits in the query are left at 0 for every candidate.
    """

    title_digits = {item_id: _digit_tokens(title) for item_id, title in corpus.items()}
    n_queries = len(queries)
    n_candidates = len(candidate_ids[0]) if candidate_ids else 0
    feature = np.zeros((n_queries, n_candidates), dtype=np.float32)
    for row, (query, ids) in enumerate(zip(queries, candidate_ids, strict=True)):
        query_digits = _digit_tokens(query)
        if not query_digits:
            continue
        for col, item_id in enumerate(ids):
            candidate_digits = title_digits.get(item_id, frozenset())
            if not candidate_digits:
                continue
            union = len(query_digits | candidate_digits)
            if union:
                feature[row, col] = len(query_digits & candidate_digits) / union
    return feature


def lexical_satisfaction_features(
    queries: Sequence[str],
    candidate_ids: Sequence[Sequence[str]],
    corpus: Mapping[str, str],
) -> dict[str, NDArray[np.float32]]:
    """Rebuild the three frozen lexical-satisfaction channels for any candidate pool.

    Generic intent tokens (`_GENERIC_QUERY_TOKENS`, e.g. "للدار"/"نبي") are dropped from the
    query side only. Keeping them in the coverage, phrase, and bigram
    denominator would dilute the candidate-specific evidence.
    """

    if len(queries) != len(candidate_ids):
        raise ValueError("queries and candidate_ids must have the same row count")
    if not candidate_ids:
        empty = np.empty((0, 0), dtype=np.float32)
        return {
            "query_token_coverage": empty,
            "phrase_short": empty.copy(),
            "char_bigram_coverage": empty.copy(),
        }
    width = len(candidate_ids[0])
    if width == 0 or any(len(row) != width for row in candidate_ids):
        raise ValueError("candidate_ids must be a non-empty rectangular matrix")

    shape = (len(queries), width)
    coverage = np.zeros(shape, dtype=np.float32)
    phrase = np.zeros(shape, dtype=np.float32)
    bigram = np.zeros(shape, dtype=np.float32)
    for row, (query_text, ids) in enumerate(zip(queries, candidate_ids, strict=True)):
        raw_tokens = _norm_text(query_text).split()
        filtered_tokens = [token for token in raw_tokens if token not in _GENERIC_QUERY_TOKENS]
        query_tokens = filtered_tokens or raw_tokens
        query = " ".join(query_tokens)
        query_token_set = set(query_tokens)
        compact_query = "".join(query_tokens)
        query_bigrams = {
            compact_query[index : index + 2] for index in range(max(len(compact_query) - 1, 1))
        }
        for col, item_id in enumerate(ids):
            try:
                product = _norm_text(corpus[item_id])
            except KeyError as error:
                raise ValueError(f"candidate is missing from corpus: {item_id}") from error
            product_tokens = product.split()
            product_token_set = set(product_tokens)
            coverage[row, col] = len(query_token_set & product_token_set) / max(
                len(query_token_set), 1
            )
            compact_product = "".join(product_tokens)
            product_bigrams = {
                compact_product[index : index + 2]
                for index in range(max(len(compact_product) - 1, 1))
            }
            bigram[row, col] = len(query_bigrams & product_bigrams) / max(len(query_bigrams), 1)
            extra_tokens = max(len(product_tokens) - len(query_tokens), 0)
            phrase[row, col] = float(query in product) - 0.05 * extra_tokens
    return {
        "query_token_coverage": coverage,
        "phrase_short": phrase,
        "char_bigram_coverage": bigram,
    }


def unique_prf_feature(
    candidate_ids: Sequence[Sequence[str]],
    lambdamart_scores: NDArray[np.floating],
    colbert_scores: NDArray[np.floating],
    corpus: Mapping[str, str],
    catalog_ids: Sequence[str],
    catalog_embeddings: NDArray[np.floating],
    *,
    top_k: int = 30,
    temperature: float = 0.03,
    chunk_size: int = 256,
) -> NDArray[np.float32]:
    """Build duplicate-balanced vector PRF from a frozen catalog embedding space.

    Prototypes use the strongest unique-title candidates under the independent
    LambdaMART + ColBERT basis. The embedding model is supplied by the caller,
    so replacing a retriever means replacing this catalog matrix rather than
    silently retaining a feature from the previous retriever.
    """

    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if len(candidate_ids) == 0:
        return np.empty((0, 0), dtype=np.float32)
    width = len(candidate_ids[0])
    if width == 0 or any(len(row) != width for row in candidate_ids):
        raise ValueError("candidate_ids must be a non-empty rectangular matrix")

    shape = (len(candidate_ids), width)
    lm = np.asarray(lambdamart_scores, dtype=np.float32)
    colbert = np.asarray(colbert_scores, dtype=np.float32)
    if lm.shape != shape or colbert.shape != shape:
        raise ValueError("score matrices must match candidate_ids shape")

    embeddings = np.asarray(catalog_embeddings, dtype=np.float32)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(catalog_ids):
        raise ValueError("catalog_embeddings rows must align with catalog_ids")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if np.any(norms <= 0.0) or not np.allclose(norms, 1.0, atol=1e-3, rtol=1e-3):
        raise ValueError("catalog_embeddings must already be L2-normalized")

    catalog_index = {item_id: index for index, item_id in enumerate(catalog_ids)}
    if len(catalog_index) != len(catalog_ids):
        raise ValueError("catalog_ids must be unique")
    try:
        indices = np.asarray(
            [[catalog_index[item_id] for item_id in row] for row in candidate_ids],
            dtype=np.int32,
        )
        title_keys = [[_title_key(corpus[item_id]) for item_id in row] for row in candidate_ids]
    except KeyError as error:
        raise ValueError(f"candidate is missing from catalog inputs: {error.args[0]}") from error

    basis = minmax_rows(lm) + 0.2 * minmax_rows(colbert)
    prototypes = np.empty((shape[0], embeddings.shape[1]), dtype=np.float32)
    for row in range(shape[0]):
        selected: list[int] = []
        seen: set[str] = set()
        for position in np.argsort(-basis[row]):
            key = title_keys[row][int(position)]
            if key in seen:
                continue
            seen.add(key)
            selected.append(int(position))
            if len(selected) == min(top_k, width):
                break
        positions = np.asarray(selected, dtype=np.int64)
        selected_scores = basis[row, positions]
        weights = np.exp((selected_scores - selected_scores.max()) / temperature).astype(np.float32)
        weights /= weights.sum()
        prototypes[row] = np.einsum(
            "n,nk->k",
            weights,
            embeddings[indices[row, positions]],
            optimize=True,
        )

    prototype_norms = np.linalg.norm(prototypes, axis=1, keepdims=True)
    prototypes = np.divide(
        prototypes,
        prototype_norms,
        out=np.zeros_like(prototypes),
        where=prototype_norms > 0.0,
    )
    result = np.empty(shape, dtype=np.float32)
    for start in range(0, shape[0], chunk_size):
        stop = min(start + chunk_size, shape[0])
        candidate_vectors = embeddings[indices[start:stop]]
        result[start:stop] = np.einsum(
            "nkd,nd->nk",
            candidate_vectors,
            prototypes[start:stop],
            optimize=True,
        )
    return result


def retriever_rank_feature(
    query_ids: Sequence[str],
    candidate_ids: Sequence[Sequence[str]],
    retriever_rankings: Mapping[str, Sequence[str]],
) -> NDArray[np.float32]:
    """Convert a frozen retriever Top-100 into a row-normalized rank channel.

    Candidates found by the retriever receive logarithmic rank discount
    ``1 / log2(rank + 2)``; candidates absent from its Top-100 receive zero.
    The result is row-minmax-normalized before fusion. Query and product IDs
    are used only for artifact alignment, never as numeric features.
    """

    if len(query_ids) != len(candidate_ids):
        raise ValueError("query_ids and candidate_ids must have the same length")
    n_candidates = len(candidate_ids[0]) if candidate_ids else 0
    if any(len(ids) != n_candidates for ids in candidate_ids):
        raise ValueError("candidate_ids must have a constant row width")

    raw = np.zeros((len(query_ids), n_candidates), dtype=np.float32)
    for row, (query_id, ids) in enumerate(zip(query_ids, candidate_ids, strict=True)):
        ranking = retriever_rankings.get(query_id)
        if ranking is None:
            raise ValueError(f"retriever rankings missing query_id {query_id!r}")
        ranks = {product_id: rank for rank, product_id in enumerate(ranking)}
        for col, product_id in enumerate(ids):
            rank = ranks.get(product_id)
            if rank is not None:
                raw[row, col] = 1.0 / math.log2(rank + 2)
    return minmax_rows(raw)


def dense_only_source_feature(
    query_ids: Sequence[str],
    candidate_ids: Sequence[Sequence[str]],
    dense_rankings: Mapping[str, Sequence[str]],
    lexical_rankings: Mapping[str, Sequence[str]],
) -> NDArray[np.float32]:
    """Mark candidates retrieved by Qwen dense but by neither lexical source.

    A missing lexical row is treated as an explicitly empty lexical result.
    """

    if len(query_ids) != len(candidate_ids):
        raise ValueError("query_ids and candidate_ids must have the same length")
    width = len(candidate_ids[0]) if candidate_ids else 0
    if any(len(ids) != width for ids in candidate_ids):
        raise ValueError("candidate_ids must have a constant row width")

    feature = np.zeros((len(query_ids), width), dtype=np.float32)
    for row, (query_id, ids) in enumerate(zip(query_ids, candidate_ids, strict=True)):
        dense = dense_rankings.get(query_id)
        if dense is None:
            raise ValueError(f"dense rankings missing query_id {query_id!r}")
        dense_ids = frozenset(dense)
        lexical_ids = frozenset(lexical_rankings.get(query_id, ()))
        feature[row] = [
            float(product_id in dense_ids and product_id not in lexical_ids)
            for product_id in ids
        ]
    return feature


_ORIGIN_POSITION_BINS = 5
_ORIGIN_LENGTH_CAP = 20
_ORIGIN_EPSILON = 1e-5


def _origin_tokens(text: str) -> tuple[str, ...]:
    return tuple(token for token in _norm_text(text).split() if any(c.isalnum() for c in token))


def _origin_position_bin(index: int, length: int) -> int:
    return min(_ORIGIN_POSITION_BINS - 1, _ORIGIN_POSITION_BINS * index // max(length, 1))


@dataclass(frozen=True, slots=True)
class OriginStatistics:
    """Noisy-channel statistics describing how titles shorten into queries.

    `token_kept`/`token_seen` estimate
    per-token retention probability; `position_kept`/`position_seen` the same
    by relative position in the title; `ratio_*` the query/title length
    compression distribution per title-length bucket.
    """

    token_seen: Counter[str]
    token_kept: Counter[str]
    position_seen: NDArray[np.float64]
    position_kept: NDArray[np.float64]
    ratio_count: NDArray[np.float64]
    ratio_sum: NDArray[np.float64]
    ratio_square_sum: NDArray[np.float64]
    global_keep: float
    global_missing: float


def learn_origin_statistics(positive_pairs: Sequence[PositivePair]) -> OriginStatistics:
    """Learn title-to-query token-retention statistics from provider positives only."""

    token_seen: Counter[str] = Counter()
    token_kept: Counter[str] = Counter()
    position_seen = np.zeros(_ORIGIN_POSITION_BINS, dtype=np.float64)
    position_kept = np.zeros(_ORIGIN_POSITION_BINS, dtype=np.float64)
    ratio_count = np.zeros(_ORIGIN_LENGTH_CAP + 1, dtype=np.float64)
    ratio_sum = np.zeros(_ORIGIN_LENGTH_CAP + 1, dtype=np.float64)
    ratio_square_sum = np.zeros(_ORIGIN_LENGTH_CAP + 1, dtype=np.float64)
    total_seen = total_kept = total_query = total_missing = 0

    for pair in positive_pairs:
        query_tokens = _origin_tokens(pair.query)
        title_tokens = _origin_tokens(pair.positive_product)
        if not query_tokens or not title_tokens:
            continue
        query_set = set(query_tokens)
        title_set = set(title_tokens)
        for index, token in enumerate(title_tokens):
            bucket = _origin_position_bin(index, len(title_tokens))
            token_seen[token] += 1
            position_seen[bucket] += 1
            total_seen += 1
            if token in query_set:
                token_kept[token] += 1
                position_kept[bucket] += 1
                total_kept += 1
        length_bucket = min(len(title_tokens), _ORIGIN_LENGTH_CAP)
        ratio = len(query_tokens) / len(title_tokens)
        ratio_count[length_bucket] += 1
        ratio_sum[length_bucket] += ratio
        ratio_square_sum[length_bucket] += ratio * ratio
        total_query += len(query_set)
        total_missing += len(query_set - title_set)

    return OriginStatistics(
        token_seen=token_seen,
        token_kept=token_kept,
        position_seen=position_seen,
        position_kept=position_kept,
        ratio_count=ratio_count,
        ratio_sum=ratio_sum,
        ratio_square_sum=ratio_square_sum,
        global_keep=total_kept / max(total_seen, 1),
        global_missing=total_missing / max(total_query, 1),
    )


def _origin_smoothed_probability(
    success: float, count: float, prior: float, smoothing: float
) -> float:
    value = (success + smoothing * prior) / (count + smoothing)
    return min(max(value, _ORIGIN_EPSILON), 1.0 - _ORIGIN_EPSILON)


def _pair_origin_components(
    query: str, title: str, statistics: OriginStatistics, smoothing: float
) -> tuple[float, float, float, float]:
    query_tokens = _origin_tokens(query)
    title_tokens = _origin_tokens(title)
    if not query_tokens or not title_tokens:
        return 0.0, 0.0, 0.0, 0.0
    query_set = set(query_tokens)
    title_set = set(title_tokens)
    token_ll = 0.0
    position_ll = 0.0
    for index, token in enumerate(title_tokens):
        token_probability = _origin_smoothed_probability(
            statistics.token_kept[token],
            statistics.token_seen[token],
            statistics.global_keep,
            smoothing,
        )
        bucket = _origin_position_bin(index, len(title_tokens))
        position_probability = _origin_smoothed_probability(
            statistics.position_kept[bucket],
            statistics.position_seen[bucket],
            statistics.global_keep,
            smoothing,
        )
        if token in query_set:
            token_ll += math.log(token_probability)
            position_ll += math.log(position_probability)
        else:
            token_ll += math.log1p(-token_probability)
            position_ll += math.log1p(-position_probability)
    token_ll /= len(title_tokens)
    position_ll /= len(title_tokens)

    missing_fraction = len(query_set - title_set) / max(len(query_set), 1)
    expected_missing = max(statistics.global_missing, _ORIGIN_EPSILON)
    missing_ll = -abs(missing_fraction - expected_missing)

    length_bucket = min(len(title_tokens), _ORIGIN_LENGTH_CAP)
    count = max(statistics.ratio_count[length_bucket], 1.0)
    expected_ratio = statistics.ratio_sum[length_bucket] / count
    variance = max(statistics.ratio_square_sum[length_bucket] / count - expected_ratio**2, 0.01)
    ratio = len(query_tokens) / len(title_tokens)
    compression_ll = -abs(ratio - expected_ratio) / math.sqrt(variance)

    return token_ll, position_ll, compression_ll, missing_ll


def origin_core_feature(
    queries: Sequence[str],
    candidate_ids: Sequence[Sequence[str]],
    corpus: Mapping[str, str],
    statistics: OriginStatistics,
    *,
    smoothing: float = 50.0,
) -> NDArray[np.float32]:
    """Component-normalized `P(query | title)` title-shortening likelihood.

    Answers a different question than relevance: how likely is this exact
    shopper query to be a shortened version of this candidate title, given
    provider-learned token/position retention and length-compression
    statistics? `statistics` must come from `learn_origin_statistics` on
    provider training positives. Each raw likelihood
    component is row-minmax-normalized before the weighted sum, which is then
    row-minmax-normalized once more. That order is part of the frozen feature
    contract.
    """

    n_queries = len(queries)
    n_candidates = len(candidate_ids[0]) if candidate_ids else 0
    raw = np.zeros((n_queries, n_candidates, 4), dtype=np.float32)
    for row, (query, ids) in enumerate(zip(queries, candidate_ids, strict=True)):
        for col, item_id in enumerate(ids):
            raw[row, col] = _pair_origin_components(
                query,
                corpus.get(item_id, ""),
                statistics,
                smoothing,
            )

    token_ll, position_ll, compression_ll, missing_ll = (
        minmax_rows(raw[:, :, component]) for component in range(raw.shape[2])
    )
    return minmax_rows(token_ll + 0.5 * position_ll + 0.5 * compression_ll + 0.5 * missing_ll)


_TITLE_PROXIMITY_NGRAM_RANGE = (2, 4)
_TITLE_PROXIMITY_MIN_DF = 2
_TITLE_PROXIMITY_MAX_FEATURES = 50000
_TITLE_PROXIMITY_SVD_DIMS = 256
_TITLE_PROXIMITY_BANDWIDTH = 0.5
_TITLE_PROXIMITY_TOP_ANCHORS = 5
_TITLE_PROXIMITY_DECAY = 0.15


def title_proximity_density_feature(
    candidate_ids: Sequence[Sequence[str]],
    corpus: Mapping[str, str],
    anchor_scores: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Score proximity to strong candidate anchors in title-similarity space.

    Catalog titles are represented with character n-gram TF-IDF followed by
    truncated SVD and L2 normalization. The highest-scoring candidates provide
    rank-decayed anchors, and nearby candidates receive a normalized density
    score.
    """

    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize as sk_normalize

    if not candidate_ids:
        return np.empty((0, 0), dtype=np.float32)
    width = len(candidate_ids[0])
    if width == 0 or any(len(row) != width for row in candidate_ids):
        raise ValueError("candidate_ids must be a non-empty rectangular matrix")
    expected_shape = (len(candidate_ids), width)
    if anchor_scores.shape != expected_shape:
        raise ValueError(
            f"anchor_scores shape {anchor_scores.shape} != {expected_shape}"
        )
    missing = sorted(
        {item_id for row in candidate_ids for item_id in row if item_id not in corpus}
    )
    if missing:
        raise ValueError(f"candidate is missing from corpus: {missing[0]}")
    if len(corpus) <= _TITLE_PROXIMITY_SVD_DIMS:
        raise ValueError(
            f"catalog needs more than {_TITLE_PROXIMITY_SVD_DIMS} titles for the frozen SVD"
        )

    item_ids = list(corpus.keys())
    id_to_idx = {item_id: idx for idx, item_id in enumerate(item_ids)}
    titles = [_norm_text(corpus[item_id]) for item_id in item_ids]

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=_TITLE_PROXIMITY_NGRAM_RANGE,
        min_df=_TITLE_PROXIMITY_MIN_DF,
        max_features=_TITLE_PROXIMITY_MAX_FEATURES,
    )
    tfidf = vectorizer.fit_transform(titles)
    svd = TruncatedSVD(n_components=_TITLE_PROXIMITY_SVD_DIMS, random_state=20260730)
    reduced = sk_normalize(svd.fit_transform(tfidf).astype(np.float32))

    n_queries = len(candidate_ids)
    candidate_vectors = np.zeros((n_queries, width, _TITLE_PROXIMITY_SVD_DIMS), dtype=np.float32)
    for row, ids in enumerate(candidate_ids):
        for col, item_id in enumerate(ids):
            candidate_vectors[row, col] = reduced[id_to_idx[item_id]]

    anchor_ranking = top_indices(anchor_scores, _TITLE_PROXIMITY_TOP_ANCHORS)
    anchor_weights = np.asarray(
        [_TITLE_PROXIMITY_DECAY**rank for rank in range(_TITLE_PROXIMITY_TOP_ANCHORS)],
        dtype=np.float32,
    )

    feature = np.zeros((n_queries, width), dtype=np.float32)
    bw_sq = _TITLE_PROXIMITY_BANDWIDTH * _TITLE_PROXIMITY_BANDWIDTH
    for row in range(n_queries):
        anchors = candidate_vectors[row, anchor_ranking[row]]
        diff = candidate_vectors[row][:, None, :] - anchors[None, :, :]
        sq_dist = (diff * diff).sum(axis=2)
        kernel = np.exp(-0.5 * sq_dist / bw_sq)
        feature[row] = (kernel * anchor_weights[None, :]).sum(axis=1)

    return minmax_rows(feature)
