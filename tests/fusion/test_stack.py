from __future__ import annotations

import numpy as np

from presto_search.fusion.stack import FusionInputs, compute_final_scores
from presto_search.fusion.weights import DEFAULT_WEIGHTS, BreadthBasisWeights, FusionWeights


def _neutral_weights(**overrides: object) -> FusionWeights:
    base = dict(
        lexical=DEFAULT_WEIGHTS.lexical,
        breadth_basis=DEFAULT_WEIGHTS.breadth_basis,
        breadth=DEFAULT_WEIGHTS.breadth,
        demand=DEFAULT_WEIGHTS.demand,
        bge=DEFAULT_WEIGHTS.bge,
        colbert=DEFAULT_WEIGHTS.colbert,
        lm_agree_boost=DEFAULT_WEIGHTS.lm_agree_boost,
        digit=DEFAULT_WEIGHTS.digit,
        prf_agree_boost=DEFAULT_WEIGHTS.prf_agree_boost,
        phrase_agree_boost=DEFAULT_WEIGHTS.phrase_agree_boost,
        bigram_agree_boost=DEFAULT_WEIGHTS.bigram_agree_boost,
        origin_core=DEFAULT_WEIGHTS.origin_core,
        qwen4b_retriever=DEFAULT_WEIGHTS.qwen4b_retriever,
        qwen_ranker=DEFAULT_WEIGHTS.qwen_ranker,
        dense_only_penalty=DEFAULT_WEIGHTS.dense_only_penalty,
        query_type_detail=DEFAULT_WEIGHTS.query_type_detail,
        title_proximity_density=DEFAULT_WEIGHTS.title_proximity_density,
    )
    base.update(overrides)
    return FusionWeights(**base)  # type: ignore[arg-type]


def _neutral_inputs(demand: np.ndarray) -> FusionInputs:
    # colbert and bge are constant per row -> minmax_rows zeros them out, so
    # neither additive term (nor the breadth basis's colbert component)
    # contributes. prf/coverage/phrase/bigram are all-zero rows -> minmax_rows
    # also zeros them (constant-row rule). Every candidate id is unique
    # across both queries and each row's top-N (pool_depth=22 >= 3
    # candidates) covers the whole row, so breadth's per-row counts are
    # constant too -> breadth contributes zero. digit_jaccard and origin_core
    # are zero. What remains is exactly minmax(lambdamart) + demand --
    # PROVIDED lm_agree_boost is also disabled (its own ranking-agreement
    # term reads colbert's ranking, which is tie-broken arbitrarily when
    # colbert is constant, so it is excluded from this hand-computed case and
    # tested separately below).
    zeros = np.zeros((2, 3), dtype=np.float32)
    return FusionInputs(
        query_ids=("1", "2"),
        queries=("q1", "q2"),
        candidate_ids=(
            ("P_000001", "P_000002", "P_000003"),
            ("P_000004", "P_000005", "P_000006"),
        ),
        lambdamart=np.asarray([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]], dtype=np.float32),
        colbert=np.full((2, 3), 5.0, dtype=np.float32),
        bge_reranker=np.full((2, 3), 7.0, dtype=np.float32),
        prf=zeros,
        coverage=zeros,
        phrase=zeros,
        bigram=zeros,
        demand=demand,
        digit_jaccard=zeros,
        origin_core=zeros,
        qwen4b_retriever=zeros,
        qwen_ranker=zeros,
        dense_only_source=zeros,
        query_type_detail=zeros,
        title_proximity_density=zeros,
    )


def test_compute_final_scores_is_deterministic() -> None:
    demand = np.zeros((2, 3), dtype=np.float32)
    inputs = _neutral_inputs(demand)

    first = compute_final_scores(inputs, DEFAULT_WEIGHTS)
    second = compute_final_scores(inputs, DEFAULT_WEIGHTS)

    np.testing.assert_array_equal(first, second)


def test_compute_final_scores_matches_hand_computed_neutral_case() -> None:
    demand = np.asarray([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    inputs = _neutral_inputs(demand)
    weights = _neutral_weights(lm_agree_boost=0.0)

    final = compute_final_scores(inputs, weights)

    expected_lm = np.asarray([[0.0, 0.5, 1.0], [1.0, 0.5, 0.0]], dtype=np.float32)
    expected = expected_lm + weights.demand * demand
    np.testing.assert_allclose(final, expected, atol=1e-6)


def test_digit_jaccard_weight_increases_score_of_matched_candidate() -> None:
    demand = np.zeros((2, 3), dtype=np.float32)
    inputs = _neutral_inputs(demand)
    digit_jaccard = np.asarray([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    inputs = FusionInputs(
        query_ids=inputs.query_ids,
        queries=inputs.queries,
        candidate_ids=inputs.candidate_ids,
        lambdamart=inputs.lambdamart,
        colbert=inputs.colbert,
        bge_reranker=inputs.bge_reranker,
        prf=inputs.prf,
        coverage=inputs.coverage,
        phrase=inputs.phrase,
        bigram=inputs.bigram,
        demand=inputs.demand,
        digit_jaccard=digit_jaccard,
        origin_core=inputs.origin_core,
        qwen4b_retriever=inputs.qwen4b_retriever,
        qwen_ranker=inputs.qwen_ranker,
        dense_only_source=inputs.dense_only_source,
        query_type_detail=inputs.query_type_detail,
        title_proximity_density=inputs.title_proximity_density,
    )
    weights_off = _neutral_weights(lm_agree_boost=0.0, digit=0.0)
    weights_on = _neutral_weights(lm_agree_boost=0.0, digit=5.0)

    final_off = compute_final_scores(inputs, weights_off)
    final_on = compute_final_scores(inputs, weights_on)

    assert final_on[0, 1] > final_off[0, 1]
    # untouched candidates are unaffected
    np.testing.assert_allclose(final_on[1], final_off[1], atol=1e-6)


def test_origin_core_weight_increases_score_of_matched_candidate() -> None:
    demand = np.zeros((2, 3), dtype=np.float32)
    inputs = _neutral_inputs(demand)
    origin_core = np.asarray([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    inputs = FusionInputs(
        query_ids=inputs.query_ids,
        queries=inputs.queries,
        candidate_ids=inputs.candidate_ids,
        lambdamart=inputs.lambdamart,
        colbert=inputs.colbert,
        bge_reranker=inputs.bge_reranker,
        prf=inputs.prf,
        coverage=inputs.coverage,
        phrase=inputs.phrase,
        bigram=inputs.bigram,
        demand=inputs.demand,
        digit_jaccard=inputs.digit_jaccard,
        origin_core=origin_core,
        qwen4b_retriever=inputs.qwen4b_retriever,
        qwen_ranker=inputs.qwen_ranker,
        dense_only_source=inputs.dense_only_source,
        query_type_detail=inputs.query_type_detail,
        title_proximity_density=inputs.title_proximity_density,
    )
    weights_off = _neutral_weights(lm_agree_boost=0.0, origin_core=0.0)
    weights_on = _neutral_weights(lm_agree_boost=0.0, origin_core=5.0)

    final_off = compute_final_scores(inputs, weights_off)
    final_on = compute_final_scores(inputs, weights_on)

    # origin_core is a post-final additive signal: it must not change the
    # stage2 ranking that controls the ColBERT agreement gate.
    np.testing.assert_allclose(
        final_on - final_off,
        weights_on.origin_core * origin_core,
        atol=1e-6,
    )


def test_qwen4b_retriever_weight_is_post_final_additive() -> None:
    demand = np.zeros((2, 3), dtype=np.float32)
    inputs = _neutral_inputs(demand)
    qwen4b_retriever = np.asarray(
        [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    inputs = FusionInputs(
        query_ids=inputs.query_ids,
        queries=inputs.queries,
        candidate_ids=inputs.candidate_ids,
        lambdamart=inputs.lambdamart,
        colbert=inputs.colbert,
        bge_reranker=inputs.bge_reranker,
        prf=inputs.prf,
        coverage=inputs.coverage,
        phrase=inputs.phrase,
        bigram=inputs.bigram,
        demand=inputs.demand,
        digit_jaccard=inputs.digit_jaccard,
        origin_core=inputs.origin_core,
        qwen4b_retriever=qwen4b_retriever,
        qwen_ranker=inputs.qwen_ranker,
        dense_only_source=inputs.dense_only_source,
        query_type_detail=inputs.query_type_detail,
        title_proximity_density=inputs.title_proximity_density,
    )
    weights_off = _neutral_weights(lm_agree_boost=0.0, qwen4b_retriever=0.0)
    weights_on = _neutral_weights(lm_agree_boost=0.0, qwen4b_retriever=2.0)

    final_off = compute_final_scores(inputs, weights_off)
    final_on = compute_final_scores(inputs, weights_on)

    np.testing.assert_allclose(
        final_on - final_off,
        weights_on.qwen4b_retriever * qwen4b_retriever,
        atol=1e-6,
    )


def test_qwen_ranker_weight_is_post_final_additive_after_row_normalization() -> None:
    demand = np.zeros((2, 3), dtype=np.float32)
    inputs = _neutral_inputs(demand)
    qwen_ranker = np.asarray(
        [[-3.0, 1.0, -1.0], [5.0, 5.0, 5.0]],
        dtype=np.float32,
    )
    inputs = FusionInputs(
        query_ids=inputs.query_ids,
        queries=inputs.queries,
        candidate_ids=inputs.candidate_ids,
        lambdamart=inputs.lambdamart,
        colbert=inputs.colbert,
        bge_reranker=inputs.bge_reranker,
        prf=inputs.prf,
        coverage=inputs.coverage,
        phrase=inputs.phrase,
        bigram=inputs.bigram,
        demand=inputs.demand,
        digit_jaccard=inputs.digit_jaccard,
        origin_core=inputs.origin_core,
        qwen4b_retriever=inputs.qwen4b_retriever,
        qwen_ranker=qwen_ranker,
        dense_only_source=inputs.dense_only_source,
        query_type_detail=inputs.query_type_detail,
        title_proximity_density=inputs.title_proximity_density,
    )
    weights_off = _neutral_weights(lm_agree_boost=0.0, qwen_ranker=0.0)
    weights_on = _neutral_weights(lm_agree_boost=0.0, qwen_ranker=2.0)

    final_off = compute_final_scores(inputs, weights_off)
    final_on = compute_final_scores(inputs, weights_on)

    expected = np.asarray([[0.0, 2.0, 1.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    np.testing.assert_allclose(final_on - final_off, expected, atol=1e-6)


def test_dense_only_penalty_is_post_final_subtractive() -> None:
    inputs = _neutral_inputs(np.zeros((2, 3), dtype=np.float32))
    dense_only = np.asarray(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    inputs = FusionInputs(
        query_ids=inputs.query_ids,
        queries=inputs.queries,
        candidate_ids=inputs.candidate_ids,
        lambdamart=inputs.lambdamart,
        colbert=inputs.colbert,
        bge_reranker=inputs.bge_reranker,
        prf=inputs.prf,
        coverage=inputs.coverage,
        phrase=inputs.phrase,
        bigram=inputs.bigram,
        demand=inputs.demand,
        digit_jaccard=inputs.digit_jaccard,
        origin_core=inputs.origin_core,
        qwen4b_retriever=inputs.qwen4b_retriever,
        qwen_ranker=inputs.qwen_ranker,
        dense_only_source=dense_only,
        query_type_detail=inputs.query_type_detail,
        title_proximity_density=inputs.title_proximity_density,
    )
    weights_off = _neutral_weights(lm_agree_boost=0.0, dense_only_penalty=0.0)
    weights_on = _neutral_weights(lm_agree_boost=0.0, dense_only_penalty=2.0)

    final_off = compute_final_scores(inputs, weights_off)
    final_on = compute_final_scores(inputs, weights_on)

    np.testing.assert_allclose(final_on - final_off, -2.0 * dense_only, atol=1e-6)


def test_query_type_detail_is_post_final_additive() -> None:
    inputs = _neutral_inputs(np.zeros((2, 3), dtype=np.float32))
    type_detail = np.asarray(
        [[0.0, 1.0, 0.25], [0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    inputs = FusionInputs(
        query_ids=inputs.query_ids,
        queries=inputs.queries,
        candidate_ids=inputs.candidate_ids,
        lambdamart=inputs.lambdamart,
        colbert=inputs.colbert,
        bge_reranker=inputs.bge_reranker,
        prf=inputs.prf,
        coverage=inputs.coverage,
        phrase=inputs.phrase,
        bigram=inputs.bigram,
        demand=inputs.demand,
        digit_jaccard=inputs.digit_jaccard,
        origin_core=inputs.origin_core,
        qwen4b_retriever=inputs.qwen4b_retriever,
        qwen_ranker=inputs.qwen_ranker,
        dense_only_source=inputs.dense_only_source,
        query_type_detail=type_detail,
        title_proximity_density=inputs.title_proximity_density,
    )
    weights_off = _neutral_weights(lm_agree_boost=0.0, query_type_detail=0.0)
    weights_on = _neutral_weights(lm_agree_boost=0.0, query_type_detail=8.0)

    final_off = compute_final_scores(inputs, weights_off)
    final_on = compute_final_scores(inputs, weights_on)

    np.testing.assert_allclose(final_on - final_off, 8.0 * type_detail, atol=1e-6)


def test_title_proximity_density_is_post_final_additive() -> None:
    inputs = _neutral_inputs(np.zeros((2, 3), dtype=np.float32))
    density = np.asarray(
        [[0.0, 1.0, 0.4], [0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    inputs = FusionInputs(
        query_ids=inputs.query_ids,
        queries=inputs.queries,
        candidate_ids=inputs.candidate_ids,
        lambdamart=inputs.lambdamart,
        colbert=inputs.colbert,
        bge_reranker=inputs.bge_reranker,
        prf=inputs.prf,
        coverage=inputs.coverage,
        phrase=inputs.phrase,
        bigram=inputs.bigram,
        demand=inputs.demand,
        digit_jaccard=inputs.digit_jaccard,
        origin_core=inputs.origin_core,
        qwen4b_retriever=inputs.qwen4b_retriever,
        qwen_ranker=inputs.qwen_ranker,
        dense_only_source=inputs.dense_only_source,
        query_type_detail=inputs.query_type_detail,
        title_proximity_density=density,
    )
    weights_off = _neutral_weights(lm_agree_boost=0.0, title_proximity_density=0.0)
    weights_on = _neutral_weights(lm_agree_boost=0.0, title_proximity_density=7.0)

    final_off = compute_final_scores(inputs, weights_off)
    final_on = compute_final_scores(inputs, weights_on)

    np.testing.assert_allclose(final_on - final_off, 7.0 * density, atol=1e-6)


def test_lm_agree_boost_amplifies_lexical_when_lm_and_colbert_already_agree() -> None:
    # colbert now varies (not constant), so its ranking is well-defined:
    # column 0 is the top pick in both rows, matching lambdamart's top pick
    # too -> lm/colbert agree on top-1 for both queries.
    zeros = np.zeros((2, 3), dtype=np.float32)
    inputs = FusionInputs(
        query_ids=("1", "2"),
        queries=("q1", "q2"),
        candidate_ids=(
            ("P_000001", "P_000002", "P_000003"),
            ("P_000004", "P_000005", "P_000006"),
        ),
        lambdamart=np.asarray([[3.0, 2.0, 1.0], [3.0, 2.0, 1.0]], dtype=np.float32),
        colbert=np.asarray([[9.0, 8.0, 7.0], [9.0, 8.0, 7.0]], dtype=np.float32),
        bge_reranker=np.full((2, 3), 7.0, dtype=np.float32),
        prf=zeros,
        coverage=zeros,
        phrase=zeros,
        bigram=zeros,
        demand=zeros,
        digit_jaccard=zeros,
        origin_core=zeros,
        qwen4b_retriever=zeros,
        qwen_ranker=zeros,
        dense_only_source=zeros,
        query_type_detail=zeros,
        title_proximity_density=zeros,
    )
    # zero out colbert's own additive contribution so only the lm_agree_boost
    # multiplier on `lexical` is under test.
    flat_breadth_basis = BreadthBasisWeights(
        colbert=0.0, prf=0.0, coverage=0.0, phrase=0.0, bigram=0.0, pool_depth=22
    )
    weights_off = _neutral_weights(
        colbert=0.0, breadth_basis=flat_breadth_basis, lm_agree_boost=0.0
    )
    weights_on = _neutral_weights(colbert=0.0, breadth_basis=flat_breadth_basis, lm_agree_boost=2.0)

    final_off = compute_final_scores(inputs, weights_off)
    final_on = compute_final_scores(inputs, weights_on)

    # top-1 candidate (column 0) benefits from the boost more than a
    # lower-ranked one, since lexical scales multiplicatively.
    assert (final_on[:, 0] - final_off[:, 0] > final_on[:, 2] - final_off[:, 2]).all()


def test_prf_agree_boost_amplifies_prf_when_prf_and_bge_already_agree() -> None:
    # prf and bge_reranker both vary (not constant) and share the same top-1
    # pick (column 0) -> prf/bge agree. lambdamart and colbert are held
    # neutral (constant / zero) so only the prf_agree_boost multiplier is
    # exercised; bge's own additive term and colbert's own additive term are
    # zeroed via weight overrides so only the ranking-agreement they provide
    # matters, not their raw magnitude.
    zeros = np.zeros((2, 3), dtype=np.float32)
    inputs = FusionInputs(
        query_ids=("1", "2"),
        queries=("q1", "q2"),
        candidate_ids=(
            ("P_000001", "P_000002", "P_000003"),
            ("P_000004", "P_000005", "P_000006"),
        ),
        lambdamart=zeros,
        colbert=np.full((2, 3), 5.0, dtype=np.float32),
        bge_reranker=np.asarray([[9.0, 8.0, 7.0], [9.0, 8.0, 7.0]], dtype=np.float32),
        prf=np.asarray([[3.0, 2.0, 1.0], [3.0, 2.0, 1.0]], dtype=np.float32),
        coverage=zeros,
        phrase=zeros,
        bigram=zeros,
        demand=zeros,
        digit_jaccard=zeros,
        origin_core=zeros,
        qwen4b_retriever=zeros,
        qwen_ranker=zeros,
        dense_only_source=zeros,
        query_type_detail=zeros,
        title_proximity_density=zeros,
    )
    weights_off = _neutral_weights(bge=0.0, colbert=0.0, lm_agree_boost=0.0, prf_agree_boost=0.0)
    weights_on = _neutral_weights(bge=0.0, colbert=0.0, lm_agree_boost=0.0, prf_agree_boost=1.0)

    final_off = compute_final_scores(inputs, weights_off)
    final_on = compute_final_scores(inputs, weights_on)

    assert (final_on[:, 0] > final_off[:, 0]).all()
    np.testing.assert_allclose(final_on[:, 2], final_off[:, 2], atol=1e-6)


def test_higher_breadth_weight_pushes_frequently_pooled_candidates_down() -> None:
    zeros = np.zeros((2, 2), dtype=np.float32)
    candidate_ids = (("P_000001", "P_000002"), ("P_000001", "P_000003"))
    # P_000001 is every query's top lambdamart pick -> pooled twice with
    # pool_depth=1, unlike P_000002/P_000003 -> it should end up with the
    # larger breadth penalty.
    inputs = FusionInputs(
        query_ids=("1", "2"),
        queries=("q1", "q2"),
        candidate_ids=candidate_ids,
        lambdamart=np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32),
        colbert=np.full((2, 2), 5.0, dtype=np.float32),
        bge_reranker=np.full((2, 2), 7.0, dtype=np.float32),
        prf=zeros,
        coverage=zeros,
        phrase=zeros,
        bigram=zeros,
        demand=zeros,
        digit_jaccard=zeros,
        origin_core=zeros,
        qwen4b_retriever=zeros,
        qwen_ranker=zeros,
        dense_only_source=zeros,
        query_type_detail=zeros,
        title_proximity_density=zeros,
    )
    narrow_pool_weights = _neutral_weights(
        breadth_basis=BreadthBasisWeights(
            colbert=0.0, prf=0.0, coverage=0.0, phrase=0.0, bigram=0.0, pool_depth=1
        ),
        lm_agree_boost=0.0,  # colbert is constant here -> arbitrary tie-break; excluded
    )

    final = compute_final_scores(inputs, narrow_pool_weights)

    # P_000001 (column 0 in both rows) starts with the higher lambdamart
    # score but is penalized by breadth for being pooled in both queries;
    # confirm the penalty is actually applied by comparing to breadth=0.
    unpenalized_weights = _neutral_weights(
        breadth_basis=narrow_pool_weights.breadth_basis,
        breadth=0.0,
        lm_agree_boost=0.0,
    )
    final_unpenalized = compute_final_scores(inputs, unpenalized_weights)

    assert final[0, 0] < final_unpenalized[0, 0]
    assert final[1, 0] < final_unpenalized[1, 0]
