"""Candidate-aware fusion over normalized retrieval and ranking signals.

Agreement gates modulate supporting signals, while immutable weight presets
define the final score composition.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from presto_search.fusion.arrays import minmax_rows, top1_agreement, top_indices
from presto_search.fusion.features import breadth_feature
from presto_search.fusion.weights import DEFAULT_WEIGHTS, FusionWeights


@dataclass(frozen=True, slots=True)
class FusionInputs:
    """Per-(query, candidate) signal arrays, all shape (n_queries, n_candidates).

    `lambdamart`, `colbert`, `bge_reranker`, `prf`, `coverage`, `phrase`, and
    `bigram` are raw (un-normalized) scores -- `compute_final_scores` row-minmax
    normalizes each internally. `demand` must already be normalized (the
    output of `features.demand_feature`), since its log1p+minmax step is not
    a plain minmax and must not be applied twice. `digit_jaccard` (the output
    of `features.digit_jaccard_feature`) is already bounded in [0, 1] and
    used as-is. `origin_core` (the output of `features.origin_core_feature`)
    is already row-minmax-normalized and used as-is. `qwen4b_retriever` (the
    output of `features.retriever_rank_feature`) is also already
    row-minmax-normalized. `qwen_ranker` contains raw cross-encoder logits and
    is row-minmax-normalized inside `compute_final_scores`.
    """

    query_ids: tuple[str, ...]
    queries: tuple[str, ...]
    candidate_ids: tuple[tuple[str, ...], ...]
    lambdamart: NDArray[np.float32]
    colbert: NDArray[np.float32]
    bge_reranker: NDArray[np.float32]
    prf: NDArray[np.float32]
    coverage: NDArray[np.float32]
    phrase: NDArray[np.float32]
    bigram: NDArray[np.float32]
    demand: NDArray[np.float32]
    digit_jaccard: NDArray[np.float32]
    origin_core: NDArray[np.float32]
    qwen4b_retriever: NDArray[np.float32]
    qwen_ranker: NDArray[np.float32]
    dense_only_source: NDArray[np.float32]
    query_type_detail: NDArray[np.float32]
    title_proximity_density: NDArray[np.float32]

    def __post_init__(self) -> None:
        n_queries = len(self.queries)
        if n_queries == 0:
            raise ValueError("fusion inputs must contain at least one query")
        if len(self.query_ids) != n_queries:
            raise ValueError("query_ids must have one entry per query")
        if len(set(self.query_ids)) != len(self.query_ids):
            raise ValueError("query_ids must be unique")
        if len(self.candidate_ids) != n_queries:
            raise ValueError("candidate_ids must have one row per query")
        width = len(self.candidate_ids[0])
        if width == 0 or any(len(row) != width for row in self.candidate_ids):
            raise ValueError("candidate_ids must be a non-empty rectangular matrix")
        if any(len(set(row)) != len(row) for row in self.candidate_ids):
            raise ValueError("candidate IDs must be unique within each query")
        misaligned = {
            name: array.shape
            for name, array in (
                ("lambdamart", self.lambdamart),
                ("colbert", self.colbert),
                ("bge_reranker", self.bge_reranker),
                ("prf", self.prf),
                ("coverage", self.coverage),
                ("phrase", self.phrase),
                ("bigram", self.bigram),
                ("demand", self.demand),
                ("digit_jaccard", self.digit_jaccard),
                ("origin_core", self.origin_core),
                ("qwen4b_retriever", self.qwen4b_retriever),
                ("qwen_ranker", self.qwen_ranker),
                ("dense_only_source", self.dense_only_source),
                ("query_type_detail", self.query_type_detail),
                ("title_proximity_density", self.title_proximity_density),
            )
            if array.shape != (n_queries, width)
        }
        if misaligned:
            raise ValueError(
                f"signal arrays must all have shape {(n_queries, width)}: {misaligned}"
            )


def compute_final_scores(
    inputs: FusionInputs, weights: FusionWeights = DEFAULT_WEIGHTS
) -> NDArray[np.float32]:
    """Return final fused scores, shape (n_queries, n_candidates), higher is better."""

    lm = minmax_rows(inputs.lambdamart)
    colbert_mm = minmax_rows(inputs.colbert)
    prf = minmax_rows(inputs.prf)
    coverage = minmax_rows(inputs.coverage)
    phrase = minmax_rows(inputs.phrase)
    bigram = minmax_rows(inputs.bigram)
    bge_mm = minmax_rows(inputs.bge_reranker)
    qwen_ranker_mm = minmax_rows(inputs.qwen_ranker)

    colbert_ranking = top_indices(colbert_mm, colbert_mm.shape[1])
    bge_ranking = top_indices(inputs.bge_reranker, inputs.bge_reranker.shape[1])

    prf_ranking = top_indices(prf, prf.shape[1])
    prf_bge_agree = top1_agreement(prf_ranking, bge_ranking)
    prf_conditioned = prf * (1.0 + weights.prf_agree_boost * prf_bge_agree)[:, None]

    phrase_ranking = top_indices(phrase, phrase.shape[1])
    phrase_bge_agree = top1_agreement(phrase_ranking, bge_ranking)
    phrase_conditioned = phrase * (1.0 + weights.phrase_agree_boost * phrase_bge_agree)[:, None]

    bigram_ranking = top_indices(bigram, bigram.shape[1])
    bigram_bge_agree = top1_agreement(bigram_ranking, bge_ranking)
    bigram_conditioned = bigram * (1.0 + weights.bigram_agree_boost * bigram_bge_agree)[:, None]

    lw = weights.lexical
    lexical_raw = (
        lm
        + lw.prf * prf_conditioned
        + lw.coverage * coverage
        + lw.phrase * phrase_conditioned
        + lw.bigram * bigram_conditioned
    )
    lm_ranking = top_indices(lm, lm.shape[1])
    lm_colbert_agree = top1_agreement(lm_ranking, colbert_ranking)
    lexical = lexical_raw * (1.0 + weights.lm_agree_boost * lm_colbert_agree)[:, None]

    bw = weights.breadth_basis
    basis_score = (
        lm
        + bw.colbert * colbert_mm
        + bw.prf * prf
        + bw.coverage * coverage
        + bw.phrase * phrase
        + bw.bigram * bigram
    )
    basis_ranking = top_indices(basis_score, basis_score.shape[1])
    breadth = breadth_feature(basis_ranking, inputs.candidate_ids, bw.pool_depth)

    lexical_ranking = top_indices(lexical, lexical.shape[1])
    disagree_scale = (1.0 + (1.0 - top1_agreement(lexical_ranking, bge_ranking)))[:, None]

    stage2 = (
        lexical
        + weights.bge * bge_mm * disagree_scale
        + weights.demand * inputs.demand
        - weights.breadth * breadth
        + weights.digit * inputs.digit_jaccard
    )

    stage2_ranking = top_indices(stage2, stage2.shape[1])
    agree_scale = (1.0 + top1_agreement(stage2_ranking, colbert_ranking))[:, None]

    final: NDArray[np.float32] = (
        stage2
        + weights.colbert * colbert_mm * agree_scale
        + weights.origin_core * inputs.origin_core
        + weights.qwen4b_retriever * inputs.qwen4b_retriever
        + weights.qwen_ranker * qwen_ranker_mm
        - weights.dense_only_penalty * inputs.dense_only_source
        + weights.query_type_detail * inputs.query_type_detail
        + weights.title_proximity_density * inputs.title_proximity_density
    )
    return final
