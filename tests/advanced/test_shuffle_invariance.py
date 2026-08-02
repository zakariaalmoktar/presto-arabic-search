from __future__ import annotations

import numpy as np

from scripts.build_advanced_chain import (
    stage_intent_residual,
    stage_query_product_tfidf,
    stage_rank_coherence_layer1,
    stage_rank_coherence_layer2,
)


def _run_chain(row_order: list[int]) -> dict[str, list[str]]:
    all_qids = ["q1", "q2", "q3", "q4"]
    all_queries = ["شاحن", "شاحن ايفون", "شاحن سامسونج", "سماعة"]
    all_candidates = [["P1", "P2", "P3"] for _ in all_qids]
    checkpoint = {
        "q1": ["P2", "P1", "P3"],
        "q2": ["P1", "P2", "P3"],
        "q3": ["P1", "P3", "P2"],
        "q4": ["P3", "P2", "P1"],
    }
    qids = [all_qids[index] for index in row_order]
    queries = [all_queries[index] for index in row_order]
    candidate_ids = [all_candidates[index] for index in row_order]
    attention = np.repeat(np.eye(3, dtype=np.float16)[None, :, :], len(qids), axis=0)

    ranking = stage_query_product_tfidf(
        qids=qids,
        queries=queries,
        candidate_ids=candidate_ids,
        ranking_map=checkpoint,
        attention=attention,
    )
    ranking = stage_intent_residual(
        qids=qids,
        queries=queries,
        candidate_ids=candidate_ids,
        ranking_map=ranking,
        attention=attention,
    )
    ranking = stage_rank_coherence_layer1(
        qids=qids,
        queries=queries,
        candidate_ids=candidate_ids,
        ranking_map=ranking,
        checkpoint_ranking_map=checkpoint,
        attention=attention,
    )
    return stage_rank_coherence_layer2(
        qids=qids,
        queries=queries,
        candidate_ids=candidate_ids,
        ranking_map=ranking,
        attention=attention,
    )


def test_full_chain_is_query_row_shuffle_invariant() -> None:
    assert _run_chain([0, 1, 2, 3]) == _run_chain([3, 1, 0, 2])
