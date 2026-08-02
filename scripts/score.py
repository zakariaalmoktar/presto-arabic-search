#!/usr/bin/env python3
"""Fusion-stack entrypoint: cached signal arrays in, a ranking JSONL out.

    python scripts/score.py --cache-root path/to/cache --out rankings.jsonl
    python scripts/score.py --cache-root path/to/cache --out rankings.jsonl --evaluate --qrels qrels.tsv

Weights are defined in `presto_search.fusion.weights`. The optional
`--evaluate` step reports nDCG@10 after rankings have been produced.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import cast

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from presto_search.fusion.arrays import top_indices  # noqa: E402
from presto_search.fusion.cache_paths import CacheLayout, FusionCacheError  # noqa: E402
from presto_search.fusion.stack import FusionInputs, compute_final_scores  # noqa: E402
from presto_search.fusion.weights import (  # noqa: E402
    DEFAULT_WEIGHTS,
    QWEN4B_REPLACEMENT_NDCG_AT_10,
    QWEN4B_REPLACEMENT_WEIGHTS,
    QWEN4B_TITLE_PROXIMITY_NDCG_AT_10,
    QWEN4B_TITLE_PROXIMITY_WEIGHTS,
    VALIDATED_NDCG_AT_10,
    FusionWeights,
)


class ScoreError(RuntimeError):
    """Raised when the fusion cache cannot be assembled into aligned score arrays."""


def _load_jsonl(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _load_score_map(path: Path, key: str) -> dict[str, list[float]]:
    scores: dict[str, list[float]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            payload = json.loads(line)
            query_id = str(payload["query_id"])
            if query_id in scores:
                raise ScoreError(
                    f"{path}:{line_number}: duplicate query_id={query_id!r}"
                )
            scores[query_id] = list(payload[key])
    return scores


def _require_matching_qids(cache_array: np.lib.npyio.NpzFile, reference: list[str], path: Path) -> None:
    if [str(q) for q in cache_array["qids"]] != reference:
        raise ScoreError(f"{path}: qids do not match the reference cache order")


def build_fusion_inputs(cache: CacheLayout) -> FusionInputs:
    """Load every cached signal and align it to one canonical query order."""

    lexical = np.load(cache.lexical_features)
    prf = np.load(cache.prf_features)
    demand_cache = np.load(cache.demand_feature)
    digit_cache = np.load(cache.digit_jaccard_feature)
    origin_cache = np.load(cache.origin_core_feature)
    qwen4b_cache = np.load(cache.qwen4b_retriever_feature)
    qwen_ranker_cache = np.load(cache.qwen_ranker_feature)
    source_cache = np.load(cache.retrieval_source_feature)
    type_detail_cache = np.load(cache.query_type_detail_feature)
    title_proximity_cache = np.load(cache.title_proximity_density_feature)

    qids = [str(q) for q in lexical["qids"]]
    if not qids or len(set(qids)) != len(qids):
        raise ScoreError(f"{cache.lexical_features}: qids must be non-empty and unique")
    for array, path in (
        (prf, cache.prf_features),
        (demand_cache, cache.demand_feature),
        (digit_cache, cache.digit_jaccard_feature),
        (origin_cache, cache.origin_core_feature),
        (qwen4b_cache, cache.qwen4b_retriever_feature),
        (qwen_ranker_cache, cache.qwen_ranker_feature),
        (source_cache, cache.retrieval_source_feature),
        (type_detail_cache, cache.query_type_detail_feature),
        (title_proximity_cache, cache.title_proximity_density_feature),
    ):
        _require_matching_qids(array, qids, path)

    rows = _load_jsonl(cache.candidates_top100)
    row_by_qid = {str(row["query_id"]): row for row in rows}
    if len(row_by_qid) != len(rows):
        raise ScoreError(f"{cache.candidates_top100}: duplicate query_id")
    missing = [qid for qid in qids if qid not in row_by_qid]
    extra = sorted(set(row_by_qid) - set(qids))
    if missing or extra:
        raise ScoreError(
            f"{cache.candidates_top100}: query IDs differ; "
            f"missing={missing[:3]}, extra={extra[:3]}"
        )
    ordered_rows = [row_by_qid[qid] for qid in qids]

    colbert_by_qid = _load_score_map(cache.bge_m3_colbert_scores, "colbert")
    bge_by_qid = _load_score_map(cache.bge_reranker_scores, "score")
    for path, score_map in (
        (cache.bge_m3_colbert_scores, colbert_by_qid),
        (cache.bge_reranker_scores, bge_by_qid),
    ):
        if set(score_map) != set(qids):
            raise ScoreError(f"{path}: query IDs do not exactly match lexical qids")

    return FusionInputs(
        query_ids=tuple(qids),
        queries=tuple(str(row["query"]) for row in ordered_rows),
        candidate_ids=tuple(
            tuple(str(item_id) for item_id in cast(list[object], row["item_ids"]))
            for row in ordered_rows
        ),
        lambdamart=np.asarray([row["lambdamart_scores"] for row in ordered_rows], dtype=np.float32),
        colbert=np.asarray([colbert_by_qid[qid] for qid in qids], dtype=np.float32),
        bge_reranker=np.asarray([bge_by_qid[qid] for qid in qids], dtype=np.float32),
        prf=np.asarray(prf["unique_prf_k30"], dtype=np.float32),
        coverage=np.asarray(lexical["query_token_coverage"], dtype=np.float32),
        phrase=np.asarray(lexical["phrase_short"], dtype=np.float32),
        bigram=np.asarray(lexical["char_bigram_coverage"], dtype=np.float32),
        demand=np.asarray(demand_cache["demand"], dtype=np.float32),
        digit_jaccard=np.asarray(digit_cache["digit_jaccard"], dtype=np.float32),
        origin_core=np.asarray(origin_cache["origin_core"], dtype=np.float32),
        qwen4b_retriever=np.asarray(qwen4b_cache["qwen4b_retriever"], dtype=np.float32),
        qwen_ranker=np.asarray(qwen_ranker_cache["qwen_ranker"], dtype=np.float32),
        dense_only_source=np.asarray(source_cache["dense_only_source"], dtype=np.float32),
        query_type_detail=np.asarray(type_detail_cache["query_type_detail"], dtype=np.float32),
        title_proximity_density=np.asarray(
            title_proximity_cache["title_proximity_density"], dtype=np.float32
        ),
    )


def _write_rankings_jsonl(path: Path, rankings: dict[str, tuple[str, ...]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for qid, product_ids in rankings.items():
            handle.write(json.dumps({"query_id": qid, "product_ids": list(product_ids)}) + "\n")
    tmp_path.replace(path)


def _evaluate(rankings: dict[str, tuple[str, ...]], qrels_path: Path, *, validated_ndcg: float) -> dict[str, object]:
    from presto_search.evaluation.metrics import has_relevant_item, ndcg_at_k
    from presto_search.evaluation.qrels import load_qrels

    qrels = load_qrels(qrels_path)
    ndcg_values: list[float] = []
    for qid, ranked in rankings.items():
        relevance = qrels.for_query(qid)
        if not has_relevant_item(relevance, minimum_relevance=1):
            continue
        ndcg_values.append(ndcg_at_k(list(ranked), relevance, 10))

    mean_ndcg = float(np.mean(ndcg_values)) if ndcg_values else 0.0
    return {
        "queries_scored": len(rankings),
        "queries_with_relevant_item": len(ndcg_values),
        "ndcg_at_10": mean_ndcg,
        "validated_ndcg_at_10": validated_ndcg,
        "delta_vs_validated": mean_ndcg - validated_ndcg,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--qrels", type=Path, default=None, help="required if --evaluate is set")
    parser.add_argument(
        "--weights",
        choices=("default", "qwen4b-replacement", "qwen4b-title-proximity"),
        default="qwen4b-title-proximity",
        help="explicit frozen fusion weight set (default: the best validated preset)",
    )
    args = parser.parse_args()

    if args.evaluate and args.qrels is None:
        parser.error("--evaluate requires --qrels")

    cache = CacheLayout.under(args.cache_root)
    try:
        cache.require_all()
        inputs = build_fusion_inputs(cache)
    except (FusionCacheError, ScoreError) as error:
        print(f"score failed: {error}", file=sys.stderr)
        return 2

    selected: tuple[FusionWeights, float]
    if args.weights == "qwen4b-title-proximity":
        selected = (QWEN4B_TITLE_PROXIMITY_WEIGHTS, QWEN4B_TITLE_PROXIMITY_NDCG_AT_10)
    elif args.weights == "qwen4b-replacement":
        selected = (QWEN4B_REPLACEMENT_WEIGHTS, QWEN4B_REPLACEMENT_NDCG_AT_10)
    else:
        selected = (DEFAULT_WEIGHTS, VALIDATED_NDCG_AT_10)
    weights, validated_ndcg = selected

    final_scores = compute_final_scores(inputs, weights)
    ranking_cols = top_indices(final_scores, final_scores.shape[1])

    rankings = {
        qid: tuple(candidate_ids[int(col)] for col in ranking_cols[row])
        for row, (qid, candidate_ids) in enumerate(zip(inputs.query_ids, inputs.candidate_ids, strict=True))
    }
    _write_rankings_jsonl(args.out, rankings)

    report: dict[str, object] = {"out": str(args.out), "query_count": len(rankings), "weights": args.weights}
    if args.evaluate:
        report["evaluation"] = _evaluate(rankings, args.qrels, validated_ndcg=validated_ndcg)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
