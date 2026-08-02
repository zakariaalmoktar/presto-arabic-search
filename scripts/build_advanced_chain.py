#!/usr/bin/env python3
"""Run the final structured reranking pipeline.

    python scripts/build_advanced_chain.py \\
        --candidates path/to/candidates_top100.jsonl \\
        --start-ranking data/checkpoints/multihead-attention-0.683522-top100.jsonl.gz \\
        --semantic-attention path/to/candidate-semantic-attention-f16.npy \\
        --out rankings-advanced.jsonl

If `--semantic-attention` doesn't exist yet, pass `--catalog-embeddings` and
`--catalog-item-ids`; the candidate-similarity cache will be built once and
reused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from presto_search.advanced.attention import (  # noqa: E402
    build_or_load_attention,
    load_attention,
    propagate,
)
from presto_search.advanced.dataset import load_advanced_inputs  # noqa: E402
from presto_search.advanced.features import (  # noqa: E402
    build_intent_cluster_features,
    build_rank_coherence_features,
    build_tfidf_seeds,
    quartiles,
)
from presto_search.advanced.rankings_io import load_rankings, write_rankings  # noqa: E402
from presto_search.fusion.arrays import top_indices  # noqa: E402
from presto_search.fusion.features import _norm_text  # noqa: E402


def _rank_discount(
    ranking_map: dict[str, list[str]],
    qids: list[str],
    candidate_ids: list[list[str]],
) -> tuple[np.ndarray, np.ndarray]:
    """Turn a `{query_id: [product_ids in rank order]}` map into a dense
    `1/log2(rank+2)` discount array plus the per-row column order (needed for
    the depth-50 rerank constraint in stages 3-4)."""

    width = len(candidate_ids[0])
    base = np.zeros((len(qids), width), dtype=np.float32)
    order = np.empty((len(qids), width), dtype=np.int16)
    for row, qid in enumerate(qids):
        ranking = ranking_map[qid]
        columns = {item_id: column for column, item_id in enumerate(candidate_ids[row])}
        if len(ranking) != width or set(ranking) != set(candidate_ids[row]):
            raise RuntimeError(f"pool mismatch at qid={qid}")
        for rank, item_id in enumerate(ranking):
            column = columns[item_id]
            base[row, column] = 1.0 / np.log2(rank + 2.0)
            order[row, rank] = column
    return base, order


def _materialize(
    scores: np.ndarray, qids: list[str], candidate_ids: list[list[str]]
) -> dict[str, list[str]]:
    order = top_indices(scores, scores.shape[1])
    return {
        qid: [candidate_ids[row][int(column)] for column in order[row]]
        for row, qid in enumerate(qids)
    }


def stage_query_product_tfidf(
    *, qids, queries, candidate_ids, ranking_map, attention
) -> dict[str, list[str]]:
    """Apply rank-discounted related-query product evidence."""

    base, _order = _rank_discount(ranking_map, qids, candidate_ids)
    ranked_ids = [ranking_map[qid] for qid in qids]
    seeds = build_tfidf_seeds(queries=queries, candidate_ids=candidate_ids, ranked_ids=ranked_ids)
    seed = seeds["idf100"]
    message = propagate(attention=attention, values=seed, anchor_count=3, bandwidth=0.5)

    token_sets = [frozenset(_norm_text(q).split()) for q in queries]
    token_rows: dict[str, set[int]] = {}
    for row, tokens in enumerate(token_sets):
        for token in tokens:
            token_rows.setdefault(token, set()).add(row)
    one_token = np.asarray([len(t) == 1 for t in token_sets], dtype=bool)
    neighbor_count = np.zeros(len(qids), dtype=np.float32)
    for row, tokens in enumerate(token_sets):
        if len(tokens) == 1:
            neighbor_count[row] = sum(
                token_sets[n] > tokens for n in token_rows[next(iter(tokens))]
            )
    supported = one_token & (seed.max(axis=1) > 0.0)
    gate = supported & (quartiles(neighbor_count, supported) >= 1)
    scores = base.copy()
    scores[gate] += 0.55 * seed[gate] + 0.40 * message[gate]
    return _materialize(scores, qids, candidate_ids)


def stage_intent_residual(
    *, qids, queries, candidate_ids, ranking_map, attention
) -> dict[str, list[str]]:
    """Apply intent-clustered related-query evidence."""

    base, _order = _rank_discount(ranking_map, qids, candidate_ids)
    ranked_ids = [ranking_map[qid] for qid in qids]
    features, neighbor_count = build_intent_cluster_features(
        queries=queries, candidate_ids=candidate_ids, ranked_ids=ranked_ids
    )
    feature = features["consensus"]
    message = propagate(attention=attention, values=feature, anchor_count=3, bandwidth=0.5)

    one_token = np.asarray(
        [len(_norm_text(q).split()) == 1 for q in queries], dtype=bool
    )
    supported = one_token & (feature.max(axis=1) > 0.0)
    gate = supported & (quartiles(neighbor_count, supported) >= 2)
    scores = base.copy()
    scores[gate] += 0.10 * feature[gate] + 0.05 * message[gate]
    return _materialize(scores, qids, candidate_ids)


def stage_rank_coherence_layer1(
    *, qids, queries, candidate_ids, ranking_map, checkpoint_ranking_map, attention
) -> dict[str, list[str]]:
    """Apply first-pass agreement refinement within the current Top-50.

    `ranking_map` supplies the current order, while `checkpoint_ranking_map`
    supplies the reference ranking used to compute agreement.
    """

    base, base_order = _rank_discount(ranking_map, qids, candidate_ids)
    source_ranked_ids = [checkpoint_ranking_map[qid] for qid in qids]
    features, neighbor_count = build_rank_coherence_features(
        queries=queries, candidate_ids=candidate_ids, source_ranked_ids=source_ranked_ids
    )
    feature = features["rbo"]
    message = propagate(attention=attention, values=feature, anchor_count=3, bandwidth=0.5)

    one_token = np.asarray(
        [len(_norm_text(q).split()) == 1 for q in queries], dtype=bool
    )
    supported = one_token & (feature.max(axis=1) > 0.0)
    gate = supported & (quartiles(neighbor_count, supported) >= 1)
    depth_mask = np.zeros_like(base, dtype=bool)
    depth_mask[np.arange(len(qids))[:, None], base_order[:, :50]] = True

    scores = base.copy()
    rows = np.flatnonzero(gate)
    scores[rows] += (feature[rows] + 0.30 * message[rows]) * depth_mask[rows]
    return _materialize(scores, qids, candidate_ids)


def stage_rank_coherence_layer2(
    *, qids, queries, candidate_ids, ranking_map, attention
) -> dict[str, list[str]]:
    """Apply the final agreement refinement within the current Top-50."""

    base, base_order = _rank_discount(ranking_map, qids, candidate_ids)
    ranked_ids = [ranking_map[qid] for qid in qids]
    features, neighbor_count = build_rank_coherence_features(
        queries=queries, candidate_ids=candidate_ids, source_ranked_ids=ranked_ids
    )
    feature = features["rbo"]
    message = propagate(attention=attention, values=feature, anchor_count=3, bandwidth=0.5)

    one_token = np.asarray(
        [len(_norm_text(q).split()) == 1 for q in queries], dtype=bool
    )
    supported = one_token & (feature.max(axis=1) > 0.0)
    gate = supported & (quartiles(neighbor_count, supported) >= 1)

    depth_mask = np.zeros_like(base, dtype=bool)
    depth_mask[np.arange(len(qids))[:, None], base_order[:, :50]] = True

    scores = base.copy()
    rows = np.flatnonzero(gate)
    scores[rows] += (0.60 * feature[rows] + 0.20 * message[rows]) * depth_mask[rows]
    return _materialize(scores, qids, candidate_ids)


STAGES = (
    ("query_product_tfidf", stage_query_product_tfidf),
    ("intent_residual", stage_intent_residual),
    ("rank_coherence_layer1", stage_rank_coherence_layer1),
    ("rank_coherence_layer2", stage_rank_coherence_layer2),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_attention(
    args: argparse.Namespace,
    candidate_ids: list[list[str]],
    alignment_sha256: str,
) -> np.ndarray:
    expected_shape = (
        len(candidate_ids),
        len(candidate_ids[0]),
        len(candidate_ids[0]),
    )
    if args.semantic_attention.exists():
        return load_attention(
            path=args.semantic_attention,
            expected_shape=expected_shape,
            alignment_sha256=alignment_sha256,
        )
    if args.catalog_embeddings is None or args.catalog_item_ids is None:
        raise SystemExit(
            f"{args.semantic_attention} does not exist and --catalog-embeddings/"
            "--catalog-item-ids were not given to build it"
    )
    item_ids = [str(v) for v in json.loads(args.catalog_item_ids.read_text(encoding="utf-8"))]
    index_by_id = {item_id: index for index, item_id in enumerate(item_ids)}
    if len(index_by_id) != len(item_ids):
        raise SystemExit(f"duplicate product ID in {args.catalog_item_ids}")
    try:
        candidate_index = np.asarray(
            [[index_by_id[item_id] for item_id in row] for row in candidate_ids],
            dtype=np.int32,
        )
    except KeyError as error:
        raise SystemExit(
            f"candidate product is missing from catalog embedding IDs: {error.args[0]}"
        ) from error
    vectors = np.load(args.catalog_embeddings, mmap_mode="r")
    return build_or_load_attention(
        candidate_index=candidate_index,
        title_vectors=vectors,
        path=args.semantic_attention,
        alignment_sha256=alignment_sha256,
        backend=args.attention_backend,
    )


def _load_reproduction_manifest(
    path: Path,
    *,
    query_count: int,
    pool_width: int,
    alignment_sha256: str,
    start_ranking: Path,
    attention_path: Path,
) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    actual = {
        "query_count": query_count,
        "pool_width": pool_width,
        "candidate_alignment_sha256": alignment_sha256,
        "start_ranking_sha256": _sha256(start_ranking),
        "semantic_attention_sha256": _sha256(attention_path),
    }
    for field, value in actual.items():
        if payload.get(field) != value:
            raise RuntimeError(
                f"reproduction manifest mismatch for {field}: "
                f"found {value!r}, expected {payload.get(field)!r}"
            )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--candidates",
        type=Path,
        required=True,
        help="JSONL with query_id, query, and ordered item_ids",
    )
    parser.add_argument("--start-ranking", type=Path, required=True)
    parser.add_argument("--semantic-attention", type=Path, required=True)
    parser.add_argument("--catalog-embeddings", type=Path, default=None)
    parser.add_argument("--catalog-item-ids", type=Path, default=None)
    parser.add_argument(
        "--attention-backend",
        choices=("numpy", "torch"),
        default="numpy",
        help="backend used only when the attention cache must be built",
    )
    parser.add_argument(
        "--verify-reproduction-manifest",
        type=Path,
        default=None,
        help="strictly verify official artifact hashes and the final output",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--qrels", type=Path, default=None)
    args = parser.parse_args()

    inputs = load_advanced_inputs(args.candidates)
    qids = list(inputs.query_ids)
    queries = list(inputs.queries)
    candidate_ids = [list(row) for row in inputs.candidate_ids]

    attention = _build_attention(args, candidate_ids, inputs.alignment_sha256)
    checkpoint_ranking_map = load_rankings(args.start_ranking)
    expected_qids = set(qids)
    found_qids = set(checkpoint_ranking_map)
    if found_qids != expected_qids:
        missing = sorted(expected_qids - found_qids)
        extra = sorted(found_qids - expected_qids)
        raise RuntimeError(
            "start-ranking query IDs do not match candidates: "
            f"missing={missing[:3]}, extra={extra[:3]}"
        )
    ranking_map = checkpoint_ranking_map

    reproduction_manifest = None
    if args.verify_reproduction_manifest is not None:
        reproduction_manifest = _load_reproduction_manifest(
            args.verify_reproduction_manifest,
            query_count=len(qids),
            pool_width=len(candidate_ids[0]),
            alignment_sha256=inputs.alignment_sha256,
            start_ranking=args.start_ranking,
            attention_path=args.semantic_attention,
        )

    report: dict[str, object] = {"stages": []}
    for name, stage_fn in STAGES:
        kwargs = dict(
            qids=qids,
            queries=queries,
            candidate_ids=candidate_ids,
            ranking_map=ranking_map,
            attention=attention,
        )
        if name == "rank_coherence_layer1":
            kwargs["checkpoint_ranking_map"] = checkpoint_ranking_map
        ranking_map = stage_fn(**kwargs)
        print(f"completed stage {name}", flush=True)
        report["stages"].append({"name": name})

    write_rankings(args.out, ranking_map)
    report["out"] = str(args.out)
    report["query_count"] = len(ranking_map)
    report["candidate_alignment_sha256"] = inputs.alignment_sha256

    if reproduction_manifest is not None:
        output_sha256 = _sha256(args.out)
        expected_sha256 = reproduction_manifest.get("final_rankings_sha256")
        if output_sha256 != expected_sha256:
            raise RuntimeError(
                f"final ranking checksum mismatch: {output_sha256} != {expected_sha256}"
            )
        report["reproduction_verified"] = True
        report["final_rankings_sha256"] = output_sha256

    if args.evaluate:
        if args.qrels is None:
            parser.error("--evaluate requires --qrels")
        from presto_search.evaluation.metrics import has_relevant_item, ndcg_at_k
        from presto_search.evaluation.qrels import load_qrels

        qrels = load_qrels(args.qrels)
        values = []
        for qid, ranked in ranking_map.items():
            relevance = qrels.for_query(qid)
            if not has_relevant_item(relevance, minimum_relevance=1):
                continue
            values.append(ndcg_at_k(ranked, relevance, 10))
        report["evaluation"] = {
            "ndcg_at_10": float(np.mean(values)) if values else 0.0,
            "queries_scored": len(values),
        }

    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
