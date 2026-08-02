#!/usr/bin/env python3
"""Build a small, fully synthetic cache so the whole pipeline runs with zero
external setup -- no real retriever/ranker models, no competition data, no
download. It provides a deterministic end-to-end functional example. The
synthetic inputs are not intended to reproduce benchmark results.

    python scripts/build_demo_cache.py --out data/demo
    python scripts/score.py --cache-root data/demo --out /tmp/demo_rankings.jsonl --weights qwen4b-title-proximity
    python scripts/build_advanced_chain.py --candidates data/demo/candidates_top100.jsonl \
        --start-ranking data/demo/start_ranking.jsonl \
        --semantic-attention data/demo/semantic_attention.npy \
        --catalog-embeddings data/demo/catalog_emb.npy \
        --catalog-item-ids data/demo/catalog_item_ids.json \
        --out /tmp/demo_advanced_rankings.jsonl

Every array is seeded (`--seed`, default 0) so this is itself reproducible.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from presto_search.fusion.arrays import top_indices  # noqa: E402
from presto_search.fusion.cache_paths import CacheLayout  # noqa: E402

# A tiny synthetic catalog: base nouns x brands x modifiers. Real Arabic
# words, but a made-up mini-catalog -- not competition data.
_NOUNS = ["شاحن", "سماعة", "حذاء", "قميص", "حقيبة"]
_BRANDS = ["اوريجن", "زد-تك", "نوفا", "بلو-وايف"]
_MODIFIERS = ["سريع", "لاسلكي", "ازرق", "رياضي", "جلد", "خفيف"]


def _build_catalog(rng: np.random.Generator) -> dict[str, str]:
    catalog: dict[str, str] = {}
    index = 0
    for noun in _NOUNS:
        for brand in _BRANDS:
            # Each noun and brand pair gets a few modifier variants.
            for modifiers in ([], [_MODIFIERS[0]], [_MODIFIERS[1]], [_MODIFIERS[2]]):
                index += 1
                item_id = f"D_{index:05d}"
                name = " ".join([brand, noun, *modifiers])
                catalog[item_id] = name
    return catalog


def _build_queries(catalog: dict[str, str], rng: np.random.Generator) -> list[str]:
    # Include both broad and more-specific related queries.
    queries = list(_NOUNS)
    for noun in _NOUNS:
        for modifier in _MODIFIERS[:3]:
            queries.append(f"{noun} {modifier}")
    return queries


def _candidate_pool(query: str, catalog: dict[str, str], pool_size: int, rng: np.random.Generator) -> list[str]:
    tokens = query.split()
    matches = [item_id for item_id, name in catalog.items() if all(t in name for t in tokens)]
    rest = [item_id for item_id in catalog if item_id not in matches]
    rng.shuffle(matches)
    rng.shuffle(rest)
    pool = (matches + rest)[:pool_size]
    rng.shuffle(pool)
    return pool


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="demo cache root, e.g. data/demo")
    parser.add_argument("--pool-size", type=int, default=20)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cache = CacheLayout.under(out)

    catalog = _build_catalog(rng)
    queries = _build_queries(catalog, rng)
    qids = [str(i) for i in range(1, len(queries) + 1)]

    corpus_path = out / "corpus.jsonl"
    with corpus_path.open("w", encoding="utf-8") as handle:
        for item_id, name in catalog.items():
            handle.write(json.dumps({"item_id": item_id, "name": name}, ensure_ascii=False) + "\n")

    candidate_ids: list[list[str]] = []
    with cache.candidates_top100.open("w", encoding="utf-8") as handle:
        for qid, query in zip(qids, queries, strict=True):
            pool = _candidate_pool(query, catalog, args.pool_size, rng)
            candidate_ids.append(pool)
            lambdamart_scores = sorted(rng.normal(size=len(pool)).tolist(), reverse=True)
            handle.write(
                json.dumps(
                    {
                        "query_id": qid,
                        "query": query,
                        "item_ids": pool,
                        "lambdamart_scores": lambdamart_scores,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    pool_width = args.pool_size
    n = len(qids)

    def _write_score_jsonl(path: Path, key: str) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for qid, pool in zip(qids, candidate_ids, strict=True):
                handle.write(
                    json.dumps({"query_id": qid, key: rng.normal(size=len(pool)).tolist()}, ensure_ascii=False)
                    + "\n"
                )

    _write_score_jsonl(cache.bge_m3_colbert_scores, "colbert")
    _write_score_jsonl(cache.bge_reranker_scores, "score")

    def _write_feature_npz(path: Path, key: str, *, nonneg: bool = False) -> None:
        values = rng.random((n, pool_width)) if nonneg else rng.normal(size=(n, pool_width))
        np.savez(path, qids=np.asarray(qids), **{key: values.astype(np.float32)})

    np.savez(
        cache.lexical_features,
        qids=np.asarray(qids),
        query_token_coverage=rng.random((n, pool_width)).astype(np.float32),
        phrase_short=rng.random((n, pool_width)).astype(np.float32),
        char_bigram_coverage=rng.random((n, pool_width)).astype(np.float32),
    )
    _write_feature_npz(cache.prf_features, "unique_prf_k30", nonneg=True)
    _write_feature_npz(cache.demand_feature, "demand", nonneg=True)
    _write_feature_npz(cache.digit_jaccard_feature, "digit_jaccard", nonneg=True)
    _write_feature_npz(cache.origin_core_feature, "origin_core", nonneg=True)
    _write_feature_npz(cache.qwen4b_retriever_feature, "qwen4b_retriever")
    _write_feature_npz(cache.qwen_ranker_feature, "qwen_ranker")
    _write_feature_npz(cache.retrieval_source_feature, "dense_only_source", nonneg=True)
    _write_feature_npz(cache.query_type_detail_feature, "query_type_detail", nonneg=True)

    # title_proximity_density_feature reduces catalog titles to a fixed
    # 256-d SVD space (see presto_search.fusion.features), which needs more
    # character-n-gram vocabulary than this tiny demo catalog has. A real
    # catalog (thousands of distinct titles) clears that bar trivially --
    # run scripts/build_title_proximity_cache.py against one to build the
    # real feature. Here, zero it out (a documented no-op, not a hidden
    # shortcut): compute_final_scores weights it, but 0 contributes 0.
    np.savez(
        cache.title_proximity_density_feature,
        qids=np.asarray(qids),
        title_proximity_density=np.zeros((n, pool_width), dtype=np.float32),
    )

    print("building catalog embeddings + a starting ranking for the advanced chain ...", flush=True)
    item_ids = list(catalog)
    vectors = rng.normal(size=(len(item_ids), args.embedding_dim)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    np.save(out / "catalog_emb.npy", vectors)
    (out / "catalog_item_ids.json").write_text(json.dumps(item_ids, ensure_ascii=False), encoding="utf-8")

    # A starting ranking for build_advanced_chain.py's --start-ranking:
    # candidates ordered by the same synthetic lambdamart_scores written
    # above (any frozen ranking works as a starting point; the real
    # checkpoint is a specific one -- see docs/RESULTS.md).
    start_path = out / "start_ranking.jsonl"
    with cache.candidates_top100.open(encoding="utf-8") as handle, start_path.open(
        "w", encoding="utf-8"
    ) as out_handle:
        for line in handle:
            row = json.loads(line)
            scores = np.asarray(row["lambdamart_scores"], dtype=np.float32)
            order = top_indices(scores[None, :], len(scores))[0]
            ranked = [row["item_ids"][int(c)] for c in order]
            out_handle.write(
                json.dumps({"query_id": row["query_id"], "product_ids": ranked}, ensure_ascii=False) + "\n"
            )

    print(f"demo cache ready at {out} ({n} queries, {len(catalog)} catalog items)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
