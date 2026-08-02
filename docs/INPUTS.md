# Input contracts

This document describes the external inputs and cache schemas required by the
released ranking pipeline.

## Final reranking inputs

The advanced chain is independent of the core fusion arrays. It needs:

1. A candidate JSONL passed as `--candidates`. Every line is:

   ```json
   {"query_id":"10","query":"شاحن","item_ids":["P_000001","P_000002"]}
   ```

   Query IDs must be unique. `query` must be non-empty. Every row must contain
   the same positive number of unique product IDs. Row order and product order
   are part of the attention-cache alignment contract.

2. A starting-ranking JSONL (plain or `.gz`) passed as `--start-ranking`:

   ```json
   {"query_id":"10","product_ids":["P_000002","P_000001"]}
   ```

   It must contain exactly the same queries and product pool per query as the
   candidate JSONL.

3. Either an existing `--semantic-attention` `.npy` plus its adjacent
   `.manifest.json`, or both inputs needed to build them:

   - `--catalog-embeddings`: a 2-D `.npy` matrix of L2-normalized vectors.
   - `--catalog-item-ids`: a JSON list mapping embedding rows to product IDs.

The attention manifest binds the tensor to a SHA256 fingerprint of the exact
query-row and candidate-column order. Reusing a same-shaped cache after
shuffling either axis fails loudly.

## Core fusion cache

`scripts/score.py --cache-root DIR` expects these files under `DIR`. Let `N`
be the query count and `K` the fixed candidate-pool width.

| File | Required fields |
|---|---|
| `candidates_top100.jsonl` | `query_id`, `query`, `item_ids[K]`, `lambdamart_scores[K]` |
| `bge_m3_colbert_scores.jsonl` | `query_id`, `colbert[K]` |
| `bge_reranker_scores.jsonl` | `query_id`, `score[K]` |
| `lexical_features.npz` | `qids[N]`, `query_token_coverage[N,K]`, `phrase_short[N,K]`, `char_bigram_coverage[N,K]` |
| `prf_features.npz` | `qids[N]`, `unique_prf_k30[N,K]` |
| `demand_feature.npz` | `qids[N]`, `demand[N,K]` |
| `digit_jaccard_feature.npz` | `qids[N]`, `digit_jaccard[N,K]` |
| `origin_core_feature.npz` | `qids[N]`, `origin_core[N,K]` |
| `qwen4b_retriever_feature.npz` | `qids[N]`, `qwen4b_retriever[N,K]` |
| `qwen_ranker_feature.npz` | `qids[N]`, `qwen_ranker[N,K]` |
| `retrieval_source_feature.npz` | `qids[N]`, `dense_only_source[N,K]` |
| `query_type_detail_feature.npz` | `qids[N]`, `query_type_detail[N,K]` |
| `title_proximity_density_feature.npz` | `qids[N]`, `title_proximity_density[N,K]` |

All qid sets must match exactly, candidate rows must be rectangular, and all
score arrays must have shape `(N, K)`. `scripts/build_title_proximity_cache.py`
can build the last file once the other core inputs and a catalog JSONL with
`item_id`/`name` fields exist. This extraction does not contain the upstream
retriever/ranker pipeline that creates the remaining files.

## Official reproduction manifest

`data/checkpoints/reproduction-manifest.json` records the exact candidate
alignment, starting checkpoint, semantic-attention tensor, final ranking,
internal metric, and public Kaggle metric used for the reported best result.
Pass it through `--verify-reproduction-manifest` to turn every hash mismatch
into an error. The manifest does not replace the externally licensed inputs.
