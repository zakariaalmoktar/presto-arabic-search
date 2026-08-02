# Methodology

## System design

Hybrid retrieval combines TF-IDF, BM25, and the fine-tuned Qwen3-Embedding-4B
retriever over the complete product catalog. Reciprocal Rank Fusion produces a
shared Top-100 candidate pool for every downstream component.

The Qwen3-Reranker-0.6B cross-encoder scores each query-product pair in that
pool. A fixed candidate-aware fusion policy combines the Qwen outputs with
frozen BGE, ColBERT, and lightweight text-matching signals. Text matching is
used as supporting evidence rather than the primary ranking mechanism.

Candidate-level refinement uses agreement among ranking signals and similarity
between products already present in the pool. Final reranking adds a controlled
related-query consistency signal. These stages only adjust candidate order and
cannot introduce products from outside the shared Top-100 pool.

## Training and evaluation

The retriever and ranker are trained on provider-labeled data. Provider
validation selects their checkpoints using Recall@100 for the retriever and
nDCG@10 for the ranker. Final system quality is reported on the 29,014-query
internal benchmark and the Kaggle public leaderboard.

Training configurations and model identities are published in
[`configs/`](../configs/) and [`docs/MODELS.md`](MODELS.md). Input schemas for
fusion and final reranking are documented in [`docs/INPUTS.md`](INPUTS.md).
