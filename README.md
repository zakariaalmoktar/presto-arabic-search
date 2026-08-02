# Presto Arabic Search

[![License: MIT](https://img.shields.io/badge/Code-MIT-0b7285.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Tests](https://github.com/zakariaalmoktar/presto-arabic-search/actions/workflows/tests.yml/badge.svg)](https://github.com/zakariaalmoktar/presto-arabic-search/actions/workflows/tests.yml)

An open Arabic e-commerce search system combining neural retrieval, listwise
reranking, candidate-aware fusion, and structured ranking refinement.

The system reached **0.685417 nDCG@10** on the 29,014-query internal evaluation
and **0.68455** on the Kaggle public leaderboard. Training and full-catalog
inference were completed on a single **RunPod NVIDIA A40 with 48 GB VRAM and
50 GB system RAM**; no distributed or multi-GPU training was used.

## System overview

```mermaid
flowchart LR
    Q[Query] --> H[Hybrid retrieval]
    H --> P[Top-100 candidates]
    P --> R[Qwen cross-encoder]
    P --> X[Frozen semantic and text support]
    R --> F[Candidate-aware fusion]
    X --> F
    F --> S[Final reranking]
    S --> O[Top-10 products]
```

The neural components are fine-tuned independently:

- **Retriever:** Qwen3-Embedding-4B with attention-only LoRA and a
  false-negative-aware multi-positive InfoNCE objective.
- **Ranker:** Qwen3-Reranker-0.6B with attention-only LoRA and listwise
  LambdaLoss optimized for nDCG.

Hybrid retrieval combines TF-IDF, BM25, and dense retrieval over the complete
107,041-product catalog. The resulting Top-100 pool is reranked through a fixed
fusion policy that combines the Qwen outputs with frozen BGE, ColBERT, and
lightweight text-matching signals. Candidate-level and query-relational
refinement then produce the final Top-10 without expanding the pool.

## Open models

The released weights are compact LoRA adapters. Their Apache-2.0 Qwen base
models are downloaded automatically at load time.

| Component | Base model | Released adapter | Training objective |
|---|---|---|---|
| Dense retriever | [Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B) | [presto-qwen3-embedding-4b-arabic-ecommerce](https://huggingface.co/ZakariaAlMoktar/presto-qwen3-embedding-4b-arabic-ecommerce) | Multi-positive InfoNCE |
| Cross-encoder ranker | [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | [presto-qwen3-reranker-0.6b-arabic-ecommerce](https://huggingface.co/ZakariaAlMoktar/presto-qwen3-reranker-0.6b-arabic-ecommerce) | Listwise LambdaLoss |

Exact revisions, prompts, hyperparameters, and released checkpoint identities
are pinned in [`configs/`](configs/) and documented in
[`docs/MODELS.md`](docs/MODELS.md).

## Results

| Final system | Internal nDCG@10 | Kaggle public |
|---|---:|---:|
| **Final submitted reranking** | **0.685417** | **0.68455** |

Released artifact identities are stored in
[`data/checkpoints/reproduction-manifest.json`](data/checkpoints/reproduction-manifest.json).

Methodology and evaluation metrics are available in
[`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) and
[`docs/RESULTS.md`](docs/RESULTS.md).

## Installation

Core ranking and the synthetic demo require Python 3.11 or newer:

```bash
git clone https://github.com/zakariaalmoktar/presto-arabic-search.git
cd presto-arabic-search
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[title-proximity,dev]"
```

Install the neural training dependencies only when training the released
models:

```bash
python -m pip install -e ".[training,dev]"
```

GPU candidate-attention construction is optional:

```bash
python -m pip install -e ".[attention-gpu]"
```

## Zero-setup demo

The demo creates a small synthetic Arabic catalog, builds every required
cache, runs fusion, and executes the structured refinement chain:

```bash
python scripts/build_demo_cache.py --out data/demo

python scripts/score.py \
    --cache-root data/demo \
    --out /tmp/presto-demo-ranking.jsonl

python scripts/build_advanced_chain.py \
    --candidates data/demo/candidates_top100.jsonl \
    --start-ranking data/demo/start_ranking.jsonl \
    --semantic-attention data/demo/semantic_attention.npy \
    --catalog-embeddings data/demo/catalog_emb.npy \
    --catalog-item-ids data/demo/catalog_item_ids.json \
    --out /tmp/presto-demo-refined.jsonl
```

The synthetic scores are not competition measurements; the demo verifies the
installation, schemas, and end-to-end control flow without requiring private
data or a GPU.

## Training

Training uses one JSON object per query:

```json
{"query":"شاحن ايفون","positives":["شاحن ايفون سريع 20 واط"],"hard_negatives":["شاحن سامسونج 25 واط"]}
```

Train the dense retriever:

```bash
python scripts/train_retriever.py \
    --config configs/retriever.yaml \
    --train-data path/to/train.jsonl \
    --output-dir runs/retriever
```

Train the cross-encoder ranker:

```bash
python scripts/train_ranker.py \
    --config configs/ranker.yaml \
    --train-data path/to/train.jsonl \
    --validation-data path/to/provider-validation.jsonl \
    --output-dir runs/ranker
```

The loaders reject empty lists, duplicates, positive-negative overlap, and
query overlap between training and validation. Full details are in
[`docs/TRAINING.md`](docs/TRAINING.md).

## Ranking with real inputs

The fusion entry point consumes a rectangular Top-100 candidate pool and its
aligned score arrays:

```bash
python scripts/build_title_proximity_cache.py \
    --cache-root path/to/cache \
    --corpus path/to/catalog.jsonl

python scripts/score.py \
    --cache-root path/to/cache \
    --out rankings.jsonl
```

Run the final structured refinement from the released starting checkpoint:

```bash
python scripts/build_advanced_chain.py \
    --candidates path/to/cache/candidates_top100.jsonl \
    --start-ranking data/checkpoints/multihead-attention-0.683522-top100.jsonl.gz \
    --semantic-attention path/to/candidate-semantic-attention-f16.npy \
    --catalog-embeddings path/to/catalog-embeddings.npy \
    --catalog-item-ids path/to/catalog-item-ids.json \
    --attention-backend torch \
    --verify-reproduction-manifest data/checkpoints/reproduction-manifest.json \
    --out rankings-advanced.jsonl

python scripts/build_submission.py \
    --rankings rankings-advanced.jsonl \
    --query-ids test_queries.csv \
    --out submission.csv
```

The complete cache schema and alignment requirements are defined in
[`docs/INPUTS.md`](docs/INPUTS.md).

## Repository layout

```text
configs/                    Frozen retriever and ranker recipes
data/checkpoints/           Reproduction checkpoint and manifest
docs/                       Methodology, models, inputs, training, and results
model_cards/                Hugging Face release cards
scripts/
  train_retriever.py        Qwen3-Embedding-4B LoRA training
  train_ranker.py           Qwen3-Reranker-0.6B LambdaLoss training
  score.py                  Candidate fusion
  build_advanced_chain.py   Four-stage ranking refinement
src/presto_search/
  training/                 Public data and objective contracts
  fusion/                   Candidate-aware feature fusion
  advanced/                 Final structured reranking
  evaluation/               nDCG@10 implementation
tests/                      Unit, invariance, and end-to-end tests
```

## Reproducibility boundary

This repository includes the model-training objectives and recipes, released
LoRA adapters, fusion implementation, frozen 0.683522 Top-100 checkpoint, and
all four final refinement stages. Competition catalog text, queries, provider
labels, and large intermediate score caches are not redistributed. Users can
train on data following the public JSONL contract or apply the released models
to their own catalog.

## Citation

```bibtex
@software{almoktar2026presto,
  author  = {Zakaria Al Moktar},
  title   = {Presto Arabic Search: Neural Retrieval and Structured Refinement for Arabic E-Commerce},
  year    = {2026},
  url     = {https://github.com/zakariaalmoktar/presto-arabic-search}
}
```

## License

The source code is released under the [MIT License](LICENSE). The released
LoRA adapters are distributed under Apache-2.0 and require their corresponding
Qwen base models, which are also Apache-2.0. Dataset and competition materials
remain subject to their original terms.
