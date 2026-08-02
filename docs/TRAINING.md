# Model training

## Environment

The released retriever and ranker were trained on one RunPod NVIDIA A40 with
48 GB VRAM and 50 GB system RAM. The training recipes use bfloat16 and
attention-only LoRA, so neither model requires full-parameter fine-tuning.

```bash
python -m pip install -e ".[training,dev]"
```

## Input format

Both training commands accept UTF-8 JSONL with one unique query per line:

```json
{"query":"قهوة عربية","positives":["قهوة عربية محمصة 500 جرام"],"hard_negatives":["قهوة سريعة الذوبان 200 جرام"]}
```

Required fields:

| Field | Type | Constraint |
|---|---|---|
| `query` | string | non-empty and unique within a file |
| `positives` | list of strings | at least one unique product title |
| `hard_negatives` | list of strings | unique and disjoint from positives |

Ranker training additionally requires at least one hard negative for every
query. Training and validation files must be query-disjoint.

## Dense retriever

```bash
python scripts/train_retriever.py \
    --config configs/retriever.yaml \
    --train-data data/train.jsonl \
    --output-dir runs/retriever
```

Each batch samples up to four positives and four hard negatives per query.
The multi-positive InfoNCE denominator masks catalog titles that are known
positives for the same query after conservative Unicode, digit, punctuation,
unit-spacing, and whitespace normalization. This prevents equivalent product
surfaces from being treated as negatives while preserving the original model
text.

The public adapter corresponds to `checkpoint-2000`. The recipe retains the
original 4,000-step ceiling and writes intermediate checkpoints every 500
steps.

## Cross-encoder ranker

```bash
python scripts/train_ranker.py \
    --config configs/ranker.yaml \
    --train-data data/train.jsonl \
    --validation-data data/provider-validation.jsonl \
    --output-dir runs/ranker
```

Lists contain up to four positive and four negative product titles. The
cross-encoder is optimized with listwise LambdaLoss and keeps the checkpoint
with the strongest validation nDCG@10. The released adapter is
`checkpoint-1235`.

## Frozen optimization contracts

| Setting | Retriever | Ranker |
|---|---:|---:|
| Base model | Qwen3-Embedding-4B | Qwen3-Reranker-0.6B |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 | 16 / 32 / 0.05 |
| LoRA targets | q/k/v/o projections | q/k/v/o projections |
| Effective batch | 64 queries | 64 lists |
| Learning rate | 2e-5 | 2e-5 |
| Precision | bfloat16 | bfloat16 |
| Objective | multi-positive InfoNCE | listwise LambdaLoss |

The configuration files are the machine-readable source of truth for the
full hyperparameter set and pinned upstream model revisions.
