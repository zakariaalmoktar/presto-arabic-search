---
language:
- ar
- en
license: apache-2.0
library_name: sentence-transformers
pipeline_tag: text-ranking
base_model: Qwen/Qwen3-Reranker-0.6B
tags:
- peft
- lora
- reranker
- ecommerce
- arabic
---

# Presto Qwen3 Reranker 0.6B — Arabic E-Commerce

LoRA adapter for cross-encoder ranking of Arabic and mixed-language product
titles. The adapter is fine-tuned from `Qwen/Qwen3-Reranker-0.6B` with
listwise LambdaLoss.

## Model details

| Property | Value |
|---|---|
| Base model | `Qwen/Qwen3-Reranker-0.6B` |
| Base revision | `e61197ed45024b0ed8a2d74b80b4d909f1255473` |
| Released checkpoint | `checkpoint-1235` |
| Adapter | LoRA r=16, alpha=32, dropout=0.05 |
| Target modules | q/k/v/o attention projections |
| Maximum sequence length | 256 tokens |
| Training objective | listwise LambdaLoss |
| Training hardware | Single NVIDIA A40, 48 GB VRAM |

## Usage

```python
import torch.nn as nn
from sentence_transformers import CrossEncoder

model = CrossEncoder(
    "ZakariaAlMoktar/presto-qwen3-reranker-0.6b-arabic-ecommerce",
    activation_fn=nn.Identity(),
    device="cuda",
)

pairs = [
    ("قهوة عربية", "قهوة عربية محمصة 500 جرام"),
    ("قهوة عربية", "شاحن هاتف سريع"),
]
scores = model.predict(pairs)
```

The model returns raw cross-encoder scores. Calibrate scores within each query
when combining them with retrieval or lexical channels.

## Training

Each list contains up to four relevant products and four labeled hard
negatives. The released `checkpoint-1235` was selected on provider validation.
The complete training recipe is available in the
[Presto Arabic Search repository](https://github.com/zakariaalmoktar/presto-arabic-search).

## Intended use

The adapter is designed to rerank a bounded candidate set. It is not a
full-catalog retriever and should be applied after candidate generation.

## Limitations

The score is uncalibrated and is most useful as one relevance signal inside a
multi-signal ranking system. Performance may shift on catalogs whose language,
taxonomy, or title style differs from the training domain.

## License

Apache-2.0. The adapter requires the Apache-2.0 Qwen base model.
