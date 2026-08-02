# Released models

## Model index

| Role | Adapter | Base model | Frozen checkpoint |
|---|---|---|---|
| Dense retrieval | [`ZakariaAlMoktar/presto-qwen3-embedding-4b-arabic-ecommerce`](https://huggingface.co/ZakariaAlMoktar/presto-qwen3-embedding-4b-arabic-ecommerce) | `Qwen/Qwen3-Embedding-4B@5cf2132abc99cad020ac570b19d031efec650f2b` | `checkpoint-2000` |
| Cross-encoder ranking | [`ZakariaAlMoktar/presto-qwen3-reranker-0.6b-arabic-ecommerce`](https://huggingface.co/ZakariaAlMoktar/presto-qwen3-reranker-0.6b-arabic-ecommerce) | `Qwen/Qwen3-Reranker-0.6B@e61197ed45024b0ed8a2d74b80b4d909f1255473` | `checkpoint-1235` |

Both releases contain LoRA adapter weights rather than duplicated base-model
weights. This keeps downloads small and preserves the base model's upstream
identity and license.

## Retriever loading

```python
import torch
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "ZakariaAlMoktar/presto-qwen3-embedding-4b-arabic-ecommerce",
    device="cuda",
    model_kwargs={"dtype": torch.bfloat16},
)

query = (
    "Instruct: Given an Arabic or mixed-language e-commerce search query, "
    "retrieve all catalog products that match the requested product type, "
    "brand, model, variant, attributes, and constraints.\n"
    "Query: شاحن ايفون سريع"
)
query_vector = model.encode([query], normalize_embeddings=True)
product_vectors = model.encode(
    ["شاحن ايفون USB-C بقدرة 20 واط", "غطاء هاتف سامسونج"],
    normalize_embeddings=True,
)
scores = query_vector @ product_vectors.T
```

The retrieval instruction is applied to queries only. Product titles are
encoded without the instruction prefix.

## Ranker loading

```python
import torch.nn as nn
from sentence_transformers import CrossEncoder

model = CrossEncoder(
    "ZakariaAlMoktar/presto-qwen3-reranker-0.6b-arabic-ecommerce",
    activation_fn=nn.Identity(),
    device="cuda",
)

pairs = [
    ("شاحن ايفون سريع", "شاحن ايفون USB-C بقدرة 20 واط"),
    ("شاحن ايفون سريع", "غطاء هاتف سامسونج"),
]
scores = model.predict(pairs)
```

The ranker returns raw scores. Normalize or calibrate them within each query
before combining them with other retrieval signals.

## Provenance

The two adapters were trained on provider-labeled Arabic e-commerce
query-product pairs. Training used a single RunPod NVIDIA A40 with 48 GB VRAM
and 50 GB system RAM. Exact recipes are stored in
[`configs/retriever.yaml`](../configs/retriever.yaml) and
[`configs/ranker.yaml`](../configs/ranker.yaml).

The original private run stores are intentionally retained as archival
provenance. The public repositories contain only the selected adapters and
the minimal configuration needed to load them.
