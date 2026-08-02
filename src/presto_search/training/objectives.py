"""False-negative-aware multi-positive contrastive objective."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence

_ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_EASTERN_ARABIC = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")
_PUNCTUATION = re.compile(r"[^\w\s]+", re.UNICODE)
_SPACES = re.compile(r"\s+")
_UNIT_SPACING = re.compile(r"\s*(mm|cm|m|kg|g|ml|l|oz|inch|in)\b", re.IGNORECASE)


class ContrastiveLossError(ValueError):
    """Raised when a contrastive batch violates its declared contract."""


def identity_key(text: str) -> str:
    """Normalize only equivalence-level surface differences used for masking."""

    value = unicodedata.normalize("NFKC", text)
    value = value.translate(_ARABIC_INDIC).translate(_EASTERN_ARABIC).casefold()
    value = _PUNCTUATION.sub(" ", value)
    value = _UNIT_SPACING.sub(r"\1", value)
    return _SPACES.sub(" ", value).strip()


def multi_positive_infonce_loss(
    query_embeddings: object,
    candidate_embeddings: object,
    *,
    candidate_names: Sequence[str],
    positive_indices: Sequence[Sequence[int]],
    known_positive_keys: Mapping[str, frozenset[str]],
    queries: Sequence[str],
    temperature: float,
) -> object:
    """Compute multi-positive InfoNCE while masking equivalent known positives."""

    import torch
    from torch.nn import functional

    if temperature <= 0.0:
        raise ContrastiveLossError("temperature must be positive")
    if query_embeddings.ndim != 2 or candidate_embeddings.ndim != 2:
        raise ContrastiveLossError("embedding tensors must be two-dimensional")
    if len(queries) != query_embeddings.shape[0]:
        raise ContrastiveLossError("queries must align with query embeddings")
    if len(candidate_names) != candidate_embeddings.shape[0]:
        raise ContrastiveLossError("candidate names must align with candidate embeddings")
    if len(positive_indices) != len(queries):
        raise ContrastiveLossError("positive indices must align with queries")

    query_vectors = functional.normalize(query_embeddings, p=2, dim=1)
    candidate_vectors = functional.normalize(candidate_embeddings, p=2, dim=1)
    similarities = query_vectors @ candidate_vectors.transpose(0, 1) / temperature
    losses = []
    for row_index, (query, indices) in enumerate(zip(queries, positive_indices, strict=True)):
        if query not in known_positive_keys:
            raise ContrastiveLossError(f"missing known positives for query {query!r}")
        selected = tuple(int(index) for index in indices)
        if not selected:
            raise ContrastiveLossError(f"query has no sampled positive: {query!r}")
        if any(index < 0 or index >= len(candidate_names) for index in selected):
            raise ContrastiveLossError("positive index is outside the candidate batch")
        allowed = torch.tensor(
            [
                index in selected or identity_key(name) not in known_positive_keys[query]
                for index, name in enumerate(candidate_names)
            ],
            dtype=torch.bool,
            device=similarities.device,
        )
        losses.append(
            torch.logsumexp(similarities[row_index, allowed], dim=0)
            - torch.logsumexp(similarities[row_index, list(selected)], dim=0)
        )
    return torch.stack(losses).mean()
