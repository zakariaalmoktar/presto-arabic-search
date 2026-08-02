"""Durable on-disk locations for the fusion stack's cached signal arrays.

The exact file and array schema is documented in ``docs/INPUTS.md``. Missing
files fail here before scoring instead of surfacing as a downstream KeyError.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

DEFAULT_CACHE_ROOT = Path("artifacts/fusion-stack/cache")


class FusionCacheError(FileNotFoundError):
    """Raised when a required fusion-stack cache file is missing."""


@dataclass(frozen=True, slots=True)
class CacheLayout:
    """Named, required cache files for one fusion-stack run."""

    root: Path
    candidates_top100: Path
    bge_m3_colbert_scores: Path
    bge_reranker_scores: Path
    lexical_features: Path
    prf_features: Path
    demand_feature: Path
    digit_jaccard_feature: Path
    origin_core_feature: Path
    qwen4b_retriever_feature: Path
    qwen_ranker_feature: Path
    retrieval_source_feature: Path
    query_type_detail_feature: Path
    title_proximity_density_feature: Path

    @classmethod
    def under(cls, root: Path = DEFAULT_CACHE_ROOT) -> CacheLayout:
        """Build the standard layout rooted at `root` (files need not exist yet)."""

        return cls(
            root=root,
            candidates_top100=root / "candidates_top100.jsonl",
            bge_m3_colbert_scores=root / "bge_m3_colbert_scores.jsonl",
            bge_reranker_scores=root / "bge_reranker_scores.jsonl",
            lexical_features=root / "lexical_features.npz",
            prf_features=root / "prf_features.npz",
            demand_feature=root / "demand_feature.npz",
            digit_jaccard_feature=root / "digit_jaccard_feature.npz",
            origin_core_feature=root / "origin_core_feature.npz",
            qwen4b_retriever_feature=root / "qwen4b_retriever_feature.npz",
            qwen_ranker_feature=root / "qwen_ranker_feature.npz",
            retrieval_source_feature=root / "retrieval_source_feature.npz",
            query_type_detail_feature=root / "query_type_detail_feature.npz",
            title_proximity_density_feature=root / "title_proximity_density_feature.npz",
        )

    def require_all(self) -> None:
        """Raise `FusionCacheError` naming the first missing file, if any."""

        for field in fields(self):
            if field.name == "root":
                continue
            path = getattr(self, field.name)
            if not path.is_file():
                raise FusionCacheError(
                    f"missing fusion-stack cache file {path} (field={field.name!r}); "
                    f"see docs/INPUTS.md for the cache contract under {self.root}"
                )
