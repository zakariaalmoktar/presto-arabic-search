"""Immutable weight presets for candidate-aware fusion."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LexicalWeights:
    """Weights combining the base LambdaMART score with lexical-overlap features."""

    prf: float
    coverage: float
    phrase: float
    bigram: float


@dataclass(frozen=True, slots=True)
class BreadthBasisWeights:
    """Weights for the auxiliary cascade score whose top-N pooling defines `breadth`.

    This is a *separate* blend from `LexicalWeights` -- it exists only to rank
    candidates for the top-`pool_depth` popularity count that
    `features.breadth_feature` consumes, and was tuned independently.
    """

    colbert: float
    prf: float
    coverage: float
    phrase: float
    bigram: float
    pool_depth: int


@dataclass(frozen=True, slots=True)
class FusionWeights:
    """Full three-stage fusion weight set."""

    lexical: LexicalWeights
    breadth_basis: BreadthBasisWeights
    breadth: float
    demand: float
    bge: float
    colbert: float
    lm_agree_boost: float
    digit: float
    prf_agree_boost: float
    phrase_agree_boost: float
    bigram_agree_boost: float
    origin_core: float
    qwen4b_retriever: float
    qwen_ranker: float
    dense_only_penalty: float
    query_type_detail: float
    title_proximity_density: float


# lexical = lm + prf*prf + coverage*coverage + phrase*phrase + bigram*bigram
_LEXICAL = LexicalWeights(prf=2.5, coverage=4.0, phrase=0.75, bigram=1.25)

# original_score (breadth ranking basis) =
#   lm + colbert*colbert_mm + prf*prf + coverage*coverage + phrase*phrase + bigram*bigram
# top-`pool_depth` candidates per query are pooled across queries to form the
# breadth popularity count.
_BREADTH_BASIS = BreadthBasisWeights(
    colbert=0.5, prf=1.5, coverage=7.5, phrase=0.5, bigram=0.75, pool_depth=22
)

# Agreement weights condition supporting signals on agreement between their
# top-ranked candidates. Retriever and ranker channels use the released Qwen
# checkpoints documented in `docs/MODELS.md`.
DEFAULT_WEIGHTS = FusionWeights(
    lexical=_LEXICAL,
    breadth_basis=_BREADTH_BASIS,
    breadth=0.75,
    demand=10.0,
    bge=0.75,
    colbert=0.25,
    lm_agree_boost=2.0,
    digit=0.5,
    prf_agree_boost=1.0,
    phrase_agree_boost=1.0,
    bigram_agree_boost=0.5,
    origin_core=0.75,
    qwen4b_retriever=0.45,
    qwen_ranker=1.55,
    dense_only_penalty=0.0,
    query_type_detail=0.0,
    title_proximity_density=0.0,
)

# Reference score associated with the default preset.
VALIDATED_NDCG_AT_10 = 0.6642722904639917


# Preset for the Qwen3-Embedding-4B candidate pool.
QWEN4B_REPLACEMENT_WEIGHTS = FusionWeights(
    lexical=LexicalWeights(prf=2.5, coverage=5.0, phrase=1.0, bigram=1.25),
    breadth_basis=BreadthBasisWeights(
        colbert=0.0,
        prf=1.5,
        coverage=7.5,
        phrase=0.5,
        bigram=0.75,
        pool_depth=22,
    ),
    breadth=1.25,
    demand=5.0,
    bge=0.1,
    colbert=0.05,
    lm_agree_boost=2.0,
    digit=1.0,
    prf_agree_boost=1.25,
    phrase_agree_boost=1.0,
    bigram_agree_boost=0.5,
    origin_core=1.0,
    qwen4b_retriever=0.2,
    qwen_ranker=1.8,
    dense_only_penalty=1.0,
    query_type_detail=8.0,
    title_proximity_density=0.0,
)

# Reference score associated with the Qwen replacement preset.
QWEN4B_REPLACEMENT_NDCG_AT_10 = 0.6685830950737

# Qwen replacement preset with title-similarity density support.
QWEN4B_TITLE_PROXIMITY_WEIGHTS = FusionWeights(
    lexical=LexicalWeights(prf=2.5, coverage=5.0, phrase=1.0, bigram=1.25),
    breadth_basis=BreadthBasisWeights(
        colbert=0.0,
        prf=1.5,
        coverage=7.5,
        phrase=0.5,
        bigram=0.75,
        pool_depth=22,
    ),
    breadth=1.25,
    demand=5.0,
    bge=0.1,
    colbert=0.05,
    lm_agree_boost=2.0,
    digit=1.0,
    prf_agree_boost=1.25,
    phrase_agree_boost=1.0,
    bigram_agree_boost=0.5,
    origin_core=1.0,
    qwen4b_retriever=0.2,
    qwen_ranker=1.8,
    dense_only_penalty=1.0,
    query_type_detail=8.0,
    title_proximity_density=7.0,
)

QWEN4B_TITLE_PROXIMITY_NDCG_AT_10 = 0.6729913603363986
