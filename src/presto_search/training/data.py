"""Validated JSONL input format shared by retriever and ranker training."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


class TrainingInputError(ValueError):
    """Raised when a training row violates the public input contract."""


@dataclass(frozen=True, slots=True)
class TrainingExample:
    """One query with relevant products and labeled hard negatives."""

    query: str
    positives: tuple[str, ...]
    hard_negatives: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.query.strip():
            raise TrainingInputError("query must be non-empty")
        if not self.positives:
            raise TrainingInputError(f"query has no positives: {self.query!r}")
        if len(self.positives) != len(set(self.positives)):
            raise TrainingInputError(f"query has duplicate positives: {self.query!r}")
        if len(self.hard_negatives) != len(set(self.hard_negatives)):
            raise TrainingInputError(f"query has duplicate hard negatives: {self.query!r}")
        overlap = set(self.positives) & set(self.hard_negatives)
        if overlap:
            raise TrainingInputError(
                f"positive/negative overlap for query {self.query!r}: {sorted(overlap)[:3]}"
            )


def load_training_examples(path: Path) -> tuple[TrainingExample, ...]:
    """Load one JSON object per line with query, positives, and hard_negatives."""

    if not path.is_file():
        raise TrainingInputError(f"training file does not exist: {path}")
    examples: list[TrainingExample] = []
    seen_queries: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue
            try:
                payload = json.loads(raw_line)
            except json.JSONDecodeError as error:
                raise TrainingInputError(f"{path}:{line_number}: invalid JSON") from error
            if not isinstance(payload, dict):
                raise TrainingInputError(f"{path}:{line_number}: expected a JSON object")
            try:
                query = str(payload["query"])
                positives = tuple(str(value) for value in payload["positives"])
                hard_negatives = tuple(str(value) for value in payload["hard_negatives"])
            except (KeyError, TypeError) as error:
                raise TrainingInputError(
                    f"{path}:{line_number}: expected query, positives, and hard_negatives"
                ) from error
            if query in seen_queries:
                raise TrainingInputError(f"{path}:{line_number}: duplicate query {query!r}")
            seen_queries.add(query)
            examples.append(TrainingExample(query, positives, hard_negatives))
    if not examples:
        raise TrainingInputError(f"training file is empty: {path}")
    return tuple(examples)


def assert_query_disjoint(
    train: tuple[TrainingExample, ...], validation: tuple[TrainingExample, ...]
) -> None:
    """Reject query overlap between the two declared partitions."""

    overlap = {row.query for row in train} & {row.query for row in validation}
    if overlap:
        raise TrainingInputError(
            f"train and validation are not query-disjoint; example={sorted(overlap)[0]!r}"
        )
