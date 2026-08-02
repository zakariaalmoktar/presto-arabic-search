"""Minimal training-label contract needed by the fusion feature builders.

Trimmed from prestoai's `data/training/contracts.py`: only the
`PositivePair` dataclass that `fusion.features` needs, without the parquet
loaders / provider-pipeline machinery this package doesn't use.
"""

from __future__ import annotations

from dataclasses import dataclass

_MAX_TEXT_LENGTH = 2000


class TrainingDataError(ValueError):
    """Raised when training data violates its schema contract."""


def _validate_text(field: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise TrainingDataError(f"{field} must be a non-empty string")
    if len(value) > _MAX_TEXT_LENGTH:
        raise TrainingDataError(f"{field} exceeds {_MAX_TEXT_LENGTH} characters")


@dataclass(frozen=True, order=True, slots=True)
class PositivePair:
    """A query and one product text labelled relevant."""

    query: str
    positive_product: str

    def __post_init__(self) -> None:
        _validate_text("query", self.query)
        _validate_text("positive_product", self.positive_product)
