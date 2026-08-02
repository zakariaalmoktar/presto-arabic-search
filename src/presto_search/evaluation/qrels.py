"""Strict evaluator-only loading for graded relevance judgments."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from presto_search.identifiers import is_product_id, is_query_id

_QRELS_HEADER = ("query_id", "iter", "item_id", "relevance")
_ALLOWED_RELEVANCE = frozenset({-1, 0, 1, 2, 3})


class EvaluationContractError(ValueError):
    """Raised when evaluator inputs violate their strict schema."""


@dataclass(frozen=True, order=True, slots=True)
class Judgment:
    """One graded query-product relevance label."""

    query_id: str
    product_id: str
    relevance: int

    def __post_init__(self) -> None:
        if not is_query_id(self.query_id):
            raise EvaluationContractError(
                f"invalid query_id {self.query_id!r}; expected decimal digits"
            )
        if not is_product_id(self.product_id):
            raise EvaluationContractError(
                f"invalid product_id {self.product_id!r}; expected P_ followed by 6 digits"
            )
        if self.relevance not in _ALLOWED_RELEVANCE:
            raise EvaluationContractError(
                f"invalid relevance {self.relevance}; expected one of {sorted(_ALLOWED_RELEVANCE)}"
            )


@dataclass(frozen=True, slots=True)
class RelevanceJudgments:
    """Immutable query-product relevance mapping available only to evaluators."""

    _by_query: Mapping[str, Mapping[str, int]]
    judgment_count: int

    @classmethod
    def from_judgments(cls, judgments: Iterable[Judgment]) -> RelevanceJudgments:
        """Build immutable judgments while rejecting duplicate query-product labels."""

        grouped: defaultdict[str, dict[str, int]] = defaultdict(dict)
        judgment_count = 0
        for judgment in judgments:
            products = grouped[judgment.query_id]
            if judgment.product_id in products:
                raise EvaluationContractError(
                    f"duplicate qrels pair ({judgment.query_id!r}, {judgment.product_id!r})"
                )
            products[judgment.product_id] = judgment.relevance
            judgment_count += 1
        if not judgment_count:
            raise EvaluationContractError("qrels must contain at least one judgment")

        immutable = MappingProxyType(
            {
                query_id: MappingProxyType(dict(sorted(products.items())))
                for query_id, products in sorted(grouped.items())
            }
        )
        return cls(_by_query=immutable, judgment_count=judgment_count)

    @property
    def query_ids(self) -> frozenset[str]:
        """Return all query IDs with judgments."""

        return frozenset(self._by_query)

    def for_query(self, query_id: str) -> Mapping[str, int]:
        """Return immutable product grades for one known query."""

        try:
            return self._by_query[query_id]
        except KeyError as error:
            raise EvaluationContractError(f"no judgments for query_id {query_id!r}") from error

    def restrict(
        self,
        *,
        query_ids: Iterable[str],
        product_ids: Iterable[str],
    ) -> RelevanceJudgments:
        """Keep labels for an evaluator-selected query and catalog subset only."""

        selected_queries = frozenset(query_ids)
        if not selected_queries:
            raise EvaluationContractError("query_ids must not be empty when restricting qrels")
        unknown_queries = selected_queries - self.query_ids
        if unknown_queries:
            raise EvaluationContractError(
                f"cannot restrict qrels to unknown query_id {min(unknown_queries)!r}"
            )
        selected_products = frozenset(product_ids)
        if not selected_products:
            raise EvaluationContractError("product_ids must not be empty when restricting qrels")
        invalid_products = sorted(
            product_id for product_id in selected_products if not is_product_id(product_id)
        )
        if invalid_products:
            raise EvaluationContractError(
                f"cannot restrict qrels to invalid product_id {invalid_products[0]!r}"
            )
        restricted = {
            query_id: {
                product_id: relevance
                for product_id, relevance in self._by_query[query_id].items()
                if product_id in selected_products
            }
            for query_id in sorted(selected_queries)
        }
        immutable = MappingProxyType(
            {query_id: MappingProxyType(products) for query_id, products in restricted.items()}
        )
        return RelevanceJudgments(
            _by_query=immutable,
            judgment_count=sum(len(products) for products in restricted.values()),
        )

    def query_ids_with_relevance(self, *, minimum_relevance: int = 1) -> frozenset[str]:
        """Return query IDs that retain at least one label at the requested grade."""

        if minimum_relevance not in {1, 2, 3}:
            raise EvaluationContractError("minimum_relevance must be 1, 2, or 3")
        return frozenset(
            query_id
            for query_id, products in self._by_query.items()
            if any(relevance >= minimum_relevance for relevance in products.values())
        )

    def relevance_distribution(self) -> Mapping[int, int]:
        """Return an immutable grade-to-count profile."""

        counts = Counter(
            relevance for products in self._by_query.values() for relevance in products.values()
        )
        return MappingProxyType(dict(sorted(counts.items())))


def load_qrels(path: Path) -> RelevanceJudgments:
    """Load the benchmark TSV qrels without exposing them to prediction modules."""

    judgments: list[Judgment] = []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source, delimiter="\t", strict=True)
            header = next(reader, None)
            if header is None:
                raise EvaluationContractError(f"{path}: qrels file is empty")
            if tuple(header) != _QRELS_HEADER:
                raise EvaluationContractError(
                    f"{path}: expected header {_QRELS_HEADER}, found {tuple(header)}"
                )
            for line_number, row in enumerate(reader, start=2):
                if len(row) != len(_QRELS_HEADER):
                    raise EvaluationContractError(
                        f"{path}:{line_number}: expected 4 fields, found {len(row)}"
                    )
                query_id, iteration, product_id, relevance_text = row
                if iteration != "0":
                    raise EvaluationContractError(
                        f"{path}:{line_number}: iter must be '0', found {iteration!r}"
                    )
                try:
                    relevance = int(relevance_text)
                except ValueError as error:
                    raise EvaluationContractError(
                        f"{path}:{line_number}: relevance must be an integer"
                    ) from error
                try:
                    judgments.append(Judgment(query_id, product_id, relevance))
                except EvaluationContractError as error:
                    raise EvaluationContractError(f"{path}:{line_number}: {error}") from error
    except EvaluationContractError:
        raise
    except (OSError, UnicodeError, csv.Error) as error:
        raise EvaluationContractError(f"{path}: could not read valid UTF-8 TSV: {error}") from error
    return RelevanceJudgments.from_judgments(judgments)
