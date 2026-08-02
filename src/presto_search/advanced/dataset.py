"""Validated input contract for final structured reranking.

The advanced chain needs query text and its ordered candidate pool.  It does
not need the fusion stack's score arrays, so keeping this loader independent
from ``scripts/score.py`` makes the best-ranking path usable on its own.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


class AdvancedInputError(ValueError):
    """Raised when a reranking candidate file violates its contract."""


@dataclass(frozen=True, slots=True)
class AdvancedInputs:
    """Canonical query order and candidate pools consumed by every layer."""

    query_ids: tuple[str, ...]
    queries: tuple[str, ...]
    candidate_ids: tuple[tuple[str, ...], ...]

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.query_ids), len(self.candidate_ids[0]))

    @property
    def alignment_sha256(self) -> str:
        """Fingerprint row order, query IDs, and candidate-column order."""

        digest = hashlib.sha256()
        for query_id, item_ids in zip(
            self.query_ids, self.candidate_ids, strict=True
        ):
            payload = json.dumps(
                {"query_id": query_id, "item_ids": item_ids},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            digest.update(payload.encode("utf-8"))
            digest.update(b"\n")
        return digest.hexdigest()


def load_advanced_inputs(path: Path) -> AdvancedInputs:
    """Load JSONL rows with ``query_id``, ``query``, and ``item_ids``.

    Query IDs and every row's product IDs must be unique. Candidate rows must
    form a non-empty rectangular matrix because all later stages are dense
    array operations over a fixed-width pool.
    """

    query_ids: list[str] = []
    queries: list[str] = []
    candidate_ids: list[tuple[str, ...]] = []
    seen_query_ids: set[str] = set()
    width: int | None = None

    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                row = json.loads(line)
                raw_query_id = row["query_id"]
                raw_query = row["query"]
                raw_item_ids = row["item_ids"]
            except (json.JSONDecodeError, KeyError, TypeError) as error:
                raise AdvancedInputError(
                    f"{path}:{line_number}: expected query_id, query, and item_ids"
                ) from error

            if not isinstance(raw_query_id, (str, int)) or not isinstance(
                raw_query, str
            ):
                raise AdvancedInputError(
                    f"{path}:{line_number}: query_id must be scalar and query must be text"
                )
            if not isinstance(raw_item_ids, list) or not all(
                isinstance(value, str) for value in raw_item_ids
            ):
                raise AdvancedInputError(
                    f"{path}:{line_number}: item_ids must be a JSON list of strings"
                )
            query_id = str(raw_query_id)
            query = raw_query
            item_ids = tuple(raw_item_ids)

            if not query_id or not query.strip():
                raise AdvancedInputError(
                    f"{path}:{line_number}: query_id and query must be non-empty"
                )
            if query_id in seen_query_ids:
                raise AdvancedInputError(
                    f"{path}:{line_number}: duplicate query_id={query_id!r}"
                )
            if not item_ids:
                raise AdvancedInputError(
                    f"{path}:{line_number}: candidate pool must be non-empty"
                )
            if len(set(item_ids)) != len(item_ids):
                raise AdvancedInputError(
                    f"{path}:{line_number}: duplicate product ID in candidate pool"
                )
            if width is None:
                width = len(item_ids)
            elif len(item_ids) != width:
                raise AdvancedInputError(
                    f"{path}:{line_number}: candidate width {len(item_ids)} != {width}"
                )

            seen_query_ids.add(query_id)
            query_ids.append(query_id)
            queries.append(query)
            candidate_ids.append(item_ids)

    if not query_ids:
        raise AdvancedInputError(f"{path}: no candidate rows")
    return AdvancedInputs(
        query_ids=tuple(query_ids),
        queries=tuple(queries),
        candidate_ids=tuple(candidate_ids),
    )
