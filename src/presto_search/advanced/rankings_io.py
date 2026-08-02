"""Read and write the JSONL ranking format used between reranking stages."""

from __future__ import annotations

import gzip
import json
from pathlib import Path


def load_rankings(path: Path) -> dict[str, list[str]]:
    opener = gzip.open if path.suffix == ".gz" else open
    rankings: dict[str, list[str]] = {}
    with opener(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                row = json.loads(line)
                query_id = str(row["query_id"])
                raw_product_ids = row["product_ids"]
            except (json.JSONDecodeError, KeyError, TypeError) as error:
                raise ValueError(f"{path}:{line_number}: invalid ranking row") from error
            if not isinstance(raw_product_ids, list) or not all(
                isinstance(value, str) for value in raw_product_ids
            ):
                raise ValueError(
                    f"{path}:{line_number}: product_ids must be a JSON list of strings"
                )
            product_ids = list(raw_product_ids)
            if query_id in rankings:
                raise ValueError(
                    f"{path}:{line_number}: duplicate query_id={query_id!r}"
                )
            if not product_ids or len(set(product_ids)) != len(product_ids):
                raise ValueError(
                    f"{path}:{line_number}: product_ids must be non-empty and unique"
                )
            rankings[query_id] = product_ids
    if not rankings:
        raise ValueError(f"{path}: no ranking rows")
    return rankings


def write_rankings(path: Path, rankings: dict[str, list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for qid, product_ids in rankings.items():
            handle.write(
                json.dumps(
                    {"query_id": qid, "product_ids": product_ids},
                    ensure_ascii=False,
                )
                + "\n"
            )
    temporary.replace(path)
