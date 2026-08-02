#!/usr/bin/env python3
"""Build a Kaggle-style `query_id,product_id` CSV from a rankings JSONL.

    python scripts/build_submission.py \
        --rankings rankings.jsonl \
        --query-ids test_queries.csv \
        --out submission.csv

`--query-ids` is any CSV with a `query_id` column (e.g. the competition's
`test_queries.csv`) that fixes the row order and the exact set of queries
the submission must cover.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

TOP_K = 10


class SubmissionBuildError(ValueError):
    """Raised when rankings and the target query set disagree."""


def _load_rankings(path: Path) -> dict[str, tuple[str, ...]]:
    rankings: dict[str, tuple[str, ...]] = {}
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            row = json.loads(line)
            query_id = str(row["query_id"])
            if query_id in rankings:
                raise SubmissionBuildError(
                    f"{path}:{line_number}: duplicate query_id={query_id!r}"
                )
            raw_product_ids = row["product_ids"]
            if not isinstance(raw_product_ids, list) or not all(
                isinstance(value, str) for value in raw_product_ids
            ):
                raise SubmissionBuildError(
                    f"{path}:{line_number}: product_ids must be a JSON list of strings"
                )
            product_ids = tuple(raw_product_ids)
            if len(product_ids) < TOP_K:
                raise SubmissionBuildError(
                    f"{path}:{line_number}: query_id={query_id!r} has only {len(product_ids)} products"
                )
            top_ids = product_ids[:TOP_K]
            if len(set(top_ids)) != TOP_K:
                raise SubmissionBuildError(
                    f"{path}:{line_number}: query_id={query_id!r} has duplicate Top-{TOP_K} IDs"
                )
            rankings[query_id] = top_ids
    return rankings


def _target_query_ids(path: Path) -> tuple[str, ...]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if "query_id" not in (reader.fieldnames or []):
            raise SubmissionBuildError(f"{path}: no 'query_id' column, found {reader.fieldnames}")
        query_ids = tuple(str(row["query_id"]) for row in reader)
        if len(set(query_ids)) != len(query_ids):
            raise SubmissionBuildError(f"{path}: duplicate query_id in target rows")
        return query_ids


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--query-ids", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rankings = _load_rankings(args.rankings)
    query_ids = _target_query_ids(args.query_ids)

    missing = [qid for qid in query_ids if qid not in rankings]
    if missing:
        raise SubmissionBuildError(f"{len(missing)} query ids missing from rankings, e.g. {missing[0]}")
    extra = sorted(set(rankings) - set(query_ids))
    if extra:
        raise SubmissionBuildError(
            f"{len(extra)} unexpected query ids in rankings, e.g. {extra[0]}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["query_id", "product_id"])
        for qid in query_ids:
            writer.writerow([qid, " ".join(rankings[qid])])

    print(f"wrote {len(query_ids)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
