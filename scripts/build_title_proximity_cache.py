#!/usr/bin/env python3
"""Build `title_proximity_density_feature.npz`, the one cache file that
`presto_search.fusion.features.title_proximity_density_feature` needs.

The feature anchors come from the frozen stack's top-5 predictions computed
with `title_proximity_density=0.0`. The script then builds the feature and
writes it to the cache directory.

    python scripts/build_title_proximity_cache.py \
        --cache-root path/to/cache --corpus path/to/corpus.jsonl
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from score import build_fusion_inputs  # noqa: E402

from presto_search.fusion.cache_paths import CacheLayout  # noqa: E402
from presto_search.fusion.features import title_proximity_density_feature  # noqa: E402
from presto_search.fusion.stack import compute_final_scores  # noqa: E402
from presto_search.fusion.weights import QWEN4B_REPLACEMENT_WEIGHTS  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True, help="catalog JSONL with item_id/name fields")
    args = parser.parse_args()

    cache = CacheLayout.under(args.cache_root)
    out_path = cache.title_proximity_density_feature

    print("loading existing caches with a zero placeholder for the new feature...", flush=True)
    placeholder_path = out_path.with_name("title_proximity_density_feature.placeholder-tmp.npz")
    lexical = np.load(cache.lexical_features)
    qids = [str(q) for q in lexical["qids"]]
    n_queries = len(qids)
    n_cand = np.asarray(lexical["query_token_coverage"]).shape[1]
    np.savez(
        placeholder_path,
        qids=np.asarray(qids),
        title_proximity_density=np.zeros((n_queries, n_cand), dtype=np.float32),
    )
    placeholder_cache = dataclasses.replace(cache, title_proximity_density_feature=placeholder_path)
    inputs_zero = build_fusion_inputs(placeholder_cache)
    placeholder_path.unlink()

    print(
        "computing anchor scores from the frozen production stack "
        "(title_proximity_density weight is 0.0 in QWEN4B_REPLACEMENT_WEIGHTS)...",
        flush=True,
    )
    anchor_scores = compute_final_scores(inputs_zero, QWEN4B_REPLACEMENT_WEIGHTS)

    print("loading catalog corpus...", flush=True)
    corpus: dict[str, str] = {}
    with args.corpus.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            corpus[str(row["item_id"])] = str(row["name"])
    print(f"catalog: {len(corpus)} items", flush=True)

    print(
        "building title_proximity_density feature (char n-gram TF-IDF -> SVD-256 -> multi-anchor KDE); "
        "requires scikit-learn (pip install 'presto-search[title-proximity]')...",
        flush=True,
    )
    feature = title_proximity_density_feature(inputs_zero.candidate_ids, corpus, anchor_scores)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, qids=np.asarray(qids), title_proximity_density=feature)
    print(f"saved {out_path} shape={feature.shape}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
