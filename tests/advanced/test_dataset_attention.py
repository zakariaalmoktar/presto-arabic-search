from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from presto_search.advanced.attention import (
    AttentionCacheError,
    attention_manifest_path,
    build_or_load_attention,
    load_attention,
)
from presto_search.advanced.dataset import AdvancedInputError, load_advanced_inputs


def _write_candidates(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_candidate_fingerprint_changes_when_rows_are_shuffled(tmp_path: Path) -> None:
    rows = [
        {"query_id": "1", "query": "شاحن", "item_ids": ["P1", "P2"]},
        {"query_id": "2", "query": "سماعة", "item_ids": ["P3", "P4"]},
    ]
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    _write_candidates(first, rows)
    _write_candidates(second, list(reversed(rows)))

    first_inputs = load_advanced_inputs(first)
    second_inputs = load_advanced_inputs(second)

    assert first_inputs.alignment_sha256 != second_inputs.alignment_sha256


def test_candidate_loader_rejects_duplicate_query_ids(tmp_path: Path) -> None:
    path = tmp_path / "duplicates.jsonl"
    _write_candidates(
        path,
        [
            {"query_id": "1", "query": "شاحن", "item_ids": ["P1", "P2"]},
            {"query_id": "1", "query": "سماعة", "item_ids": ["P3", "P4"]},
        ],
    )
    with pytest.raises(AdvancedInputError, match="duplicate query_id"):
        load_advanced_inputs(path)


def test_attention_cache_manifest_rejects_stale_alignment(tmp_path: Path) -> None:
    vectors = np.asarray([[1.0, 0.0], [0.0, 1.0], [2**-0.5, 2**-0.5]], dtype=np.float32)
    candidate_index = np.asarray([[0, 1], [1, 2]], dtype=np.int32)
    path = tmp_path / "attention.npy"

    built = build_or_load_attention(
        candidate_index=candidate_index,
        title_vectors=vectors,
        path=path,
        alignment_sha256="a" * 64,
    )
    assert built.shape == (2, 2, 2)
    assert attention_manifest_path(path).is_file()

    loaded = load_attention(
        path=path,
        expected_shape=(2, 2, 2),
        alignment_sha256="a" * 64,
    )
    np.testing.assert_array_equal(loaded, built)
    with pytest.raises(AttentionCacheError, match="alignment_sha256"):
        load_attention(
            path=path,
            expected_shape=(2, 2, 2),
            alignment_sha256="b" * 64,
        )


def test_attention_builder_rejects_non_normalized_vectors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="L2-normalized"):
        build_or_load_attention(
            candidate_index=np.asarray([[0, 1]], dtype=np.int32),
            title_vectors=np.asarray([[2.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            path=tmp_path / "attention.npy",
            alignment_sha256="a" * 64,
        )
