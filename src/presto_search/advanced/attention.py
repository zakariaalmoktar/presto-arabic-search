"""Candidate-to-candidate attention with an alignment-safe disk cache."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Literal

import numpy as np

from presto_search.fusion.arrays import minmax_rows, top_indices

ATTENTION_CACHE_SCHEMA_VERSION = 1


class AttentionCacheError(RuntimeError):
    """Raised when an attention cache is stale, corrupt, or misaligned."""


def attention_manifest_path(path: Path) -> Path:
    return path.with_name(path.name + ".manifest.json")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def load_attention(
    *,
    path: Path,
    expected_shape: tuple[int, int, int],
    alignment_sha256: str,
    verify_content: bool = True,
) -> np.memmap:
    """Load a cache only if its manifest proves candidate alignment.

    Shape alone cannot detect a shuffled query row or candidate column.  The
    manifest therefore binds the tensor to the exact query/candidate order.
    """

    manifest_path = attention_manifest_path(path)
    if not path.is_file():
        raise AttentionCacheError(f"attention cache does not exist: {path}")
    if not manifest_path.is_file():
        raise AttentionCacheError(
            f"attention manifest is missing: {manifest_path}; rebuild the cache "
            "with catalog embeddings instead of trusting an unaligned tensor"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as error:
        raise AttentionCacheError(f"invalid attention manifest: {manifest_path}") from error

    expected = {
        "schema_version": ATTENTION_CACHE_SCHEMA_VERSION,
        "shape": list(expected_shape),
        "dtype": "float16",
        "alignment_sha256": alignment_sha256,
    }
    for field, value in expected.items():
        if manifest.get(field) != value:
            raise AttentionCacheError(
                f"stale attention cache {path}: manifest {field}={manifest.get(field)!r}, "
                f"expected {value!r}"
            )
    if verify_content and manifest.get("content_sha256") != _sha256(path):
        raise AttentionCacheError(f"attention cache checksum mismatch: {path}")

    attention = np.load(path, mmap_mode="r")
    if attention.shape != expected_shape or attention.dtype != np.float16:
        raise AttentionCacheError(
            f"attention array contract mismatch: shape={attention.shape}, dtype={attention.dtype}"
        )
    return attention


def _validate_build_inputs(
    candidate_index: np.ndarray, title_vectors: np.ndarray
) -> tuple[int, int, int]:
    if candidate_index.ndim != 2 or not candidate_index.size:
        raise ValueError("candidate_index must be a non-empty two-dimensional array")
    if title_vectors.ndim != 2 or not len(title_vectors):
        raise ValueError("title_vectors must be a non-empty two-dimensional array")
    if candidate_index.min() < 0 or candidate_index.max() >= len(title_vectors):
        raise ValueError("candidate_index contains an out-of-range catalog row")

    norms = np.linalg.norm(np.asarray(title_vectors, dtype=np.float32), axis=1)
    if np.any(norms <= 0.0) or not np.allclose(norms, 1.0, atol=2e-3, rtol=2e-3):
        raise ValueError(
            "title_vectors must be L2-normalized before cosine attention is built"
        )
    rows, width = candidate_index.shape
    return rows, width, title_vectors.shape[1]


def _build_numpy(
    *, candidate_index: np.ndarray, title_vectors: np.ndarray, output: np.memmap
) -> None:
    batch_size = 32
    for start in range(0, len(candidate_index), batch_size):
        stop = min(start + batch_size, len(candidate_index))
        batch = np.asarray(title_vectors[candidate_index[start:stop]], dtype=np.float32)
        similarities = np.matmul(batch, batch.transpose(0, 2, 1))
        output[start:stop] = np.clip(similarities, -1.0, 1.0).astype(np.float16)
        if stop % 1024 == 0 or stop == len(candidate_index):
            print(f"attention {stop}/{len(candidate_index)}", flush=True)


def _build_torch(
    *, candidate_index: np.ndarray, title_vectors: np.ndarray, output: np.memmap
) -> None:
    try:
        import torch
    except ImportError as error:
        raise RuntimeError(
            "the torch attention backend requires `pip install -e '.[attention-gpu]'`"
        ) from error

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 128 if device.type == "cuda" else 32
    print(f"build attention on {device} batch_size={batch_size}", flush=True)
    for start in range(0, len(candidate_index), batch_size):
        stop = min(start + batch_size, len(candidate_index))
        # Advanced indexing materializes a writable batch even when the catalog
        # matrix is a read-only memmap; passing the memmap itself to PyTorch
        # triggers an undefined-behavior warning.
        selected = np.asarray(
            title_vectors[candidate_index[start:stop]], dtype=np.float32
        )
        batch = torch.from_numpy(selected).to(device=device, dtype=torch.float32)
        output[start:stop] = (
            torch.bmm(batch, batch.transpose(1, 2))
            .clamp(-1.0, 1.0)
            .cpu()
            .numpy()
            .astype(np.float16)
        )
        if stop % 1024 == 0 or stop == len(candidate_index):
            print(f"attention {stop}/{len(candidate_index)}", flush=True)


def build_or_load_attention(
    *,
    candidate_index: np.ndarray,
    title_vectors: np.ndarray,
    path: Path,
    alignment_sha256: str,
    backend: Literal["numpy", "torch"] = "numpy",
) -> np.memmap:
    """Build a cosine-similarity tensor atomically, or load its safe cache."""

    rows, width, embedding_dimension = _validate_build_inputs(
        candidate_index, title_vectors
    )
    expected_shape = (rows, width, width)
    if path.exists():
        return load_attention(
            path=path,
            expected_shape=expected_shape,
            alignment_sha256=alignment_sha256,
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    output = np.lib.format.open_memmap(
        temporary, mode="w+", dtype=np.float16, shape=expected_shape
    )
    try:
        if backend == "numpy":
            _build_numpy(
                candidate_index=candidate_index,
                title_vectors=title_vectors,
                output=output,
            )
        elif backend == "torch":
            _build_torch(
                candidate_index=candidate_index,
                title_vectors=title_vectors,
                output=output,
            )
        else:
            raise ValueError(f"unknown attention backend: {backend}")
        output.flush()
    except BaseException:
        del output
        temporary.unlink(missing_ok=True)
        raise
    del output
    try:
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

    _write_json_atomic(
        attention_manifest_path(path),
        {
            "schema_version": ATTENTION_CACHE_SCHEMA_VERSION,
            "shape": list(expected_shape),
            "dtype": "float16",
            "alignment_sha256": alignment_sha256,
            "embedding_dimension": embedding_dimension,
            "content_sha256": _sha256(path),
        },
    )
    return load_attention(
        path=path,
        expected_shape=expected_shape,
        alignment_sha256=alignment_sha256,
        verify_content=False,
    )


def propagate(
    *,
    attention: np.ndarray,
    values: np.ndarray,
    anchor_count: int,
    bandwidth: float,
    batch_size: int = 128,
) -> np.ndarray:
    """Spread candidate values to their nearest neighbors in embedding space."""

    if attention.shape != (values.shape[0], values.shape[1], values.shape[1]):
        raise ValueError("attention and values shapes do not align")
    if anchor_count <= 0 or anchor_count > values.shape[1]:
        raise ValueError("anchor_count must fit within the candidate width")
    if bandwidth <= 0.0:
        raise ValueError("bandwidth must be positive")

    rows, _width = values.shape
    output = np.zeros_like(values, dtype=np.float32)
    valid = values.max(axis=1) > 0.0
    anchors = top_indices(values, anchor_count)
    anchor_values = np.take_along_axis(values, anchors, axis=1)
    weights = _softmax_rows(anchor_values, 0.10)
    for start in range(0, rows, batch_size):
        stop = min(start + batch_size, rows)
        similarities = np.asarray(attention[start:stop], dtype=np.float32)
        selected = np.take_along_axis(
            similarities, anchors[start:stop, None, :], axis=2
        )
        distance = np.maximum(2.0 - 2.0 * selected, 0.0)
        kernel = np.exp(-0.5 * distance / (bandwidth**2))
        output[start:stop] = np.einsum(
            "bwk,bk->bw", kernel, weights[start:stop], optimize=True
        )
    output = minmax_rows(output)
    output[~valid] = 0.0
    return output


def _softmax_rows(values: np.ndarray, temperature: float) -> np.ndarray:
    scaled = values / temperature
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    weights = np.exp(scaled)
    return weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-9)
