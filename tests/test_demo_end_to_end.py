"""End-to-end test for the zero-setup synthetic demo path."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_demo_cache_runs_end_to_end(tmp_path: Path) -> None:
    demo_root = tmp_path / "demo"
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "build_demo_cache.py"), "--out", str(demo_root)],
        check=True,
        cwd=REPO_ROOT,
    )

    rankings_path = tmp_path / "rankings.jsonl"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "score.py"),
            "--cache-root",
            str(demo_root),
            "--out",
            str(rankings_path),
            "--weights",
            "qwen4b-title-proximity",
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    assert rankings_path.exists() and rankings_path.stat().st_size > 0

    advanced_out = tmp_path / "advanced_rankings.jsonl"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "build_advanced_chain.py"),
            "--candidates",
            str(demo_root / "candidates_top100.jsonl"),
            "--start-ranking",
            str(demo_root / "start_ranking.jsonl"),
            "--semantic-attention",
            str(demo_root / "semantic_attention.npy"),
            "--catalog-embeddings",
            str(demo_root / "catalog_emb.npy"),
            "--catalog-item-ids",
            str(demo_root / "catalog_item_ids.json"),
            "--out",
            str(advanced_out),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    assert advanced_out.exists() and advanced_out.stat().st_size > 0
