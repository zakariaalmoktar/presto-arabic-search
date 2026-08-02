import json

import pytest

from presto_search.training.data import (
    TrainingInputError,
    assert_query_disjoint,
    load_training_examples,
)


def test_load_training_examples_and_reject_overlap(tmp_path) -> None:
    train_path = tmp_path / "train.jsonl"
    train_path.write_text(
        json.dumps(
            {
                "query": "شاحن ايفون",
                "positives": ["شاحن ايفون سريع"],
                "hard_negatives": ["شاحن سامسونج"],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    rows = load_training_examples(train_path)
    assert rows[0].query == "شاحن ايفون"
    with pytest.raises(TrainingInputError, match="not query-disjoint"):
        assert_query_disjoint(rows, rows)


def test_reject_positive_negative_overlap(tmp_path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(
        '{"query":"q","positives":["p"],"hard_negatives":["p"]}\n',
        encoding="utf-8",
    )
    with pytest.raises(TrainingInputError, match="positive/negative overlap"):
        load_training_examples(path)
