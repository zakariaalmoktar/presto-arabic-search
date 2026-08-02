#!/usr/bin/env python3
"""Fine-tune the released Qwen3-Reranker-0.6B with listwise LambdaLoss."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from presto_search.training.data import assert_query_disjoint, load_training_examples


def load_config(path: Path) -> dict[str, Any]:
    import yaml

    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"configuration must be a mapping: {path}")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/ranker.yaml"))
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--validation-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import torch.nn as nn
    from datasets import Dataset
    from peft import LoraConfig, TaskType
    from sentence_transformers import CrossEncoder
    from sentence_transformers.cross_encoder import (
        CrossEncoderTrainer,
        CrossEncoderTrainingArguments,
    )
    from sentence_transformers.cross_encoder.evaluation import CrossEncoderRerankingEvaluator
    from sentence_transformers.cross_encoder.losses import LambdaLoss

    config = load_config(args.config)
    model_config = config["model"]
    train_config = config["training"]
    lora_config = config["lora"]
    train_rows = load_training_examples(args.train_data)
    validation_rows = load_training_examples(args.validation_data)
    assert_query_disjoint(train_rows, validation_rows)

    positives_cap = int(train_config["positives_per_query"])
    negatives_cap = int(train_config["negatives_per_query"])

    def as_dataset(rows: tuple[Any, ...]) -> Dataset:
        documents = [
            list((*row.positives[:positives_cap], *row.hard_negatives[:negatives_cap]))
            for row in rows
        ]
        scores = [
            [1.0] * min(len(row.positives), positives_cap)
            + [0.0] * min(len(row.hard_negatives), negatives_cap)
            for row in rows
        ]
        if any(not row.hard_negatives for row in rows):
            raise ValueError("ranker training requires at least one hard negative per query")
        return Dataset.from_dict(
            {"query": [row.query for row in rows], "documents": documents, "scores": scores}
        )

    train_dataset = as_dataset(train_rows)
    validation_dataset = as_dataset(validation_rows)
    instruction = model_config["instruction"]
    model = CrossEncoder(
        model_config["repository"],
        revision=model_config["revision"],
        max_length=int(model_config["max_length"]),
        device=args.device,
        trust_remote_code=False,
        num_labels=1,
        activation_fn=nn.Identity(),
        prompts={"query": instruction},
        default_prompt_name="query",
    )
    model.add_adapter(
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(lora_config["rank"]),
            lora_alpha=int(lora_config["alpha"]),
            lora_dropout=float(lora_config["dropout"]),
            target_modules=list(lora_config["target_modules"]),
            bias="none",
        )
    )

    evaluator = CrossEncoderRerankingEvaluator(
        samples=[
            {
                "query": row.query,
                "positive": list(row.positives[:positives_cap]),
                "documents": list(
                    (*row.positives[:positives_cap], *row.hard_negatives[:negatives_cap])
                ),
            }
            for row in validation_rows
        ],
        at_k=10,
        name="provider",
        prompt_name="query",
        batch_size=int(train_config["list_batch_size"]),
        show_progress_bar=True,
        write_csv=False,
    )
    arguments: dict[str, Any] = {
        "output_dir": str(args.output_dir),
        "num_train_epochs": float(train_config["epochs"]),
        "per_device_train_batch_size": int(train_config["list_batch_size"]),
        "per_device_eval_batch_size": int(train_config["list_batch_size"]),
        "gradient_accumulation_steps": int(train_config["gradient_accumulation_steps"]),
        "learning_rate": float(train_config["learning_rate"]),
        "lr_scheduler_type": train_config["scheduler"],
        "warmup_steps": float(train_config["warmup_ratio"]),
        "bf16": train_config["precision"] == "bf16",
        "eval_strategy": "steps",
        "save_strategy": "steps",
        "eval_steps": 0.2,
        "save_steps": 0.2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_provider_ndcg@10",
        "greater_is_better": True,
        "logging_steps": 10,
        "report_to": [],
        "seed": int(config["seed"]),
        "data_seed": int(config["seed"]),
        "prompts": instruction,
    }
    if args.max_steps is not None:
        if args.max_steps <= 0:
            raise SystemExit("--max-steps must be positive")
        arguments.update(
            max_steps=args.max_steps,
            eval_steps=max(1, args.max_steps // 5),
            save_steps=max(1, args.max_steps // 5),
        )
    trainer = CrossEncoderTrainer(
        model=model,
        args=CrossEncoderTrainingArguments(**arguments),
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        loss=LambdaLoss(model),
        evaluator=evaluator,
    )
    trainer.train()
    trainer.save_model(str(args.output_dir / "best-adapter"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
