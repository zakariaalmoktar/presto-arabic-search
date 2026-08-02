#!/usr/bin/env python3
"""Fine-tune the released Qwen3-Embedding-4B retriever with LoRA."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from presto_search.training.data import TrainingExample, load_training_examples
from presto_search.training.objectives import identity_key, multi_positive_infonce_loss


def load_config(path: Path) -> dict[str, Any]:
    import yaml

    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"configuration must be a mapping: {path}")
    return payload


def sample_batch(
    examples: tuple[TrainingExample, ...],
    indices: list[int],
    *,
    seed: int,
    step: int,
    positives_per_query: int,
    negatives_per_query: int,
) -> tuple[list[str], list[str], list[list[int]], dict[str, frozenset[str]]]:
    queries: list[str] = []
    candidates: list[str] = []
    positive_indices: list[list[int]] = []
    known_positive_keys: dict[str, frozenset[str]] = {}
    for index in indices:
        example = examples[index]
        rng = random.Random(f"{seed}:{step}:{example.query}")
        positives = sorted(example.positives)
        negatives = sorted(example.hard_negatives)
        if len(positives) > positives_per_query:
            positives = rng.sample(positives, positives_per_query)
        if len(negatives) > negatives_per_query:
            negatives = rng.sample(negatives, negatives_per_query)
        offset = len(candidates)
        queries.append(example.query)
        candidates.extend((*positives, *negatives))
        positive_indices.append(list(range(offset, offset + len(positives))))
        known_positive_keys[example.query] = frozenset(
            identity_key(value) for value in example.positives
        )
    return queries, candidates, positive_indices, known_positive_keys


def encode_with_grad(model: Any, texts: list[str], *, max_length: int) -> Any:
    previous = model.max_seq_length
    model.max_seq_length = max_length
    try:
        features = model.tokenize(texts)
        features = {name: value.to(model.device) for name, value in features.items()}
        return model(features)["sentence_embedding"]
    finally:
        model.max_seq_length = previous


def save_checkpoint(model: Any, output_dir: Path, step: int, config: dict[str, Any]) -> None:
    checkpoint_dir = output_dir / f"checkpoint-{step}"
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(str(checkpoint_dir))
    (checkpoint_dir / "training-recipe.json").write_text(
        json.dumps({"global_step": step, "config": config}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/retriever.yaml"))
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import torch
    from peft import LoraConfig, TaskType
    from sentence_transformers import SentenceTransformer
    from tqdm.auto import tqdm
    from transformers import get_constant_schedule_with_warmup

    config = load_config(args.config)
    model_config = config["model"]
    train_config = config["training"]
    lora_config = config["lora"]
    examples = load_training_examples(args.train_data)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available")

    seed = int(config["seed"])
    torch.manual_seed(seed)
    random.seed(seed)
    dtype = torch.bfloat16 if train_config["precision"] == "bf16" else torch.float32
    model = SentenceTransformer(
        model_config["repository"],
        revision=model_config["revision"],
        device=args.device,
        prompts={"query": model_config["query_prompt"]},
        default_prompt_name="query",
        model_kwargs={"torch_dtype": dtype, "attn_implementation": "sdpa"},
        trust_remote_code=False,
    )
    model.add_adapter(
        LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=int(lora_config["rank"]),
            lora_alpha=int(lora_config["alpha"]),
            lora_dropout=float(lora_config["dropout"]),
            target_modules=list(lora_config["target_modules"]),
            bias="none",
        )
    )
    if train_config.get("gradient_checkpointing", False):
        model[0].auto_model.gradient_checkpointing_enable()

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("LoRA attachment produced no trainable parameters")
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(train_config["learning_rate"]),
        weight_decay=0.0,
    )
    scheduler = get_constant_schedule_with_warmup(
        optimizer, num_warmup_steps=int(train_config["warmup_steps"])
    )

    max_steps = int(args.max_steps or train_config["max_steps"])
    batch_size = int(train_config["batch_size"])
    accumulation_steps = int(train_config["gradient_accumulation_steps"])
    if accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")
    checkpoint_every = int(train_config["checkpoint_every_steps"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    order: list[int] = []
    cursor = 0
    model.train()
    progress = tqdm(range(1, max_steps + 1), desc="retriever training", unit="step")
    for step in progress:
        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0
        for micro_step in range(accumulation_steps):
            if cursor + batch_size > len(order):
                order = list(range(len(examples)))
                random.Random(f"{seed}:{step}:{micro_step}:shuffle").shuffle(order)
                cursor = 0
            batch_indices = order[cursor : cursor + batch_size]
            cursor += batch_size
            queries, candidates, positive_indices, known_keys = sample_batch(
                examples,
                batch_indices,
                seed=seed,
                step=step * accumulation_steps + micro_step,
                positives_per_query=int(train_config["positives_per_query"]),
                negatives_per_query=int(train_config["negatives_per_query"]),
            )
            prompted_queries = [f"{model_config['query_prompt']}{query}" for query in queries]
            query_vectors = encode_with_grad(
                model, prompted_queries, max_length=int(train_config["query_max_length"])
            )
            candidate_vectors = encode_with_grad(
                model, candidates, max_length=int(train_config["product_max_length"])
            )
            loss = multi_positive_infonce_loss(
                query_vectors,
                candidate_vectors,
                candidate_names=candidates,
                positive_indices=positive_indices,
                known_positive_keys=known_keys,
                queries=queries,
                temperature=float(train_config["temperature"]),
            )
            accumulated_loss += float(loss.item())
            (loss / accumulation_steps).backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        optimizer.step()
        scheduler.step()
        progress.set_postfix(loss=f"{accumulated_loss / accumulation_steps:.5f}")
        if step % checkpoint_every == 0 or step == max_steps:
            save_checkpoint(model, args.output_dir, step, config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
