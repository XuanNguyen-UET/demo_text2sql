import argparse
import inspect
import json
import os
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import train_on_responses_only

MODEL_NAME = "Qwen/Qwen2.5-Coder-7B-Instruct"

SYSTEM_PROMPT = (
    "You are a Text-to-SQL assistant specialized in SQLite. "
    "Given a database schema, optional evidence, and a natural language question, "
    "analyze the question and generate a valid SQLite query. "
    "Use only tables and columns that appear in the provided schema. "
    "Do not invent schema elements. "
    "Select only the information requested by the question. "
    "The final SQL must be a read-only query starting with SELECT or WITH. "
    "Your response must strictly follow this format: "
    "<think>reasoning steps</think><answer>final SQL only</answer>. "
    "Do not use Markdown code blocks. "
    "Do not write explanations after </answer>."
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_json_records(data_path: str) -> list[dict[str, Any]]:
    with open(data_path, "r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError("The SFT dataset must be a JSON list.")

    return records


def extract_answer_sql(output_seq: str) -> str | None:
    match = re.search(
        r"<answer>\s*(.*?)\s*</answer>",
        output_seq,
        flags=re.DOTALL | re.IGNORECASE,
    )
    return match.group(1).strip() if match else None


def validate_records(records: list[dict[str, Any]]) -> None:
    invalid_records = []

    for index, item in enumerate(records):
        input_seq = item.get("input_seq", "")
        output_seq = item.get("output_seq", "")
        sql = extract_answer_sql(output_seq)

        issues = []

        if not isinstance(input_seq, str) or not input_seq.strip():
            issues.append("missing_input_seq")

        if not isinstance(output_seq, str) or not output_seq.strip():
            issues.append("missing_output_seq")

        for tag in ["<think>", "</think>", "<answer>", "</answer>"]:
            if tag not in output_seq:
                issues.append(f"missing_{tag}")

        if "```" in output_seq:
            issues.append("markdown_code_block_remains")

        if sql is None:
            issues.append("cannot_extract_answer")
        else:
            if not sql.upper().startswith(("SELECT", "WITH")):
                issues.append("sql_not_select_or_with")
            if not sql.endswith(";"):
                issues.append("sql_missing_semicolon")

        if issues:
            invalid_records.append({"index": index, "issues": issues})

    if invalid_records:
        examples = invalid_records[:5]
        raise ValueError(f"Invalid SFT records found: {examples}")


def clean_input_seq(input_seq: str) -> str:
    text = input_seq.strip()

    text = re.sub(
        r"\n\s*Output Format:\s*.*$",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    ).strip()

    text = re.sub(
        r"\n\s*Take a deep breath and think step by step to find the correct SQL query\.\s*$",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()

    response_instruction = (
        "\n\nResponse Format:\n"
        "Return your answer using exactly the following structure:\n"
        "<think>\n"
        "Step-by-step reasoning for constructing the SQL query.\n"
        "</think>\n"
        "<answer>\n"
        "Final SQLite SQL query only. Do not use Markdown code blocks.\n"
        "</answer>"
    )

    return text + response_instruction


def build_training_text(tokenizer, item: dict[str, Any]) -> str:
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": clean_input_seq(item["input_seq"]),
        },
        {
            "role": "assistant",
            "content": item["output_seq"].strip(),
        },
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )


def check_token_lengths(
    tokenizer, records: list[dict[str, str]], max_seq_length: int
) -> None:
    over_length = []

    for index, item in enumerate(records):
        token_count = len(
            tokenizer(
                item["text"],
                add_special_tokens=False,
                truncation=False,
            )["input_ids"]
        )

        if token_count > max_seq_length:
            over_length.append((index, token_count))

    if over_length:
        raise ValueError(
            f"Some samples exceed max_seq_length={max_seq_length}: {over_length[:10]}"
        )


def build_sft_config(args: argparse.Namespace) -> SFTConfig:
    config_kwargs = {
        "output_dir": args.output_dir,
        "per_device_train_batch_size": args.train_batch_size,
        "per_device_eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "num_train_epochs": args.num_train_epochs,
        "learning_rate": args.learning_rate,
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
        "lr_scheduler_type": "cosine",
        "optim": "adamw_8bit",
        "fp16": not is_bfloat16_supported(),
        "bf16": is_bfloat16_supported(),
        "logging_steps": args.logging_steps,
        "eval_strategy": "steps",
        "eval_steps": args.eval_steps,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": args.save_total_limit,
        "report_to": "none",
        "seed": args.seed,
        "data_seed": args.seed,
        "gradient_checkpointing": True,
        "max_grad_norm": args.max_grad_norm,
        "packing": False,
        "dataset_text_field": "text",
    }

    supported_params = set(inspect.signature(SFTConfig.__init__).parameters.keys())

    if "max_length" in supported_params:
        config_kwargs["max_length"] = None

    if "max_seq_length" in supported_params:
        config_kwargs["max_seq_length"] = None

    if "padding_free" in supported_params:
        config_kwargs["padding_free"] = False

    if (
        "eval_strategy" not in supported_params
        and "evaluation_strategy" in supported_params
    ):
        config_kwargs["evaluation_strategy"] = config_kwargs.pop("eval_strategy")

    config_kwargs = {
        key: value for key, value in config_kwargs.items() if key in supported_params
    }

    return SFTConfig(**config_kwargs)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--max_seq_length", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=3407)

    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--lora_dropout", type=float, default=0.0)

    parser.add_argument("--num_train_epochs", type=int, default=2)
    parser.add_argument("--train_batch_size", type=int, default=2)
    parser.add_argument("--eval_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)

    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)

    parser.add_argument("--eval_ratio", type=float, default=0.10)
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--eval_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=20)
    parser.add_argument("--save_total_limit", type=int, default=3)

    args = parser.parse_args()

    os.environ["WANDB_DISABLED"] = "true"

    set_seed(args.seed)

    records = load_json_records(args.data_path)
    validate_records(records)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
        use_rslora=False,
        loftq_config=None,
    )

    formatted_records = [
        {
            "text": build_training_text(tokenizer, item),
        }
        for item in records
    ]

    check_token_lengths(
        tokenizer=tokenizer,
        records=formatted_records,
        max_seq_length=args.max_seq_length,
    )

    dataset = Dataset.from_list(formatted_records)
    split_dataset = dataset.train_test_split(
        test_size=args.eval_ratio,
        seed=args.seed,
        shuffle=True,
    )

    train_dataset = split_dataset["train"]
    eval_dataset = split_dataset["test"]

    sft_args = build_sft_config(args)

    trainer_params = set(inspect.signature(SFTTrainer.__init__).parameters.keys())

    trainer_kwargs = {
        "model": model,
        "args": sft_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
    }

    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer
    else:
        raise RuntimeError(
            "SFTTrainer supports neither processing_class nor tokenizer."
        )

    trainer = SFTTrainer(**trainer_kwargs)

    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    trainer.train()
    trainer.evaluate()

    adapter_dir = Path(args.output_dir) / "lora_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    print(f"Saved LoRA adapter to: {adapter_dir}")


if __name__ == "__main__":
    main()
