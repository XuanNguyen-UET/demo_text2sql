import argparse
import inspect
import json
import os
import random
import re
import sqlite3
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset
from peft import PeftModel
from trl import GRPOConfig, GRPOTrainer
from unsloth import FastLanguageModel, is_bfloat16_supported


MODEL_NAME = "Qwen/Qwen2.5-Coder-7B-Instruct"

SYSTEM_PROMPT = (
    "You are a Text-to-SQL assistant specialized in SQLite. "
    "Given a database schema, draft SQL candidates, their execution results, and a natural language question, "
    "analyze the candidates and select the correct SQL query. "
    "One of the draft SQL queries is correct. "
    "Return your reasoning inside <think>...</think> and the final SQL only inside <answer>...</answer>. "
    "The final SQL must be a read-only SQLite query starting with SELECT or WITH. "
    "Do not use Markdown code blocks. "
    "Do not write explanations after </answer>."
)

READONLY_PATTERN = re.compile(r"^\s*(SELECT|WITH)\b", flags=re.IGNORECASE)
BLOCKED_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA)\b",
    flags=re.IGNORECASE,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_json_records(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as file:
        records = json.load(file)
    if not isinstance(records, list):
        raise ValueError("The GRPO dataset must be a JSON list.")
    return records


def clean_input_seq_for_grpo(input_seq: str) -> str:
    text = input_seq.strip()
    text = re.sub(
        r"^\s*You first thinks about the reasoning process in the mind and then provides the user with the answer\.\s*",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    text = re.sub(r"\n\s*Output Format:\s*.*$", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    text = re.sub(r"\n\s*Let me solve this step by step\.\s*$", "", text, flags=re.IGNORECASE).strip()
    return (
        text
        + "\n\nResponse Format:\n"
        + "Return your answer using exactly this format:\n"
        + "<think>\n"
        + "Reasoning for selecting the correct draft SQL.\n"
        + "</think>\n"
        + "<answer>\n"
        + "Final SQLite SQL query only.\n"
        + "</answer>"
    )


def build_prompt_messages(input_seq: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": clean_input_seq_for_grpo(input_seq)},
    ]


def normalize_sql(sql: str) -> str:
    sql = sql.strip()
    sql = re.sub(r"```(?:sql|sqlite)?", "", sql, flags=re.IGNORECASE).strip()
    sql = sql.replace("```", "").strip()
    sql = re.sub(r"^\s*--.*?$", "", sql, flags=re.MULTILINE).strip()
    return sql.rstrip(";").strip() + ";"


def is_readonly_sql(sql: str) -> bool:
    sql = normalize_sql(sql)
    return bool(READONLY_PATTERN.search(sql)) and not bool(BLOCKED_SQL_PATTERN.search(sql))


def completion_to_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        return completion.get("content", "")
    if isinstance(completion, list):
        if not completion:
            return ""
        if isinstance(completion[0], dict):
            return "".join(message.get("content", "") for message in completion)
        return "".join(str(part) for part in completion)
    return str(completion)


def extract_sql_from_completion(completion: Any) -> str | None:
    text = completion_to_text(completion)
    answer_match = re.search(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if answer_match:
        return normalize_sql(answer_match.group(1))
    sql_block_match = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if sql_block_match:
        return normalize_sql(sql_block_match.group(1))
    sql_match = re.search(r"\b(?:SELECT|WITH)\b.*?;", text, flags=re.DOTALL | re.IGNORECASE)
    if sql_match:
        return normalize_sql(sql_match.group(0))
    return None


def get_sqlite_path(database_dir: str | Path, db_id: str) -> Path:
    db_dir = Path(database_dir) / db_id
    candidates = [db_dir / f"{db_id}.sqlite", db_dir / f"{db_id}.db", db_dir / f"{db_id}.sqlite3"]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    sqlite_files = list(db_dir.glob("*.sqlite")) + list(db_dir.glob("*.db")) + list(db_dir.glob("*.sqlite3"))
    if sqlite_files:
        return sqlite_files[0]
    raise FileNotFoundError(f"No SQLite file found for db_id={db_id} in {db_dir}")


def canonicalize_result(rows: list[tuple]) -> tuple[tuple[str, ...], ...]:
    normalized_rows = []
    for row in rows:
        normalized_rows.append(tuple("" if value is None else str(value) for value in row))
    return tuple(sorted(normalized_rows))


class SQLiteRewardExecutor:
    def __init__(self, database_dir: str | Path, timeout_sec: int = 8, max_rows: int = 200) -> None:
        self.database_dir = Path(database_dir)
        self.timeout_sec = timeout_sec
        self.max_rows = max_rows

    @lru_cache(maxsize=4096)
    def execute_cached(self, db_id: str, sql: str) -> tuple[str, str | None, tuple[tuple[str, ...], ...]]:
        result = self.execute(db_id, sql)
        if result["status"] != "success":
            return result["status"], result["error"], tuple()
        return result["status"], None, result["canonical_result"]

    def execute(self, db_id: str, sql: str) -> dict[str, Any]:
        sql = normalize_sql(sql)
        if not is_readonly_sql(sql):
            return {"status": "blocked", "error": "SQL is not read-only.", "canonical_result": tuple(), "elapsed_sec": 0.0}
        db_path = get_sqlite_path(self.database_dir, db_id)
        start_time = time.time()
        try:
            with sqlite3.connect(db_path, timeout=self.timeout_sec) as conn:
                deadline = start_time + self.timeout_sec

                def progress_handler() -> int:
                    return 1 if time.time() > deadline else 0

                conn.set_progress_handler(progress_handler, 10000)
                cursor = conn.cursor()
                cursor.execute(sql)
                rows = cursor.fetchmany(self.max_rows + 1)
            return {
                "status": "success",
                "error": None,
                "canonical_result": canonicalize_result(rows[: self.max_rows]),
                "elapsed_sec": time.time() - start_time,
            }
        except Exception as exc:
            error_text = str(exc)
            status = "timeout" if "interrupted" in error_text.lower() else "error"
            return {"status": status, "error": error_text, "canonical_result": tuple(), "elapsed_sec": time.time() - start_time}


def make_reward_functions(executor: SQLiteRewardExecutor):
    def format_reward_func(completions, **kwargs) -> list[float]:
        rewards = []
        for completion in completions:
            text = completion_to_text(completion)
            reward = 0.0
            reward += 0.3 if re.search(r"<think>.*?</think>", text, flags=re.DOTALL | re.IGNORECASE) else 0.0
            reward += 0.5 if re.search(r"<answer>.*?</answer>", text, flags=re.DOTALL | re.IGNORECASE) else 0.0
            reward += 0.2 if "```" not in text else 0.0
            rewards.append(reward)
        return rewards

    def sql_safety_reward_func(completions, **kwargs) -> list[float]:
        rewards = []
        for completion in completions:
            sql = extract_sql_from_completion(completion)
            if sql is None:
                rewards.append(0.0)
                continue
            rewards.append((0.5 if sql.upper().startswith(("SELECT", "WITH")) else 0.0) + (0.5 if is_readonly_sql(sql) else 0.0))
        return rewards

    def execution_reward_func(completions, db_id, **kwargs) -> list[float]:
        rewards = []
        for completion, current_db_id in zip(completions, db_id):
            sql = extract_sql_from_completion(completion)
            if sql is None or not is_readonly_sql(sql):
                rewards.append(-0.5)
                continue
            status, error, result = executor.execute_cached(current_db_id, sql)
            if status == "success":
                rewards.append(1.0 if len(result) > 0 else 0.6)
            elif status == "timeout":
                rewards.append(-0.8)
            else:
                rewards.append(-0.5)
        return rewards

    def execution_match_reward_func(completions, db_id, output, **kwargs) -> list[float]:
        rewards = []
        for completion, current_db_id, gold_sql in zip(completions, db_id, output):
            pred_sql = extract_sql_from_completion(completion)
            if pred_sql is None or not is_readonly_sql(pred_sql):
                rewards.append(0.0)
                continue
            pred_status, pred_error, pred_result = executor.execute_cached(current_db_id, pred_sql)
            gold_status, gold_error, gold_result = executor.execute_cached(current_db_id, normalize_sql(gold_sql))
            rewards.append(3.0 if pred_status == "success" and gold_status == "success" and pred_result == gold_result else 0.0)
        return rewards

    return [format_reward_func, sql_safety_reward_func, execution_reward_func, execution_match_reward_func]


def build_grpo_dataset(records: list[dict[str, Any]], limit: int | None = None) -> Dataset:
    rows = []
    selected_records = records if limit is None else records[:limit]
    for item in selected_records:
        rows.append(
            {
                "prompt": build_prompt_messages(item["input_seq"]),
                "id": item.get("id"),
                "db_id": item["db_id"],
                "output": normalize_sql(item["output"]),
                "question": item.get("question", ""),
            }
        )
    return Dataset.from_list(rows)


def load_model_with_sft_adapter(args: argparse.Namespace):
    try:
        from unsloth import PatchFastRL
        PatchFastRL("GRPO", FastLanguageModel)
    except Exception:
        pass
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )
    model = PeftModel.from_pretrained(model, args.sft_adapter_dir, is_trainable=True)
    if hasattr(FastLanguageModel, "for_training"):
        model = FastLanguageModel.for_training(model)
    return model, tokenizer


def build_grpo_config(args: argparse.Namespace) -> GRPOConfig:
    config_kwargs = {
        "output_dir": args.output_dir,
        "learning_rate": args.learning_rate,
        "adam_beta1": 0.9,
        "adam_beta2": 0.99,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "lr_scheduler_type": "cosine",
        "optim": "adamw_8bit",
        "logging_steps": args.logging_steps,
        "bf16": is_bfloat16_supported(),
        "fp16": not is_bfloat16_supported(),
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "num_generations": args.num_generations,
        "max_prompt_length": args.max_prompt_length,
        "max_completion_length": args.max_completion_length,
        "max_steps": args.max_steps,
        "save_steps": args.save_steps,
        "max_grad_norm": args.max_grad_norm,
        "report_to": "none",
        "remove_unused_columns": False,
        "seed": args.seed,
    }
    supported_params = set(inspect.signature(GRPOConfig.__init__).parameters.keys())
    if "use_vllm" in supported_params:
        config_kwargs["use_vllm"] = False
    if "temperature" in supported_params:
        config_kwargs["temperature"] = args.temperature
    if "top_p" in supported_params:
        config_kwargs["top_p"] = args.top_p
    return GRPOConfig(**{key: value for key, value in config_kwargs.items() if key in supported_params})


def build_trainer(model, tokenizer, train_dataset: Dataset, reward_funcs: list, training_args: GRPOConfig):
    trainer_kwargs = {
        "model": model,
        "reward_funcs": reward_funcs,
        "args": training_args,
        "train_dataset": train_dataset,
    }
    trainer_params = set(inspect.signature(GRPOTrainer.__init__).parameters.keys())
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = GRPOTrainer(**trainer_kwargs)
    try:
        trainer.processing_class = tokenizer
    except Exception:
        pass
    try:
        trainer.tokenizer = tokenizer
    except Exception:
        pass
    return trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GRPO setup for Qwen2.5-Coder-7B-Instruct Text-to-SQL.")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--database_dir", type=str, required=True)
    parser.add_argument("--sft_adapter_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_seq_length", type=int, default=8192)
    parser.add_argument("--max_prompt_length", type=int, default=8192)
    parser.add_argument("--max_completion_length", type=int, default=768)
    parser.add_argument("--num_generations", type=int, default=4)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=50)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--warmup_ratio", type=float, default=0.10)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_grad_norm", type=float, default=0.3)
    parser.add_argument("--sql_timeout_sec", type=int, default=8)
    parser.add_argument("--max_result_rows", type=int, default=200)
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--save_steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["WANDB_DISABLED"] = "true"
    set_seed(args.seed)
    records = load_json_records(args.data_path)
    train_dataset = build_grpo_dataset(records, limit=args.limit)
    executor = SQLiteRewardExecutor(args.database_dir, timeout_sec=args.sql_timeout_sec, max_rows=args.max_result_rows)
    reward_funcs = make_reward_functions(executor)
    model, tokenizer = load_model_with_sft_adapter(args)
    training_args = build_grpo_config(args)
    trainer = build_trainer(model, tokenizer, train_dataset, reward_funcs, training_args)
    trainer.train()
    adapter_dir = Path(args.output_dir) / "grpo_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"Saved GRPO adapter to: {adapter_dir}")


if __name__ == "__main__":
    main()
