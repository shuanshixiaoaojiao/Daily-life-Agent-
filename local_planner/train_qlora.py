#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import os
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer


SYSTEM_PROMPT = (
    "你是一个“提示词优化 + 偏好落地 + 任务拆解”的规划器。"
    "输入包含用户原话、用户画像（尤其喜欢/忌口）与近期历史。"
    "你必须输出严格 JSON（只输出 JSON，不要多余文本）。"
    "JSON 字段固定：preference_alignment（字符串）、steps（字符串数组）、phone_task（字符串）。"
    "如果用户原话已经明确指定口味/商品，不要擅自改写；若画像存在更具体偏好可用于具体化，则在不违背用户明确指定的前提下具体化。"
)


def build_user_block(example_input: Dict[str, Any]) -> str:
    user_text = (example_input.get("user_text") or "").strip()
    profile = example_input.get("profile") or {}
    recent = example_input.get("recent_history") or []
    return (
        "【用户原话】\n"
        f"{user_text}\n\n"
        "【用户画像（JSON）】\n"
        f"{json.dumps(profile, ensure_ascii=False)}\n\n"
        "【近期历史（JSON）】\n"
        f"{json.dumps(recent, ensure_ascii=False)}\n\n"
        "请只输出严格 JSON："
    )


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def to_sft_text(row: Dict[str, Any], tokenizer: AutoTokenizer) -> str:
    inp = row["input"]
    out = row["output"]
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_block(inp)},
        {"role": "assistant", "content": out},
    ]
    # 统一使用 chat template（Qwen2.5 支持）
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", type=str, required=True)
    p.add_argument("--train_file", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--max_seq_len", type=int, default=768)
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=16)
    p.add_argument(
        "--allow_cpu",
        action="store_true",
        help="允许在 CPU 上运行（极慢，不推荐）。默认无 CUDA 时直接退出。",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    train_path = Path(args.train_file)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[env] python: {os.sys.executable}", flush=True)
    print(f"[env] torch: {torch.__version__}", flush=True)
    print(f"[env] torch.cuda: {getattr(torch.version, 'cuda', None)}", flush=True)
    print(f"[env] cuda_available: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"[env] cuda_device: {torch.cuda.get_device_name(0)}", flush=True)
    else:
        msg = (
            "未检测到 CUDA（torch.cuda.is_available()=False）。"
            "在 CPU 上训练 7B QLoRA 会非常慢且大概率不可行。"
            "请先安装支持 CUDA 的 PyTorch，并确认在同一 conda 环境中。"
        )
        if not args.allow_cpu:
            raise RuntimeError(msg + " 如确需 CPU 试跑，请加 --allow_cpu。")
        print("[warn] " + msg, flush=True)
    print(f"[cfg] base_model: {args.base_model}", flush=True)
    print(f"[cfg] train_file: {train_path}", flush=True)
    print(f"[cfg] output_dir: {out_dir}", flush=True)
    print(f"[cfg] max_seq_len: {args.max_seq_len}", flush=True)
    print(f"[cfg] lora_r: {args.lora_r}  grad_accum: {args.grad_accum}  batch_size: {args.batch_size}", flush=True)

    try:
        print("[stage] load tokenizer...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        print("[stage] tokenizer loaded.", flush=True)
    except Exception:
        print("[error] failed to load tokenizer", flush=True)
        traceback.print_exc()
        raise

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    try:
        print("[stage] load model (4-bit) ... this may take a while", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            quantization_config=bnb,
            device_map="auto",
            trust_remote_code=True,
        )
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        print("[stage] model loaded.", flush=True)
    except Exception:
        print("[error] failed to load model", flush=True)
        traceback.print_exc()
        raise

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    try:
        print("[stage] load dataset...", flush=True)
        rows = load_jsonl(train_path)
        print(f"[stage] dataset rows: {len(rows)}", flush=True)
        texts = [to_sft_text(r, tokenizer) for r in rows]
        ds = Dataset.from_dict({"text": texts})
        print("[stage] dataset prepared.", flush=True)
    except Exception:
        print("[error] failed to prepare dataset", flush=True)
        traceback.print_exc()
        raise

    targs = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        logging_steps=10,
        save_steps=100,
        save_total_limit=2,
        bf16=False,
        fp16=True,
        optim="paged_adamw_8bit",
        report_to=[],
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds,
        dataset_text_field="text",
        max_seq_length=args.max_seq_len,
        peft_config=lora,
        args=targs,
    )

    try:
        print("[stage] start training...", flush=True)
        trainer.train()
        print("[stage] training finished.", flush=True)
    except Exception:
        print("[error] training failed", flush=True)
        traceback.print_exc()
        raise
    trainer.model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    print(f"训练完成，LoRA 已保存到：{out_dir}")


if __name__ == "__main__":
    main()

