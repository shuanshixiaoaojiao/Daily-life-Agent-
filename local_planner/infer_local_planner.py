#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


SYSTEM_PROMPT = (
    "你是一个“提示词优化 + 偏好落地 + 任务拆解”的规划器。"
    "输入包含用户原话、用户画像（尤其喜欢/忌口）与近期历史。"
    "你必须输出严格 JSON（只输出 JSON，不要多余文本）。"
    "JSON 字段固定：preference_alignment（字符串）、steps（字符串数组）、phone_task（字符串）。"
)


def build_user_block(user_text: str, profile: Dict[str, Any], recent_history: List[Dict[str, Any]]) -> str:
    return (
        "【用户原话】\n"
        f"{user_text.strip()}\n\n"
        "【用户画像（JSON）】\n"
        f"{json.dumps(profile, ensure_ascii=False)}\n\n"
        "【近期历史（JSON）】\n"
        f"{json.dumps(recent_history, ensure_ascii=False)}\n\n"
        "请只输出严格 JSON："
    )


def extract_json(text: str) -> str:
    start = text.find("{")
    if start < 0:
        return text.strip()
    depth = 0
    in_str = False
    esc = False
    quote = ""
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == quote:
                in_str = False
            continue
        if c in "\"'":
            in_str = True
            quote = c
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return text[start:].strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", type=str, required=True)
    ap.add_argument("--lora_dir", type=str, required=True)
    ap.add_argument("--user_text", type=str, required=True)
    ap.add_argument("--profile_file", type=str, default="memory/user_profile.json")
    ap.add_argument("--max_tokens", type=int, default=800)
    args = ap.parse_args()

    profile_path = Path(args.profile_file)
    profile = {}
    if profile_path.is_file():
        try:
            profile = json.loads(profile_path.read_text(encoding="utf-8"))
        except Exception:
            profile = {}

    recent_history: List[Dict[str, Any]] = []

    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb,
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, args.lora_dir)
    model.eval()

    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_block(args.user_text, profile, recent_history)},
    ]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=args.max_tokens,
            do_sample=False,
            temperature=0.0,
            pad_token_id=tok.eos_token_id,
        )

    text = tok.decode(out[0], skip_special_tokens=True)
    # 只打印模型新增部分更直观，但这里先做 JSON 抽取
    blob = extract_json(text)
    print(blob)
    try:
        obj = json.loads(blob)
        print("\n（解析成功）字段：", list(obj.keys()))
    except Exception as e:
        print("\n（解析失败）", e)


if __name__ == "__main__":
    main()

