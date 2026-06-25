#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple


REQUIRED_OUTPUT_KEYS = ["preference_alignment", "steps", "phone_task"]


def _err(msg: str) -> None:
    print(msg, file=sys.stderr)


def validate_line(obj: Dict[str, Any], line_no: int) -> List[str]:
    errors: List[str] = []
    if "input" not in obj or "output" not in obj:
        errors.append("必须包含 input 与 output 字段")
        return errors

    inp = obj.get("input") or {}
    if not isinstance(inp, dict):
        errors.append("input 必须是对象(dict)")
        return errors

    user_text = inp.get("user_text")
    if not isinstance(user_text, str) or not user_text.strip():
        errors.append("input.user_text 必须是非空字符串")

    out = obj.get("output")
    if not isinstance(out, str) or not out.strip():
        errors.append("output 必须是非空 JSON 字符串")
        return errors

    try:
        out_obj = json.loads(out)
    except Exception as e:
        errors.append(f"output 不是合法 JSON：{e}")
        return errors

    if not isinstance(out_obj, dict):
        errors.append("output JSON 解析后必须是对象(dict)")
        return errors

    for k in REQUIRED_OUTPUT_KEYS:
        if k not in out_obj:
            errors.append(f"output 缺少字段：{k}")

    if "steps" in out_obj and not isinstance(out_obj["steps"], list):
        errors.append("output.steps 必须是数组(list)")
    if "steps" in out_obj and isinstance(out_obj["steps"], list):
        if not out_obj["steps"]:
            errors.append("output.steps 不能为空")
        else:
            for i, s in enumerate(out_obj["steps"]):
                if not isinstance(s, str) or not s.strip():
                    errors.append(f"output.steps[{i}] 必须是非空字符串")

    for k in ("preference_alignment", "phone_task"):
        if k in out_obj and (not isinstance(out_obj[k], str) or not out_obj[k].strip()):
            errors.append(f"output.{k} 必须是非空字符串")

    return errors


def main() -> int:
    if len(sys.argv) < 2:
        _err("用法：python local_planner/validate_dataset.py local_planner/data/train.jsonl")
        return 2
    p = Path(sys.argv[1])
    if not p.is_file():
        _err(f"文件不存在：{p}")
        return 2

    bad = 0
    total = 0
    for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        total += 1
        try:
            obj = json.loads(line)
        except Exception as e:
            bad += 1
            _err(f"[第 {idx} 行] 不是合法 JSONL：{e}")
            continue
        errs = validate_line(obj, idx)
        if errs:
            bad += 1
            _err(f"[第 {idx} 行] 校验失败：")
            for m in errs:
                _err(f"  - {m}")

    if total == 0:
        _err("没有读取到任何样本（文件为空？）")
        return 2

    if bad:
        _err(f"\n校验结束：{bad}/{total} 行有问题")
        return 1

    print(f"校验通过：{total} 条样本")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

