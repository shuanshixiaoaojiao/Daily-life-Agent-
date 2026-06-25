#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
将 memory/history.jsonl 中的记忆记录同步到 LangSmith。

依赖:
    pip install langsmith

所需环境变量:
    LANGSMITH_API_KEY   - 你的 LangSmith API Key
    LANGSMITH_PROJECT   - 目标项目名称（如: "phone-agent-memory"）
    LANGSMITH_ENDPOINT  - 可选，自定义 LangSmith 服务地址，默认官方 SaaS

使用示例:
    # 同步所有历史记录
    python sync_langsmith.py

    # 只同步最近 20 条
    python sync_langsmith.py --limit 20

脚本会为每条 history.jsonl 记录在 LangSmith 中创建一个 run，
以便在 LangSmith 的 UI 中统一查看「任务 + 结果」轨迹。
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from typing import Any, Dict, List

from langsmith import Client

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MEMORY_FILE = os.path.join(BASE_DIR, "memory", "history.jsonl")
DOTENV_FILE = os.path.join(BASE_DIR, ".env")


def _strip_quotes(value: str) -> str:
    v = value.strip()
    if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
        return v[1:-1].strip()
    return v


def _strip_inline_comment(value: str) -> str:
    """
    去掉 value 末尾的 # 注释（尽量不影响引号内的 #）。
    """
    s = value.rstrip()
    if "#" not in s:
        return s
    in_single = False
    in_double = False
    for i, ch in enumerate(s):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return s[:i].rstrip()
    return s


def load_env_from_dotenv_if_missing() -> None:
    """
    轻量加载 .env（不依赖 python-dotenv）。
    仅在 LANGSMITH_API_KEY / LANGSMITH_PROJECT 缺失时尝试读取。
    """
    if os.getenv("LANGSMITH_API_KEY") and os.getenv("LANGSMITH_PROJECT"):
        return
    if not os.path.isfile(DOTENV_FILE):
        return

    try:
        with open(DOTENV_FILE, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                # 兼容 bash 风格：export KEY=VALUE
                if key.startswith("export "):
                    key = key[len("export ") :].strip()

                value = _strip_inline_comment(value)
                value = _strip_quotes(value)

                # 只加载我们关心的变量（避免把 export 之类写错的键塞进环境）
                if key in {"LANGSMITH_API_KEY", "LANGSMITH_PROJECT", "LANGSMITH_ENDPOINT"}:
                    if key and value and not os.getenv(key):
                        os.environ[key] = value
    except Exception:
        # 读取失败不影响主流程
        return


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sync phone-agent memory history to LangSmith"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="仅同步最近 N 条记录；0 表示全部同步",
    )
    return parser.parse_args()


def load_history(limit: int = 0) -> List[Dict[str, Any]]:
    if not os.path.isfile(MEMORY_FILE):
        print(f"[!] 未找到记忆文件: {MEMORY_FILE}")
        return []

    records: List[Dict[str, Any]] = []
    with open(MEMORY_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                records.append(rec)
            except Exception as e:
                print(f"[!] 跳过无法解析的记录: {e}")

    if limit and limit > 0:
        records = records[-limit:]

    return records


def parse_ts(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        # 兼容 2025-02-22T10:00:00Z / 带时区的 ISO 格式
        if ts.endswith("Z"):
            ts = ts.replace("Z", "+00:00")
        return datetime.fromisoformat(ts)
    except Exception:
        return None


def main() -> None:
    args = parse_args()

    # 支持从项目根目录 .env 读取（无需手动 set）
    load_env_from_dotenv_if_missing()

    api_key = os.getenv("LANGSMITH_API_KEY")
    project = os.getenv("LANGSMITH_PROJECT")
    if not api_key or not project:
        print("[X] 请先配置 LangSmith 环境变量：")
        print("    set LANGSMITH_API_KEY=你的_API_Key")
        print("    set LANGSMITH_PROJECT=你的项目名称")
        print("    (PowerShell 对应为 $env:LANGSMITH_API_KEY / $env:LANGSMITH_PROJECT)")
        return

    client = Client()

    records = load_history(limit=args.limit)
    if not records:
        print("[!] 没有可同步的记录。")
        return

    print(f"[*] 准备同步 {len(records)} 条记录到 LangSmith 项目: {project}")

    for idx, rec in enumerate(records, start=1):
        task = rec.get("task") or ""
        enhanced = rec.get("enhanced_task") or ""
        result = rec.get("result_summary") or ""
        lang = rec.get("lang") or "cn"
        device_type = rec.get("device_type") or "adb"
        model = rec.get("model") or ""
        base_url = rec.get("base_url") or ""
        ts = parse_ts(rec.get("timestamp"))

        # 构造唯一 reference_id，便于将来去重/追踪
        reference_id = f"{rec.get('timestamp','')}::{task[:80]}"

        inputs = {
            "task": task,
            "enhanced_task": enhanced,
            "lang": lang,
            "device_type": device_type,
        }
        outputs = {
            "result_summary": result,
        }

        tags = [
            "phone-agent",
            "memory-sync",
            f"device:{device_type}",
            f"lang:{lang}",
        ]
        if model:
            tags.append(f"model:{model}")

        try:
            run = client.create_run(
                project_name=project,
                name="phone-agent-task",
                inputs=inputs,
                outputs=outputs,
                tags=tags,
                start_time=ts,
                end_time=ts,
                reference_example_id=None,
                reference_id=reference_id,
                extra={
                    "base_url": base_url,
                },
            )
            print(f"[{idx}/{len(records)}] 已创建 run: {run.id}")
        except Exception as e:
            print(f"[{idx}/{len(records)}] 创建 run 失败: {e}")

    print("[✓] 同步完成。请在 LangSmith 项目中查看这些 runs。")


if __name__ == "__main__":
    main()