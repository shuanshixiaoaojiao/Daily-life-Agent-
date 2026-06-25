#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能体性能测评脚本

基于 memory/history.jsonl 分析任务执行情况，输出测评报告。
用法：
    python evaluate_agent.py                         # 分析全部历史
    python evaluate_agent.py --limit 50              # 最近 50 条
    python evaluate_agent.py --output report.json    # 输出 JSON
    python evaluate_agent.py --exclude-infra         # 剔除 401 / 连接与网络类 API 异常后再统计
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

BASE_DIR = Path(__file__).resolve().parent
HISTORY_FILE = BASE_DIR / "memory" / "history.jsonl"


def is_infra_failure(result_summary: str) -> bool:
    """
    基础设施类失败：不参与「任务能力」口径统计。
    含鉴权 401、连接错误、常见网络层 API 异常（与 evaluate_planner_ab 中 401+Connection 对齐并略扩展超时类）。
    """
    text = result_summary or ""
    if "Error code: 401" in text:
        return True
    if "Connection error" in text:
        return True
    if "APITimeoutError" in text:
        return True
    if "APIConnectionError" in text:
        return True
    return False


def _classify_result(rec: Dict[str, Any]) -> str:
    """分类单条记录：success | partial | failure"""
    res = (rec.get("result_summary") or "").strip()
    if not res:
        return "unknown"

    # 失败：模型/连接错误
    if "Model error" in res or "Error code:" in res or "Connection error" in res:
        return "failure"
    if "Max steps reached" in res:
        return "failure"

    # 部分成功：需要用户接管（Take_over）、或应用未安装
    if "Take_over" in res or "do(action=" in res[:50]:
        return "partial"
    if "没有安装" in res or "未安装" in res:
        return "partial"

    # 成功：任务完成、已找到、已打开、已添加等
    success_phrases = [
        "任务完成",
        "任务已完成",
        "已经成功",
        "已成功",
        "已找到",
        "已打开",
        "已添加",
        "已经找到",
        "已经打开",
        "已经添加",
        "订单已准备",
        "订单已准备好",
        "准备好外卖",
        "推荐产品",
    ]
    for p in success_phrases:
        if p in res:
            return "success"

    # 有较完整的结果描述（含价格、商品等）视为成功
    if "¥" in res and len(res) > 80:
        return "success"
    if "价格" in res and "商品" in res:
        return "success"

    return "partial"


def load_history(limit: int = 0) -> List[Dict[str, Any]]:
    """加载历史记录"""
    if not HISTORY_FILE.is_file():
        return []
    records = []
    for line in HISTORY_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except Exception:
            continue
    if limit > 0:
        records = records[-limit:]
    return records


def extract_error_type(res: str) -> str:
    """提取错误类型"""
    if "Error code: 401" in res:
        return "401_认证失败"
    if "Error code: 404" in res:
        return "404_模型未找到"
    if "Error code: 400" in res:
        return "400_参数错误"
    if "Connection error" in res:
        return "连接错误"
    if "Max steps reached" in res:
        return "步数超限"
    return "其他"


def run_evaluation(
    limit: int = 0,
    output_json: str | None = None,
    exclude_infra: bool = False,
) -> Dict[str, Any]:
    """执行测评并返回结果。exclude_infra=True 时剔除 401、Connection error、API 连接/超时类摘要后再算占比。"""
    records = load_history(limit)
    if not records:
        return {
            "total": 0,
            "message": "无历史记录，无法测评。请先运行智能体执行一些任务。",
        }

    success = []
    partial = []
    failure = []
    error_types: Dict[str, int] = defaultdict(int)
    excluded_infra: List[Dict[str, Any]] = []

    for rec in records:
        res = rec.get("result_summary", "") or ""
        if exclude_infra and is_infra_failure(res):
            excluded_infra.append(rec)
            continue

        status = _classify_result(rec)
        rec["_status"] = status

        if status == "success":
            success.append(rec)
        elif status == "partial":
            partial.append(rec)
        else:
            failure.append(rec)
            err = extract_error_type(res)
            error_types[err] += 1

    total = len(records)
    effective_total = total - len(excluded_infra)
    if exclude_infra and effective_total == 0:
        return {
            "eval_time": datetime.now().isoformat(),
            "total": total,
            "exclude_infra": True,
            "excluded_infra_count": len(excluded_infra),
            "effective_total": 0,
            "message": "剔除基础设施/连接类记录后无剩余样本，无法计算成功率。",
        }

    denom = effective_total if exclude_infra else total
    success_rate = len(success) / denom * 100 if denom else 0
    partial_rate = len(partial) / denom * 100 if denom else 0
    failure_rate = len(failure) / denom * 100 if denom else 0

    report: Dict[str, Any] = {
        "eval_time": datetime.now().isoformat(),
        "total": total,
        "success_count": len(success),
        "partial_count": len(partial),
        "failure_count": len(failure),
        "success_rate_pct": round(success_rate, 1),
        "partial_rate_pct": round(partial_rate, 1),
        "failure_rate_pct": round(failure_rate, 1),
        "error_breakdown": dict(error_types),
        "sample_success": [r.get("task", "")[:50] for r in success[-3:]],
        "sample_failure": [r.get("task", "")[:50] for r in failure[-3:]],
    }
    if exclude_infra:
        report["exclude_infra"] = True
        report["excluded_infra_count"] = len(excluded_infra)
        report["effective_total"] = effective_total

    if output_json:
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    return report


def print_report(report: Dict[str, Any]) -> None:
    """打印测评报告"""
    print()
    print("=" * 60)
    print("  AutoGLM 智能体测评报告")
    print("=" * 60)
    print(f"  测评时间: {report.get('eval_time', '')[:19]}")
    print()

    if report.get("total", 0) == 0:
        print(report.get("message", "无数据"))
        print()
        return

    total = report["total"]
    print(f"  总任务数: {total}")
    if report.get("exclude_infra"):
        ex = report.get("excluded_infra_count", 0)
        eff = report.get("effective_total", total)
        print(f"  已剔除基础设施/连接类: {ex} 条（401、Connection error、API 连接/超时等）")
        print(f"  参与统计条数: {eff}")
    print()
    print("  结果分布:")
    denom_note = "（分母为参与统计条数）" if report.get("exclude_infra") else ""
    print(f"    - 成功: {report['success_count']} ({report['success_rate_pct']}%{denom_note})")
    print(f"    - 部分成功: {report['partial_count']} ({report['partial_rate_pct']}%{denom_note})")
    print(f"    - 失败: {report['failure_count']} ({report['failure_rate_pct']}%{denom_note})")
    print()

    if report.get("error_breakdown"):
        print("  失败原因分布:")
        for err, cnt in sorted(report["error_breakdown"].items(), key=lambda x: -x[1]):
            print(f"    - {err}: {cnt} 次")
        print()

    if report.get("sample_success"):
        print("  成功样例:")
        for s in report["sample_success"]:
            print(f"    - {s}...")
        print()

    if report.get("sample_failure"):
        print("  失败样例:")
        for s in report["sample_failure"]:
            print(f"    - {s}...")
        print()

    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="智能体性能测评")
    parser.add_argument("--limit", type=int, default=0, help="只分析最近 N 条（0=全部）")
    parser.add_argument("--output", "-o", type=str, default=None, help="输出 JSON 报告路径")
    parser.add_argument(
        "--exclude-infra",
        action="store_true",
        help="剔除 401、Connection error、APIConnectionError、APITimeoutError 后再统计占比",
    )
    args = parser.parse_args()

    report = run_evaluation(
        limit=args.limit,
        output_json=args.output,
        exclude_infra=args.exclude_infra,
    )
    print_report(report)


if __name__ == "__main__":
    main()
