#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
规划模型 A/B 评估脚本

用途：
1) 横向对比：无规划 / Kimi / 星火
2) 纵向对比：首条规划记录前后
3) 输出提升指标：绝对提升（百分点）与相对提升（%）
4) 支持剔除基础设施异常（401 / Connection error / API 连接与超时类）

用法示例：
    python evaluate_planner_ab.py
    python evaluate_planner_ab.py --history memory/history.jsonl
    python evaluate_planner_ab.py --exclude-infra
    python evaluate_planner_ab.py --output reports/planner_ab_report.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_HISTORY = Path("memory/history.jsonl")


def classify_result(result_summary: str) -> str:
    """分类单条记录：success | partial | failure | unknown"""
    text = (result_summary or "").strip()
    if not text:
        return "unknown"

    if (
        "Model error" in text
        or "Error code:" in text
        or "Connection error" in text
        or "Max steps reached" in text
    ):
        return "failure"

    if "Take_over" in text or "do(action=" in text[:50] or "没有安装" in text or "未安装" in text:
        return "partial"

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
    for phrase in success_phrases:
        if phrase in text:
            return "success"

    if ("¥" in text and len(text) > 80) or ("价格" in text and "商品" in text):
        return "success"

    return "partial"


def is_infra_failure(result_summary: str) -> bool:
    """是否属于基础设施失败（可选剔除）：401、连接错误、API 连接/超时类（与 evaluate_agent.is_infra_failure 口径一致）"""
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


def planner_group(record: Dict[str, Any]) -> str:
    """
    分组：
    - no_plan
    - plan_kimi
    - plan_spark
    - plan_other
    """
    kp = record.get("kimi_plan")
    if not isinstance(kp, dict):
        return "no_plan"
    source = str(kp.get("planner_source") or "kimi").strip().lower()
    if source == "kimi":
        return "plan_kimi"
    if source == "spark":
        return "plan_spark"
    return "plan_other"


def safe_pct(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return round(numerator * 100.0 / denominator, 1)


def relative_change(base: float, target: float) -> Optional[float]:
    """
    相对提升百分比：
        (target - base) / base * 100
    base=0 时返回 None
    """
    if base == 0:
        return None
    return round((target - base) / base * 100.0, 1)


@dataclass
class GroupStats:
    name: str
    total: int
    success_count: int
    partial_count: int
    failure_count: int
    unknown_count: int
    infra_failure_count: int
    success_rate_pct: float
    partial_rate_pct: float
    failure_rate_pct: float
    effective_rate_pct: float  # success + partial

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "total": self.total,
            "success_count": self.success_count,
            "partial_count": self.partial_count,
            "failure_count": self.failure_count,
            "unknown_count": self.unknown_count,
            "infra_failure_count": self.infra_failure_count,
            "success_rate_pct": self.success_rate_pct,
            "partial_rate_pct": self.partial_rate_pct,
            "failure_rate_pct": self.failure_rate_pct,
            "effective_rate_pct": self.effective_rate_pct,
        }


def compute_group_stats(name: str, records: List[Dict[str, Any]]) -> GroupStats:
    total = len(records)
    success = sum(1 for r in records if r["_status"] == "success")
    partial = sum(1 for r in records if r["_status"] == "partial")
    failure = sum(1 for r in records if r["_status"] == "failure")
    unknown = sum(1 for r in records if r["_status"] == "unknown")
    infra = sum(1 for r in records if r["_infra_failure"])
    return GroupStats(
        name=name,
        total=total,
        success_count=success,
        partial_count=partial,
        failure_count=failure,
        unknown_count=unknown,
        infra_failure_count=infra,
        success_rate_pct=safe_pct(success, total),
        partial_rate_pct=safe_pct(partial, total),
        failure_rate_pct=safe_pct(failure, total),
        effective_rate_pct=safe_pct(success + partial, total),
    )


def read_history(history_path: Path) -> List[Dict[str, Any]]:
    if not history_path.is_file():
        return []
    records: List[Dict[str, Any]] = []
    for line in history_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except Exception:
            continue
    return records


def build_comparison(base: GroupStats, target: GroupStats) -> Dict[str, Any]:
    succ_abs = round(target.success_rate_pct - base.success_rate_pct, 1)
    eff_abs = round(target.effective_rate_pct - base.effective_rate_pct, 1)
    return {
        "base": base.name,
        "target": target.name,
        "success_abs_pp": succ_abs,
        "success_relative_pct": relative_change(base.success_rate_pct, target.success_rate_pct),
        "effective_abs_pp": eff_abs,
        "effective_relative_pct": relative_change(base.effective_rate_pct, target.effective_rate_pct),
    }


def run_evaluation(
    history_path: Path,
    exclude_infra: bool = False,
    limit: int = 0,
) -> Dict[str, Any]:
    raw_records = read_history(history_path)
    if limit > 0:
        raw_records = raw_records[-limit:]

    records: List[Dict[str, Any]] = []
    for rec in raw_records:
        rec["_status"] = classify_result(str(rec.get("result_summary") or ""))
        rec["_infra_failure"] = is_infra_failure(str(rec.get("result_summary") or ""))
        rec["_planner_group"] = planner_group(rec)
        records.append(rec)

    if exclude_infra:
        records = [r for r in records if not r["_infra_failure"]]

    if not records:
        return {
            "total": 0,
            "message": "无可分析数据（可能历史为空，或剔除基础设施异常后无样本）。",
        }

    no_plan = [r for r in records if r["_planner_group"] == "no_plan"]
    plan_kimi = [r for r in records if r["_planner_group"] == "plan_kimi"]
    plan_spark = [r for r in records if r["_planner_group"] == "plan_spark"]
    plan_other = [r for r in records if r["_planner_group"] == "plan_other"]
    plan_any = [r for r in records if r["_planner_group"] != "no_plan"]

    idx_first_plan = next((i for i, r in enumerate(records) if r["_planner_group"] != "no_plan"), None)
    pre = records[:idx_first_plan] if idx_first_plan is not None else records
    post = records[idx_first_plan:] if idx_first_plan is not None else []

    group_stats = {
        "overall": compute_group_stats("overall", records).to_dict(),
        "no_plan": compute_group_stats("no_plan", no_plan).to_dict(),
        "plan_any": compute_group_stats("plan_any", plan_any).to_dict(),
        "plan_kimi": compute_group_stats("plan_kimi", plan_kimi).to_dict(),
        "plan_spark": compute_group_stats("plan_spark", plan_spark).to_dict(),
        "plan_other": compute_group_stats("plan_other", plan_other).to_dict(),
        "pre_plan": compute_group_stats("pre_plan", pre).to_dict(),
        "post_plan": compute_group_stats("post_plan", post).to_dict(),
    }

    no_plan_stats = compute_group_stats("no_plan", no_plan)
    plan_any_stats = compute_group_stats("plan_any", plan_any)
    pre_stats = compute_group_stats("pre_plan", pre)
    post_stats = compute_group_stats("post_plan", post)
    kimi_stats = compute_group_stats("plan_kimi", plan_kimi)
    spark_stats = compute_group_stats("plan_spark", plan_spark)

    comparisons = {
        "horizontal_no_plan_vs_plan_any": build_comparison(no_plan_stats, plan_any_stats),
        "horizontal_spark_vs_kimi": build_comparison(spark_stats, kimi_stats),
        "longitudinal_pre_vs_post": build_comparison(pre_stats, post_stats),
    }

    return {
        "total": len(records),
        "history_path": str(history_path),
        "exclude_infra": exclude_infra,
        "limit": limit,
        "group_stats": group_stats,
        "comparisons": comparisons,
    }


def print_report(report: Dict[str, Any]) -> None:
    if report.get("total", 0) == 0:
        print(report.get("message", "无数据"))
        return

    print("=" * 72)
    print("规划模型 A/B 评估报告")
    print("=" * 72)
    print(f"样本总数: {report['total']}")
    print(f"历史文件: {report['history_path']}")
    print(f"剔除基础设施异常: {report['exclude_infra']}")
    print()

    print("一、分组指标（成功率 / 有效完成率）")
    for key in (
        "overall",
        "no_plan",
        "plan_any",
        "plan_kimi",
        "plan_spark",
        "pre_plan",
        "post_plan",
    ):
        s = report["group_stats"][key]
        print(
            f"- {s['name']:<10} N={s['total']:<4} "
            f"success={s['success_rate_pct']:>5.1f}% "
            f"effective={s['effective_rate_pct']:>5.1f}% "
            f"failure={s['failure_rate_pct']:>5.1f}% "
            f"infra_fail={s['infra_failure_count']}"
        )

    print()
    print("二、提升对比（绝对提升百分点 / 相对提升%）")
    for name, cmp_data in report["comparisons"].items():
        succ_rel = cmp_data["success_relative_pct"]
        eff_rel = cmp_data["effective_relative_pct"]
        succ_rel_str = "NA" if succ_rel is None else f"{succ_rel:+.1f}%"
        eff_rel_str = "NA" if eff_rel is None else f"{eff_rel:+.1f}%"
        print(
            f"- {name}: "
            f"success {cmp_data['success_abs_pp']:+.1f}pp ({succ_rel_str}), "
            f"effective {cmp_data['effective_abs_pp']:+.1f}pp ({eff_rel_str})"
        )

    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="规划模型与执行结果对比评估")
    parser.add_argument(
        "--history",
        type=str,
        default=str(DEFAULT_HISTORY),
        help="history.jsonl 路径",
    )
    parser.add_argument(
        "--exclude-infra",
        action="store_true",
        help="剔除基础设施失败（401、Connection error、APIConnectionError、APITimeoutError）",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="只分析最近 N 条（0 表示全部）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="输出 JSON 报告文件路径（可选）",
    )
    args = parser.parse_args()

    report = run_evaluation(
        history_path=Path(args.history),
        exclude_infra=args.exclude_infra,
        limit=args.limit,
    )

    print_report(report)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已写入报告: {output_path}")


if __name__ == "__main__":
    main()
