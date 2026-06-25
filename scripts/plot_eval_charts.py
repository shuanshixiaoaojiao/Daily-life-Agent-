#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
根据测评 JSON 与 memory/history.jsonl 生成测评图表（PNG）。
依赖：pip install matplotlib

用法：
    python scripts/plot_eval_charts.py                    # 默认：端到端图剔除 401/连接/网络类 API 异常
    python scripts/plot_eval_charts.py --include-infra # 饼图含全部记录（含基础设施失败）
    python scripts/plot_eval_charts.py --planner-json reports/planner_ab_clean.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 文档快照：docs/测评报告.md 与 docs/智能体任务完成测试报告.md（用于「报告口径」对比图）
DOC_SNAPSHOTS = [
    {"label": "测评报告\n2026-03-24 (n=27)", "success": 10, "partial": 5, "failure": 12},
    {"label": "任务完成报告\n2026-04-08 (n=40)", "success": 18, "partial": 6, "failure": 16},
]


def _setup_matplotlib() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def plot_agent_report(report: dict, out_dir: Path, exclude_infra: bool) -> Path | None:
    import matplotlib.pyplot as plt

    if report.get("effective_total") == 0:
        return None
    total = report.get("effective_total", report.get("total", 0))
    if total == 0:
        return None

    labels = ["成功", "部分成功", "失败"]
    sizes = [
        report.get("success_count", 0),
        report.get("partial_count", 0),
        report.get("failure_count", 0),
    ]
    colors = ["#2ecc71", "#f39c12", "#e74c3c"]

    fig, ax = plt.subplots(figsize=(6, 5))
    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=labels,
        autopct=lambda p: f"{p:.1f}%\n({int(round(p * total / 100))})",
        colors=colors,
        startangle=90,
        textprops={"fontsize": 11},
    )
    for aut in autotexts:
        aut.set_fontsize(10)
    sub = "已剔除 401 / Connection / API 连接与超时" if exclude_infra else "全量记录"
    ax.set_title(f"端到端任务结果（{sub}，n={total}）", fontsize=12)
    suffix = "_exinfra" if exclude_infra else "_all"
    path = out_dir / f"01_agent_end_to_end_pie{suffix}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

    err = report.get("error_breakdown") or {}
    if err:
        fig2, ax2 = plt.subplots(figsize=(7, 4.5))
        items = sorted(err.items(), key=lambda x: -x[1])
        names = [k for k, _ in items]
        vals = [v for _, v in items]
        ax2.barh(names[::-1], vals[::-1], color="#3498db")
        ax2.set_xlabel("次数")
        sub2 = "剔除基础设施/连接后" if exclude_infra else "全量"
        ax2.set_title(f"失败原因分布（{sub2}）")
        fig2.tight_layout()
        p2 = out_dir / f"02_agent_failure_breakdown{suffix}.png"
        fig2.savefig(p2, dpi=150)
        plt.close(fig2)
        return path

    return path


def plot_doc_snapshots(out_dir: Path) -> Path:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(DOC_SNAPSHOTS))
    w = 0.25
    s = [d["success"] for d in DOC_SNAPSHOTS]
    p = [d["partial"] for d in DOC_SNAPSHOTS]
    f = [d["failure"] for d in DOC_SNAPSHOTS]
    ax.bar([i - w for i in x], s, width=w, label="成功", color="#2ecc71")
    ax.bar(x, p, width=w, label="部分成功", color="#f39c12")
    ax.bar([i + w for i in x], f, width=w, label="失败", color="#e74c3c")
    ax.set_xticks(list(x))
    ax.set_xticklabels([d["label"] for d in DOC_SNAPSHOTS], fontsize=10)
    ax.set_ylabel("条数")
    ax.legend()
    ax.set_title("文档中两次全量 history 统计对比（口径见 evaluate_agent.py）")
    fig.tight_layout()
    path = out_dir / "03_doc_history_snapshots.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_planner_ab(data: dict, out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    gs = data.get("group_stats") or {}
    order = [
        ("overall", "总体"),
        ("no_plan", "无规划"),
        ("plan_any", "有规划"),
        ("plan_kimi", "Kimi 规划"),
        ("plan_spark", "星火规划"),
        ("pre_plan", "规划前"),
        ("post_plan", "规划后"),
    ]
    names: list[str] = []
    succ: list[float] = []
    eff: list[float] = []
    totals: list[int] = []
    for key, zh in order:
        block = gs.get(key)
        if not block or block.get("total", 0) == 0:
            continue
        names.append(f"{zh}\n(n={block['total']})")
        succ.append(float(block.get("success_rate_pct", 0)))
        eff.append(float(block.get("effective_rate_pct", 0)))
        totals.append(int(block["total"]))

    if names:
        fig, ax = plt.subplots(figsize=(9, 5))
        idx = range(len(names))
        bw = 0.35
        ax.bar([i - bw / 2 for i in idx], succ, bw, label="成功率 %", color="#9b59b6")
        ax.bar([i + bw / 2 for i in idx], eff, bw, label="有效率 % (成功+部分)", color="#1abc9c")
        ax.set_xticks(list(idx))
        ax.set_xticklabels(names, fontsize=9)
        ax.set_ylabel("百分比")
        ax.set_ylim(0, 105)
        ax.legend(loc="upper right")
        ax.set_title("规划 A/B：各组成功率与有效率（数据来自 planner JSON）")
        fig.tight_layout()
        fig.savefig(out_dir / "04_planner_groups_rates.png", dpi=150)
        plt.close(fig)

    comp = data.get("comparisons") or {}
    if not comp:
        return

    labels_map = {
        "horizontal_no_plan_vs_plan_any": "无规划 vs 有规划\n(成功/有效 绝对百分点差)",
        "horizontal_spark_vs_kimi": "星火 vs Kimi\n(目标−基准，正值=Kimi更高)",
        "longitudinal_pre_vs_post": "规划前 vs 规划后",
    }
    keys_order = list(labels_map.keys())
    fig2, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    succ_pp = []
    eff_pp = []
    lbls = []
    for k in keys_order:
        if k not in comp:
            continue
        c = comp[k]
        lbls.append(labels_map[k])
        succ_pp.append(float(c.get("success_abs_pp", 0)))
        eff_pp.append(float(c.get("effective_abs_pp", 0)))

    x2 = range(len(lbls))
    w2 = 0.35
    axes[0].bar([i - w2 / 2 for i in x2], succ_pp, w2, label="成功率 Δpp", color="#e67e22")
    axes[0].axhline(0, color="#333", linewidth=0.8)
    axes[0].set_xticks(list(x2))
    axes[0].set_xticklabels(lbls, fontsize=8)
    axes[0].set_ylabel("百分点")
    axes[0].set_title("成功率 绝对差 (目标组 − 基准组)")
    axes[0].legend()

    axes[1].bar([i - w2 / 2 for i in x2], eff_pp, w2, color="#16a085")
    axes[1].axhline(0, color="#333", linewidth=0.8)
    axes[1].set_xticks(list(x2))
    axes[1].set_xticklabels(lbls, fontsize=8)
    axes[1].set_ylabel("百分点")
    axes[1].set_title("有效率 绝对差")

    fig2.suptitle("规划对比摘要（interpretation：小样本组需谨慎）", fontsize=12)
    fig2.tight_layout()
    fig2.savefig(out_dir / "05_planner_comparisons_pp.png", dpi=150)
    plt.close(fig2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--planner-json",
        type=Path,
        default=ROOT / "reports" / "planner_ab_clean.json",
        help="planner_ab 统计 JSON 路径",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "reports" / "charts",
        help="输出 PNG 目录",
    )
    parser.add_argument(
        "--include-infra",
        action="store_true",
        help="端到端饼图/失败分布包含 401 与连接类失败（默认剔除后再绘制）",
    )
    args = parser.parse_args()

    _setup_matplotlib()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    from evaluate_agent import run_evaluation

    exclude_infra = not args.include_infra
    agent_report = run_evaluation(limit=0, output_json=None, exclude_infra=exclude_infra)
    p1 = plot_agent_report(agent_report, out_dir, exclude_infra=exclude_infra)
    plot_doc_snapshots(out_dir)

    pj = args.planner_json
    if pj.is_file():
        data = json.loads(pj.read_text(encoding="utf-8"))
        plot_planner_ab(data, out_dir)
    else:
        print(f"跳过规划图：未找到 {pj}")

    print(f"图表已写入: {out_dir.resolve()}")
    if p1:
        for png in sorted(out_dir.glob("*.png")):
            print(f"  - {png.name}")
    else:
        print("  当前无 history 数据，仅生成文档对比与（若存在）规划图。")
        for png in sorted(out_dir.glob("*.png")):
            print(f"  - {png.name}")


if __name__ == "__main__":
    main()
