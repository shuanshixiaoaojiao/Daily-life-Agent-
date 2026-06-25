#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from emotion import extract_amount


@dataclass
class SafetyPolicy:
    risk_level: str  # low|medium|high
    require_confirmation: bool
    max_amount_without_confirm: float
    style: str  # neutral|gentle|firm

    def to_dict(self) -> Dict[str, Any]:
        return {
            "risk_level": self.risk_level,
            "require_confirmation": self.require_confirmation,
            "max_amount_without_confirm": self.max_amount_without_confirm,
            "style": self.style,
        }


def _join_list(items: List[str], limit: int = 6) -> str:
    cleaned = [str(x).strip() for x in items if str(x).strip()]
    if not cleaned:
        return ""
    if len(cleaned) > limit:
        cleaned = cleaned[:limit] + ["…"]
    return "、".join(cleaned)


def build_preference_context(profile: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """
    Build a compact preference summary string + a snapshot dict for history.jsonl.
    """
    basic = (profile or {}).get("basic_info", {}) or {}
    prefs = (profile or {}).get("preferences", {}) or {}
    inferred = (profile or {}).get("inferred_preferences", []) or []

    schedule = prefs.get("schedule", {}) or {}
    food = prefs.get("food", {}) or {}
    interests = prefs.get("interests", {}) or {}
    consumption = prefs.get("consumption", {}) or {}

    likes = _join_list(food.get("likes", []) or [])
    dislikes = _join_list(food.get("dislikes", []) or [])
    hobbies = _join_list((interests.get("hobbies", []) or []) + (interests.get("sports", []) or []))

    budget = (consumption.get("budget", {}) or {})
    monthly = float(budget.get("monthly", 0) or 0)
    weekly = float(budget.get("weekly", 0) or 0)
    daily = float(budget.get("daily", 0) or 0)

    inferred_text = ""
    if inferred:
        last = inferred[-1] if isinstance(inferred[-1], dict) else {"content": str(inferred[-1])}
        inferred_text = str(last.get("content", "")).strip()

    parts: List[str] = []
    if basic.get("name"):
        parts.append(f"称呼：{basic.get('name')}")
    if basic.get("residence"):
        parts.append(f"居住地：{basic.get('residence')}")
    if schedule.get("wake_up") or schedule.get("sleep"):
        parts.append(f"作息：起床{schedule.get('wake_up') or '未知'}，睡觉{schedule.get('sleep') or '未知'}")
    if likes:
        parts.append(f"饮食喜欢：{likes}")
    if dislikes:
        parts.append(f"饮食忌口：{dislikes}")
    if hobbies:
        parts.append(f"兴趣：{hobbies}")
    if monthly or weekly or daily:
        b = []
        if daily:
            b.append(f"日{int(daily)}")
        if weekly:
            b.append(f"周{int(weekly)}")
        if monthly:
            b.append(f"月{int(monthly)}")
        parts.append("预算：" + " / ".join(b))
    if inferred_text:
        parts.append(f"推断偏好：{inferred_text}")

    summary = "；".join(parts) if parts else "暂无明确偏好信息"
    snapshot = {
        "basic_info": {
            k: basic.get(k)
            for k in ["name", "age", "gender", "occupation", "residence"]
            if basic.get(k)
        },
        "schedule": {k: schedule.get(k) for k in ["wake_up", "sleep", "work_start", "work_end"] if schedule.get(k)},
        "food": {
            "likes": (food.get("likes", []) or [])[:10],
            "dislikes": (food.get("dislikes", []) or [])[:10],
        },
        "interests": {
            "hobbies": (interests.get("hobbies", []) or [])[:10],
            "sports": (interests.get("sports", []) or [])[:10],
            "entertainment": (interests.get("entertainment", []) or [])[:10],
        },
        "budget": {"daily": daily, "weekly": weekly, "monthly": monthly},
        "inferred_latest": inferred_text,
    }
    return summary, snapshot


_SENSITIVE_KWS = [
    "转账",
    "付款",
    "支付",
    "充值",
    "下单",
    "购买",
    "解绑银行卡",
    "绑定银行卡",
    "解绑银行卡",
    "解绑银行卡",
    "删除账号",
    "注销",
    "清空",
    "格式化",
    "改密码",
    "重置密码",
    "授权",
    "隐私",
    "验证码",
    "提现",
]


def build_safety_policy(profile: Dict[str, Any]) -> SafetyPolicy:
    """
    Build a safety policy from profile. Currently conservative defaults.
    """
    prefs = (profile or {}).get("preferences", {}) or {}
    consumption = prefs.get("consumption", {}) or {}
    budget = (consumption.get("budget", {}) or {})

    monthly = float(budget.get("monthly", 0) or 0)
    weekly = float(budget.get("weekly", 0) or 0)
    daily = float(budget.get("daily", 0) or 0)

    # Choose a threshold from budget; fallback 200
    threshold = 200.0
    if daily:
        threshold = max(50.0, min(500.0, daily))
    elif weekly:
        threshold = max(80.0, min(800.0, weekly / 7.0))
    elif monthly:
        threshold = max(80.0, min(800.0, monthly / 30.0))

    # Default: require confirmation for sensitive operations; amount-based confirmation for purchases/payments.
    return SafetyPolicy(
        risk_level="medium",
        require_confirmation=True,
        max_amount_without_confirm=float(threshold),
        style="neutral",
    )


def assess_sensitivity(text: str, policy: SafetyPolicy) -> Dict[str, Any]:
    t = (text or "").strip()
    lowered = t.lower()
    hit = any(k in t for k in _SENSITIVE_KWS) or any(k in lowered for k in ["transfer", "pay", "password", "delete", "logout"])
    amount = extract_amount(t)
    over_amount = amount is not None and amount >= policy.max_amount_without_confirm

    requires = bool(policy.require_confirmation and (hit or over_amount))

    reason = []
    if hit:
        reason.append("包含敏感关键词")
    if over_amount:
        reason.append(f"金额≈{amount:g} 超过阈值 {policy.max_amount_without_confirm:g}")

    return {
        "requires_confirmation": requires,
        "amount": amount,
        "reason": "；".join(reason) if reason else "",
    }

