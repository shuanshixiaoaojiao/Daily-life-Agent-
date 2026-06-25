#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore


@dataclass
class EmotionResult:
    label: str  # calm/joy/anger/sad/anxiety/urgent
    score: float  # 0-1
    confidence: float  # 0-1
    method: str  # heuristic|llm|fallback

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "score": float(self.score),
            "confidence": float(self.confidence),
            "method": self.method,
        }


_RE_AMOUNT = re.compile(r"(\d+(?:\.\d+)?)\s*(元|块|rmb|人民币|￥|\$|usd)?", re.I)


def predict_emotion_heuristic(text: str) -> EmotionResult:
    t = (text or "").strip()
    if not t:
        return EmotionResult(label="calm", score=0.1, confidence=0.6, method="heuristic")

    lowered = t.lower()
    score = 0.2
    confidence = 0.55
    label = "calm"

    urgent_hits = sum(k in t for k in ["马上", "立刻", "尽快", "急", "紧急", "现在"])
    angry_hits = sum(k in t for k in ["气死", "生气", "烦死", "垃圾", "崩溃", "离谱"])
    sad_hits = sum(k in t for k in ["难过", "伤心", "沮丧", "失望", "想哭"])
    anxiety_hits = sum(k in t for k in ["焦虑", "担心", "害怕", "慌", "紧张", "不安"])
    joy_hits = sum(k in t for k in ["开心", "高兴", "太棒", "喜欢", "感激", "谢谢"])

    exclam = t.count("!") + t.count("！")
    question = t.count("?") + t.count("？")

    if urgent_hits:
        label = "urgent"
        score = min(1.0, 0.55 + 0.1 * urgent_hits + 0.05 * exclam)
        confidence = min(0.92, 0.65 + 0.08 * urgent_hits)
    elif angry_hits:
        label = "anger"
        score = min(1.0, 0.55 + 0.1 * angry_hits + 0.05 * exclam)
        confidence = min(0.9, 0.62 + 0.08 * angry_hits)
    elif anxiety_hits:
        label = "anxiety"
        score = min(1.0, 0.5 + 0.1 * anxiety_hits + 0.03 * question)
        confidence = min(0.88, 0.6 + 0.08 * anxiety_hits)
    elif sad_hits:
        label = "sad"
        score = min(1.0, 0.5 + 0.1 * sad_hits)
        confidence = min(0.86, 0.58 + 0.08 * sad_hits)
    elif joy_hits:
        label = "joy"
        score = min(1.0, 0.45 + 0.08 * joy_hits)
        confidence = min(0.85, 0.58 + 0.06 * joy_hits)
    else:
        label = "calm"
        score = min(0.4, 0.15 + 0.03 * exclam + 0.02 * question)
        confidence = 0.55

    # If text contains money/pay keywords, slightly raise urgency/anxiety baseline
    if any(k in lowered for k in ["pay", "transfer", "付款", "支付", "转账", "充值", "下单", "购买"]):
        score = min(1.0, score + 0.05)

    return EmotionResult(label=label, score=score, confidence=confidence, method="heuristic")


def predict_emotion_llm(
    text: str,
    *,
    base_url: str,
    api_key: str,
    model: str,
    timeout_s: float = 20.0,
) -> Optional[EmotionResult]:
    if OpenAI is None:
        return None
    t = (text or "").strip()
    if not t:
        return EmotionResult(label="calm", score=0.1, confidence=0.6, method="llm")

    client = OpenAI(base_url=base_url, api_key=(api_key or "").strip() or "EMPTY", timeout=timeout_s)
    system = (
        "你是一个情感分类器。只输出严格 JSON，不要额外文本。\n"
        '输出格式：{"label":"calm|joy|anger|sad|anxiety|urgent","score":0-1,"confidence":0-1}\n'
        "label 表示主要情绪；score 表示强度；confidence 表示你对分类的把握。\n"
    )
    user = f"文本：{t}"
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.0,
            max_tokens=200,
            stream=False,
        )
        content = (resp.choices[0].message.content or "").strip()
        data = json.loads(content)
        label = str(data.get("label") or "").strip() or "calm"
        score = float(data.get("score", 0.3))
        conf = float(data.get("confidence", 0.6))
        if label not in {"calm", "joy", "anger", "sad", "anxiety", "urgent"}:
            label = "calm"
        score = max(0.0, min(1.0, score))
        conf = max(0.0, min(1.0, conf))
        return EmotionResult(label=label, score=score, confidence=conf, method="llm")
    except Exception:
        return None


def predict_emotion(
    text: str,
    *,
    llm: Optional[Dict[str, str]] = None,
    llm_threshold: float = 0.72,
) -> EmotionResult:
    """
    Hybrid emotion prediction:
    - Always run heuristic.
    - If heuristic confidence is low and llm config is provided, call LLM.
    """
    h = predict_emotion_heuristic(text)
    if h.confidence >= llm_threshold or not llm:
        return h

    llm_res = predict_emotion_llm(
        text,
        base_url=llm.get("base_url", ""),
        api_key=llm.get("api_key", "EMPTY"),
        model=llm.get("model", ""),
    )
    if llm_res is None:
        return EmotionResult(label=h.label, score=h.score, confidence=min(0.65, h.confidence), method="fallback")
    return llm_res


def extract_amount(text: str) -> float | None:
    """
    Best-effort amount extractor for safety heuristics.
    Returns the maximum amount mentioned in text.
    """
    t = (text or "").strip()
    if not t:
        return None
    amounts = []
    for m in _RE_AMOUNT.finditer(t):
        try:
            amounts.append(float(m.group(1)))
        except Exception:
            continue
    return max(amounts) if amounts else None

