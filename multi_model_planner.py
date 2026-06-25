#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

from preferences.context import build_preference_context

try:
    from dotenv import load_dotenv

    _root = os.path.dirname(os.path.abspath(__file__))
    load_dotenv(os.path.join(_root, ".env"))
except Exception:
    pass

KIMI_BASE_URL = "https://api.moonshot.cn/v1"
# 默认切到 Kimi K2.5（官方推荐，默认启用思考能力）
KIMI_MODEL_NAME = "kimi-k2.5"

_PLANNER_SYSTEM_TOOL_WEATHER = (
    "【工具路由】\n"
    "- 若用户仅咨询天气、气温、降水、风力、穿衣或出行建议，且不需要在手机上执行 App 自动化：\n"
    '  - JSON 中 tool_route 填 "weather_advice"；weather_city_en 填 OpenWeather 英文城市名（如 Beijing, Shanghai）；\n'
    "    从用户话中提取城市；若无则依据画像中的常居地（若有），否则用 Beijing。\n"
    '  - phone_task 必须为空字符串 ""；steps 说明将调用天气工具并基于实况回答。\n'
    "- 若用户明确要求在手机上打开天气类 App 操作，则 tool_route 留空，phone_task 写手机指令。\n\n"
)

_PLANNER_USER_JSON_TOOL_WEATHER = """
6. tool_route：需要手机自动化填空 ""；纯天气/穿衣/出行咨询填 "weather_advice"。
7. weather_city_en：OpenWeather 的英文城市名；非天气咨询填空 ""。

示例·天气（勿照抄）：用户「今天天气怎样？穿什么出门？」未提城市、画像无城市：
{
  "emotion_label": "calm",
  "emotion_reason": "日常关心天气与穿搭。",
  "preference_alignment": "未指定城市，选用默认可查询地 chengdu。",
  "steps": [
    "识别为天气咨询，调用天气工具获取实况。",
    "结合实况给出穿衣与出行建议。"
  ],
  "phone_task": "",
  "tool_route": "weather_advice",
  "weather_city_en": "chengdu"
}
"""


def _normalize_api_key(raw: str | None) -> str:
    """去掉首尾空格、尖括号占位、引号（.env 里误写 <sk-xxx> 会导致 401）。"""
    if not raw:
        return ""
    s = raw.strip()
    if s.startswith("<") and s.endswith(">"):
        s = s[1:-1].strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        s = s[1:-1].strip()
    return s


def _get_kimi_api_key() -> str:
    """
    获取 Kimi 的 API Key。

    建议在环境变量中配置（优先级从高到低）：
    - KIMI_API_KEY
    - MOONSHOT_API_KEY
    - PHONE_AGENT_API_KEY
    """
    for name in ("KIMI_API_KEY", "MOONSHOT_API_KEY", "PHONE_AGENT_API_KEY"):
        v = _normalize_api_key(os.getenv(name))
        if v:
            return v
    return "EMPTY"


PLAN_TOOL_ROUTE_WEATHER = "weather_advice"
"""规划 JSON 中 tool_route 取值：仅查天气并生成穿衣/出行建议，不执行手机自动化。"""


@dataclass
class PlanResult:
    emotion_label: str = "neutral"
    emotion_reason: str = ""
    steps: List[str] = None  # type: ignore[assignment]
    phone_task: str = ""
    """结合用户画像将模糊需求具体化后的说明（供展示与审计）。"""
    preference_alignment: str = ""
    """Kimi 思考过程（reasoning_content），用于展示/审计。"""
    reasoning_content: str = ""
    planner_source: str = "kimi"
    """规划来源：kimi | spark | local"""
    tool_route: str = ""
    """空：走手机自动化；weather_advice：调用天气工具 + 文本建议。"""
    weather_city_en: str = ""
    """OpenWeather 查询用英文城市名（如 Beijing）。"""

    def __post_init__(self) -> None:
        if self.steps is None:
            self.steps = []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "emotion_label": self.emotion_label,
            "emotion_reason": self.emotion_reason,
            "steps": list(self.steps),
            "phone_task": self.phone_task,
            "preference_alignment": self.preference_alignment,
            "reasoning_content": self.reasoning_content,
            "planner_source": self.planner_source,
            "tool_route": self.tool_route,
            "weather_city_en": self.weather_city_en,
        }


def _extract_json_object(text: str) -> str:
    """从模型输出中提取最外层 JSON 对象（大括号平衡，避免误截断）。"""
    if not text:
        return ""
    work = text
    if "```" in work:
        pos = work.find("```")
        rest = work[pos + 3 :].lstrip()
        if rest.lower().startswith("json"):
            rest = rest[4:].lstrip()
        br = rest.find("{")
        if br >= 0:
            work = rest[br:]
    start = work.find("{")
    if start < 0:
        return work.strip()
    depth = 0
    in_str = False
    esc = False
    quote = ""
    for i in range(start, len(work)):
        c = work[i]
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
                return work[start : i + 1]
    return work[start:].strip()


def _strip_json(text: str) -> str:
    return _extract_json_object(text)


def _call_kimi(
    messages: List[Dict[str, Any]],
    *,
    model_name: str,
    timeout_s: float = 45.0,
) -> str:
    client = OpenAI(
        base_url=KIMI_BASE_URL,
        api_key=_get_kimi_api_key(),
        timeout=timeout_s,
    )
    resp = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=0.2,
        max_tokens=2048,
        stream=False,
    )
    return (resp.choices[0].message.content or "").strip()


def _call_kimi_with_reasoning(
    messages: List[Dict[str, Any]],
    *,
    model_name: str,
    timeout_s: float = 60.0,
) -> Tuple[str, str]:
    """
    按 Moonshot 文档：reasoning_content 与 content 同级，且 openai SDK 类型未声明该字段，
    需通过 hasattr/getattr 读取（delta/message 两种场景都兼容）。
    """
    client = OpenAI(
        base_url=KIMI_BASE_URL,
        api_key=_get_kimi_api_key(),
        timeout=timeout_s,
    )

    # 流式：reasoning_content 通常先于 content 出现
    stream = client.chat.completions.create(
        model=model_name,
        messages=messages,
        max_tokens=2048,
        stream=True,
        temperature=0.2,
    )

    reasoning_parts: List[str] = []
    content_parts: List[str] = []

    for chunk in stream:
        if not getattr(chunk, "choices", None):
            continue
        choice = chunk.choices[0]
        delta = getattr(choice, "delta", None)
        if delta is None:
            continue
        # reasoning_content 不在类型定义里，用 hasattr/getattr
        if hasattr(delta, "reasoning_content"):
            rc = getattr(delta, "reasoning_content")
            if rc:
                reasoning_parts.append(str(rc))
        c = getattr(delta, "content", None)
        if c:
            content_parts.append(str(c))

    content = "".join(content_parts).strip()
    reasoning = "".join(reasoning_parts).strip()
    return content, reasoning


def _build_plan_messages(
    user_text: str,
    profile: Dict[str, Any],
    recent_history: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """构建规划所需的 system + user 消息（Kimi 与 Spark 共用）。"""
    pref_summary, _ = build_preference_context(profile)
    profile_detail = _profile_detail_for_prompt(profile)
    history_lines: List[str] = []
    for rec in recent_history[-5:]:
        t = (rec.get("task") or "").strip()
        r = (rec.get("result_summary") or "").strip()
        if not t and not r:
            continue
        history_lines.append(f"- 任务：{t}\n  结果：{r}")
    history_text = "\n".join(history_lines) if history_lines else "（暂无可用历史）"
    system = (
        "你是手机自动化任务规划助手，必须完成四件事：\n"
        "1）理解用户真实意图与情绪；\n"
        "2）【提示词优化 / 偏好落地】把用户模糊说法与用户画像对齐，生成可执行的具体需求；\n"
        "3）拆解为清晰步骤；\n"
        "4）输出给 autoglm-phone 的中文执行指令。\n\n"
        "【偏好落地硬性规则】\n"
        "- 当用户提到笼统类别（如「水果」「甜的」「清淡」「辣的」「奶茶」「冰淇淋」等），而画像里存在更具体的偏好（如喜欢的水果：西瓜、草莓），"
        "你必须在 phone_task 与 steps 中使用该具体项，而不是停留在笼统类别。\n"
        "- 例：用户说「我喜欢吃水果，给我点一个冰淇淋」，画像中「饮食喜欢」含西瓜 → "
        "应优化为帮用户点「西瓜味冰淇淋」或「西瓜口味的冰淇淋/雪糕」，并在 preference_alignment 中写明依据。\n"
        "- 若画像中有多个喜欢项，选与用户当前场景最相关的一个；若完全无相关具体项，再使用「水果味」等合理泛化，并在 preference_alignment 中说明「画像无更细项」。\n"
        "- 若用户明确指定口味/商品，以用户原话为准，不要擅自替换。\n"
        "- 忌口（不喜欢的食物）必须在 phone_task 中排除，避免点到用户讨厌的成分。\n\n"
        "只输出严格 JSON，不要 Markdown 代码块，不要额外解释。"
    )
    user_prompt = f"""
【当前用户自然语言需求】
{user_text.strip()}

【用户偏好摘要（自然语言）】
{pref_summary}

【用户画像结构化要点（偏好落地优先使用）】
{profile_detail}

【近期历史任务与结果】
{history_text}

请用 JSON 输出，字段如下（缺一不可，无内容可用空字符串或空数组）：
1. emotion_label：主导情绪英文标签（calm / joy / anger / sad / anxiety / urgent 等）。
2. emotion_reason：中文简述判断理由。
3. preference_alignment：【必填】用 1～3 句话中文说明：如何把用户表述与画像对齐；若用了具体水果/口味请点名；若无可用画像则写明。
4. steps：字符串数组，每一步面向人类可读；第一步应体现「已根据偏好将需求具体化为……」若 applicable。
5. phone_task：给 autoglm-phone 的最终中文指令，必须体现优化后的具体动作（如具体口味、具体 App 操作），可直接执行。

示例（逻辑参考，勿照抄）：用户「我喜欢吃水果，点一个冰淇淋」，画像喜欢含「西瓜」时：
{{
  "emotion_label": "joy",
  "emotion_reason": "用户表达喜好与点餐需求，语气轻松。",
  "preference_alignment": "用户泛指水果类喜好，画像中明确喜欢吃西瓜，故将冰淇淋具体化为西瓜味冰淇淋。",
  "steps": [
    "根据用户偏好，将需求具体化为：点一份西瓜味冰淇淋（或西瓜口味雪糕）。",
    "打开手机外卖或具备点餐功能的 App，搜索西瓜味冰淇淋。",
    "选择合适商家与规格，加入购物车并提交订单（需用户确认支付）。"
  ],
  "phone_task": "请在手机上打开外卖或常用点餐应用，搜索并为用户下单一份西瓜味冰淇淋（雪糕）；若有多款，优先选评分高且含真实西瓜/西瓜口味的商品；避免用户画像中标注的不喜欢食材。"
}}
"""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user_prompt},
    ]


def _profile_detail_for_prompt(profile: Dict[str, Any]) -> str:
    """从画像中提取对「偏好落地」最关键的结构化信息。"""
    p = profile or {}
    basic = p.get("basic_info") or {}
    prefs = p.get("preferences") or {}
    food = prefs.get("food") or {}
    likes = food.get("likes") or []
    dislikes = food.get("dislikes") or []
    schedule = prefs.get("schedule") or {}
    interests = prefs.get("interests") or {}
    lines: List[str] = []
    if basic.get("name"):
        lines.append(f"- 称呼/姓名：{basic.get('name')}")
    if basic.get("residence"):
        lines.append(
            f"- 居住地/常居地：{basic.get('residence')}（用户未点名城市时，天气、出行、本地生活类任务应优先据此推断地点；"
            f"OpenWeather 需英文城市名时请从该信息合理映射为 weather_city_en）"
        )
    if likes:
        lines.append(f"- 饮食喜欢（请优先用于具体化订单/推荐）：{', '.join(str(x) for x in likes[:15])}")
    if dislikes:
        lines.append(f"- 饮食忌口/不喜欢：{', '.join(str(x) for x in dislikes[:15])}")
    if schedule.get("wake_up") or schedule.get("sleep"):
        lines.append(
            f"- 作息：起床 {schedule.get('wake_up') or '未知'}，睡觉 {schedule.get('sleep') or '未知'}"
        )
    hobbies = (interests.get("hobbies") or [])[:8]
    if hobbies:
        lines.append(f"- 兴趣爱好：{', '.join(str(x) for x in hobbies)}")
    inferred = p.get("inferred_preferences") or []
    if inferred and isinstance(inferred[-1], dict):
        last = str(inferred[-1].get("content", "")).strip()
        if last:
            lines.append(f"- 最近一条推断偏好：{last}")
    return "\n".join(lines) if lines else "（画像中暂无结构化偏好，仅按用户原话理解）"


def plan_with_kimi(
    user_text: str,
    profile: Dict[str, Any],
    recent_history: List[Dict[str, Any]],
    *,
    model_name: str = KIMI_MODEL_NAME,
) -> PlanResult:
    """
    使用 Kimi 进行情感分析 + 提示词优化（偏好落地）+ 任务拆解，并返回适合交给 autoglm-phone 的执行指令。
    """
    pref_summary, _snapshot = build_preference_context(profile)
    profile_detail = _profile_detail_for_prompt(profile)

    history_lines: List[str] = []
    for rec in recent_history[-5:]:
        t = (rec.get("task") or "").strip()
        r = (rec.get("result_summary") or "").strip()
        if not t and not r:
            continue
        history_lines.append(f"- 任务：{t}\n  结果：{r}")
    history_text = "\n".join(history_lines) if history_lines else "（暂无可用历史）"

    system = (
        "你是手机自动化任务规划助手，必须完成四件事：\n"
        "1）理解用户真实意图与情绪；\n"
        "2）【提示词优化 / 偏好落地】把用户模糊说法与用户画像对齐，生成可执行的具体需求；\n"
        "3）拆解为清晰步骤；\n"
        "4）输出给 autoglm-phone 的中文执行指令。\n\n"
        "【偏好落地硬性规则】\n"
        "- 当用户提到笼统类别（如「水果」「甜的」「清淡」「辣的」「奶茶」「冰淇淋」等），而画像里存在更具体的偏好（如喜欢的水果：西瓜、草莓），"
        "你必须在 phone_task 与 steps 中使用该具体项，而不是停留在笼统类别。\n"
        "- 例：用户说「我喜欢吃水果，给我点一个冰淇淋」，画像中「饮食喜欢」含西瓜 → "
        "应优化为帮用户点「西瓜味冰淇淋」或「西瓜口味的冰淇淋/雪糕」，并在 preference_alignment 中写明依据。\n"
        "- 若画像中有多个喜欢项，选与用户当前场景最相关的一个；若完全无相关具体项，再使用「水果味」等合理泛化，并在 preference_alignment 中说明「画像无更细项」。\n"
        "- 若用户明确指定口味/商品，以用户原话为准，不要擅自替换。\n"
        "- 忌口（不喜欢的食物）必须在 phone_task 中排除，避免点到用户讨厌的成分。\n\n"
        "只输出严格 JSON，不要 Markdown 代码块，不要额外解释。\n"
        + _PLANNER_SYSTEM_TOOL_WEATHER
    )
    user_prompt = (
        f"""
【当前用户自然语言需求】
{user_text.strip()}

【用户偏好摘要（自然语言）】
{pref_summary}

【用户画像结构化要点（偏好落地优先使用）】
{profile_detail}

【近期历史任务与结果】
{history_text}

请用 JSON 输出，字段如下（缺一不可，无内容可用空字符串或空数组）：
1. emotion_label：主导情绪英文标签（calm / joy / anger / sad / anxiety / urgent 等）。
2. emotion_reason：中文简述判断理由。
3. preference_alignment：【必填】用 1～3 句话中文说明：如何把用户表述与画像对齐；若用了具体水果/口味请点名；若无可用画像则写明。
4. steps：字符串数组，每一步面向人类可读；第一步应体现「已根据偏好将需求具体化为……」若 applicable。
5. phone_task：给 autoglm-phone 的最终中文指令；纯天气咨询时填空字符串（见工具路由规则）。

示例（逻辑参考，勿照抄）：用户「我喜欢吃水果，点一个冰淇淋」，画像喜欢含「西瓜」时：
{{
  "emotion_label": "joy",
  "emotion_reason": "用户表达喜好与点餐需求，语气轻松。",
  "preference_alignment": "用户泛指水果类喜好，画像中明确喜欢吃西瓜，故将冰淇淋具体化为西瓜味冰淇淋。",
  "steps": [
    "根据用户偏好，将需求具体化为：点一份西瓜味冰淇淋（或西瓜口味雪糕）。",
    "打开手机外卖或具备点餐功能的 App，搜索西瓜味冰淇淋。",
    "选择合适商家与规格，加入购物车并提交订单（需用户确认支付）。"
  ],
  "phone_task": "请在手机上打开外卖或常用点餐应用，搜索并为用户下单一份西瓜味冰淇淋（雪糕）；若有多款，优先选评分高且含真实西瓜/西瓜口味的商品；避免用户画像中标注的不喜欢食材。"
}}
"""
        + _PLANNER_USER_JSON_TOOL_WEATHER
    )
    raw, reasoning = _call_kimi_with_reasoning(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user_prompt},
        ],
        model_name=model_name,
    )
    blob = _extract_json_object(raw)
    try:
        data = json.loads(blob)
    except json.JSONDecodeError:
        # 尝试修复常见尾部逗号、单引号键（轻量）
        blob2 = re.sub(r",\s*}", "}", blob)
        blob2 = re.sub(r",\s*]", "]", blob2)
        data = json.loads(blob2)

    label = str(data.get("emotion_label") or "neutral").strip()
    reason = str(data.get("emotion_reason") or "").strip()
    steps_list = data.get("steps") or []
    if not isinstance(steps_list, list):
        steps_list = [str(steps_list)]
    steps = [str(s).strip() for s in steps_list if str(s).strip()]
    alignment = str(data.get("preference_alignment") or "").strip()
    tool_route = str(data.get("tool_route") or "").strip()
    weather_city_en = str(data.get("weather_city_en") or "").strip()
    if tool_route == PLAN_TOOL_ROUTE_WEATHER:
        phone_task = ""
    else:
        phone_task = str(data.get("phone_task") or user_text).strip() or user_text

    return PlanResult(
        emotion_label=label or "neutral",
        emotion_reason=reason,
        steps=steps,
        phone_task=phone_task,
        preference_alignment=alignment,
        reasoning_content=reasoning,
        tool_route=tool_route,
        weather_city_en=weather_city_en,
    )


def _build_plan_messages(
    user_text: str,
    pref_summary: str,
    profile_detail: str,
    history_text: str,
) -> List[Dict[str, str]]:
    """构建规划用 system + user 消息（Kimi 与 Spark 共用）。"""
    system = (
        "你是手机自动化任务规划助手，必须完成四件事：\n"
        "1）理解用户真实意图与情绪；\n"
        "2）【提示词优化 / 偏好落地】把用户模糊说法与用户画像对齐，生成可执行的具体需求；\n"
        "3）拆解为清晰步骤；\n"
        "4）输出给 autoglm-phone 的中文执行指令。\n\n"
        "【偏好落地硬性规则】\n"
        "- 当用户提到笼统类别（如「水果」「甜的」「清淡」「辣的」「奶茶」「冰淇淋」等），而画像里存在更具体的偏好（如喜欢的水果：西瓜、草莓），"
        "你必须在 phone_task 与 steps 中使用该具体项，而不是停留在笼统类别。\n"
        "- 例：用户说「我喜欢吃水果，给我点一个冰淇淋」，画像中「饮食喜欢」含西瓜 → "
        "应优化为帮用户点「西瓜味冰淇淋」或「西瓜口味的冰淇淋/雪糕」，并在 preference_alignment 中写明依据。\n"
        "- 若画像中有多个喜欢项，选与用户当前场景最相关的一个；若完全无相关具体项，再使用「水果味」等合理泛化，并在 preference_alignment 中说明「画像无更细项」。\n"
        "- 若用户明确指定口味/商品，以用户原话为准，不要擅自替换。\n"
        "- 忌口（不喜欢的食物）必须在 phone_task 中排除，避免点到用户讨厌的成分。\n\n"
        "只输出严格 JSON，不要 Markdown 代码块，不要额外解释。"
    )
    user_prompt = f"""
【当前用户自然语言需求】
{user_text.strip()}

【用户偏好摘要（自然语言）】
{pref_summary}

【用户画像结构化要点（偏好落地优先使用）】
{profile_detail}

【近期历史任务与结果】
{history_text}

请用 JSON 输出，字段如下（缺一不可，无内容可用空字符串或空数组）：
1. emotion_label：主导情绪英文标签（calm / joy / anger / sad / anxiety / urgent 等）。
2. emotion_reason：中文简述判断理由。
3. preference_alignment：【必填】用 1～3 句话中文说明：如何把用户表述与画像对齐；若用了具体水果/口味请点名；若无可用画像则写明。
4. steps：字符串数组，每一步面向人类可读；第一步应体现「已根据偏好将需求具体化为……」若 applicable。
5. phone_task：给 autoglm-phone 的最终中文指令，必须体现优化后的具体动作（如具体口味、具体 App 操作），可直接执行。

示例（逻辑参考，勿照抄）：用户「我喜欢吃水果，点一个冰淇淋」，画像喜欢含「西瓜」时：
{{
  "emotion_label": "joy",
  "emotion_reason": "用户表达喜好与点餐需求，语气轻松。",
  "preference_alignment": "用户泛指水果类喜好，画像中明确喜欢吃西瓜，故将冰淇淋具体化为西瓜味冰淇淋。",
  "steps": [
    "根据用户偏好，将需求具体化为：点一份西瓜味冰淇淋（或西瓜口味雪糕）。",
    "打开手机外卖或具备点餐功能的 App，搜索西瓜味冰淇淋。",
    "选择合适商家与规格，加入购物车并提交订单（需用户确认支付）。"
  ],
  "phone_task": "请在手机上打开外卖或常用点餐应用，搜索并为用户下单一份西瓜味冰淇淋（雪糕）；若有多款，优先选评分高且含真实西瓜/西瓜口味的商品；避免用户画像中标注的不喜欢食材。"
}}
"""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user_prompt},
    ]


def plan_with_spark(
    user_text: str,
    profile: Dict[str, Any],
    recent_history: List[Dict[str, Any]],
) -> PlanResult:
    """
    使用讯飞星火 X2 进行情感分析 + 偏好落地 + 任务拆解。
    需在 .env 配置 XFYUN_SPARK_APP_ID、XFYUN_SPARK_API_KEY、XFYUN_SPARK_API_SECRET。
    """
    pref_summary, _ = build_preference_context(profile)
    profile_detail = _profile_detail_for_prompt(profile)
    history_lines: List[str] = []
    for rec in recent_history[-5:]:
        t = (rec.get("task") or "").strip()
        r = (rec.get("result_summary") or "").strip()
        if not t and not r:
            continue
        history_lines.append(f"- 任务：{t}\n  结果：{r}")
    history_text = "\n".join(history_lines) if history_lines else "（暂无可用历史）"
    messages = _build_plan_messages(user_text, pref_summary, profile_detail, history_text)

    from xfyun_spark_client import chat as spark_chat

    raw, reasoning = spark_chat(messages, temperature=0.2, thinking_type="enabled")
    blob = _extract_json_object(raw)
    try:
        data = json.loads(blob)
    except json.JSONDecodeError:
        blob2 = re.sub(r",\s*}", "}", blob)
        blob2 = re.sub(r",\s*]", "]", blob2)
        data = json.loads(blob2)

    label = str(data.get("emotion_label") or "neutral").strip()
    reason = str(data.get("emotion_reason") or "").strip()
    steps_list = data.get("steps") or []
    if not isinstance(steps_list, list):
        steps_list = [str(steps_list)]
    steps = [str(s).strip() for s in steps_list if str(s).strip()]
    phone_task = str(data.get("phone_task") or user_text).strip()
    alignment = str(data.get("preference_alignment") or "").strip()

    return PlanResult(
        emotion_label=label or "neutral",
        emotion_reason=reason,
        steps=steps,
        phone_task=phone_task or user_text,
        preference_alignment=alignment,
        reasoning_content=reasoning,
    )


def plan_with_spark(
    user_text: str,
    profile: Dict[str, Any],
    recent_history: List[Dict[str, Any]],
) -> PlanResult:
    """
    使用讯飞星火 X2 进行情感分析 + 偏好落地 + 任务拆解，返回适合交给 autoglm-phone 的执行指令。
    与 plan_with_kimi 使用相同的提示词逻辑，仅后端模型不同。
    """
    pref_summary, _snapshot = build_preference_context(profile)
    profile_detail = _profile_detail_for_prompt(profile)

    history_lines: List[str] = []
    for rec in recent_history[-5:]:
        t = (rec.get("task") or "").strip()
        r = (rec.get("result_summary") or "").strip()
        if not t and not r:
            continue
        history_lines.append(f"- 任务：{t}\n  结果：{r}")
    history_text = "\n".join(history_lines) if history_lines else "（暂无可用历史）"

    system = (
        "你是手机自动化任务规划助手，必须完成四件事：\n"
        "1）理解用户真实意图与情绪；\n"
        "2）【提示词优化 / 偏好落地】把用户模糊说法与用户画像对齐，生成可执行的具体需求；\n"
        "3）拆解为清晰步骤；\n"
        "4）输出给 autoglm-phone 的中文执行指令。\n\n"
        "【偏好落地硬性规则】\n"
        "- 当用户提到笼统类别（如「水果」「甜的」「清淡」「辣的」「奶茶」「冰淇淋」等），而画像里存在更具体的偏好（如喜欢的水果：西瓜、草莓），"
        "你必须在 phone_task 与 steps 中使用该具体项，而不是停留在笼统类别。\n"
        "- 例：用户说「我喜欢吃水果，给我点一个冰淇淋」，画像中「饮食喜欢」含西瓜 → "
        "应优化为帮用户点「西瓜味冰淇淋」或「西瓜口味的冰淇淋/雪糕」，并在 preference_alignment 中写明依据。\n"
        "- 若画像中有多个喜欢项，选与用户当前场景最相关的一个；若完全无相关具体项，再使用「水果味」等合理泛化，并在 preference_alignment 中说明「画像无更细项」。\n"
        "- 若用户明确指定口味/商品，以用户原话为准，不要擅自替换。\n"
        "- 忌口（不喜欢的食物）必须在 phone_task 中排除，避免点到用户讨厌的成分。\n\n"
        "只输出严格 JSON，不要 Markdown 代码块，不要额外解释。"
    )
    user_prompt = f"""
【当前用户自然语言需求】
{user_text.strip()}

【用户偏好摘要（自然语言）】
{pref_summary}

【用户画像结构化要点（偏好落地优先使用）】
{profile_detail}

【近期历史任务与结果】
{history_text}

请用 JSON 输出，字段如下（缺一不可，无内容可用空字符串或空数组）：
1. emotion_label：主导情绪英文标签（calm / joy / anger / sad / anxiety / urgent 等）。
2. emotion_reason：中文简述判断理由。
3. preference_alignment：【必填】用 1～3 句话中文说明：如何把用户表述与画像对齐；若用了具体水果/口味请点名；若无可用画像则写明。
4. steps：字符串数组，每一步面向人类可读；第一步应体现「已根据偏好将需求具体化为……」若 applicable。
5. phone_task：给 autoglm-phone 的最终中文指令，必须体现优化后的具体动作（如具体口味、具体 App 操作），可直接执行。

示例（逻辑参考，勿照抄）：用户「我喜欢吃水果，点一个冰淇淋」，画像喜欢含「西瓜」时：
{{
  "emotion_label": "joy",
  "emotion_reason": "用户表达喜好与点餐需求，语气轻松。",
  "preference_alignment": "用户泛指水果类喜好，画像中明确喜欢吃西瓜，故将冰淇淋具体化为西瓜味冰淇淋。",
  "steps": [
    "根据用户偏好，将需求具体化为：点一份西瓜味冰淇淋（或西瓜口味雪糕）。",
    "打开手机外卖或具备点餐功能的 App，搜索西瓜味冰淇淋。",
    "选择合适商家与规格，加入购物车并提交订单（需用户确认支付）。"
  ],
  "phone_task": "请在手机上打开外卖或常用点餐应用，搜索并为用户下单一份西瓜味冰淇淋（雪糕）；若有多款，优先选评分高且含真实西瓜/西瓜口味的商品；避免用户画像中标注的不喜欢食材。"
}}
"""
    from xfyun_spark_client import chat as spark_chat

    raw, reasoning = spark_chat(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user_prompt},
        ],
    )
    blob = _extract_json_object(raw)
    try:
        data = json.loads(blob)
    except json.JSONDecodeError:
        blob2 = re.sub(r",\s*}", "}", blob)
        blob2 = re.sub(r",\s*]", "]", blob2)
        data = json.loads(blob2)

    label = str(data.get("emotion_label") or "neutral").strip()
    reason = str(data.get("emotion_reason") or "").strip()
    steps_list = data.get("steps") or []
    if not isinstance(steps_list, list):
        steps_list = [str(steps_list)]
    steps = [str(s).strip() for s in steps_list if str(s).strip()]
    phone_task = str(data.get("phone_task") or user_text).strip()
    alignment = str(data.get("preference_alignment") or "").strip()

    return PlanResult(
        emotion_label=label or "neutral",
        emotion_reason=reason,
        steps=steps,
        phone_task=phone_task or user_text,
        preference_alignment=alignment,
        reasoning_content=reasoning,
    )


def plan_with_spark(
    user_text: str,
    profile: Dict[str, Any],
    recent_history: List[Dict[str, Any]],
) -> PlanResult:
    """
    使用讯飞星火 X2 进行情感分析 + 偏好落地 + 任务拆解，返回 PlanResult。
    与 plan_with_kimi 使用相同提示词逻辑，可通过 PLANNER_MODEL=spark 切换。
    """
    try:
        from xfyun_spark_client import chat as spark_chat
    except ImportError:
        raise ImportError("请安装 websocket-client: pip install websocket-client")

    pref_summary, _snapshot = build_preference_context(profile)
    profile_detail = _profile_detail_for_prompt(profile)

    history_lines: List[str] = []
    for rec in recent_history[-5:]:
        t = (rec.get("task") or "").strip()
        r = (rec.get("result_summary") or "").strip()
        if not t and not r:
            continue
        history_lines.append(f"- 任务：{t}\n  结果：{r}")
    history_text = "\n".join(history_lines) if history_lines else "（暂无可用历史）"

    system = (
        "你是手机自动化任务规划助手，必须完成四件事：\n"
        "1）理解用户真实意图与情绪；\n"
        "2）【提示词优化 / 偏好落地】把用户模糊说法与用户画像对齐，生成可执行的具体需求；\n"
        "3）拆解为清晰步骤；\n"
        "4）输出给 autoglm-phone 的中文执行指令。\n\n"
        "【偏好落地硬性规则】\n"
        "- 当用户提到笼统类别（如「水果」「甜的」「清淡」「辣的」「奶茶」「冰淇淋」等），而画像里存在更具体的偏好（如喜欢的水果：西瓜、草莓），"
        "你必须在 phone_task 与 steps 中使用该具体项，而不是停留在笼统类别。\n"
        "- 例：用户说「我喜欢吃水果，给我点一个冰淇淋」，画像中「饮食喜欢」含西瓜 → "
        "应优化为帮用户点「西瓜味冰淇淋」或「西瓜口味的冰淇淋/雪糕」，并在 preference_alignment 中写明依据。\n"
        "- 若画像中有多个喜欢项，选与用户当前场景最相关的一个；若完全无相关具体项，再使用「水果味」等合理泛化，并在 preference_alignment 中说明「画像无更细项」。\n"
        "- 若用户明确指定口味/商品，以用户原话为准，不要擅自替换。\n"
        "- 忌口（不喜欢的食物）必须在 phone_task 中排除，避免点到用户讨厌的成分。\n\n"
        "只输出严格 JSON，不要 Markdown 代码块，不要额外解释。"
    )
    user_prompt = f"""
【当前用户自然语言需求】
{user_text.strip()}

【用户偏好摘要（自然语言）】
{pref_summary}

【用户画像结构化要点（偏好落地优先使用）】
{profile_detail}

【近期历史任务与结果】
{history_text}

请用 JSON 输出，字段如下（缺一不可，无内容可用空字符串或空数组）：
1. emotion_label：主导情绪英文标签（calm / joy / anger / sad / anxiety / urgent 等）。
2. emotion_reason：中文简述判断理由。
3. preference_alignment：【必填】用 1～3 句话中文说明：如何把用户表述与画像对齐；若用了具体水果/口味请点名；若无可用画像则写明。
4. steps：字符串数组，每一步面向人类可读；第一步应体现「已根据偏好将需求具体化为……」若 applicable。
5. phone_task：给 autoglm-phone 的最终中文指令，必须体现优化后的具体动作（如具体口味、具体 App 操作），可直接执行。

示例（逻辑参考，勿照抄）：用户「我喜欢吃水果，点一个冰淇淋」，画像喜欢含「西瓜」时：
{{
  "emotion_label": "joy",
  "emotion_reason": "用户表达喜好与点餐需求，语气轻松。",
  "preference_alignment": "用户泛指水果类喜好，画像中明确喜欢吃西瓜，故将冰淇淋具体化为西瓜味冰淇淋。",
  "steps": [
    "根据用户偏好，将需求具体化为：点一份西瓜味冰淇淋（或西瓜口味雪糕）。",
    "打开手机外卖或具备点餐功能的 App，搜索西瓜味冰淇淋。",
    "选择合适商家与规格，加入购物车并提交订单（需用户确认支付）。"
  ],
  "phone_task": "请在手机上打开外卖或常用点餐应用，搜索并为用户下单一份西瓜味冰淇淋（雪糕）；若有多款，优先选评分高且含真实西瓜/西瓜口味的商品；避免用户画像中标注的不喜欢食材。"
}}
"""
    raw, reasoning = spark_chat(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=2048,
        thinking_type="enabled",
    )

    blob = _extract_json_object(raw)
    try:
        data = json.loads(blob)
    except json.JSONDecodeError:
        blob2 = re.sub(r",\s*}", "}", blob)
        blob2 = re.sub(r",\s*]", "]", blob2)
        data = json.loads(blob2)

    label = str(data.get("emotion_label") or "neutral").strip()
    reason = str(data.get("emotion_reason") or "").strip()
    steps_list = data.get("steps") or []
    if not isinstance(steps_list, list):
        steps_list = [str(steps_list)]
    steps = [str(s).strip() for s in steps_list if str(s).strip()]
    phone_task = str(data.get("phone_task") or user_text).strip()
    alignment = str(data.get("preference_alignment") or "").strip()

    return PlanResult(
        emotion_label=label or "neutral",
        emotion_reason=reason,
        steps=steps,
        phone_task=phone_task or user_text,
        preference_alignment=alignment,
        reasoning_content=reasoning,
    )


def plan_with_spark(
    user_text: str,
    profile: Dict[str, Any],
    recent_history: List[Dict[str, Any]],
) -> PlanResult:
    """
    使用讯飞星火 X2 进行情感分析 + 偏好落地 + 任务拆解，可替代 Kimi。
    文档：https://www.xfyun.cn/doc/spark/X1ws.html
    """
    pref_summary, _snapshot = build_preference_context(profile)
    profile_detail = _profile_detail_for_prompt(profile)

    history_lines: List[str] = []
    for rec in recent_history[-5:]:
        t = (rec.get("task") or "").strip()
        r = (rec.get("result_summary") or "").strip()
        if not t and not r:
            continue
        history_lines.append(f"- 任务：{t}\n  结果：{r}")
    history_text = "\n".join(history_lines) if history_lines else "（暂无可用历史）"

    system = (
        "你是手机自动化任务规划助手，必须完成四件事：\n"
        "1）理解用户真实意图与情绪；\n"
        "2）【提示词优化 / 偏好落地】把用户模糊说法与用户画像对齐，生成可执行的具体需求；\n"
        "3）拆解为清晰步骤；\n"
        "4）输出给 autoglm-phone 的中文执行指令。\n\n"
        "【偏好落地硬性规则】\n"
        "- 当用户提到笼统类别（如「水果」「甜的」「清淡」「辣的」「奶茶」「冰淇淋」等），而画像里存在更具体的偏好（如喜欢的水果：西瓜、草莓），"
        "你必须在 phone_task 与 steps 中使用该具体项，而不是停留在笼统类别。\n"
        "- 例：用户说「我喜欢吃水果，给我点一个冰淇淋」，画像中「饮食喜欢」含西瓜 → "
        "应优化为帮用户点「西瓜味冰淇淋」或「西瓜口味的冰淇淋/雪糕」，并在 preference_alignment 中写明依据。\n"
        "- 若画像中有多个喜欢项，选与用户当前场景最相关的一个；若完全无相关具体项，再使用「水果味」等合理泛化，并在 preference_alignment 中说明「画像无更细项」。\n"
        "- 若用户明确指定口味/商品，以用户原话为准，不要擅自替换。\n"
        "- 忌口（不喜欢的食物）必须在 phone_task 中排除，避免点到用户讨厌的成分。\n\n"
        "只输出严格 JSON，不要 Markdown 代码块，不要额外解释。"
    )
    user_prompt = f"""
【当前用户自然语言需求】
{user_text.strip()}

【用户偏好摘要（自然语言）】
{pref_summary}

【用户画像结构化要点（偏好落地优先使用）】
{profile_detail}

【近期历史任务与结果】
{history_text}

请用 JSON 输出，字段如下（缺一不可，无内容可用空字符串或空数组）：
1. emotion_label：主导情绪英文标签（calm / joy / anger / sad / anxiety / urgent 等）。
2. emotion_reason：中文简述判断理由。
3. preference_alignment：【必填】用 1～3 句话中文说明：如何把用户表述与画像对齐；若用了具体水果/口味请点名；若无可用画像则写明。
4. steps：字符串数组，每一步面向人类可读；第一步应体现「已根据偏好将需求具体化为……」若 applicable。
5. phone_task：给 autoglm-phone 的最终中文指令，必须体现优化后的具体动作（如具体口味、具体 App 操作），可直接执行。

示例（逻辑参考，勿照抄）：用户「我喜欢吃水果，点一个冰淇淋」，画像喜欢含「西瓜」时：
{{
  "emotion_label": "joy",
  "emotion_reason": "用户表达喜好与点餐需求，语气轻松。",
  "preference_alignment": "用户泛指水果类喜好，画像中明确喜欢吃西瓜，故将冰淇淋具体化为西瓜味冰淇淋。",
  "steps": [
    "根据用户偏好，将需求具体化为：点一份西瓜味冰淇淋（或西瓜口味雪糕）。",
    "打开手机外卖或具备点餐功能的 App，搜索西瓜味冰淇淋。",
    "选择合适商家与规格，加入购物车并提交订单（需用户确认支付）。"
  ],
  "phone_task": "请在手机上打开外卖或常用点餐应用，搜索并为用户下单一份西瓜味冰淇淋（雪糕）；若有多款，优先选评分高且含真实西瓜/西瓜口味的商品；避免用户画像中标注的不喜欢食材。"
}}
"""
    from xfyun_spark_client import chat as spark_chat

    raw, reasoning = spark_chat(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        thinking_type="enabled",
    )
    blob = _extract_json_object(raw)
    try:
        data = json.loads(blob)
    except json.JSONDecodeError:
        blob2 = re.sub(r",\s*}", "}", blob)
        blob2 = re.sub(r",\s*]", "]", blob2)
        data = json.loads(blob2)

    label = str(data.get("emotion_label") or "neutral").strip()
    reason = str(data.get("emotion_reason") or "").strip()
    steps_list = data.get("steps") or []
    if not isinstance(steps_list, list):
        steps_list = [str(steps_list)]
    steps = [str(s).strip() for s in steps_list if str(s).strip()]
    phone_task = str(data.get("phone_task") or user_text).strip()
    alignment = str(data.get("preference_alignment") or "").strip()

    return PlanResult(
        emotion_label=label or "neutral",
        emotion_reason=reason,
        steps=steps,
        phone_task=phone_task or user_text,
        preference_alignment=alignment,
        reasoning_content=reasoning,
    )


def plan_with_spark(
    user_text: str,
    profile: Dict[str, Any],
    recent_history: List[Dict[str, Any]],
) -> PlanResult:
    """
    使用讯飞星火 X2 进行情感分析 + 偏好落地 + 任务拆解，可替代 Kimi。
    文档：https://www.xfyun.cn/doc/spark/X1ws.html
    """
    from xfyun_spark_client import chat

    pref_summary, _snapshot = build_preference_context(profile)
    profile_detail = _profile_detail_for_prompt(profile)

    history_lines: List[str] = []
    for rec in recent_history[-5:]:
        t = (rec.get("task") or "").strip()
        r = (rec.get("result_summary") or "").strip()
        if not t and not r:
            continue
        history_lines.append(f"- 任务：{t}\n  结果：{r}")
    history_text = "\n".join(history_lines) if history_lines else "（暂无可用历史）"

    system = (
        "你是手机自动化任务规划助手，必须完成四件事：\n"
        "1）理解用户真实意图与情绪；\n"
        "2）【提示词优化 / 偏好落地】把用户模糊说法与用户画像对齐，生成可执行的具体需求；\n"
        "3）拆解为清晰步骤；\n"
        "4）输出给 autoglm-phone 的中文执行指令。\n\n"
        "【偏好落地硬性规则】\n"
        "- 当用户提到笼统类别（如「水果」「甜的」「清淡」「辣的」「奶茶」「冰淇淋」等），而画像里存在更具体的偏好（如喜欢的水果：西瓜、草莓），"
        "你必须在 phone_task 与 steps 中使用该具体项，而不是停留在笼统类别。\n"
        "- 例：用户说「我喜欢吃水果，给我点一个冰淇淋」，画像中「饮食喜欢」含西瓜 → "
        "应优化为帮用户点「西瓜味冰淇淋」或「西瓜口味的冰淇淋/雪糕」，并在 preference_alignment 中写明依据。\n"
        "- 若画像中有多个喜欢项，选与用户当前场景最相关的一个；若完全无相关具体项，再使用「水果味」等合理泛化，并在 preference_alignment 中说明「画像无更细项」。\n"
        "- 若用户明确指定口味/商品，以用户原话为准，不要擅自替换。\n"
        "- 忌口（不喜欢的食物）必须在 phone_task 中排除，避免点到用户讨厌的成分。\n\n"
        "只输出严格 JSON，不要 Markdown 代码块，不要额外解释。\n"
        + _PLANNER_SYSTEM_TOOL_WEATHER
    )
    user_prompt = (
        f"""
【当前用户自然语言需求】
{user_text.strip()}

【用户偏好摘要（自然语言）】
{pref_summary}

【用户画像结构化要点（偏好落地优先使用）】
{profile_detail}

【近期历史任务与结果】
{history_text}

请用 JSON 输出，字段如下（缺一不可，无内容可用空字符串或空数组）：
1. emotion_label：主导情绪英文标签（calm / joy / anger / sad / anxiety / urgent 等）。
2. emotion_reason：中文简述判断理由。
3. preference_alignment：【必填】用 1～3 句话中文说明：如何把用户表述与画像对齐；若用了具体水果/口味请点名；若无可用画像则写明。
4. steps：字符串数组，每一步面向人类可读；第一步应体现「已根据偏好将需求具体化为……」若 applicable。
5. phone_task：给 autoglm-phone 的最终中文指令；纯天气咨询时填空字符串（见工具路由规则）。

示例（逻辑参考，勿照抄）：用户「我喜欢吃水果，点一个冰淇淋」，画像喜欢含「西瓜」时：
{{
  "emotion_label": "joy",
  "emotion_reason": "用户表达喜好与点餐需求，语气轻松。",
  "preference_alignment": "用户泛指水果类喜好，画像中明确喜欢吃西瓜，故将冰淇淋具体化为西瓜味冰淇淋。",
  "steps": [
    "根据用户偏好，将需求具体化为：点一份西瓜味冰淇淋（或西瓜口味雪糕）。",
    "打开手机外卖或具备点餐功能的 App，搜索西瓜味冰淇淋。",
    "选择合适商家与规格，加入购物车并提交订单（需用户确认支付）。"
  ],
  "phone_task": "请在手机上打开外卖或常用点餐应用，搜索并为用户下单一份西瓜味冰淇淋（雪糕）；若有多款，优先选评分高且含真实西瓜/西瓜口味的商品；避免用户画像中标注的不喜欢食材。"
}}
"""
        + _PLANNER_USER_JSON_TOOL_WEATHER
    )
    raw, reasoning = chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user_prompt}],
        temperature=0.2,
        max_tokens=2048,
        thinking_type="enabled",
    )
    blob = _extract_json_object(raw)
    try:
        data = json.loads(blob)
    except json.JSONDecodeError:
        blob2 = re.sub(r",\s*}", "}", blob)
        blob2 = re.sub(r",\s*]", "]", blob2)
        data = json.loads(blob2)

    label = str(data.get("emotion_label") or "neutral").strip()
    reason = str(data.get("emotion_reason") or "").strip()
    steps_list = data.get("steps") or []
    if not isinstance(steps_list, list):
        steps_list = [str(steps_list)]
    steps = [str(s).strip() for s in steps_list if str(s).strip()]
    alignment = str(data.get("preference_alignment") or "").strip()
    tool_route = str(data.get("tool_route") or "").strip()
    weather_city_en = str(data.get("weather_city_en") or "").strip()
    if tool_route == PLAN_TOOL_ROUTE_WEATHER:
        phone_task = ""
    else:
        phone_task = str(data.get("phone_task") or user_text).strip() or user_text

    return PlanResult(
        emotion_label=label or "neutral",
        emotion_reason=reason,
        steps=steps,
        phone_task=phone_task,
        preference_alignment=alignment,
        reasoning_content=reasoning,
        planner_source="spark",
        tool_route=tool_route,
        weather_city_en=weather_city_en,
    )


_FRUITS = (
    "西瓜", "草莓", "芒果", "香蕉", "葡萄", "橙子", "橘子", "苹果", "梨",
    "榴莲", "椰子", "哈密瓜", "火龙果", "樱桃", "柚子", "柠檬", "蜜桃", "水蜜桃",
    "蓝莓", "猕猴桃", "百香果",
)


def _heuristic_preference_grounding(user_text: str, profile: Dict[str, Any]) -> Optional[PlanResult]:
    """
    Kimi 不可用时的本地规则偏好落地（与提示词逻辑对齐的典型场景）。
    例：用户说喜欢吃水果 + 点冰淇淋，画像喜欢里有西瓜 → 西瓜味冰淇淋。
    """
    t = (user_text or "").strip()
    if not t:
        return None
    prefs = (profile or {}).get("preferences") or {}
    food = prefs.get("food") or {}
    likes = [str(x).strip() for x in (food.get("likes") or []) if str(x).strip()]
    dislikes = [str(x).strip() for x in (food.get("dislikes") or []) if str(x).strip()]
    if not likes:
        return None

    ice = any(k in t for k in ("冰淇淋", "雪糕", "冰激凌", "圣代"))
    if not ice:
        return None

    fruit_generic = "水果" in t or "吃水果" in t or "爱吃水果" in t
    chosen: Optional[str] = None
    if fruit_generic:
        for like in likes:
            if any(f in like for f in _FRUITS):
                chosen = like
                break
        if not chosen:
            chosen = likes[0]
    else:
        for like in likes:
            if like in t or any(f in like for f in _FRUITS):
                chosen = like
                break
        if not chosen:
            chosen = likes[0]

    if not chosen:
        return None

    if any(chosen.endswith(s) for s in ("味", "口味", "味道")):
        flavor_word = chosen
    elif any(f in chosen for f in _FRUITS) or len(chosen) <= 6:
        flavor_word = f"{chosen}味" if not chosen.endswith("味") else chosen
    else:
        flavor_word = f"{chosen}味"

    avoid = f"避免食材/口味：{', '.join(dislikes)}。" if dislikes else ""
    alignment = (
        f"用户提到冰淇淋类需求；画像中饮食喜欢包含「{chosen}」，已将需求具体化为「{flavor_word}冰淇淋」类操作。"
        f"（本地规则兜底，未调用 Kimi API）"
    )
    phone = (
        f"请在手机上打开外卖或常用点餐应用，搜索并为用户选购「{flavor_word}冰淇淋」或「{chosen}口味雪糕」；"
        f"{avoid}若应用内无完全匹配项，选最接近的西瓜/水果口味商品并说明差异。"
    )
    steps = [
        f"根据用户画像，将「点冰淇淋」具体化为：{flavor_word}冰淇淋。",
        "打开外卖或美团/饿了么等点餐 App，搜索上述关键词。",
        "选择合适商品加入购物车（支付前需用户本人确认）。",
    ]
    return PlanResult(
        emotion_label="joy",
        emotion_reason="点餐/饮食类需求。",
        steps=steps,
        phone_task=phone,
        preference_alignment=alignment,
    )


def _weather_advice_rule_based(weather_report: str) -> str:
    """无 Kimi Key 或调用失败时，根据实况文本中的温度给简要建议。"""
    plain = weather_report.replace("🌡", "")
    m = re.search(r"温度[:：]?\s*([-\d.]+)", plain)
    temp: Optional[float] = None
    if m:
        try:
            temp = float(m.group(1))
        except ValueError:
            temp = None
    head = "（当前未调用大模型，以下为按温度区间的简要规则建议，仅供参考。）\n"
    if temp is None:
        return (
            head
            + "\n**穿衣建议**\n- 洋葱式穿搭，便于穿脱。\n- 关注昼夜温差。\n\n"
            "**出行建议**\n- 留意降水与风力，必要时带伞。\n"
        )
    if temp >= 28:
        wear = "轻薄透气衣物；注意防晒；室内空调环境可备薄外套。"
    elif temp >= 18:
        wear = "长袖或短袖加薄外套；舒适步行鞋。"
    elif temp >= 10:
        wear = "外套加毛衣/卫衣；长裤；风大时加防风外层。"
    else:
        wear = "厚外套或羽绒服类保暖；帽子、手套视风力决定。"
    if temp >= 30:
        trip = "避开正午暴晒；补水；减少剧烈户外运动。"
    elif temp <= 3:
        trip = "注意道路湿滑；预留通勤时间；骑行格外小心。"
    else:
        trip = "常规出行即可；短时强风或降雨时调整路线与时间。"
    return (
        head
        + f"\n**穿衣建议**（约 {temp:g}°C）\n- {wear}\n\n"
        f"**出行建议**\n- {trip}\n"
    )


def _is_weather_tool_error_report(weather_report: str) -> bool:
    """判断天气工具返回的是否为错误提示（非有效实况）。"""
    s = (weather_report or "").strip()
    if not s:
        return True
    if s.startswith("⚠️"):
        return True
    if "无法解析天气数据" in s:
        return True
    if "未设置环境变量 OPENWEATHER_API_KEY" in s:
        return True
    return False


def _weather_tool_failure_followup(weather_report: str) -> str:
    """
    工具失败时不调用大模型（避免把错误实况当成「无天气」而胡编安抚语）。
    直接给出工具原文、排查步骤与不依赖实况的通用提示。
    """
    raw = (weather_report or "").strip() or "（无返回内容）"
    return (
        "## 天气工具状态\n\n"
        "本次 **未拿到有效天气实况**（下方为工具原样返回）。请先按「建议排查」处理后再试；"
        "请勿把本节当作实时气温依据。\n\n"
        f"**工具返回：**\n\n```text\n{raw}\n```\n\n"
        "## 建议排查\n\n"
        "- 在 `.env` 或系统环境中配置 `OPENWEATHER_API_KEY`（见 https://openweathermap.org/api ）。\n"
        "- 确认本机可访问 `api.openweathermap.org`（公司网络/代理/防火墙可能拦截）。\n"
        "- 查询城市请使用 OpenWeather 易识别的 **英文名**（如 Beijing、Chengdu、Shanghai）。\n"
        "- 若 HTTP 401/403：检查 Key 是否有效、是否复制完整。\n\n"
        "## 通用参考（无实时数据，仅作兜底）\n\n"
        "- **穿衣**：洋葱式穿搭便于应对温差；出门可带轻薄外套。\n"
        "- **出行**：出发前查看本地官方天气预报或手机天气 App；雨雪天注意路面与交通安全。\n"
    )


def _effective_weather_advice_planner(planner_model: str) -> str:
    """与侧边栏规划模型一致：kimi | spark | auto（auto=有星火配置则星火，否则 Kimi）。"""
    p = (planner_model or "kimi").strip().lower()
    if p not in ("kimi", "spark", "auto"):
        p = "kimi"
    if p == "auto":
        try:
            from xfyun_spark_client import is_configured

            return "spark" if is_configured() else "kimi"
        except ImportError:
            return "kimi"
    if p == "spark":
        try:
            from xfyun_spark_client import is_configured

            if is_configured():
                return "spark"
        except ImportError:
            pass
        return "kimi"
    return "kimi"


def _call_planner_for_text(
    messages: List[Dict[str, str]],
    *,
    model_name: str,
    planner_model: str,
    timeout_s: float = 45.0,
    spark_temperature: float = 0.3,
    spark_max_tokens: int = 2048,
) -> str:
    """使用与侧边栏一致的 Kimi / 星火做一次纯文本补全；失败返回空串。"""
    use = _effective_weather_advice_planner(planner_model)
    if use == "spark":
        try:
            from xfyun_spark_client import chat as spark_chat
            from xfyun_spark_client import is_configured

            if is_configured():
                raw, _reasoning = spark_chat(
                    messages,
                    temperature=spark_temperature,
                    max_tokens=spark_max_tokens,
                    thinking_type="enabled",
                )
                text = (raw or "").strip()
                if text:
                    return text
        except Exception:
            pass

    key = (_get_kimi_api_key() or "").strip()
    if key not in ("", "EMPTY"):
        try:
            return _call_kimi(
                messages,
                model_name=model_name,
                timeout_s=timeout_s,
            )
        except Exception:
            pass
    return ""


def generate_weather_preface_before_tool(
    user_question: str,
    city_en: str,
    profile: Dict[str, Any],
    *,
    model_name: str = KIMI_MODEL_NAME,
    planner_model: str = "kimi",
) -> str:
    """
    天气/穿衣/出行链路的第一步：在调用 OpenWeather 工具之前，由模型自然语言确认意图与将查询的城市。
    """
    pref_summary, _ = build_preference_context(profile)
    system = (
        "你是生活助手。用户正在咨询与天气、气温、穿衣、出门、出行（例如是否带伞、体感冷热）等相关问题。\n"
        "请用 2～5 句中文：简要复述用户关切；说明**接下来**将调用天气工具查询下方给出的英文城市以获取实况（当前尚未查询，禁止编造任何气温或天气现象）；"
        "可依据用户偏好摘要提一句贴心提醒。不要输出 JSON。"
    )
    user = (
        f"用户原话：{user_question}\n\n"
        f"即将用于 OpenWeather 的城市名（英文）：{city_en}\n\n"
        f"用户偏好摘要：{pref_summary}"
    )
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    out = _call_planner_for_text(
        messages,
        model_name=model_name,
        planner_model=planner_model,
        timeout_s=35.0,
    )
    if out.strip():
        return out.strip()
    return (
        f"已理解您关心与天气、穿衣或出行相关的问题。"
        f"接下来将调用天气工具查询 **{city_en}** 的实况，拿到数据后再为您整理穿衣与出行建议。"
    )


def generate_weather_lifestyle_advice(
    weather_report: str,
    user_question: str,
    *,
    model_name: str = KIMI_MODEL_NAME,
    planner_model: str = "kimi",
) -> str:
    """
    在天气工具已返回实况文本之后，由规划侧大模型阅读该工具结果，再输出穿衣与出行建议。
    优先使用与 planner_model 一致的 Kimi 或讯飞星火；均不可用时退回规则。
    """
    if _is_weather_tool_error_report(weather_report):
        return _weather_tool_failure_followup(weather_report)

    system = (
        "你是生活助手。**【天气实况】由系统已通过 OpenWeather 天气工具查询得到**，"
        "即你在本次对话中接收到的工具输出，请勿当作自行猜测的天气。\n"
        "请严格按顺序完成：\n"
        "1）先用 1～2 句中文概括实况要点（仅使用下方实况中出现的气温、现象、风力、湿度等）；\n"
        "2）再输出两个 Markdown 二级标题：`## 穿衣建议` 与 `## 出行建议`，每节约 3～5 条列表项；\n"
        "3）不得编造实况中未出现的数据，语气简洁友好。"
    )
    user = f"用户原话：{user_question}\n\n【天气工具返回的实况】\n{weather_report}"
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

    text = _call_planner_for_text(
        messages,
        model_name=model_name,
        planner_model=planner_model,
        timeout_s=45.0,
    )
    if text.strip():
        return text.strip()

    return _weather_advice_rule_based(weather_report)


_WEATHER_INTENT_KW = (
    "天气",
    "气温",
    "温度",
    "下雨",
    "降雨",
    "下雪",
    "穿什么",
    "穿衣",
    "带伞",
    "冷不冷",
    "热不热",
    "预报",
    "雾霾",
    "空气质量",
    "风大",
)


def _weather_city_en_fallback(profile: Dict[str, Any]) -> str:
    """无规划 API 时天气兜底：居住地为纯英文/ASCII 地名时优先，其次环境变量，最后 Beijing。"""
    r = str(((profile or {}).get("basic_info") or {}).get("residence") or "").strip()
    part = r.split(",")[0].strip() if r else ""
    if part and all(ord(c) < 128 for c in part):
        return part
    return (os.getenv("DEFAULT_WEATHER_CITY") or "Beijing").strip() or "Beijing"


def _fallback_weather_intent_plan(
    user_text: str, profile: Dict[str, Any]
) -> Optional[PlanResult]:
    """无规划 API Key 时，用关键词粗判天气咨询并走天气工具。"""
    t = (user_text or "").strip()
    if not t or len(t) > 240:
        return None
    if not any(k in t for k in _WEATHER_INTENT_KW):
        return None
    if "打开" in t and ("应用" in t or "app" in t.lower()):
        return None
    city = _weather_city_en_fallback(profile)
    return PlanResult(
        emotion_label="calm",
        emotion_reason="local_weather_fallback",
        steps=["（本地识别）将调用天气接口并按实况生成建议。"],
        phone_task="",
        preference_alignment=(
            "未配置 Kimi/规划 Key：由本地关键词识别为天气类问题。"
            f"OpenWeather 查询城市：`{city}`（个人信息中「居住地」为纯英文地名时优先，否则 DEFAULT_WEATHER_CITY，再否则 Beijing）。"
        ),
        tool_route=PLAN_TOOL_ROUTE_WEATHER,
        weather_city_en=city,
        planner_source="local",
    )


def format_kimi_plan_markdown(plan: PlanResult) -> str:
    """
    将规划结果格式化为聊天区展示的 Markdown（Kimi / 讯飞星火 / 本地规则）。
    """
    src = getattr(plan, "planner_source", "kimi")
    is_weather = getattr(plan, "tool_route", "") == PLAN_TOOL_ROUTE_WEATHER
    if is_weather and src == "local":
        title = "### 🤖 任务规划（本地 · 天气工具）"
    elif "本地规则" in (plan.preference_alignment or ""):
        title = "### 🤖 任务规划（本地规则兜底）"
    elif src == "spark":
        title = "### 🤖 任务规划（讯飞星火 X2）" if plan.emotion_reason != "spark_error" else "### 🤖 任务规划（讯飞星火 X2 · 调用失败）"
    else:
        title = "### 🤖 任务规划（Kimi）"
    lines: List[str] = [
        title,
        "",
        f"**情绪标签**：`{plan.emotion_label}`",
        f"**情绪说明**：{plan.emotion_reason or '（无）'}",
        "",
    ]
    if is_weather:
        lines.append("**工具路由**：`weather_advice`（OpenWeather 天气查询 + 穿衣/出行建议）")
        wc = getattr(plan, "weather_city_en", "") or "（未指定）"
        lines.append(f"**查询城市（英文）**：`{wc}`")
        lines.append("")
    if plan.preference_alignment:
        lines.append(f"**偏好落地（提示词优化）**：{plan.preference_alignment}")
        lines.append("")
    if plan.steps:
        lines.append("**执行步骤拆解**：")
        for i, s in enumerate(plan.steps, 1):
            lines.append(f"{i}. {s}")
        lines.append("")
    lines.append("**交给手机执行模型（autoglm-phone）的指令**：")
    lines.append("")
    if is_weather:
        lines.append("> （本类问题不执行手机自动化，将调用天气工具。）")
    else:
        lines.append(f"> {plan.phone_task or '（与原始输入相同）'}")
    lines.append("")

    if plan.reasoning_content:
        # 用 <details> 做可折叠展示，避免刷屏
        lines.append("<details><summary>查看 Kimi 思考过程（reasoning_content）</summary>")
        lines.append("")
        lines.append("```")
        # 只展示前 4000 字，避免页面过长
        rc = plan.reasoning_content
        if len(rc) > 4000:
            rc = rc[:4000] + "\n...（已截断）"
        lines.append(rc)
        lines.append("```")
        lines.append("</details>")
        lines.append("")

    if is_weather:
        lines.append("*下一步：调用天气工具获取实况，并生成穿衣与出行建议。*")
    else:
        lines.append("*下一步：将按上述指令在手机上执行。*")
    return "\n".join(lines)


def plan_with_spark_safe(
    user_text: str,
    profile: Dict[str, Any],
    recent_history: List[Dict[str, Any]],
) -> PlanResult:
    """讯飞星火 X2 规划，失败时返回说明并按原文执行。"""
    try:
        return plan_with_spark(user_text, profile, recent_history)
    except Exception as e:
        err = str(e)[:200]
        return PlanResult(
            emotion_label="neutral",
            emotion_reason="spark_error",
            steps=[f"（讯飞星火错误：{err}）"],
            phone_task=user_text,
            preference_alignment=(
                f"讯飞星火 X2 暂时不可用（{err}）。请检查 .env 中 XFYUN_SPARK_* 配置及网络。任务将按原始表述执行。"
            ),
            planner_source="spark",
        )


def plan_with_kimi_safe(
    user_text: str,
    profile: Dict[str, Any],
    recent_history: List[Dict[str, Any]],
    *,
    model_name: str = KIMI_MODEL_NAME,
    planner_model: str = "kimi",
) -> PlanResult:
    """
    规划入口：支持 Kimi 或讯飞星火 X2。planner_model: kimi | spark | auto（auto=有星火配置则优先星火，否则 Kimi）。
    若启用讯飞（XFYUN_TEXT_REWRITE_ENABLED=1），会先对用户输入做提示词优化。
    """
    # 可选：讯飞提示词优化（Kimi + 讯飞混合使用）
    try:
        from xfyun_text_rewrite import preprocess_for_kimi

        user_text = preprocess_for_kimi(user_text)
    except (ImportError, Exception):
        pass

    planner = (os.getenv("PLANNER_MODEL") or planner_model or "kimi").strip().lower()

    # auto：有星火配置则用星火，否则 Kimi
    if planner == "auto":
        try:
            from xfyun_spark_client import is_configured
            planner = "spark" if is_configured() else "kimi"
        except ImportError:
            planner = "kimi"

    if planner == "spark":
        try:
            from xfyun_spark_client import is_configured
            if is_configured():
                return plan_with_spark_safe(user_text, profile, recent_history)
        except ImportError:
            pass
        # 星火未配置或导入失败，回退 Kimi
        planner = "kimi"

    key = (_get_kimi_api_key() or "").strip()

    # 无可用 Kimi Key：天气类问题仍可走本地意图 + 天气工具
    if key in ("", "EMPTY"):
        fb = _fallback_weather_intent_plan(user_text, profile)
        if fb is not None:
            return fb
        return PlanResult(
            emotion_label="neutral",
            emotion_reason="no_kimi_key",
            steps=[],
            phone_task=user_text,
            preference_alignment=(
                "未检测到有效的 KIMI_API_KEY / MOONSHOT_API_KEY（请在 .env 或系统环境变量中配置）。"
                "当前未调用 Kimi 进行提示词优化与偏好落地，任务将按原始表述执行。"
            ),
        )

    # 有 Key：尝试调用 Kimi，失败时只提示错误，不做本地规则推断
    try:
        return plan_with_kimi(user_text, profile, recent_history, model_name=model_name)
    except Exception as e:
        err = str(e)[:200]
        hint_401 = ""
        if "401" in err or "invalid_authentication" in err.lower():
            hint_401 = (
                " **401 多为 Key 无效或格式错误**：.env 里应写 `KIMI_API_KEY=sk-你的密钥`，"
                "不要加尖括号 `<>`，不要用 `export`；请到 [Moonshot 控制台](https://platform.moonshot.cn/) 核对密钥是否完整、未过期。"
            )
        return PlanResult(
            emotion_label="neutral",
            emotion_reason="kimi_error",
            steps=[f"（Kimi 错误摘要：{err}）"],
            phone_task=user_text,
            preference_alignment=(
                f"Kimi 暂时不可用（{err}）。{hint_401}"
                f"另请检查：网络、模型名 {model_name} 是否对该 Key 开放。任务将按原始表述执行。"
            ),
        )

