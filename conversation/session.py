#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from emotion import EmotionResult, predict_emotion
from preferences.context import SafetyPolicy, assess_sensitivity, build_preference_context, build_safety_policy
from user_profile import user_profile


def _utc_ts() -> str:
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"


def _ensure_dir(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def _safe_json_loads(line: str) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(line)
    except Exception:
        return None


@dataclass
class SessionTurn:
    role: str  # user|assistant
    content: str
    timestamp: str = field(default_factory=_utc_ts)


@dataclass
class PendingExecution:
    original_user_text: str
    enhanced_task: str
    meta: Dict[str, Any]


@dataclass
class ConversationSession:
    """
    Multi-turn conversation wrapper:
    - keeps turns
    - predicts emotion (hybrid)
    - injects preference summary + safety policy into enhanced task
    - manages confirmation (/confirm /cancel) before executing sensitive tasks
    """

    history_file: str = "memory/history.jsonl"
    use_history_context: bool = True
    history_context_limit: int = 4
    turns: List[SessionTurn] = field(default_factory=list)
    short_term_summary: str = ""
    last_emotion: Optional[EmotionResult] = None
    preference_snapshot: Dict[str, Any] = field(default_factory=dict)
    preference_summary: str = ""
    safety_policy: Optional[SafetyPolicy] = None
    pending: Optional[PendingExecution] = None

    def reset(self) -> None:
        self.turns.clear()
        self.short_term_summary = ""
        self.last_emotion = None
        self.pending = None

    # -------- Memory/history helpers --------
    def load_recent_history(self, limit: int = 6) -> List[Dict[str, Any]]:
        path = self.history_file
        if not os.path.isfile(path):
            return []
        try:
            with open(path, "r", encoding="utf-8") as f:
                records = []
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = _safe_json_loads(line)
                    if rec:
                        records.append(rec)
            return records[-limit:] if limit > 0 else records
        except Exception:
            return []

    def append_history(self, record: Dict[str, Any]) -> None:
        _ensure_dir(self.history_file)
        try:
            with open(self.history_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:
            pass

    # -------- Preference & safety --------
    def refresh_preferences(self) -> None:
        profile = user_profile.get_profile()
        summary, snapshot = build_preference_context(profile)
        self.preference_summary = summary
        self.preference_snapshot = snapshot
        self.safety_policy = build_safety_policy(profile)

    # -------- Task building --------
    def build_agent_task(
        self,
        user_text: str,
        *,
        lang: str,
        model_hint: Optional[Dict[str, str]] = None,
        emotion_source: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        if not self.safety_policy or not self.preference_summary:
            self.refresh_preferences()

        emotion_text = (emotion_source or user_text).strip() or user_text
        emotion = predict_emotion(emotion_text, llm=model_hint)
        self.last_emotion = emotion

        history_ctx = ""
        if self.use_history_context and (self.history_context_limit or 0) > 0:
            recent = self.load_recent_history(limit=self.history_context_limit)
            history_lines: List[str] = []
            for rec in recent:
                t = (rec.get("task") or "").strip()
                r = (rec.get("result_summary") or "").strip()
                if not t and not r:
                    continue
                history_lines.append(f"- 任务：{t}\n  结果：{r}")
            history_ctx = "\n".join(history_lines).strip()
        safety = self.safety_policy or build_safety_policy({})

        tone = "中性、清晰"
        if emotion.label in ("anxiety", "sad"):
            tone = "温和、安抚、给出清晰步骤"
        elif emotion.label in ("anger",):
            tone = "克制、客观、优先解决问题"
        elif emotion.label in ("urgent",):
            tone = "简洁、优先级明确、快速执行"
        elif emotion.label in ("joy",):
            tone = "积极、简洁"

        if lang == "en":
            prefix = (
                "You are a phone automation agent. Follow the user's preferences and safety policy.\n"
                f"- User preference summary: {self.preference_summary}\n"
                f"- Emotion: {emotion.label} (score={emotion.score:.2f}, confidence={emotion.confidence:.2f})\n"
                f"- Response style: {tone}\n"
                f"- Safety: require confirmation for sensitive ops; confirm if amount >= {safety.max_amount_without_confirm:g}\n"
            )
            if history_ctx:
                prefix += f"- Recent history:\n{history_ctx}\n"
            prefix += "\nTask:\n"
            enhanced = prefix + user_text
        else:
            prefix = (
                "你是一个手机自动化智能体。请结合用户偏好与安全策略完成任务。\n"
                f"- 用户偏好摘要：{self.preference_summary}\n"
                f"- 当前情绪：{emotion.label}（强度={emotion.score:.2f}，置信度={emotion.confidence:.2f}）\n"
                f"- 回复语气：{tone}\n"
                f"- 安全策略：遇到敏感操作必须先征求确认；金额≥{safety.max_amount_without_confirm:g} 的支付/转账必须二次确认。\n"
            )
            if history_ctx:
                prefix += f"- 近期历史：\n{history_ctx}\n"
            prefix += "\n当前任务：\n"
            enhanced = prefix + user_text

        sensitivity = assess_sensitivity(user_text, safety)
        meta = {
            "emotion": emotion.to_dict(),
            "preference_snapshot": self.preference_snapshot,
            "preference_summary": self.preference_summary,
            "safety_policy": safety.to_dict(),
            "sensitivity": sensitivity,
        }
        return enhanced, meta

    @staticmethod
    def is_session_command(text: str) -> bool:
        """是否为会话内置命令（不走 Kimi 规划）。"""
        c = (text or "").strip().lower()
        return c in (
            "/reset",
            "reset",
            "重置",
            "重置会话",
            "清空",
            "清空会话",
            "/summary",
            "summary",
            "摘要",
            "查看摘要",
            "对话摘要",
            "/prefs",
            "prefs",
            "偏好",
            "查看偏好",
            "偏好摘要",
            "/cancel",
            "cancel",
            "取消",
            "取消执行",
            "/confirm",
            "confirm",
            "确认",
            "确认执行",
            "继续执行",
        )

    # -------- Commands & processing --------
    def handle_user_text(
        self,
        user_text: str,
        *,
        lang: str = "cn",
        model_hint: Optional[Dict[str, str]] = None,
        run_agent: Optional[Callable[[str], str]] = None,
        extra_record_fields: Optional[Dict[str, Any]] = None,
        chat_user_shown: Optional[str] = None,
        chat_planner_block: Optional[str] = None,
        history_task_label: Optional[str] = None,
        conversation_only_reply: Optional[str] = None,
    ) -> str:
        """
        Main entry for both CLI and Streamlit.
        If run_agent is provided, may execute immediately (or after /confirm).

        chat_user_shown: 聊天区展示的用户原文（如 Kimi 规划前的输入）。
        chat_planner_block: 插入在用户后、执行前的助手消息（如 Kimi 分析 Markdown）。
        history_task_label: 写入 history.jsonl 的 task 字段（建议用用户原始需求）。
        conversation_only_reply: 若设置，在用户与规划消息入列后直接写入该助手回复并落库，不调用 run_agent。
        """
        text = (user_text or "").strip()
        if not text:
            return "请输入内容。" if lang == "cn" else "Please enter something."

        cmd_source = (chat_user_shown or text).strip()
        cmd = cmd_source.lower()

        if chat_user_shown is not None:
            self.turns.append(SessionTurn(role="user", content=chat_user_shown.strip()))
            if chat_planner_block:
                self.turns.append(SessionTurn(role="assistant", content=chat_planner_block.strip()))
        else:
            self.turns.append(SessionTurn(role="user", content=text))

        if conversation_only_reply is not None:
            task_label = (history_task_label or chat_user_shown or text).strip()
            if not self.preference_summary:
                self.refresh_preferences()
            self._record_interaction(
                task=task_label,
                enhanced_task="[天气工具] OpenWeather",
                result=str(conversation_only_reply),
                lang=lang,
                meta={
                    "emotion": None,
                    "preference_snapshot": self.preference_snapshot,
                    "preference_summary": self.preference_summary,
                    "sensitivity": {},
                },
                extra=extra_record_fields,
            )
            self.turns.append(SessionTurn(role="assistant", content=conversation_only_reply.strip()))
            return conversation_only_reply.strip()

        # 支持英文命令和常见中文短语
        if cmd in ("/reset", "reset", "重置", "重置会话", "清空", "清空会话"):
            self.reset()
            msg = "已重置会话。" if lang == "cn" else "Session reset."
            self.turns.append(SessionTurn(role="assistant", content=msg))
            return msg
        if cmd in ("/summary", "summary", "摘要", "查看摘要", "对话摘要"):
            msg = self.get_summary(lang=lang)
            self.turns.append(SessionTurn(role="assistant", content=msg))
            return msg
        if cmd in ("/prefs", "prefs", "偏好", "查看偏好", "偏好摘要"):
            self.refresh_preferences()
            msg = (f"偏好摘要：{self.preference_summary}" if lang == "cn" else f"Preference summary: {self.preference_summary}")
            self.turns.append(SessionTurn(role="assistant", content=msg))
            return msg
        if cmd in ("/cancel", "cancel", "取消", "取消执行"):
            self.pending = None
            msg = "已取消待执行任务。" if lang == "cn" else "Cancelled pending execution."
            self.turns.append(SessionTurn(role="assistant", content=msg))
            return msg
        if cmd in ("/confirm", "confirm", "确认", "确认执行", "继续执行"):
            if not self.pending:
                msg = "当前没有需要确认的任务。" if lang == "cn" else "No pending task to confirm."
                self.turns.append(SessionTurn(role="assistant", content=msg))
                return msg
            if not run_agent:
                msg = "缺少执行器，无法运行。" if lang == "cn" else "No executor provided."
                self.turns.append(SessionTurn(role="assistant", content=msg))
                return msg
            pending = self.pending
            self.pending = None
            result = run_agent(pending.enhanced_task)
            self._record_interaction(
                task=pending.original_user_text,
                enhanced_task=pending.enhanced_task,
                result=str(result),
                lang=lang,
                meta=pending.meta,
                extra=extra_record_fields,
            )
            self.turns.append(SessionTurn(role="assistant", content=str(result)))
            return str(result)

        task_label = (history_task_label or chat_user_shown or text).strip()
        emotion_src = chat_user_shown if chat_user_shown else text
        enhanced, meta = self.build_agent_task(
            text, lang=lang, model_hint=model_hint, emotion_source=emotion_src
        )
        requires = bool(meta.get("sensitivity", {}).get("requires_confirmation"))

        if requires and run_agent is not None:
            reason = (meta.get("sensitivity", {}).get("reason") or "").strip()
            prompt = (
                f"检测到可能的敏感操作（{reason}）。为安全起见，请先确认：输入 `/confirm` 继续执行，或输入 `/cancel` 取消。"
                if lang == "cn"
                else f"Sensitive operation detected ({reason}). Type `/confirm` to proceed or `/cancel` to cancel."
            )
            self.pending = PendingExecution(
                original_user_text=task_label, enhanced_task=enhanced, meta=meta
            )
            self.turns.append(SessionTurn(role="assistant", content=prompt))
            return prompt

        if run_agent is None:
            msg = enhanced
            self.turns.append(SessionTurn(role="assistant", content=msg))
            return msg

        result = run_agent(enhanced)
        self._record_interaction(
            task=task_label,
            enhanced_task=enhanced,
            result=str(result),
            lang=lang,
            meta=meta,
            extra=extra_record_fields,
        )
        self.turns.append(SessionTurn(role="assistant", content=str(result)))
        return str(result)

    def _record_interaction(
        self,
        *,
        task: str,
        enhanced_task: str,
        result: str,
        lang: str,
        meta: Dict[str, Any],
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        rec: Dict[str, Any] = {
            "timestamp": _utc_ts(),
            "task": task,
            "enhanced_task": enhanced_task,
            "result_summary": (result or "")[:500],
            "lang": lang,
            "emotion": meta.get("emotion"),
            "preference_snapshot": meta.get("preference_snapshot"),
        }
        if extra:
            rec.update(extra)
        self.append_history(rec)

    def get_summary(self, *, lang: str = "cn", max_turns: int = 10) -> str:
        turns = self.turns[-max_turns:]
        if not turns:
            return "（空会话）" if lang == "cn" else "(empty session)"
        lines: List[str] = []
        for t in turns:
            role = "你" if (lang == "cn" and t.role == "user") else ("我" if lang == "cn" else t.role)
            if lang != "cn":
                role = t.role
            lines.append(f"{role}: {t.content}")
        header = "最近对话摘要：" if lang == "cn" else "Recent turns:"
        return header + "\n" + "\n".join(lines)

