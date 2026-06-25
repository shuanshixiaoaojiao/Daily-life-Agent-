#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Streamlit Web UI for AutoGLM Life Agent.

用浏览器图形界面控制生活管理智能体：
- 配置模型地址 / API Key / 设备类型
- 输入自然语言任务，一键执行
- 查看最近的记忆记录（来自 memory/history.jsonl）
- 查看用户个人信息（来自 memory/user_info.json）
- 管理个人备忘录（存储在 memory/memos.db）

运行方式：
    pip install streamlit
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st
from dotenv import load_dotenv
load_dotenv()

from phone_agent import PhoneAgent
from phone_agent.agent import AgentConfig
from phone_agent.agent_ios import IOSAgentConfig, IOSPhoneAgent
from phone_agent.device_factory import DeviceType, get_device_factory, set_device_type
from phone_agent.model import ModelConfig
from phone_agent.xctest import list_devices as list_ios_devices

# 导入备忘录数据库
from memo_database import memo_db

# 导入用户画像模块
from user_profile import user_profile, extract_memory_fragments, generate_inferences

# 导入向量数据库模块
from vector_db import vector_db, generate_embedding

# 会话/情感/偏好注入
from conversation.session import ConversationSession
from multi_model_planner import (
    KIMI_MODEL_NAME,
    PLAN_TOOL_ROUTE_WEATHER,
    format_kimi_plan_markdown,
    generate_weather_lifestyle_advice,
    generate_weather_preface_before_tool,
    plan_with_kimi_safe,
)

from weather import fetch_weather, format_weather

# 导入语音识别模块
try:
    from voice_io import listen_and_transcribe, speak, is_voice_available
    VOICE_AVAILABLE = True
except Exception as e:
    VOICE_AVAILABLE = False
    VOICE_IMPORT_ERROR = str(e)
    def is_voice_available():
        return False
    def listen_and_transcribe(**kwargs):
        return None
    def speak(text, **kwargs):
        pass

def delete_history_record(timestamp: str, task: str):
    """
    从history.jsonl文件中删除指定的历史记录
    """
    import json
    import os
    
    history_file = "memory/history.jsonl"
    if not os.path.exists(history_file):
        return False
    
    # 读取所有记录
    records = []
    with open(history_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                # 只保留不匹配的记录
                if not (record.get("timestamp") == timestamp and record.get("task") == task):
                    records.append(record)
            except Exception:
                continue
    
    # 写回文件
    with open(history_file, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    
    return True


BASE_DIR = Path(__file__).resolve().parent
MEMORY_FILE = BASE_DIR / "memory" / "history.jsonl"
USER_INFO_FILE = BASE_DIR / "memory" / "user_info.json"


def detect_lang(text: str) -> str:
    """Auto-detect language for prompts: return 'cn' or 'en'."""
    if not text:
        return "cn"
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            return "cn"
    return "en"


def load_recent_memory(limit: int = 10) -> List[Dict[str, Any]]:
    if not MEMORY_FILE.is_file():
        return []
    records: List[Dict[str, Any]] = []
    for line in MEMORY_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except Exception:
            continue
    return records[-limit:] if limit > 0 else records


def load_user_info() -> Dict[str, Any]:
    if not USER_INFO_FILE.is_file():
        return {}
    try:
        return json.loads(USER_INFO_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def get_current_time() -> str:
    """获取当前时间的格式化字符串"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def run_weather_query(city: str) -> str:
    """调用 weather.py 的 OpenWeather 接口，同步返回格式化文本。"""

    async def _go() -> str:
        data = await fetch_weather(city)
        return format_weather(data)

    return asyncio.run(_go())


def main() -> None:
    st.set_page_config(page_title="AutoGLM Life Agent UI", layout="wide")
    st.title("🧠 日常生活管理小助手")
    st.subheader("基于 LLM 的日常生活管理小助手")

    # 页面美化
    st.markdown(
        """
<style>
  .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1400px; }
  [data-testid="stSidebar"] {
    border-right: 1px solid rgba(49, 51, 63, 0.12);
    background: linear-gradient(180deg, rgba(250,250,252,0.98) 0%, rgba(248,249,251,0.95) 100%);
  }
  .stCaption { opacity: 0.88; font-size: 0.9em; }
  .stChatMessage {
    border-radius: 16px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    padding: 1rem 1.2rem;
  }
  div[data-testid="stChatInput"] textarea {
    border-radius: 14px;
    border: 1px solid rgba(49, 51, 63, 0.15);
    font-size: 15px;
  }
  .autoglm-badges {
    display: flex; gap: 10px; flex-wrap: wrap;
    margin: 0.5rem 0 1rem 0;
    padding: 8px 0;
  }
  .autoglm-badge {
    padding: 8px 14px; border-radius: 999px; font-size: 13px;
    border: 1px solid rgba(49, 51, 63, 0.12);
    background: linear-gradient(135deg, rgba(99,102,241,0.08) 0%, rgba(168,85,247,0.06) 100%);
    color: rgba(49, 51, 63, 0.9);
    font-weight: 500;
  }
  h1, h2, h3 { font-weight: 600 !important; }
  .stSubheader { color: rgba(49, 51, 63, 0.85) !important; }
</style>
""",
        unsafe_allow_html=True,
    )

    # Sidebar: model & device configuration（可折叠，减少首屏干扰）
    _default_base_url = os.getenv("PHONE_AGENT_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
    _default_model = os.getenv("PHONE_AGENT_MODEL", "autoglm-phone")
    _default_api_key = os.getenv("PHONE_AGENT_API_KEY", "")
    _planner_opts = [
        ("Kimi (Moonshot)", "kimi"),
        ("讯飞星火 X2", "spark"),
        ("自动（优先星火）", "auto"),
    ]
    _planner_default = (os.getenv("PLANNER_MODEL") or "kimi").strip().lower()
    if _planner_default not in ("kimi", "spark", "auto"):
        _planner_default = "kimi"
    _default_kimi = os.getenv("KIMI_MODEL_NAME", KIMI_MODEL_NAME).strip() or KIMI_MODEL_NAME

    if "cfg_base_url" not in st.session_state:
        st.session_state.cfg_base_url = _default_base_url
    if "cfg_model_name" not in st.session_state:
        st.session_state.cfg_model_name = _default_model
    if "cfg_api_key" not in st.session_state:
        st.session_state.cfg_api_key = _default_api_key
    if "cfg_lang" not in st.session_state:
        st.session_state.cfg_lang = "auto"
    if "cfg_max_steps" not in st.session_state:
        st.session_state.cfg_max_steps = 100
    if "cfg_device_type" not in st.session_state:
        st.session_state.cfg_device_type = "adb"
    if "cfg_device_id" not in st.session_state:
        st.session_state.cfg_device_id = os.getenv("PHONE_AGENT_DEVICE_ID", "")
    if "cfg_wda_url" not in st.session_state:
        st.session_state.cfg_wda_url = os.getenv("PHONE_AGENT_WDA_URL", "http://localhost:8100")
    if "cfg_dialog_mode" not in st.session_state:
        st.session_state.cfg_dialog_mode = "multi"
    if "cfg_memory_inject" not in st.session_state:
        st.session_state.cfg_memory_inject = True
    if "cfg_planner_model" not in st.session_state:
        st.session_state.cfg_planner_model = _planner_default
    if "cfg_kimi_pick" not in st.session_state:
        st.session_state.cfg_kimi_pick = (
            "kimi-k2.5"
            if _default_kimi == "kimi-k2.5"
            else ("kimi-k2-thinking" if _default_kimi == "kimi-k2-thinking" else "自定义…")
        )
    if "cfg_kimi_custom" not in st.session_state:
        st.session_state.cfg_kimi_custom = _default_kimi

    show_sys_config = st.sidebar.toggle(
        "显示系统配置",
        value=False,
        key="ui_show_sys_config",
        help="折叠后仍使用下方保存的配置；展开后可修改模型、设备与规划选项。",
    )

    if show_sys_config:
        st.sidebar.header("系统配置")
        st.sidebar.text_input(
            "模型 Base URL",
            key="cfg_base_url",
        )
        st.sidebar.text_input(
            "模型名称",
            key="cfg_model_name",
        )
        st.sidebar.text_input(
            "API Key（可留空使用环境变量）",
            key="cfg_api_key",
            type="password",
        )

        _lang_opts = [("自动(Auto)", "auto"), ("中文", "cn"), ("English", "en")]
        _lang_idx = next(
            (i for i, (_, v) in enumerate(_lang_opts) if v == st.session_state.cfg_lang),
            0,
        )
        _lang_sel = st.sidebar.selectbox(
            "界面语言 / Lang",
            options=_lang_opts,
            index=_lang_idx,
            format_func=lambda x: x[0],
            key="cfg_lang_select",
        )
        st.session_state.cfg_lang = _lang_sel[1]

        st.sidebar.slider(
            "最大步骤数 (max_steps)",
            min_value=10,
            max_value=200,
            value=int(st.session_state.cfg_max_steps),
            step=10,
            key="cfg_max_steps",
        )

        _dev_opts = [("Android (ADB)", "adb"), ("HarmonyOS (HDC)", "hdc"), ("iOS (WDA)", "ios")]
        _dev_idx = next(
            (i for i, (_, v) in enumerate(_dev_opts) if v == st.session_state.cfg_device_type),
            0,
        )
        device_type_str = st.sidebar.radio(
            "设备类型",
            options=_dev_opts,
            index=_dev_idx,
            format_func=lambda x: x[0],
            key="cfg_device_type_radio",
        )[1]
        st.session_state.cfg_device_type = device_type_str

        st.sidebar.text_input(
            "设备 ID（可留空自动选择）",
            key="cfg_device_id",
        )
        if device_type_str == "ios":
            st.sidebar.text_input(
                "WDA URL",
                key="cfg_wda_url",
            )

        st.sidebar.markdown("---")
        st.sidebar.subheader("对话模式")
        _dm_idx = 0 if st.session_state.cfg_dialog_mode == "multi" else 1
        dialog_mode = st.sidebar.radio(
            "运行方式",
            options=[("多轮对话（保留上下文）", "multi"), ("单轮对话（每次当新任务）", "single")],
            index=_dm_idx,
            key="cfg_dialog_mode_radio",
        )[1]
        st.session_state.cfg_dialog_mode = dialog_mode
        st.sidebar.toggle(
            "注入近期记忆（类似 main_memory.py）",
            key="cfg_memory_inject",
            help="开启后，会将 memory/history.jsonl 的近期记录摘要注入到任务提示中；关闭则更接近 main.py 的行为。",
        )
        st.sidebar.caption("多轮模式支持 `/reset`、`/summary`、`/prefs`；敏感任务待确认时会出现「确认 / 取消」按钮。")

        st.sidebar.markdown("---")
        st.sidebar.subheader("规划模型")
        _planner_idx = next(
            (i for i, (_, v) in enumerate(_planner_opts) if v == st.session_state.cfg_planner_model),
            0,
        )
        planner_model = st.sidebar.selectbox(
            "规划模型（情感 + 偏好落地 + 任务拆解）",
            options=_planner_opts,
            index=_planner_idx,
            format_func=lambda x: x[0],
            help="Kimi 或讯飞星火 X2 进行任务规划；星火需配置 XFYUN_SPARK_*。",
            key="cfg_planner_select",
        )[1]
        st.session_state.cfg_planner_model = planner_model

        st.sidebar.caption("Kimi 模型（当规划模型为 Kimi 时生效）")
        _preset_models = ["kimi-k2.5", "kimi-k2-thinking", "自定义…"]
        _km_idx = next(
            (i for i, m in enumerate(_preset_models) if m == st.session_state.cfg_kimi_pick),
            0,
        )
        _picked = st.sidebar.selectbox(
            "Kimi 模型名",
            options=_preset_models,
            index=_km_idx,
            help="推荐 kimi-k2.5。",
            key="cfg_kimi_pick_select",
        )
        st.session_state.cfg_kimi_pick = _picked
        if _picked == "自定义…":
            st.sidebar.text_input(
                "自定义模型名",
                key="cfg_kimi_custom",
            )

        st.sidebar.markdown("---")
        st.sidebar.caption("提示：请先用 `python check_setup.py` 确认环境正常。")
    else:
        st.sidebar.caption("系统配置已隐藏，当前使用已保存的设置。")
        st.sidebar.caption(
            f"模型：`{st.session_state.cfg_model_name}` · 设备：{st.session_state.cfg_device_type.upper()}"
        )

    base_url = st.session_state.cfg_base_url
    model_name = st.session_state.cfg_model_name
    api_key = st.session_state.cfg_api_key
    lang = st.session_state.cfg_lang
    max_steps = int(st.session_state.cfg_max_steps)
    device_type_str = st.session_state.cfg_device_type
    device_id = st.session_state.cfg_device_id
    wda_url = (
        st.session_state.cfg_wda_url
        if device_type_str == "ios"
        else "http://localhost:8100"
    )
    dialog_mode = st.session_state.cfg_dialog_mode
    memory_inject = st.session_state.cfg_memory_inject
    planner_model = st.session_state.cfg_planner_model
    if st.session_state.cfg_kimi_pick == "自定义…":
        kimi_model_name = (st.session_state.cfg_kimi_custom or "").strip() or KIMI_MODEL_NAME
    else:
        kimi_model_name = st.session_state.cfg_kimi_pick

    # Main layout: chat + memory
    col_task, col_memory = st.columns([2, 1])

    with col_task:
        st.subheader("聊天")

        session_key = f"conv_session__{dialog_mode}__mem{int(memory_inject)}"
        if session_key not in st.session_state:
            st.session_state[session_key] = ConversationSession(use_history_context=memory_inject)
        session: ConversationSession = st.session_state[session_key]
        session.use_history_context = memory_inject

        # Quick hints + session status
        if session.preference_summary:
            st.caption(f"偏好摘要：{session.preference_summary}")
        if session.last_emotion:
            e = session.last_emotion
            st.caption(f"情感：{e.label}（强度={e.score:.2f}，置信度={e.confidence:.2f}，方法={e.method}）")

        st.markdown(
            f"""
<div class="autoglm-badges">
  <div class="autoglm-badge">模式：{'多轮' if dialog_mode=='multi' else '单轮'}</div>
  <div class="autoglm-badge">规划：{'讯飞星火' if planner_model=='spark' else ('自动' if planner_model=='auto' else 'Kimi')}</div>
  <div class="autoglm-badge">记忆：{'开' if memory_inject else '关'}</div>
  <div class="autoglm-badge">输入：文本/语音可选</div>
</div>
""",
            unsafe_allow_html=True,
        )

        if dialog_mode == "multi":
            st.caption(
                "多轮模式：可使用下方「重置 / 摘要 / 偏好」或输入自然语言；"
                "当系统检测到敏感操作时，会出现「确认执行 / 取消执行」（也可输入 `/confirm` 或 `/cancel`）。"
            )
        else:
            st.caption("单轮模式：每次发送都会当作新任务执行（不保留上下文）。")

        if dialog_mode == "multi" and session.pending is not None:
            _reason = (session.pending.meta.get("sensitivity") or {}).get("reason") or "敏感操作"
            st.warning(
                f"**待确认任务**（{_reason}）：请确认是否继续执行手机自动化。"
                f"\n\n预览：{(session.pending.enhanced_task or '')[:200]}"
                f"{'…' if len(session.pending.enhanced_task or '') > 200 else ''}"
            )

        # Render chat history
        if dialog_mode == "multi":
            for turn in session.turns:
                role = "user" if turn.role == "user" else "assistant"
                with st.chat_message(role):
                    st.markdown(turn.content)
        else:
            if "single_turn_display" not in st.session_state:
                st.session_state.single_turn_display = []
            for turn in st.session_state.single_turn_display:
                with st.chat_message(turn["role"]):
                    st.markdown(turn["content"])

        # 输入方式：文本 / 语音
        input_mode = st.radio(
            "输入方式",
            options=[("文本输入", "text"), ("语音输入", "voice")],
            horizontal=True,
            index=0,
            key="chat_input_mode",
        )[1]

        def _process_message(user_msg: str) -> None:
            raw = (user_msg or "").strip()
            # 会话命令不走 Kimi；否则先 Kimi 规划并在聊天中展示分析结果
            if raw.startswith("/") or ConversationSession.is_session_command(raw):
                planned_task = raw
                chat_user_shown = None
                chat_planner_block = None
                history_label = None
                kimi_extra: Dict[str, Any] = {}
            else:
                profile = user_profile.get_profile()
                recent = session.load_recent_history(limit=3)
                plan = plan_with_kimi_safe(
                    raw, profile, recent,
                    model_name=kimi_model_name,
                    planner_model=planner_model,
                )
                planned_task = (plan.phone_task or raw).strip()
                chat_user_shown = raw
                chat_planner_block = format_kimi_plan_markdown(plan)
                history_label = raw
                kimi_extra = {"kimi_plan": plan.to_dict()}

            # Auto language selection based on message text
            lang_effective = detect_lang(user_msg) if lang == "auto" else lang

            # 天气/穿衣/出行：模型(工具前) → OpenWeather 工具 → 模型(根据实况建议)；不跑手机自动化
            if (
                not raw.startswith("/")
                and not ConversationSession.is_session_command(raw)
                and getattr(plan, "tool_route", "") == PLAN_TOOL_ROUTE_WEATHER
            ):
                city = (
                    (getattr(plan, "weather_city_en", None) or "").strip()
                    or (os.getenv("DEFAULT_WEATHER_CITY") or "").strip()
                    or "Beijing"
                )
                w_profile = user_profile.get_profile()
                try:
                    with st.spinner("步骤 1/3：模型理解需求（工具调用前）…"):
                        preface_md = generate_weather_preface_before_tool(
                            raw,
                            city,
                            w_profile,
                            model_name=kimi_model_name,
                            planner_model=planner_model,
                        )
                    with st.spinner("步骤 2/3：天气工具（OpenWeather）查询实况…"):
                        weather_report = run_weather_query(city)
                    with st.spinner("步骤 3/3：模型根据实况生成穿衣与出行建议…"):
                        advice_md = generate_weather_lifestyle_advice(
                            weather_report,
                            raw,
                            model_name=kimi_model_name,
                            planner_model=planner_model,
                        )
                    full_reply = (
                        "### 模型·第一步（调用工具前）\n\n"
                        f"{preface_md}\n\n"
                        "### 天气工具返回（OpenWeather）\n\n"
                        f"{weather_report}\n\n"
                        "### 模型·第二步（根据实况）\n\n"
                        f"{advice_md}"
                    )
                except Exception as e:
                    full_reply = f"天气流程执行失败：{e}"
                try:
                    if dialog_mode == "single":
                        temp_session = ConversationSession(
                            history_file=session.history_file,
                            use_history_context=memory_inject,
                            history_context_limit=session.history_context_limit,
                        )
                        temp_session.handle_user_text(
                            "__weather_tool__",
                            lang=lang_effective,
                            model_hint=None,
                            run_agent=None,
                            extra_record_fields={
                                "device_type": device_type_str,
                                "model": model_name,
                                "base_url": base_url,
                                **kimi_extra,
                            },
                            chat_user_shown=raw,
                            chat_planner_block=None,
                            history_task_label=history_label,
                            conversation_only_reply=full_reply,
                        )
                        st.session_state.single_turn_display = [
                            {"role": t.role, "content": t.content}
                            for t in temp_session.turns
                        ]
                        interaction_log = f"原始需求：{history_label or user_msg}\n[天气工具] {city}\n助手：{full_reply}"
                        for fragment in extract_memory_fragments(interaction_log):
                            user_profile.add_memory_fragment(fragment)
                            embedding = generate_embedding(fragment["content"])
                            vector_db.add(
                                embedding,
                                {
                                    "content": fragment["content"],
                                    "type": fragment["type"],
                                    "timestamp": fragment.get("timestamp"),
                                },
                            )
                    else:
                        session.handle_user_text(
                            "__weather_tool__",
                            lang=lang_effective,
                            model_hint=None,
                            run_agent=None,
                            extra_record_fields={
                                "device_type": device_type_str,
                                "model": model_name,
                                "base_url": base_url,
                                **kimi_extra,
                            },
                            chat_user_shown=raw,
                            chat_planner_block=None,
                            history_task_label=history_label,
                            conversation_only_reply=full_reply,
                        )
                        interaction_log = f"原始需求：{history_label or user_msg}\n[天气工具] {city}\n助手：{full_reply}"
                        for fragment in extract_memory_fragments(interaction_log):
                            user_profile.add_memory_fragment(fragment)
                            embedding = generate_embedding(fragment["content"])
                            vector_db.add(
                                embedding,
                                {
                                    "content": fragment["content"],
                                    "type": fragment["type"],
                                    "timestamp": fragment.get("timestamp"),
                                },
                            )
                except Exception as e:
                    with st.chat_message("assistant"):
                        st.error(f"处理失败：{e}")
                st.rerun()
                return

            # Prepare model hint for emotion LLM fallback
            api_key_value = api_key
            if not api_key_value:
                api_key_value = os.getenv("PHONE_AGENT_API_KEY")
            if not api_key_value:
                if "localhost:11434" in (base_url or "") or "127.0.0.1:11434" in (base_url or ""):
                    api_key_value = "ollama"
                else:
                    api_key_value = "EMPTY"

            model_hint = {"base_url": base_url, "api_key": api_key_value, "model": model_name}

            # Map device type
            if device_type_str == "adb":
                device_type = DeviceType.ADB
            elif device_type_str == "hdc":
                device_type = DeviceType.HDC
            else:
                device_type = DeviceType.IOS

            # Create model config + agent
            model_config = ModelConfig(
                base_url=base_url,
                model_name=model_name,
                api_key=api_key_value,
                lang=lang_effective,
            )

            if device_type == DeviceType.IOS:
                agent_config = IOSAgentConfig(
                    max_steps=max_steps,
                    wda_url=wda_url,
                    device_id=device_id or None,
                    verbose=True,
                    lang=lang_effective,
                )
                agent = IOSPhoneAgent(model_config=model_config, agent_config=agent_config)
            else:
                set_device_type(device_type)
                agent_config = AgentConfig(
                    max_steps=max_steps,
                    device_id=device_id or None,
                    verbose=True,
                    lang=lang_effective,
                )
                agent = PhoneAgent(model_config=model_config, agent_config=agent_config)

            extra_fields: Dict[str, Any] = {
                "device_type": device_type_str,
                "model": model_name,
                "base_url": base_url,
            }
            extra_fields.update(kimi_extra)

            planner_label = "讯飞星火" if planner_model == "spark" else ("自动" if planner_model == "auto" else "Kimi")
            with st.spinner(f"处理中...（{planner_label} 规划 → autoglm-phone 执行，请留意终端日志）"):
                try:
                    if dialog_mode == "single":
                        temp_session = ConversationSession(
                            history_file=session.history_file,
                            use_history_context=memory_inject,
                            history_context_limit=session.history_context_limit,
                        )
                        reply = temp_session.handle_user_text(
                            planned_task,
                            lang=lang_effective,
                            model_hint=model_hint,
                            run_agent=agent.run,
                            extra_record_fields=extra_fields,
                            chat_user_shown=chat_user_shown,
                            chat_planner_block=chat_planner_block,
                            history_task_label=history_label,
                        )
                        st.session_state.single_turn_display = [
                            {"role": t.role, "content": t.content}
                            for t in temp_session.turns
                        ]
                        interaction_log = f"原始需求：{history_label or user_msg}\n规划任务：{planned_task}\n助手：{reply}"
                        for fragment in extract_memory_fragments(interaction_log):
                            user_profile.add_memory_fragment(fragment)
                            embedding = generate_embedding(fragment["content"])
                            vector_db.add(
                                embedding,
                                {
                                    "content": fragment["content"],
                                    "type": fragment["type"],
                                    "timestamp": fragment.get("timestamp"),
                                },
                            )
                        st.rerun()
                    else:
                        reply = session.handle_user_text(
                            planned_task,
                            lang=lang_effective,
                            model_hint=model_hint,
                            run_agent=agent.run,
                            extra_record_fields=extra_fields,
                            chat_user_shown=chat_user_shown,
                            chat_planner_block=chat_planner_block,
                            history_task_label=history_label,
                        )

                        interaction_log = f"原始需求：{history_label or user_msg}\n规划任务：{planned_task}\n助手：{reply}"
                        memory_fragments = extract_memory_fragments(interaction_log)
                        for fragment in memory_fragments:
                            user_profile.add_memory_fragment(fragment)
                            embedding = generate_embedding(fragment["content"])
                            vector_db.add(embedding, {
                                "content": fragment["content"],
                                "type": fragment["type"],
                                "timestamp": fragment.get("timestamp")
                            })

                        st.rerun()
                except Exception as e:
                    with st.chat_message("assistant"):
                        st.error(f"执行失败：{e}")

        # 多轮控制按钮（_process_message 定义之后）
        if dialog_mode == "multi":
            col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([1, 1, 1])
            with col_ctrl1:
                if st.button("🔄 重置会话", help="清空当前对话历史，相当于重新开始一次新的会话。"):
                    _process_message("/reset")
                    st.stop()
            with col_ctrl2:
                if st.button("📝 查看摘要", help="根据最近几轮消息生成一段对话摘要，方便快速回顾上下文。"):
                    _process_message("/summary")
                    st.stop()
            with col_ctrl3:
                if st.button("💡 查看偏好", help="展示当前已记录的用户偏好摘要（作息、兴趣、饮食等）。"):
                    _process_message("/prefs")
                    st.stop()

            if session.pending is not None:
                col_ctrl4, col_ctrl5 = st.columns([1, 1])
                with col_ctrl4:
                    if st.button(
                        "确认执行",
                        help="确认后将在设备上执行待处理任务。",
                        key="btn_privacy_confirm",
                    ):
                        _process_message("/confirm")
                        st.stop()
                with col_ctrl5:
                    if st.button(
                        "取消执行",
                        help="放弃本次待执行任务。",
                        key="btn_privacy_cancel",
                    ):
                        _process_message("/cancel")
                        st.stop()

        if input_mode == "text":
            user_msg = st.chat_input("输入消息或任务（需要时会要求 /confirm）")
            if user_msg:
                _process_message(user_msg)
        else:
            if not VOICE_AVAILABLE:
                msg = "语音识别功能不可用。"
                if "VOICE_IMPORT_ERROR" in globals():
                    msg += f" 导入失败原因：{VOICE_IMPORT_ERROR}"
                msg += "；请安装依赖：pip install SpeechRecognition PyAudio"
                st.info(msg)
            else:
                col_v1, col_v2 = st.columns([1, 1])
                with col_v1:
                    if st.button("🎤 开始录音并发送", type="primary", use_container_width=True):
                        with st.spinner("请说出您的内容..."):
                            lang_effective = "cn" if (lang == "auto") else lang
                            lang_code = "zh-CN" if lang_effective == "cn" else "en-US"
                            voice_text = listen_and_transcribe(lang=lang_code)
                        if voice_text:
                            _process_message(voice_text)
                        else:
                            st.warning("语音识别失败，请重试。")
                with col_v2:
                    if st.button("切换回文本输入", use_container_width=True):
                        st.session_state.chat_input_mode = ("文本输入", "text")
                        st.rerun()

    with col_memory:
        # 标签页切换
        tab_history, tab_user, tab_memo, tab_weather = st.tabs(
            ["最近记忆", "个人信息", "备忘录", "天气"]
        )
        
        with tab_history:
            st.subheader("最近记忆记录")
            records = load_recent_memory(limit=8)
            if records:
                for rec in reversed(records):
                    ts = rec.get("timestamp", "")
                    t = rec.get("task", "")
                    res = rec.get("result_summary", "")
                    with st.expander(f"[{ts}] {t[:30]}{'...' if len(t) > 30 else ''}"):
                        st.markdown(f"**任务：** {t}")
                        st.markdown(f"**结果：** {res}")
                        _hid = hashlib.sha256(f"{ts}\n{t}".encode("utf-8")).hexdigest()[:16]
                        _pending_hist = st.session_state.get("pending_history_delete")
                        if _pending_hist == (ts, t):
                            st.caption("确认删除这条历史记录？此操作不可撤销。")
                            _h1, _h2 = st.columns(2)
                            with _h1:
                                if st.button("确认删除", key=f"hist_del_ok_{_hid}", use_container_width=True):
                                    if delete_history_record(ts, t):
                                        del st.session_state.pending_history_delete
                                        st.rerun()
                                    else:
                                        st.error("删除失败")
                            with _h2:
                                if st.button("取消", key=f"hist_del_no_{_hid}", use_container_width=True):
                                    del st.session_state.pending_history_delete
                                    st.rerun()
                        else:
                            if st.button("删除记录", key=f"hist_del_req_{_hid}", use_container_width=True):
                                st.session_state.pending_history_delete = (ts, t)
                                st.rerun()
            else:
                st.write("暂无历史记录。")
        
        with tab_user:
            st.subheader("个人信息")
            
            # 基础信息编辑
            st.markdown("### 基础信息")
            profile = user_profile.get_profile()
            basic_info = profile.get("basic_info", {})
            
            col1, col2 = st.columns(2)
            with col1:
                name = st.text_input("姓名", value=basic_info.get("name", ""))
                age = st.text_input("年龄", value=basic_info.get("age", ""))
            with col2:
                gender = st.selectbox("性别", options=["", "男", "女"], index=["", "男", "女"].index(basic_info.get("gender", "")))
                occupation = st.text_input("职业", value=basic_info.get("occupation", ""))
            residence = st.text_input(
                "居住地",
                value=basic_info.get("residence", ""),
                placeholder="例如：上海市、北京市海淀区，或 Shanghai（便于天气查询）",
                help="规划模型与偏好摘要会读取此项；未说明城市时的天气、出行等可默认按居住地理解。",
            )
            
            if st.button("更新基础信息", use_container_width=True):
                user_profile.update_basic_info({
                    "name": name,
                    "age": age,
                    "gender": gender,
                    "occupation": occupation,
                    "residence": residence,
                })
                st.success("基础信息更新成功！")
                st.rerun()
            
            # 偏好设置
            st.markdown("### 偏好设置")
            preferences = profile.get("preferences", {})
            
            # 作息习惯
            st.markdown("#### 作息习惯")
            schedule = preferences.get("schedule", {})
            col_s1, col_s2 = st.columns(2)
            with col_s1:
                wake_up = st.text_input("起床时间", value=schedule.get("wake_up", ""))
                work_start = st.text_input("上班时间", value=schedule.get("work_start", ""))
            with col_s2:
                sleep = st.text_input("睡觉时间", value=schedule.get("sleep", ""))
                work_end = st.text_input("下班时间", value=schedule.get("work_end", ""))
            
            # 饮食偏好
            st.markdown("#### 饮食偏好")
            food = preferences.get("food", {})
            likes = st.text_input("喜欢的食物", value=", ".join(food.get("likes", [])))
            dislikes = st.text_input("不喜欢的食物", value=", ".join(food.get("dislikes", [])))
            
            # 兴趣爱好
            st.markdown("#### 兴趣爱好")
            interests = preferences.get("interests", {})
            hobbies = st.text_input("爱好", value=", ".join(interests.get("hobbies", [])))
            entertainment = st.text_input("娱乐活动", value=", ".join(interests.get("entertainment", [])))
            sports = st.text_input("运动", value=", ".join(interests.get("sports", [])))
            
            if st.button("更新偏好设置", use_container_width=True):
                user_profile.update_preferences({
                    "schedule": {
                        "wake_up": wake_up,
                        "sleep": sleep,
                        "work_start": work_start,
                        "work_end": work_end
                    },
                    "food": {
                        "likes": [item.strip() for item in likes.split(",") if item.strip()],
                        "dislikes": [item.strip() for item in dislikes.split(",") if item.strip()]
                    },
                    "interests": {
                        "hobbies": [item.strip() for item in hobbies.split(",") if item.strip()],
                        "entertainment": [item.strip() for item in entertainment.split(",") if item.strip()],
                        "sports": [item.strip() for item in sports.split(",") if item.strip()]
                    }
                })
                st.success("偏好设置更新成功！")
                st.rerun()
            
            # 记忆片段
            st.markdown("### 记忆片段")
            memory_fragments = user_profile.get_memory_fragments()
            if memory_fragments:
                for fragment in reversed(memory_fragments[:5]):  # 只显示最近5条
                    st.markdown(f"- **{fragment.get('type', '未知')}**: {fragment.get('content', '')}")
            else:
                st.write("暂无记忆片段。")
            
            # 偏好推断
            st.markdown("### 偏好推断")
            inferred_preferences = user_profile.get_inferred_preferences()
            if inferred_preferences:
                for inference in reversed(inferred_preferences[:5]):  # 只显示最近5条
                    st.markdown(f"- {inference.get('content', '')}")
            else:
                st.write("暂无偏好推断。")
        
        with tab_memo:
            st.subheader("个人备忘录")
            
            # 添加新备忘录
            new_memo_content = st.text_area("添加新备忘录：", height=100, placeholder="请输入备忘录内容...")
            col_add, col_add_time = st.columns(2)
            with col_add:
                if st.button("💾 保存备忘录", use_container_width=True):
                    if new_memo_content.strip():
                        memo_id = memo_db.add_memo(new_memo_content)
                        st.success(f"备忘录保存成功！ID: {memo_id}")
                        # 刷新页面
                        st.rerun()
                    else:
                        st.warning("请输入备忘录内容")
            with col_add_time:
                if st.button("⏰ 记录当前时间", use_container_width=True):
                    time_memo = f"当前时间：{get_current_time()}"
                    memo_id = memo_db.add_memo(time_memo)
                    st.success(f"时间记录成功！ID: {memo_id}")
                    # 刷新页面
                    st.rerun()
            
            st.markdown("---")
            
            # 显示所有备忘录
            memos = memo_db.get_all_memos()
            if memos:
                for memo in memos:
                    with st.expander(f"[{memo['created_at'][:19]}] {memo['content'][:30]}{'...' if len(memo['content']) > 30 else ''}"):
                        st.markdown(f"**内容：** {memo['content']}")
                        st.markdown(f"**创建时间：** {memo['created_at']}")
                        st.markdown(f"**更新时间：** {memo['updated_at']}")
                        col_update, col_delete = st.columns(2)
                        with col_update:
                            if st.button(f"✏️ 编辑", key=f"update_{memo['id']}", use_container_width=True):
                                st.session_state.edit_memo_id = memo['id']
                                st.session_state.edit_memo_content = memo['content']
                                # 刷新页面
                                st.rerun()
                        with col_delete:
                            _mid = memo["id"]
                            if st.session_state.get("pending_memo_delete_id") == _mid:
                                st.caption("确认删除该备忘录？")
                                _m1, _m2 = st.columns(2)
                                with _m1:
                                    if st.button("确认删除", key=f"memo_del_ok_{_mid}", use_container_width=True):
                                        if memo_db.delete_memo(_mid):
                                            del st.session_state.pending_memo_delete_id
                                            st.rerun()
                                        else:
                                            st.error("删除失败")
                                with _m2:
                                    if st.button("取消", key=f"memo_del_no_{_mid}", use_container_width=True):
                                        del st.session_state.pending_memo_delete_id
                                        st.rerun()
                            else:
                                if st.button("删除", key=f"memo_del_req_{_mid}", use_container_width=True):
                                    st.session_state.pending_memo_delete_id = _mid
                                    st.rerun()
            else:
                st.write("暂无备忘录。")
            
            # 编辑备忘录
            if "edit_memo_id" in st.session_state:
                st.markdown("---")
                st.subheader("编辑备忘录")
                edit_content = st.text_area("编辑内容：", height=100, value=st.session_state.edit_memo_content)
                col_save, col_cancel = st.columns(2)
                with col_save:
                    if st.button("💾 保存修改", use_container_width=True):
                        if edit_content.strip():
                            if memo_db.update_memo(st.session_state.edit_memo_id, edit_content):
                                st.success("备忘录更新成功！")
                                # 清除编辑状态
                                del st.session_state.edit_memo_id
                                del st.session_state.edit_memo_content
                                # 刷新页面
                                st.rerun()
                            else:
                                st.error("更新失败")
                        else:
                            st.warning("请输入备忘录内容")
                with col_cancel:
                    if st.button("❌ 取消", use_container_width=True):
                        # 清除编辑状态
                        del st.session_state.edit_memo_id
                        del st.session_state.edit_memo_content
                        # 刷新页面
                        st.rerun()

        with tab_weather:
            st.subheader("天气查询")
            st.caption(
                "数据来自 OpenWeatherMap（与 weather.py 相同）。"
                "请在环境变量中设置 OPENWEATHER_API_KEY；城市名建议用英文，如 chengdu、Shanghai。"
            )
            w_city = st.text_input("城市", value="chengdu", key="weather_city_input")
            if st.button("查询天气", key="weather_query_btn"):
                city = (w_city or "").strip()
                if not city:
                    st.warning("请输入城市名称。")
                else:
                    with st.spinner("正在查询…"):
                        try:
                            weather_text = run_weather_query(city)
                        except Exception as e:
                            weather_text = f"⚠️ 查询失败: {e}"
                    st.markdown(weather_text)

    return


if __name__ == "__main__":
    main()

