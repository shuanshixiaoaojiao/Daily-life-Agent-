#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phone Agent CLI with Long/Short-Term Memory.

本文件是在 `main.py` 基础上的增强版本，通过简单的长短期记忆机制，
在每次执行任务前为大模型提供「历史任务+结果」的简要上下文，帮助提高
任务连续性与个性化效果。

- 短期记忆：当前进程内的会话历史（本次运行期间的多轮任务）。
- 长期记忆：持久化到 `memory/history.jsonl`，跨多次运行共享。

记忆设计思路与 LangSmith 等跟踪平台的理念类似，会记录：
- 时间戳、模型信息
- 设备类型
- 用户任务（原始/增强后）
- 智能体返回的结果摘要

使用方式与 `main.py` 基本一致：

    python main_memory.py "打开微信给张三发一条早安"
    python main_memory.py          # 进入交互模式
    python main_memory.py --voice  # 语音输入一次任务
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from typing import Any, Dict, List

from phone_agent import PhoneAgent
from phone_agent.agent import AgentConfig
from phone_agent.agent_ios import IOSAgentConfig, IOSPhoneAgent
from phone_agent.device_factory import DeviceType, get_device_factory, set_device_type
from phone_agent.model import ModelConfig
from phone_agent.xctest import list_devices as list_ios_devices
from phone_agent.config import get_system_prompt

# 复用 main.py 中的参数解析与环境检查逻辑
from main import (  # type: ignore
    check_model_api,
    check_system_requirements,
    handle_device_commands,
    parse_args,
)

from conversation.session import ConversationSession
from multi_model_planner import plan_with_kimi_safe


# ---------------- Memory configuration ----------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MEMORY_DIR = os.path.join(BASE_DIR, "memory")
MEMORY_FILE = os.path.join(MEMORY_DIR, "history.jsonl")

# 当前进程的会话记忆（短期）
SESSION_HISTORY: List[Dict[str, Any]] = []


def detect_lang(text: str) -> str:
    """Auto-detect language for prompts: return 'cn' or 'en'."""
    if not text:
        return "cn"
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            return "cn"
    return "en"


def _ensure_memory_dir() -> None:
    """确保记忆目录存在。"""
    if not os.path.isdir(MEMORY_DIR):
        os.makedirs(MEMORY_DIR, exist_ok=True)


def append_memory_record(record: Dict[str, Any]) -> None:
    """追加一条记忆到长期存储（JSONL）。"""
    _ensure_memory_dir()
    try:
        with open(MEMORY_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        # 记忆写入失败不影响主流程
        pass


def load_recent_memory(limit: int = 5) -> List[Dict[str, Any]]:
    """
    从长期存储中加载最近若干条记忆（不含当前进程内已追加的 SESSION_HISTORY）。
    """
    if not os.path.isfile(MEMORY_FILE):
        return []

    records: List[Dict[str, Any]] = []
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    records.append(rec)
                except Exception:
                    continue
    except Exception:
        return []

    return records[-limit:] if limit > 0 else records


def build_memory_context(lang: str = "cn", max_items: int = 3) -> str:
    """
    构建给大模型看的「历史任务+结果」描述文本。

    优先使用当前会话内的历史（SESSION_HISTORY），不足时再补充长期记忆中的最近记录。
    """
    items: List[Dict[str, Any]] = []

    # 先取当前会话内的
    if SESSION_HISTORY:
        items.extend(SESSION_HISTORY[-max_items:])

    # 若不足，再从长期记忆中补充
    if len(items) < max_items:
        need = max_items - len(items)
        recent = load_recent_memory(limit=need + max_items)
        items = (recent[-need:] if need > 0 else []) + items

    # 去重（按 timestamp + task）
    seen = set()
    unique_items: List[Dict[str, Any]] = []
    for r in reversed(items):  # 让最近的排在最后
        key = (r.get("timestamp"), r.get("task"))
        if key in seen:
            continue
        seen.add(key)
        unique_items.append(r)

    if not unique_items:
        return ""

    unique_items = list(reversed(unique_items[-max_items:]))

    lines: List[str] = []
    if lang == "cn":
        lines.append("以下是之前的一些相关任务及其结果，供你参考：")
    else:
        lines.append("Here are some previous tasks and their outcomes for context:")

    for idx, rec in enumerate(unique_items, start=1):
        t = rec.get("task") or ""
        result = rec.get("result_summary") or ""
        ts = rec.get("timestamp") or ""
        if lang == "cn":
            lines.append(f"{idx}. [{ts}] 任务: {t}\n   结果: {result}")
        else:
            lines.append(f"{idx}. [{ts}] Task: {t}\n   Result: {result}")

    return "\n".join(lines)


def enhance_task_with_memory(task: str, args: argparse.Namespace, device_type: DeviceType) -> str:
    """
    将历史记忆注入到当前任务提示中，形成增强后的任务描述。
    """
    memory_ctx = build_memory_context(lang=args.lang, max_items=3)
    if not memory_ctx:
        return task

    if args.lang == "cn":
        prefix = (
            "你是一个具备长短期记忆的手机操作智能体，下面是之前的任务与结果摘要：\n"
            f"{memory_ctx}\n\n"
            "请在理解这些历史上下文的基础上，继续完成当前新任务：\n"
        )
        return prefix + task
    else:
        prefix = (
            "You are a phone automation agent with short- and long-term memory. "
            "Here are some previous tasks and results for additional context:\n"
            f"{memory_ctx}\n\n"
            "Based on this history, please complete the following new task:\n"
        )
        return prefix + task


def record_task_result(
    task: str,
    enhanced_task: str,
    result: str,
    args: argparse.Namespace,
    device_type: DeviceType,
) -> None:
    """记录一次任务及结果到短期和长期记忆。"""
    timestamp = datetime.utcnow().isoformat(timespec="seconds") + "Z"
    rec: Dict[str, Any] = {
        "timestamp": timestamp,
        "task": task,
        "enhanced_task": enhanced_task,
        "result_summary": (result or "")[:500],
        "lang": args.lang,
        "device_type": args.device_type,
        "model": getattr(args, "model", None),
        "base_url": getattr(args, "base_url", None),
    }
    SESSION_HISTORY.append(rec)
    append_memory_record(rec)


def main() -> None:
    """Main entry point with memory support."""
    args = parse_args()

    # Set device type globally based on args
    if args.device_type == "adb":
        device_type = DeviceType.ADB
    elif args.device_type == "hdc":
        device_type = DeviceType.HDC
    else:  # ios
        device_type = DeviceType.IOS

    # Set device type globally for non-iOS devices
    if device_type != DeviceType.IOS:
        set_device_type(device_type)

    # Handle device commands (list-devices / connect / enable-tcpip 等)
    if handle_device_commands(args):
        return

    # Run system requirements check before proceeding
    if not check_system_requirements(
        device_type,
        wda_url=args.wda_url if device_type == DeviceType.IOS else "http://localhost:8100",
    ):
        sys.exit(1)

    # Check model API connectivity and model availability
    if not check_model_api(args.base_url, args.model, args.apikey):
        sys.exit(1)

    # Create configurations and agent based on device type
    # Auto language selection (before building system prompt)
    if args.lang == "auto":
        args.lang = detect_lang(args.task or "")

    model_config = ModelConfig(
        base_url=args.base_url,
        model_name=args.model,
        api_key=args.apikey,
        lang=args.lang,
    )

    if device_type == DeviceType.IOS:
        agent_config = IOSAgentConfig(
            max_steps=args.max_steps,
            wda_url=args.wda_url,
            device_id=args.device_id,
            verbose=not args.quiet,
            lang=args.lang,
        )
        agent = IOSPhoneAgent(model_config=model_config, agent_config=agent_config)
    else:
        agent_config = AgentConfig(
            max_steps=args.max_steps,
            device_id=args.device_id,
            verbose=not args.quiet,
            lang=args.lang,
        )
        agent = PhoneAgent(model_config=model_config, agent_config=agent_config)

    # Print header
    print("=" * 50)
    if device_type == DeviceType.IOS:
        print("Phone Agent iOS (with Memory) - AI-powered iOS automation")
    else:
        print("Phone Agent (with Memory) - AI-powered phone automation")
    print("=" * 50)
    print(f"Model: {model_config.model_name}")
    print(f"Base URL: {model_config.base_url}")
    print(f"Max Steps: {agent_config.max_steps}")
    print(f"Language: {agent_config.lang}")
    print(f"Device Type: {args.device_type.upper()}")
    if device_type == DeviceType.IOS:
        print(f"WDA URL: {args.wda_url}")

    # Show device info
    if device_type == DeviceType.IOS:
        devices = list_ios_devices()
        if agent_config.device_id:
            print(f"Device: {agent_config.device_id}")
        elif devices:
            device = devices[0]
            print(f"Device: {device.device_name or device.device_id[:16]}")
            if device.model and device.ios_version:
                print(f"        {device.model}, iOS {device.ios_version}")
    else:
        device_factory = get_device_factory()
        devices = device_factory.list_devices()
        if agent_config.device_id:
            print(f"Device: {agent_config.device_id}")
        elif devices:
            print(f"Device: {devices[0].device_id} (auto-detected)")

    print("=" * 50)

    # Voice input helper（与 main.py 一致，仅在本文件中复用）
    def get_voice_task() -> str | None:
        try:
            from voice_io import listen_and_transcribe, speak, is_voice_available
        except ImportError:
            print("[语音] 未找到 voice_io 模块，请在本项目目录运行。", file=sys.stderr)
            return None
        if not is_voice_available():
            return None
        lang_code = "zh-CN" if args.lang == "cn" else "en-US"
        text = listen_and_transcribe(lang=lang_code)
        if text:
            speak(
                "已收到，正在结合历史记忆执行。"
                if args.lang == "cn"
                else "Got it, running with memory.",
                lang=lang_code,
            )
        return text

    # ConversationSession-based execution (ensures emotion/prefs/history schema)
    session = ConversationSession(history_file=MEMORY_FILE)
    llm_hint = {"base_url": args.base_url, "api_key": args.apikey, "model": args.model}
    extra = {"device_type": args.device_type, "model": args.model, "base_url": args.base_url}
    from user_profile import user_profile  # 延迟导入，避免循环依赖
    profile = user_profile.get_profile()

    if args.task:
        print(f"\nTask: {args.task}\n")
        recent = session.load_recent_history(limit=3)
        plan = plan_with_kimi_safe(args.task, profile, recent)
        planned_task = plan.phone_task or args.task
        reply = session.handle_user_text(
            planned_task,
            lang=args.lang,
            model_hint=llm_hint,
            run_agent=agent.run,
            extra_record_fields=extra,
        )
        print(f"\nResult: {reply}")
    elif args.voice:
        task = get_voice_task()
        if task:
            print(f"\nTask (语音): {task}\n")
            recent = session.load_recent_history(limit=3)
            plan = plan_with_kimi_safe(task, profile, recent)
            planned_task = plan.phone_task or task
            reply = session.handle_user_text(
                planned_task,
                lang=args.lang,
                model_hint=llm_hint,
                run_agent=agent.run,
                extra_record_fields=extra,
            )
            print(f"\nResult: {reply}")
        else:
            print("未获取到语音任务，退出。")
    else:
        # Interactive / chat mode with memory
        try:
            from voice_io import is_voice_available
        except ImportError:
            def is_voice_available() -> bool:
                return False
        voice_hint = " (或输入 v 使用语音)" if is_voice_available() else ""
        if args.chat:
            print(
                "\nEntering chat mode with memory. Type 'quit' to exit."
                " Commands: /reset /summary /prefs /confirm /cancel"
                + voice_hint
                + "\n"
            )
        else:
            print(
                "\nEntering interactive mode with memory. Type 'quit' to exit."
                + voice_hint
                + "\n"
            )

        while True:
            try:
                prompt = (
                    "输入消息/任务 (v=语音，回车查看摘要): "
                    if args.lang == "cn"
                    else "Enter message/task (v=voice, empty=summary): "
                )
                task = input(prompt).strip()

                if task.lower() in ("quit", "exit", "q"):
                    print("Goodbye!")
                    break

                if not task:
                    # 空输入时展示会话摘要（或历史摘要）
                    ctx = session.get_summary(lang=args.lang, max_turns=12)
                    print("\n" + ctx + "\n")
                    continue

                if task.lower() == "v":
                    task = get_voice_task() or ""
                    if not task:
                        continue
                    print(f"任务: {task}\n")

                # 命令以 / 开头时直接透传给会话（避免误送到规划器）
                if not task.strip().startswith("/"):
                    recent = session.load_recent_history(limit=3)
                    plan = plan_with_kimi_safe(task, profile, recent)
                    planned_task = plan.phone_task or task
                else:
                    planned_task = task

                reply = session.handle_user_text(
                    planned_task,
                    lang=args.lang,
                    model_hint=llm_hint,
                    run_agent=agent.run,
                    extra_record_fields=extra,
                )
                print(f"\nResult: {reply}\n")
                if not args.chat:
                    agent.reset()

            except KeyboardInterrupt:
                print("\n\nInterrupted. Goodbye!")
                break
            except Exception as e:
                print(f"\nError: {e}\n")


if __name__ == "__main__":
    main()

