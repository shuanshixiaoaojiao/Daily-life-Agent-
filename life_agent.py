#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Life Agent - AI-powered daily life management assistant.

This module implements a general-purpose daily life management agent based on LLM,
with memory system, task extraction, and voice integration.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from phone_agent import PhoneAgent
from phone_agent.agent import AgentConfig
from phone_agent.agent_ios import IOSAgentConfig, IOSPhoneAgent
from phone_agent.device_factory import DeviceType, get_device_factory, set_device_type
from phone_agent.model import ModelConfig
from phone_agent.xctest import list_devices as list_ios_devices

# Reuse functions from main.py
from main import (
    check_model_api,
    check_system_requirements,
    handle_device_commands,
    parse_args,
)

# ---------------- Memory configuration ----------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MEMORY_DIR = os.path.join(BASE_DIR, "memory")
HISTORY_FILE = os.path.join(MEMORY_DIR, "history.jsonl")
USER_INFO_FILE = os.path.join(MEMORY_DIR, "user_info.json")

# Current session memory (short-term)
SESSION_HISTORY: List[Dict[str, Any]] = []


def _ensure_memory_dir() -> None:
    """Ensure memory directory exists."""
    if not os.path.isdir(MEMORY_DIR):
        os.makedirs(MEMORY_DIR, exist_ok=True)


def load_user_info() -> Dict[str, Any]:
    """Load user information from memory."""
    _ensure_memory_dir()
    if not os.path.isfile(USER_INFO_FILE):
        return {}
    
    try:
        with open(USER_INFO_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_user_info(user_info: Dict[str, Any]) -> None:
    """Save user information to memory."""
    _ensure_memory_dir()
    try:
        with open(USER_INFO_FILE, "w", encoding="utf-8") as f:
            json.dump(user_info, f, ensure_ascii=False, indent=2)
    except Exception:
        # Fail silently to not block main flow
        pass


def append_memory_record(record: Dict[str, Any]) -> None:
    """Append a memory record to long-term storage (JSONL)."""
    _ensure_memory_dir()
    try:
        with open(HISTORY_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        # Fail silently to not block main flow
        pass


def load_recent_memory(limit: int = 5) -> List[Dict[str, Any]]:
    """
    Load recent memory records from long-term storage.
    """
    if not os.path.isfile(HISTORY_FILE):
        return []

    records: List[Dict[str, Any]] = []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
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


def extract_user_info_from_task(task: str) -> Dict[str, Any]:
    """
    Extract user information from task description.
    This function identifies and extracts important user information like allergies, 
    health conditions, preferences, etc.
    """
    user_info = {}
    
    # Simple pattern matching for common user information
    task_lower = task.lower()
    
    # Health-related information
    if "过敏" in task or "allergic" in task_lower:
        user_info["allergies"] = task
    if "腿脚不好" in task or "leg" in task_lower or "foot" in task_lower:
        user_info["health_conditions"] = task
    if "偏好" in task or "prefer" in task_lower:
        user_info["preferences"] = task
    if "喜欢" in task or "like" in task_lower:
        user_info["likes"] = task
    if "讨厌" in task or "dislike" in task_lower:
        user_info["dislikes"] = task
    
    return user_info


def update_user_info(new_info: Dict[str, Any]) -> None:
    """Update user information with new data."""
    current_info = load_user_info()
    for key, value in new_info.items():
        if key not in current_info:
            current_info[key] = value
        elif isinstance(current_info[key], list):
            if value not in current_info[key]:
                current_info[key].append(value)
        else:
            current_info[key] = value
    save_user_info(current_info)


def build_user_info_context(lang: str = "cn") -> str:
    """
    Build user information context for the model.
    """
    user_info = load_user_info()
    if not user_info:
        return ""
    
    lines: List[str] = []
    if lang == "cn":
        lines.append("以下是用户的个人信息，供你参考：")
    else:
        lines.append("Here is the user's personal information for reference:")
    
    for key, value in user_info.items():
        if lang == "cn":
            lines.append(f"- {key}: {value}")
        else:
            lines.append(f"- {key}: {value}")
    
    return "\n".join(lines)


def build_memory_context(lang: str = "cn", max_items: int = 3) -> str:
    """
    Build history context for the model.
    """
    items: List[Dict[str, Any]] = []

    # First get current session history
    if SESSION_HISTORY:
        items.extend(SESSION_HISTORY[-max_items:])

    # If not enough, supplement from long-term memory
    if len(items) < max_items:
        need = max_items - len(items)
        recent = load_recent_memory(limit=need + max_items)
        items = (recent[-need:] if need > 0 else []) + items

    # Deduplicate
    seen = set()
    unique_items: List[Dict[str, Any]] = []
    for r in reversed(items):  # Keep recent items last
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


def enhance_task_with_context(task: str, args: argparse.Namespace, device_type: DeviceType) -> str:
    """
    Enhance task with user information and memory context.
    """
    # Extract and update user information from task
    user_info = extract_user_info_from_task(task)
    if user_info:
        update_user_info(user_info)
    
    # Build context
    user_context = build_user_info_context(lang=args.lang)
    memory_context = build_memory_context(lang=args.lang, max_items=3)
    
    context_parts = []
    if user_context:
        context_parts.append(user_context)
    if memory_context:
        context_parts.append(memory_context)
    
    if not context_parts:
        return task

    context_str = "\n\n".join(context_parts)
    
    if args.lang == "cn":
        prefix = (
            "你是一个智能生活管理助手，具备记忆能力。下面是用户的个人信息和历史任务：\n"
            f"{context_str}\n\n"
            "请在理解这些上下文的基础上，完成当前任务：\n"
        )
        return prefix + task
    else:
        prefix = (
            "You are an intelligent life management assistant with memory capability. "
            "Here is the user's personal information and historical tasks:\n"
            f"{context_str}\n\n"
            "Based on this context, please complete the following task:\n"
        )
        return prefix + task


def extract_task_details(task: str) -> Dict[str, Any]:
    """
    Extract task details from natural language input.
    This function parses tasks like "我下周可能要去杭州玩几天" and extracts
    time, location, number of people, budget, etc.
    """
    details = {}
    
    # Simple extraction logic
    task_lower = task.lower()
    
    # Extract location
    locations = ["杭州", "北京", "上海", "广州", "深圳", "成都", "西安"]
    for loc in locations:
        if loc in task:
            details["location"] = loc
            break
    
    # Extract time
    if "下周" in task:
        details["time"] = "next week"
    elif "明天" in task:
        details["time"] = "tomorrow"
    elif "今天" in task:
        details["time"] = "today"
    elif "后天" in task:
        details["time"] = "day after tomorrow"
    
    # Extract duration
    if "几天" in task:
        details["duration"] = "several days"
    elif "一天" in task:
        details["duration"] = "one day"
    elif "两天" in task:
        details["duration"] = "two days"
    
    # Extract activity
    if "玩" in task:
        details["activity"] = "travel"
    elif "工作" in task:
        details["activity"] = "work"
    elif "会议" in task:
        details["activity"] = "meeting"
    
    return details


def generate_schedule(details: Dict[str, Any]) -> str:
    """
    Generate an executable schedule based on extracted task details.
    """
    if not details:
        return "无法生成日程安排，缺少必要信息。"
    
    schedule = []
    schedule.append("日程安排：")
    
    if "location" in details:
        schedule.append(f"- 地点：{details['location']}")
    if "time" in details:
        schedule.append(f"- 时间：{details['time']}")
    if "duration" in details:
        schedule.append(f"- 时长：{details['duration']}")
    if "activity" in details:
        schedule.append(f"- 活动：{details['activity']}")
    
    # Add additional suggestions
    schedule.append("\n建议：")
    if details.get("activity") == "travel":
        schedule.append("- 查看天气情况")
        schedule.append("- 预订交通和住宿")
        schedule.append("- 规划景点路线")
    
    return "\n".join(schedule)


def record_task_result(
    task: str,
    enhanced_task: str,
    result: str,
    args: argparse.Namespace,
    device_type: DeviceType,
) -> None:
    """Record task and result to short-term and long-term memory."""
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
    """Main entry point for Life Agent."""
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

    # Handle device commands
    if handle_device_commands(args):
        return

    # Run system requirements check
    if not check_system_requirements(
        device_type,
        wda_url=args.wda_url if device_type == DeviceType.IOS else "http://localhost:8100",
    ):
        sys.exit(1)

    # Check model API connectivity
    if not check_model_api(args.base_url, args.model, args.apikey):
        sys.exit(1)

    # Create configurations and agent based on device type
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
    print("Life Agent - AI-powered daily life management assistant")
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

    # Voice input helper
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
                "已收到，正在结合个人信息和历史记忆执行。"
                if args.lang == "cn"
                else "Got it, running with personal info and memory.",
                lang=lang_code,
            )
        return text

    # Run with provided task or enter interactive mode
    if args.task:
        print(f"\nTask: {args.task}\n")
        # Extract task details and generate schedule if applicable
        task_details = extract_task_details(args.task)
        if task_details:
            schedule = generate_schedule(task_details)
            print(f"\nGenerated Schedule:\n{schedule}\n")
        enhanced = enhance_task_with_context(args.task, args, device_type)
        result = agent.run(enhanced)
        print(f"\nResult: {result}")
        record_task_result(args.task, enhanced, str(result), args, device_type)
    elif args.voice:
        task = get_voice_task()
        if task:
            print(f"\nTask (语音): {task}\n")
            # Extract task details and generate schedule if applicable
            task_details = extract_task_details(task)
            if task_details:
                schedule = generate_schedule(task_details)
                print(f"\nGenerated Schedule:\n{schedule}\n")
            enhanced = enhance_task_with_context(task, args, device_type)
            result = agent.run(enhanced)
            print(f"\nResult: {result}")
            record_task_result(task, enhanced, str(result), args, device_type)
        else:
            print("未获取到语音任务，退出。")
    else:
        # Interactive mode (text + optional voice)
        try:
            from voice_io import is_voice_available
        except ImportError:
            def is_voice_available() -> bool:
                return False
        voice_hint = " (或输入 v 使用语音)" if is_voice_available() else ""
        print(
            "\nEntering interactive mode. Type 'quit' to exit."
            + voice_hint
            + "\n"
        )

        while True:
            try:
                prompt = (
                    "输入任务 (v=语音): "
                    if args.lang == "cn"
                    else "Enter task (v=voice): "
                )
                task = input(prompt).strip()

                if task.lower() in ("quit", "exit", "q"):
                    print("Goodbye!")
                    break

                if not task:
                    continue

                if task.lower() == "v":
                    task = get_voice_task() or ""
                    if not task:
                        continue
                    print(f"任务: {task}\n")

                # Extract task details and generate schedule if applicable
                task_details = extract_task_details(task)
                if task_details:
                    schedule = generate_schedule(task_details)
                    print(f"\nGenerated Schedule:\n{schedule}\n")

                enhanced = enhance_task_with_context(task, args, device_type)
                print()
                result = agent.run(enhanced)
                print(f"\nResult: {result}\n")
                record_task_result(task, enhanced, str(result), args, device_type)
                agent.reset()

            except KeyboardInterrupt:
                print("\n\nInterrupted. Goodbye!")
                break
            except Exception as e:
                print(f"\nError: {e}\n")


if __name__ == "__main__":
    main()
