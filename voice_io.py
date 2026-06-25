#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
语音输入/输出模块：通过麦克风录入任务、可选 TTS 播报。

依赖（可选）：
    pip install SpeechRecognition PyAudio

离线识别（推荐，不依赖 Google）：
    pip install vosk
    从 https://alphacephei.com/vosk/models 下载并解压模型到本项目 models/，例如：
        models/vosk-model-small-cn-0.22/
    或设置环境变量 AUTOGLM_VOSK_MODEL 为解压后的模型目录。

环境变量：
    AUTOGLM_STT_BACKEND — auto（默认：可用则 Vosk，否则 Google）| vosk | google
    AUTOGLM_VOSK_MODEL — 指定唯一模型目录（覆盖按语言自动选择的路径）

可选 TTS：
    pip install pyttsx3
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

_recognizer = None
_mic = None
_vosk_model_cache: dict[str, Any] = {}


def _get_vosk_model_path(lang: str) -> Optional[Path]:
    """解析 Vosk 模型目录：环境变量优先，其次按语言匹配 models/ 下常见包名。"""
    explicit = os.environ.get("AUTOGLM_VOSK_MODEL", "").strip()
    if explicit:
        p = Path(explicit).expanduser()
        return p if p.is_dir() else None

    root = Path(__file__).resolve().parent / "models"
    lang_lower = (lang or "zh-CN").lower()
    if lang_lower.startswith("zh"):
        names = (
            "vosk-model-small-cn-0.22",
            "vosk-model-cn-0.22",
        )
    else:
        names = (
            "vosk-model-small-en-us-0.15",
            "vosk-model-en-us-0.22",
        )

    for name in names:
        p = root / name
        if p.is_dir():
            return p

    fallback = root / "vosk"
    if fallback.is_dir():
        return fallback

    if root.is_dir():
        for child in sorted(root.iterdir()):
            if child.is_dir() and child.name.startswith("vosk-model"):
                return child
    return None


def _can_use_vosk(lang: str) -> bool:
    try:
        import vosk  # noqa: F401
    except ImportError:
        return False
    return _get_vosk_model_path(lang) is not None


def _resolve_backend(lang: str) -> str:
    mode = os.environ.get("AUTOGLM_STT_BACKEND", "auto").strip().lower()
    if mode == "google":
        return "google"
    if mode == "vosk":
        return "vosk"
    return "vosk" if _can_use_vosk(lang) else "google"


def _any_vosk_model_dir() -> Optional[Path]:
    """用于强制 vosk 模式时检查是否具备任意本地模型。"""
    if os.environ.get("AUTOGLM_VOSK_MODEL", "").strip():
        return _get_vosk_model_path("zh-CN")
    root = Path(__file__).resolve().parent / "models"
    if root.is_dir():
        for child in sorted(root.iterdir()):
            if child.is_dir() and (
                child.name.startswith("vosk-model") or child.name == "vosk"
            ):
                return child
    return None


def _transcribe_with_vosk(audio, lang: str) -> Optional[str]:
    try:
        from vosk import KaldiRecognizer, Model
    except ImportError:
        print("[语音] 未安装 vosk。请运行: pip install vosk", file=sys.stderr)
        return None

    model_path = _get_vosk_model_path(lang)
    if not model_path:
        print(
            "[语音] 未找到 Vosk 模型。请将模型解压到项目下 models/ "
            "（如 vosk-model-small-cn-0.22）或设置 AUTOGLM_VOSK_MODEL。"
            "下载: https://alphacephei.com/vosk/models",
            file=sys.stderr,
        )
        return None

    path_key = str(model_path.resolve())
    if path_key not in _vosk_model_cache:
        _vosk_model_cache[path_key] = Model(path_key)
    model = _vosk_model_cache[path_key]

    sample_rate = 16000
    rec = KaldiRecognizer(model, sample_rate)
    raw = audio.get_raw_data(convert_rate=sample_rate, convert_width=2)
    chunk_size = 8000
    for i in range(0, len(raw), chunk_size):
        rec.AcceptWaveform(raw[i : i + chunk_size])
    result = json.loads(rec.FinalResult())
    text = (result.get("text") or "").strip()
    if not text:
        print("[语音] 未能识别。", file=sys.stderr)
        return None
    return text


def _ensure_stt() -> bool:
    """延迟初始化语音识别，失败返回 False。"""
    global _recognizer, _mic
    if _recognizer is not None:
        return True
    try:
        import speech_recognition as sr

        _recognizer = sr.Recognizer()
        _mic = sr.Microphone()
        return True
    except ImportError:
        print(
            "[语音] 未安装语音识别依赖。请运行: pip install SpeechRecognition PyAudio",
            file=sys.stderr,
        )
        return False
    except OSError as e:
        # 通常是 PyAudio/麦克风设备问题
        print(f"[语音] 未检测到麦克风或 PyAudio 异常: {e}", file=sys.stderr)
        return False
    except Exception as e:
        print(f"[语音] 初始化失败: {e}", file=sys.stderr)
        return False


def is_voice_available() -> bool:
    """检查语音输入是否可用（麦克风 + 依赖；强制 vosk 时还需模型与 vosk 包）。"""
    if not _ensure_stt():
        return False
    mode = os.environ.get("AUTOGLM_STT_BACKEND", "auto").strip().lower()
    if mode != "vosk":
        return True
    try:
        import vosk  # noqa: F401
    except ImportError:
        return False
    return _any_vosk_model_dir() is not None


def listen_and_transcribe(
    lang: str = "zh-CN",
    prompt: Optional[str] = None,
    timeout: float = 5.0,
    phrase_time_limit: float = 15.0,
) -> Optional[str]:
    """
    从麦克风听取并转成文字。

    默认可用时使用 Vosk 离线识别；否则使用 Google（需外网）。
    由环境变量 AUTOGLM_STT_BACKEND 可改为仅 vosk 或仅 google。

    Args:
        lang: 语言，zh-CN 或 en-US。
        prompt: 可选提示语（会尝试 TTS 播报）。
        timeout: 等待开始说话的超时（秒）。
        phrase_time_limit: 单次最长录音（秒）。

    Returns:
        识别到的文本，失败/超时返回 None。
    """
    if not _ensure_stt():
        return None

    if prompt:
        speak(prompt, lang=lang)

    import speech_recognition as sr

    with _mic as source:
        try:
            _recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio = _recognizer.listen(
                source, timeout=timeout, phrase_time_limit=phrase_time_limit
            )
        except sr.WaitTimeoutError:
            print("[语音] 未检测到说话，已超时。", file=sys.stderr)
            return None
        except Exception as e:
            print(f"[语音] 录音异常: {e}", file=sys.stderr)
            return None

    backend = _resolve_backend(lang)
    if backend == "vosk":
        return _transcribe_with_vosk(audio, lang)

    try:
        text = _recognizer.recognize_google(audio, language=lang)
        return (text or "").strip() or None
    except sr.UnknownValueError:
        print("[语音] 未能识别。", file=sys.stderr)
        return None
    except sr.RequestError as e:
        err_msg = str(e)
        low = err_msg.lower()
        if "10060" in err_msg or "timed out" in low:
            print(
                "[语音] 识别服务连接超时。当前使用 Google 识别需外网；"
                "可安装 Vosk 离线模型（见 voice_io 模块说明）或配置代理。",
                file=sys.stderr,
            )
        elif "502" in err_msg or "bad gateway" in low:
            print(
                "[语音] Google 识别接口返回 Bad Gateway(502)。"
                "可改用离线识别：pip install vosk 并下载模型到 models/。详情: "
                + err_msg,
                file=sys.stderr,
            )
        else:
            print(f"[语音] 识别服务请求失败（请检查网络）: {e}", file=sys.stderr)
        return None
    except Exception as e:
        print(f"[语音] 识别异常: {e}", file=sys.stderr)
        return None


def speak(text: str, lang: str = "zh-CN") -> None:
    """用系统 TTS 播报文字（可选，没装 pyttsx3 则静默跳过）。"""
    if not text or not text.strip():
        return
    try:
        import pyttsx3

        engine = pyttsx3.init()
        # 尝试按语言选择语音（不同系统差异较大，失败也不影响主流程）
        try:
            for v in engine.getProperty("voices"):
                name = (getattr(v, "name", "") or "").lower()
                if lang.startswith("zh") and "chinese" in name:
                    engine.setProperty("voice", v.id)
                    break
                if lang.startswith("en") and "english" in name:
                    engine.setProperty("voice", v.id)
                    break
        except Exception:
            pass

        engine.say(text.strip())
        engine.runAndWait()
    except ImportError:
        return
    except Exception:
        return
