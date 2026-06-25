#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
讯飞星火大模型 X2 WebSocket 客户端。

用于规划任务（情感分析、偏好落地、任务拆解），可替代或补充 Kimi。
文档：https://www.xfyun.cn/doc/spark/X1ws.html
鉴权：https://www.xfyun.cn/doc/spark/general_url_authentication.html
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import threading
import uuid
from email.utils import formatdate
from time import mktime, sleep
from typing import Any, Dict, List, Tuple

try:
    from dotenv import load_dotenv

    _root = os.path.dirname(os.path.abspath(__file__))
    load_dotenv(os.path.join(_root, ".env"))
except Exception:
    pass

DEFAULT_HOST = "spark-api.xf-yun.com"
DEFAULT_PATH = "/x2"
DEFAULT_DOMAIN = "spark-x"


def _get_spark_config() -> Tuple[str, str, str, str, str]:
    """(app_id, api_key, api_secret, url_host_path, domain)"""
    app_id = (os.getenv("XFYUN_SPARK_APP_ID") or "").strip()
    api_key = (os.getenv("XFYUN_SPARK_API_KEY") or "").strip()
    api_secret = (os.getenv("XFYUN_SPARK_API_SECRET") or "").strip()
    url = (os.getenv("XFYUN_SPARK_URL") or "").strip() or f"wss://{DEFAULT_HOST}{DEFAULT_PATH}"
    domain = (os.getenv("XFYUN_SPARK_DOMAIN") or "").strip() or DEFAULT_DOMAIN
    return app_id, api_key, api_secret, url, domain


def _build_auth_url(host: str, path: str, api_key: str, api_secret: str) -> str:
    """生成带鉴权参数的 WebSocket URL。"""
    date_str = formatdate(timeval=None, localtime=False, usegmt=True)
    request_line = f"GET {path} HTTP/1.1"
    signature_origin = f"host: {host}\ndate: {date_str}\n{request_line}"
    tmp_sha = hmac.new(
        api_secret.encode("utf-8"),
        signature_origin.encode("utf-8"),
        hashlib.sha256,
    ).digest()
    signature = base64.b64encode(tmp_sha).decode("utf-8")
    authorization_origin = (
        f'api_key="{api_key}",algorithm="hmac-sha256",'
        f'headers="host date request-line",signature="{signature}"'
    )
    authorization = base64.b64encode(authorization_origin.encode("utf-8")).decode("utf-8")
    from urllib.parse import urlencode

    params = {"authorization": authorization, "date": date_str, "host": host}
    return f"wss://{host}{path}?{urlencode(params)}"


def chat(
    messages: List[Dict[str, str]],
    *,
    domain: str = DEFAULT_DOMAIN,
    max_tokens: int = 4096,
    temperature: float = 0.2,
    thinking_type: str = "enabled",
) -> Tuple[str, str]:
    """
    调用讯飞星火 X2，返回 (content, reasoning_content)。

    :param messages: [{"role":"system/user/assistant","content":"..."}]
    :param domain: spark-x
    :param thinking_type: enabled | disabled | auto
    :return: (最终回答, 推理过程)
    """
    app_id, api_key, api_secret, url, _domain = _get_spark_config()
    domain = domain or _domain
    if not all([app_id, api_key, api_secret]):
        raise ValueError("XFYUN_SPARK_APP_ID/API_KEY/API_SECRET 未配置")

    # 解析 URL 得到 host 和 path
    from urllib.parse import urlparse

    parsed = urlparse(url)
    host = parsed.hostname or DEFAULT_HOST
    path = parsed.path or DEFAULT_PATH
    if not path.startswith("/"):
        path = "/" + path

    auth_url = _build_auth_url(host, path, api_key, api_secret)

    try:
        import websocket
    except ImportError:
        raise ImportError("请安装 websocket-client: pip install websocket-client")

    text_parts: List[Dict[str, str]] = []
    for m in messages:
        role = (m.get("role") or "user").strip().lower()
        content = (m.get("content") or "").strip()
        if content:
            text_parts.append({"role": role, "content": content})

    payload = {
        "header": {"app_id": app_id, "uid": str(uuid.uuid4())[:32]},
        "parameter": {
            "chat": {
                "domain": domain,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "thinking": {"type": thinking_type},
            }
        },
        "payload": {"message": {"text": text_parts}},
    }

    content_parts: List[str] = []
    reasoning_parts: List[str] = []

    def on_message(ws, message):
        try:
            data = json.loads(message)
            code = (data.get("header") or {}).get("code", -1)
            if code != 0:
                return
            choices = (data.get("payload") or {}).get("choices") or {}
            text_list = choices.get("text") or []
            for t in text_list:
                if isinstance(t, dict):
                    rc = t.get("reasoning_content") or ""
                    c = t.get("content") or ""
                    if rc:
                        reasoning_parts.append(rc)
                    if c:
                        content_parts.append(c)
        except (json.JSONDecodeError, KeyError):
            pass

    def on_error(ws, error):
        pass

    def on_close(ws, close_status_code, close_msg):
        pass

    def on_open(ws):
        ws.send(json.dumps(payload, ensure_ascii=False))

    ws = websocket.WebSocketApp(
        auth_url,
        on_message=on_message,
        on_error=on_error,
        on_close=on_close,
        on_open=on_open,
    )
    # websocket-client 新版本 WebSocketApp.run_forever 不支持 timeout= 关键字参数，
    # 使用 ping 保活；整体超时由线程在 deadline 后关闭连接实现。

    def _close_after_deadline() -> None:
        sleep(90)
        try:
            ws.close()
        except Exception:
            pass

    threading.Thread(target=_close_after_deadline, daemon=True).start()
    try:
        ws.run_forever(ping_interval=20, ping_timeout=20)
    except TypeError:
        ws.run_forever()

    content = "".join(content_parts).strip()
    reasoning = "".join(reasoning_parts).strip()
    return content, reasoning


def is_configured() -> bool:
    """是否已配置讯飞星火（可用于规划）。"""
    app_id, api_key, api_secret, _, _ = _get_spark_config()
    return bool(app_id and api_key and api_secret)
