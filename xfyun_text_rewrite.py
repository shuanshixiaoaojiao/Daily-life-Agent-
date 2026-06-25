#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
讯飞文本改写 API 客户端。

用于对用户原始输入做**提示词优化**（语序调整、近义替换、合规改写、错别字修正等），
提升送入 Kimi 前的输入质量。可与 Kimi 规划配合使用。
文档：https://www.xfyun.cn/doc/nlp/textRewriting/API.html
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
from email.utils import formatdate
from typing import Optional, Tuple
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

try:
    from dotenv import load_dotenv

    _root = os.path.dirname(os.path.abspath(__file__))
    load_dotenv(os.path.join(_root, ".env"))
except Exception:
    pass

API_HOST = "api.xf-yun.com"
API_PATH = "/v1/private/se3acbe7f"
API_URL = f"https://{API_HOST}{API_PATH}"

# 改写等级 L1～L6，L1 改动最小，L6 改动最大
DEFAULT_LEVEL = "L1"


def _get_config() -> Tuple[str, str, str]:
    """(app_id, api_key, api_secret)"""
    app_id = (os.getenv("XFYUN_APP_ID") or "").strip()
    api_key = (os.getenv("XFYUN_API_KEY") or "").strip()
    api_secret = (os.getenv("XFYUN_API_SECRET") or "").strip()
    return app_id, api_key, api_secret


def _build_auth_url() -> str:
    """生成带鉴权参数的完整 URL。"""
    _, api_key, api_secret = _get_config()
    if not api_key or not api_secret:
        raise ValueError("XFYUN_API_KEY 或 XFYUN_API_SECRET 未配置")

    date_str = formatdate(timeval=None, localtime=False, usegmt=True)
    request_line = f"POST {API_PATH} HTTP/1.1"

    signature_origin = f"host: {API_HOST}\ndate: {date_str}\n{request_line}"
    signature_sha = hmac.new(
        api_secret.encode("utf-8"),
        signature_origin.encode("utf-8"),
        hashlib.sha256,
    ).digest()
    signature = base64.b64encode(signature_sha).decode("utf-8")

    authorization_origin = (
        f'api_key="{api_key}",algorithm="hmac-sha256",'
        f'headers="host date request-line",signature="{signature}"'
    )
    authorization = base64.b64encode(authorization_origin.encode("utf-8")).decode("utf-8")

    from urllib.parse import urlencode

    params = {
        "host": API_HOST,
        "date": date_str,
        "authorization": authorization,
    }
    return f"{API_URL}?{urlencode(params)}"


def rewrite(text: str, level: str = DEFAULT_LEVEL) -> Optional[str]:
    """
    调用讯飞文本改写 API，返回改写后的文本。

    :param text: 原始中文文本，base64 后不超过 8000 字节（约 2500 字）
    :param level: 改写等级 L1～L6
    :return: 改写后的文本，失败时返回 None
    """
    if not text or not text.strip():
        return text

    app_id, api_key, api_secret = _get_config()
    if not all([app_id, api_key, api_secret]):
        return None

    try:
        text_b64 = base64.b64encode(text.encode("utf-8")).decode("utf-8")
        if len(text_b64) > 8000:
            return None  # 超长不处理，避免 API 报错

        body = {
            "header": {"app_id": app_id, "status": 3},
            "parameter": {
                "se3acbe7f": {
                    "level": level,
                    "result": {"encoding": "utf8", "compress": "raw", "format": "json"},
                }
            },
            "payload": {
                "input1": {
                    "encoding": "utf8",
                    "compress": "raw",
                    "format": "plain",
                    "status": 3,
                    "text": text_b64,
                }
            },
        }

        url = _build_auth_url()
        req = Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        resp = urlopen(req, timeout=15)
        data = json.loads(resp.read().decode("utf-8"))

        code = (data.get("header") or {}).get("code", -1)
        if code != 0:
            return None

        result = (data.get("payload") or {}).get("result") or {}
        text_field = result.get("text")
        if not text_field:
            return None

        decoded = base64.b64decode(text_field).decode("utf-8")
        # 返回格式示例: [["今日阳光明媚，万里无云", [[1, 7]]]]
        parsed = json.loads(decoded)
        if isinstance(parsed, list) and parsed and isinstance(parsed[0], list):
            row = parsed[0]
            if row and isinstance(row[0], str):
                return row[0].strip()
        return None
    except (HTTPError, URLError, json.JSONDecodeError, ValueError, KeyError):
        return None


def is_enabled() -> bool:
    """是否已配置并启用讯飞文本改写。"""
    if os.getenv("XFYUN_TEXT_REWRITE_ENABLED", "").strip() not in ("1", "true", "yes"):
        return False
    app_id, api_key, api_secret = _get_config()
    return bool(app_id and api_key and api_secret)


def preprocess_for_kimi(user_text: str, level: str = DEFAULT_LEVEL) -> str:
    """
    提示词优化：若启用讯飞且调用成功，返回优化后的文本；否则返回原文本。
    """
    if not is_enabled():
        return user_text
    rewritten = rewrite(user_text, level=level)
    return rewritten if rewritten else user_text
