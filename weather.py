# -*- coding: utf-8 -*-
"""
MCP Server：通过 stdio 暴露 OpenWeatherMap 天气查询工具（FastMCP）。

运行：
    pip install httpx mcp
    set OPENWEATHER_API_KEY=你的key   （Windows）
    python weather.py

在 Cursor / Claude 等客户端中将本脚本配置为 MCP 服务器（command: python, args: weather.py 的绝对路径）。
API Key 切勿提交到 Git；你曾在对话中粘贴过密钥，建议在 OpenWeather 控制台轮换为新 Key。
"""
from __future__ import annotations

import json
import os
from typing import Any

import httpx

OPENWEATHER_API_BASE = "https://api.openweathermap.org/data/2.5/weather"
USER_AGENT = "Open-AutoGLM-weather/1.0"


def _openweather_api_key() -> str | None:
    key = (os.environ.get("OPENWEATHER_API_KEY") or "").strip()
    return key or None


async def fetch_weather(city: str) -> dict[str, Any]:
    """
    从 OpenWeather API 获取天气信息。
    :param city: 城市名称（英文优先，如 chengdu；部分城市可尝试拼音）
    :return: 天气数据字典；若出错返回包含 error 的字段
    """
    api_key = _openweather_api_key()
    if not api_key:
        return {"error": "未设置环境变量 OPENWEATHER_API_KEY，无法请求 OpenWeather。"}

    params = {
        "q": city,
        "appid": api_key,
        "units": "metric",
        "lang": "zh_cn",
    }
    headers = {"User-Agent": USER_AGENT}

    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(
                OPENWEATHER_API_BASE, params=params, headers=headers, timeout=30.0
            )
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as e:
            snippet = ""
            try:
                snippet = (e.response.text or "")[:400].strip()
            except Exception:
                pass
            reason = e.response.reason_phrase or ""
            return {
                "error": (
                    f"HTTP {e.response.status_code} {reason}"
                    + (f" — {snippet}" if snippet else "")
                )
            }
        except Exception as e:
            detail = (str(e) or "").strip() or type(e).__name__
            return {"error": f"请求失败: {detail}"}


def format_weather(data: dict[str, Any] | str) -> str:
    """
    将天气数据格式化为易读文本。
    """
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except Exception as e:
            return f"无法解析天气数据: {e}"

    if "error" in data:
        return f"⚠️ {data['error']}"

    city = data.get("name", "未知")
    country = data.get("sys", {}).get("country", "未知")
    temp = data.get("main", {}).get("temp", "N/A")
    humidity = data.get("main", {}).get("humidity", "N/A")
    wind_speed = data.get("wind", {}).get("speed", "N/A")
    weather_list = data.get("weather") or [{}]
    description = weather_list[0].get("description", "未知")

    return (
        f"🌍 {city}, {country}\n"
        f"🌡 温度: {temp}°C\n"
        f"💧 湿度: {humidity}%\n"
        f"🌬 风速: {wind_speed} m/s\n"
        f"🌤 天气: {description}\n"
    )


async def query_weather(city: str) -> str:
    """
    输入指定城市的英文名称（如 Beijing、Shanghai），返回当前天气查询结果。
    （供 Streamlit 直接 await / asyncio.run，或由下方 MCP 注册为工具。）
    """
    data = await fetch_weather(city)
    return format_weather(data)


mcp = None
try:
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("WeatherServer")
    query_weather = mcp.tool()(query_weather)
except ImportError:
    pass


if __name__ == "__main__":
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    if mcp is None:
        raise SystemExit("未安装 mcp，无法以 stdio 启动 MCP。请执行: pip install mcp")
    mcp.run(transport="stdio")
