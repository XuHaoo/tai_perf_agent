# -*- coding: utf-8 -*-
# @Time    : 2026/09/02
# @Author  : xuhaoo
# @File    : tools_lanhu.py
# @Software: PyCharm
"""把 lanhu-mcp 的工具定义转换为 OpenAI 兼容的 function-calling 工具格式。

MCP 工具 schema：`{"name":..., "description":..., "inputSchema":{JSON Schema}}`
OpenAI tools：`{"type":"function","function":{"name","description","parameters":inputSchema}}`
"""

from __future__ import annotations

import re
from typing import Any

# 匹配蓝湖链接（邀请链接 / web 项目链接）
_LANHU_URL_RE = re.compile(r"https?://[^\s]*lanhuapp\.com[^\s]*", re.IGNORECASE)


def lanhu_tools_to_openai(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """将 MCP 工具列表转为 OpenAI tools 定义。"""
    out: list[dict[str, Any]] = []
    for t in tools:
        out.append(
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("inputSchema", {"type": "object", "properties": {}}),
                },
            }
        )
    return out


def looks_like_lanhu(text: str) -> bool:
    """粗略判断用户消息是否涉及蓝湖（用于自动启用工具）。"""
    if not text:
        return False
    return ("lanhuapp.com" in text) or ("蓝湖" in text) or ("lanhu" in text.lower())


def find_lanhu_url(text: str) -> str | None:
    """从消息中提取第一个蓝湖链接（邀请链接或 web 项目链接）。"""
    if not text:
        return None
    m = _LANHU_URL_RE.search(text)
    return m.group(0) if m else None
