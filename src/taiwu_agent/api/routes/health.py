# -*- coding: utf-8 -*-
# @Time    : 2026/09/02
# @Author  : xuhaoo
# @File    : health.py
# @Software: PyCharm
"""健康检查路由：
  - GET /api/health/llm — 探测百炼模型可用性
  - GET /api/health/db  — 探测数据库连通性
"""

from __future__ import annotations

from fastapi import APIRouter

from taiwu_agent.config import get_settings
from taiwu_agent.core.llm.client import LLMClient
from taiwu_agent.db.session import ping_db

router = APIRouter()

_settings = get_settings()
_client = LLMClient(_settings)


@router.get("/health/llm")
def health_llm() -> dict:
    """探测阿里云百炼模型是否可用（真实推理探测，不依赖 models.list）。"""
    ok, model, err = _client.health_check()
    return {
        "ok": ok,
        "provider": _settings.provider,
        "model": model or _settings.model,
        "error": err,
    }


@router.get("/health/db")
def health_db() -> dict:
    """探测数据库连通性（SELECT 1），永不抛异常。"""
    ok, err = ping_db()
    return {
        "ok": ok,
        "url": _settings.database_url.split("@")[-1] if _settings.database_url else "",
        "error": err,
    }
