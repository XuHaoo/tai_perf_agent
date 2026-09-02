# -*- coding: utf-8 -*-
# @Time    : 2026/09/02
# @Author  : xuhaoo
# @File    : embeddings.py
# @Software: PyCharm
"""Embedding 客户端 — 封装阿里云百炼（DashScope，OpenAI 兼容）embedding 端点。

设计原则：
- 默认复用「聊天同端」的 base_url / api_key（百炼 embedding 模型如 text-embedding-v2/v3）。
- embed() 失败直接抛错，由调用方决定降级策略（聊天时降级为历史上下文）。
- 不做降维/缓存等额外处理，保持简单。
"""

from __future__ import annotations

import logging

from openai import OpenAI

from taiwu_agent.config import Settings, get_settings

logger = logging.getLogger("taiwu_agent.embed")


class EmbeddingClient:
    """向量化客户端，指向当前 provider 的 OpenAI 兼容 embedding 端点。"""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._client = OpenAI(
            base_url=self.settings.embedding_base_url,
            api_key=self.settings.embedding_api_key or "sk-missing",
            timeout=self.settings.llm_timeout,
        )
        logger.info(
            "EmbeddingClient 初始化: base_url=%s model=%s",
            self.settings.embedding_base_url,
            self.settings.embedding_active_model,
        )

    def embed(self, text: str) -> list[float]:
        """将单段文本向量化为 float 列表。

        Raises
        ------
        RuntimeError: embedding 端点不可用或模型未加载。
        """
        text = (text or "").strip()
        if not text:
            raise ValueError("embed 输入不能为空")
        try:
            resp = self._client.embeddings.create(
                model=self.settings.embedding_active_model,
                input=text,
            )
            vec = resp.data[0].embedding
            return [float(x) for x in vec]
        except Exception as e:  # noqa: BLE001
            logger.warning("embedding 失败 model=%s: %s", self.settings.embedding_active_model, e)
            raise RuntimeError(f"embedding 不可用：{type(e).__name__}: {e}") from e
