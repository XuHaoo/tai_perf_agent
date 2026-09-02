# -*- coding: utf-8 -*-
# @Time    : 2026/09/02
# @Author  : xuhaoo
# @File    : rag.py
# @Software: PyCharm
"""RAG 检索 — 走 Qdrant 向量库做语义相似度 top-k。

检索策略：
- 查询向量由调用方（chat 路由）用 EmbeddingClient 生成后传入；
- 真正的距离计算与 top-k 排序交给 Qdrant（HNSW 索引），不再在应用侧暴力余弦；
- 该函数只负责「取回片段文本」；异常被捕获并降级为空列表，
  由上层（chat 路由）决定降级为仅历史上下文。

隔离说明：
- 知识按 scope 分区；user_id 非空时仅检索该用户片段（配合会话隔离使用）。
- 当前会话隔离尚未落地，调用方传 user_id=None 即检索 scope 内全部公共知识。
"""

from __future__ import annotations

import logging

from taiwu_agent.core.vectorstore import get_vector_store

logger = logging.getLogger("taiwu_agent.rag")


def retrieve(
    query_embedding: list[float],
    scope: str,
    top_k: int,
    user_id: str | None = None,
) -> list[str]:
    """在指定 scope（可选 user_id）内检索与 query_embedding 最相似的 top-k 片段文本。

    返回按相似度降序的片段文本列表（最多 top_k 条）。空库 / 检索异常返回 []。
    """
    if not query_embedding:
        return []
    try:
        store = get_vector_store()
        return store.retrieve(query_embedding, scope, top_k, user_id=user_id)
    except Exception as e:  # noqa: BLE001
        logger.warning("向量检索失败，降级为仅用历史上下文: %s", e)
        return []
