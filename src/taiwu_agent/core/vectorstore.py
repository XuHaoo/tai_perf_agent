# -*- coding: utf-8 -*-
# @Time    : 2026/09/02
# @Author  : xuhaoo
# @File    : vectorstore.py
# @Software: PyCharm
"""向量存储抽象与 Qdrant 实现（支持服务器模式与本地嵌入模式）。

设计要点：
- VectorStore 为抽象接口，隔离上层 RAG 检索与具体向量库实现；
  支持两种部署形态：
    * 服务器模式：QdrantClient(url=...) / (host=..., port=...)，连接独立 Qdrant 服务（生产/Docker 推荐）；
    * 本地嵌入模式：QdrantClient(path=...)，进程内嵌入、落盘到目录，无需另起 6333 服务（开发/测试回退）。
- 每条知识片段以 Point 存入固定 collection，payload 带 scope / user_id / source，
  天然支持「知识分区」与「用户/会话隔离」过滤检索。
- 集合维度在实现首次写入时按向量长度惰性创建，避免硬编码维度导致模型切换后崩溃。
- 检索失败时上层（rag.py / chat.py）负责降级为历史上下文，这里只抛出明确异常。
"""

from __future__ import annotations

import logging
import os
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from taiwu_agent.config import get_settings

logger = logging.getLogger("taiwu_agent.vectorstore")

# 所有知识片段共用同一 collection（通过 payload 的 scope / user_id 隔离）
COLLECTION = "knowledge"


@dataclass
class Chunk:
    """待写入向量库的一个知识片段。"""

    text: str
    scope: str = "default"          # 知识分区（业务隔离）
    user_id: str | None = None      # 归属用户；留空表示公共/全局（配合会话隔离使用）
    source: str = ""                # 来源（文件名 / "text"）
    metadata: dict = field(default_factory=dict)


class VectorStore(ABC):
    """向量存储抽象接口。"""

    @abstractmethod
    def add_chunks(self, chunks: list[Chunk], vectors: list[list[float]]) -> int:
        """写入一批片段及其向量，返回成功条数。"""

    @abstractmethod
    def retrieve(
        self,
        query_vector: list[float],
        scope: str,
        top_k: int,
        user_id: str | None = None,
    ) -> list[str]:
        """在指定 scope（可选 user_id）内检索 top-k 片段文本，按相似度降序。"""

    @abstractmethod
    def count(self, scope: str, user_id: str | None = None) -> int:
        """统计某 scope（可选 user_id）内的片段数。"""


class QdrantVectorStore(VectorStore):
    """Qdrant 实现：支持服务器模式（url/host）与本地嵌入模式（path）。

    - 服务器模式：传入 url 或 host(+port)，连接独立 Qdrant 服务（生产/Docker）；
    - 本地嵌入模式：仅传入 path，进程内嵌入、落盘到目录（开发/测试）。
    二者互斥：优先服务器模式（url/host 非空时启用）。
    """

    def __init__(
        self,
        path: str | None = None,
        url: str | None = None,
        host: str | None = None,
        port: int | None = None,
        api_key: str | None = None,
        collection: str = COLLECTION,
    ) -> None:
        self.collection = collection
        self._dim: int | None = None
        # 服务器模式优先；否则回退本地 path 模式
        if url or host:
            self.mode = "server"
            self.path = None
            kwargs: dict = {}
            if url:
                kwargs["url"] = url
            else:
                kwargs["host"] = host
                kwargs["port"] = port or 6333
            if api_key:
                kwargs["api_key"] = api_key
            self._client = QdrantClient(**kwargs)
        else:
            self.mode = "path"
            self.path = path or "data/qdrant"
            self._client = QdrantClient(path=self.path)

    # ------------------------------------------------------------------ #
    #  内部工具
    # ------------------------------------------------------------------ #
    def _exists(self) -> bool:
        names = {c.name for c in self._client.get_collections().collections}
        return self.collection in names

    def _ensure_collection(self, dim: int) -> None:
        """集合不存在则按 dim 创建；已存在则校验维度一致（模型切换需重建）。"""
        if self._exists():
            existing = self._client.get_collection(self.collection).config.params.vectors.size
            if existing != dim:
                hint = (
                    f"请清空 {self.path} 后重建向量库"
                    if self.mode == "path"
                    else "请删除该集合后重建（服务器模式）"
                )
                raise ValueError(
                    f"向量维度不一致：已有集合为 {existing}，新向量为 {dim}"
                    f"（embedding 模型可能已变更，{hint}）"
                )
            self._dim = existing
            return
        self._client.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        self._dim = dim
        logger.info("已创建 Qdrant 集合 %s (dim=%d)", self.collection, dim)

    # ------------------------------------------------------------------ #
    #  接口实现
    # ------------------------------------------------------------------ #
    def add_chunks(self, chunks: list[Chunk], vectors: list[list[float]]) -> int:
        if not chunks:
            return 0
        if len(chunks) != len(vectors):
            raise ValueError("chunks 与 vectors 数量必须一致")
        dim = len(vectors[0])
        self._ensure_collection(dim)

        points: list[PointStruct] = []
        for ch, vec in zip(chunks, vectors):
            payload: dict = {
                "text": ch.text,
                "scope": ch.scope,
                "user_id": ch.user_id or "",
                "source": ch.source or "",
            }
            if ch.metadata:
                payload.update(ch.metadata)
            points.append(
                PointStruct(id=str(uuid.uuid4()), vector=vec, payload=payload)
            )
        self._client.upsert(collection_name=self.collection, points=points)
        logger.info("Qdrant 写入 %d 条片段 (scope=%s)", len(points), chunks[0].scope)
        return len(points)

    def retrieve(
        self,
        query_vector: list[float],
        scope: str,
        top_k: int,
        user_id: str | None = None,
    ) -> list[str]:
        if not query_vector or not self._exists():
            return []
        must = [FieldCondition(key="scope", match=MatchValue(value=scope))]
        if user_id:
            must.append(FieldCondition(key="user_id", match=MatchValue(value=user_id)))
        res = self._client.query_points(
            collection_name=self.collection,
            query=query_vector,
            query_filter=Filter(must=must),
            limit=top_k,
        )
        return [p.payload.get("text", "") for p in res.points if p.payload]

    def count(self, scope: str, user_id: str | None = None) -> int:
        if not self._exists():
            return 0
        must = [FieldCondition(key="scope", match=MatchValue(value=scope))]
        if user_id:
            must.append(FieldCondition(key="user_id", match=MatchValue(value=user_id)))
        return self._client.count(
            collection_name=self.collection, count_filter=Filter(must=must)
        ).count


# --------------------------------------------------------------------------- #
#  模块级单例：chat / knowledge 路由共享同一客户端与集合
# --------------------------------------------------------------------------- #
_store: QdrantVectorStore | None = None


def get_vector_store() -> QdrantVectorStore:
    """获取全局向量库单例。

    模式选择优先级：
      1) QDRANT_PATH 环境变量 → 本地 path 模式（测试专用，强制隔离，不受 .env 服务器配置影响）；
      2) 配置了 QDRANT_URL 或 QDRANT_HOST → 服务器模式（生产/Docker）；
      3) 否则 → 本地 path 模式（QDRANT_DIR，开发回退）。
    """
    global _store
    if _store is None:
        settings = get_settings()
        path_env = os.environ.get("QDRANT_PATH")
        if path_env:
            _store = QdrantVectorStore(path=path_env)
            logger.info("向量库就绪(本地path, QDRANT_PATH): %s", path_env)
        elif settings.qdrant_server_configured:
            _store = QdrantVectorStore(
                url=settings.qdrant_url or None,
                host=settings.qdrant_host or None,
                port=settings.qdrant_port,
                api_key=settings.qdrant_api_key or None,
            )
            target = settings.qdrant_url or f"{settings.qdrant_host}:{settings.qdrant_port}"
            logger.info("向量库就绪(服务器): %s", target)
        else:
            p = str(settings.qdrant_path)
            _store = QdrantVectorStore(path=p)
            logger.info("向量库就绪(本地path): %s", p)
    return _store
