# -*- coding: utf-8 -*-
# @Time    : 2026/09/02
# @Author  : xuhaoo
# @File    : knowledge.py
# @Software: PyCharm
"""知识写入路由：POST /api/knowledge。

行为（见需求规格 RAG 部分）：
  - RAG_ENABLED=false → 返回 503「未启用」（不暴露任何 RAG 能力）
  - RAG_ENABLED=true  → 接收 text / file，切片 → 向量化 → 入库 knowledge_chunks
  - embedding 失败返回 502（写入侧无法降级，需明确告知）
  - 不自动把对话历史灌入知识库（仅显式 POST /api/knowledge 才写入）
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from sqlalchemy import select

from taiwu_agent.config import get_settings
from taiwu_agent.core.llm.embeddings import EmbeddingClient
from taiwu_agent.core.vectorstore import Chunk, get_vector_store
from taiwu_agent.db.models import KnowledgeChunk
from taiwu_agent.db.session import make_session

logger = logging.getLogger("taiwu_agent.knowledge")

router = APIRouter()

_settings = get_settings()
_embedding_client = EmbeddingClient(_settings)


def _chunk_text(text: str, size: int = 500) -> list[str]:
    """按段落切片，单段超长则硬截断；返回非空片段列表。"""
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    chunks: list[str] = []
    buf = ""
    for p in paras:
        if buf and len(buf) + len(p) + 1 > size:
            chunks.append(buf)
            buf = ""
        if len(p) > size:
            for i in range(0, len(p), size):
                chunks.append(p[i : i + size])
        elif buf:
            buf = buf + "\n" + p
        else:
            buf = p
    if buf:
        chunks.append(buf)
    return chunks


@router.post("/knowledge")
async def add_knowledge(
    text: str | None = Form(None, description="直接粘贴的知识文本"),
    file: UploadFile | None = File(None, description="上传知识文件（.txt/.md/.csv/.json 等纯文本）"),
    scope: str = Form("default", description="知识分区，与检索时一致"),
    chunk_size: int = Form(500, description="单片段最大字符数"),
) -> dict:
    """写入知识：切片 + 向量化 + 入库。RAG 未启用时返回 503。"""
    if not _settings.rag_enabled:
        raise HTTPException(status_code=503, detail="未启用")

    # 收集原始文本（text 与 file 至少一个）
    raw_texts: list[str] = []
    source = "text"
    if text and text.strip():
        raw_texts.append(text)
    if file is not None:
        raw = await file.read()
        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError:
            content = raw.decode("utf-8", "ignore")
        if content.strip():
            raw_texts.append(content)
            source = file.filename or "file"

    if not raw_texts:
        raise HTTPException(status_code=400, detail="text 与 file 至少提供一个")

    # 1) 切片 + 向量化（任一片段向量化失败 → 502，不写半截数据）
    chunks: list[str] = []
    vectors: list[list[float]] = []
    for raw in raw_texts:
        for chunk in _chunk_text(raw, chunk_size):
            try:
                vec = _embedding_client.embed(chunk)
            except Exception as e:  # noqa: BLE001
                raise HTTPException(status_code=502, detail=f"向量化失败：{e}")
            chunks.append(chunk)
            vectors.append(vec)

    # 2) 先写入向量库（检索的唯一来源，带 scope / user_id / source 隔离字段）
    store = get_vector_store()
    store_chunks = [Chunk(text=c, scope=scope, source=source) for c in chunks]
    try:
        store.add_chunks(store_chunks, vectors)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"写入向量库失败：{e}")

    # 3) 双写 MySQL 作为文本备份 + 列表展示（失败仅告警，不阻断已成功的向量写入）
    db = make_session()
    try:
        for c in chunks:
            db.add(KnowledgeChunk(scope=scope, content=c, source=source))
        db.commit()
        stored = len(chunks)
    except Exception as e:  # noqa: BLE001
        logger.warning("知识文本备份（MySQL）写入失败，向量库已生效: %s", e)
        stored = len(chunks)
    finally:
        db.close()

    return {"stored": stored, "scope": scope}


@router.get("/knowledge")
def list_knowledge(scope: str = "default", limit: int = 100) -> dict:
    """列出某 scope 的知识片段（仅元数据，不含向量）。RAG 未启用时返回 503。"""
    if not _settings.rag_enabled:
        raise HTTPException(status_code=503, detail="未启用")
    db = make_session()
    try:
        rows = (
            db.execute(
                select(KnowledgeChunk)
                .where(KnowledgeChunk.scope == scope)
                .order_by(KnowledgeChunk.id.desc())
                .limit(limit)
            )
            .scalars()
            .all()
        )
        return {"scope": scope, "total": len(rows), "items": [r.to_dict() for r in rows]}
    finally:
        db.close()
