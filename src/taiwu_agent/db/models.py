# -*- coding: utf-8 -*-
# @Time    : 2026/09/02
# @Author  : xuhaoo
# @File    : models.py
# @Software: PyCharm
"""数据库 ORM 模型（MySQL 8 / SQLite 通用）。

数据模型（见需求规格）：
  - conversations(id, title, created_at)
  - conversation_messages(id, conversation_id, role, content, model, status, error, created_at)
  - knowledge_chunks(id, scope, content, embedding, source, created_at)   # RAG 知识片段
"""

from __future__ import annotations

import json
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """声明基类。"""


class Conversation(Base):
    """一次会话。"""

    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(255), default="新会话")
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.now, server_default=func.now()
    )

    messages: Mapped[list["ConversationMessage"]] = relationship(
        "ConversationMessage",
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="ConversationMessage.created_at",
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class ConversationMessage(Base):
    """会话中的一条消息。"""

    __tablename__ = "conversation_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), index=True
    )
    role: Mapped[str] = mapped_column(String(32))  # user / assistant
    content: Mapped[str] = mapped_column(Text, default="")
    model: Mapped[str | None] = mapped_column(String(128), nullable=True)  # 产出该消息的模型
    status: Mapped[str] = mapped_column(String(32), default="success")  # success / error / pending
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    # 附件元数据（JSON 列表：[ {id, filename, kind, size} ]），随消息持久化
    # nullable=True：旧表通过 ALTER ADD COLUMN 补列时，MySQL 不允许给有数据的表
    # 加 NOT NULL 列（TEXT 又不能设 server default），故显式允许为空；
    # 读库得到的 NULL 在 get_attachments() 中安全降级为空列表。
    attachments: Mapped[str] = mapped_column(Text, default="[]", nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.now, server_default=func.now()
    )

    conversation: Mapped["Conversation"] = relationship("Conversation", back_populates="messages")

    def get_attachments(self) -> list[dict]:
        """读出附件元数据（JSON → list），解析失败返回空列表。"""
        try:
            data = json.loads(self.attachments)
            return data if isinstance(data, list) else []
        except (ValueError, TypeError):
            return []

    def set_attachments(self, items: list[dict]) -> None:
        """写入附件元数据（list → JSON）。"""
        self.attachments = json.dumps(items, ensure_ascii=False)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "conversation_id": self.conversation_id,
            "role": self.role,
            "content": self.content,
            "model": self.model,
            "status": self.status,
            "error": self.error,
            "attachments": self.get_attachments(),
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class KnowledgeChunk(Base):
    """RAG 知识片段（向量化后入库）。

    embedding 存 JSON 序列化后的 float 列表（应用侧计算余弦相似度）。
    MySQL 8.0.13+ 也可改用原生 VECTOR 类型，此处为保持 SQLite/MySQL 通用而取 JSON 方案。
    """

    __tablename__ = "knowledge_chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    scope: Mapped[str] = mapped_column(String(64), default="default", index=True)  # 知识分区
    content: Mapped[str] = mapped_column(Text, default="")
    # JSON 序列化的向量（list[float]），便于跨库兼容与 Python 端算余弦
    embedding: Mapped[str] = mapped_column(Text, default="[]")
    source: Mapped[str | None] = mapped_column(String(255), nullable=True)  # 来源（文件名/text）
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.now, server_default=func.now()
    )

    def set_embedding(self, vec: list[float]) -> None:
        """写入向量（float 列表 → JSON）。"""
        self.embedding = json.dumps(vec, ensure_ascii=False)

    def get_embedding(self) -> list[float]:
        """读出向量（JSON → float 列表）；解析失败返回空列表。"""
        try:
            vec = json.loads(self.embedding)
            return [float(x) for x in vec] if isinstance(vec, list) else []
        except (ValueError, TypeError):
            return []

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "scope": self.scope,
            "content": self.content,
            "source": self.source,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class Setting(Base):
    """全局键值配置（运行期可编辑，覆盖 .env 默认值）。

    例如 welcome_message：仅后台（PUT /api/settings 或 .env）可修改并写入此表，前端不暴露编辑入口；读取时优先取库内值，
    库内无记录则回退到 .env / config.py 的默认值。主键即 key（如 "welcome_message"）。
    """

    __tablename__ = "settings"

    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    value: Mapped[str] = mapped_column(Text, default="")

    def to_dict(self) -> dict:
        return {"key": self.key, "value": self.value}
