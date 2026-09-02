# -*- coding: utf-8 -*-
# @Time    : 2026/09/02
# @Author  : xuhaoo
# @File    : conversations.py
# @Software: PyCharm
"""会话路由：
  - POST   /api/conversations           新建会话
  - GET    /api/conversations           会话列表（按创建时间倒序）
  - GET    /api/conversations/{id}      读取会话及其消息历史
  - PATCH  /api/conversations/{id}      重命名会话
  - DELETE /api/conversations/{id}      删除会话（级联删除其消息）
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from taiwu_agent.db.models import Conversation, ConversationMessage
from taiwu_agent.db.session import get_db

router = APIRouter()


class ConversationCreate(BaseModel):
    """新建会话请求体。"""

    title: str | None = Field(None, description="会话标题（留空则默认「新会话」）")


class ConversationRename(BaseModel):
    """重命名会话请求体。"""

    title: str = Field(..., description="新标题（不能为空）")


class ConversationOut(BaseModel):
    """会话概要。"""

    id: int
    title: str
    created_at: str | None


class MessageOut(BaseModel):
    """消息条目。"""

    id: int
    role: str
    content: str
    model: str | None
    status: str
    error: str | None
    attachments: list = []
    created_at: str | None


class ConversationDetail(ConversationOut):
    """会话详情（含消息历史）。"""

    messages: list[MessageOut]


class MessageUpdate(BaseModel):
    """更新单条消息（用于前端暂停生成后持久化已输出的部分内容）。"""

    content: str | None = Field(None, description="新的消息内容（留空表示不修改）")
    status: str | None = Field(None, description="新的状态：success | error | pending")


@router.post("/conversations", response_model=ConversationOut, status_code=201)
def create_conversation(
    body: ConversationCreate, db: Session = Depends(get_db)
) -> ConversationOut:
    """新建一个会话，写入 conversations 表。"""
    conv = Conversation(title=body.title or "新会话")
    db.add(conv)
    db.commit()
    db.refresh(conv)
    return ConversationOut.model_validate(conv.to_dict())


@router.get("/conversations", response_model=list[ConversationOut])
def list_conversations(db: Session = Depends(get_db)) -> list[ConversationOut]:
    """会话列表（最新创建在前）。"""
    rows = (
        db.execute(select(Conversation).order_by(Conversation.created_at.desc()))
        .scalars()
        .all()
    )
    return [ConversationOut.model_validate(r.to_dict()) for r in rows]


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
def get_conversation(conversation_id: int, db: Session = Depends(get_db)) -> ConversationDetail:
    """读取会话及其全部消息历史（按时间正序）。"""
    conv = db.get(Conversation, conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="会话不存在")

    msgs = (
        db.execute(
            select(ConversationMessage)
            .where(ConversationMessage.conversation_id == conversation_id)
            .order_by(ConversationMessage.created_at.asc())
        )
        .scalars()
        .all()
    )
    data = conv.to_dict()
    data["messages"] = [MessageOut.model_validate(m.to_dict()) for m in msgs]
    return ConversationDetail.model_validate(data)


@router.patch("/conversations/{conversation_id}/messages/{message_id}", response_model=MessageOut)
def update_message(
    conversation_id: int,
    message_id: int,
    body: MessageUpdate,
    db: Session = Depends(get_db),
) -> MessageOut:
    """更新单条消息（如暂停生成后写入已输出的部分内容）。

    仅允许修改属于该会话的消息；content/status 可单独或同时更新。
    """
    msg = db.get(ConversationMessage, message_id)
    if msg is None or msg.conversation_id != conversation_id:
        raise HTTPException(status_code=404, detail="消息不存在或不属于本会话")
    if body.content is not None:
        msg.content = body.content
    if body.status is not None:
        if body.status not in ("success", "error", "pending"):
            raise HTTPException(status_code=400, detail="status 非法")
        msg.status = body.status
    db.commit()
    db.refresh(msg)
    return MessageOut.model_validate(msg.to_dict())


@router.patch("/conversations/{conversation_id}", response_model=ConversationOut)
def rename_conversation(
    conversation_id: int, body: ConversationRename, db: Session = Depends(get_db)
) -> ConversationOut:
    """重命名指定会话。"""
    conv = db.get(Conversation, conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="会话不存在")

    title = (body.title or "").strip()
    if not title:
        raise HTTPException(status_code=400, detail="标题不能为空")
    if len(title) > 255:
        raise HTTPException(status_code=400, detail="标题过长（最多 255 字）")

    conv.title = title
    db.commit()
    db.refresh(conv)
    return ConversationOut.model_validate(conv.to_dict())


@router.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: int, db: Session = Depends(get_db)) -> None:
    """删除指定会话（级联删除其全部消息）。"""
    conv = db.get(Conversation, conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="会话不存在")

    db.delete(conv)  # 关联 messages 设置了 cascade=all, delete-orphan，自动一并删除
    db.commit()
