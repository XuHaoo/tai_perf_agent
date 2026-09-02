# -*- coding: utf-8 -*-
# @Time    : 2026/09/02
# @Author  : xuhaoo
# @File    : chat.py
# @Software: PyCharm
"""对话路由：POST /api/chat。

行为（见需求规格）：
  - 读取最近 N 条历史消息拼上下文（不注入固定提示词）
  - RAG 开启时：向量化用户问题 → knowledge_chunks 余弦 top-k → 拼进上下文；
    检索为空或失败静默降级为仅用历史上下文（不报错、不中断）
  - 调用阿里云百炼模型（多模型按 BAILIAN_MODEL 顺序故障转移，只试已配置的）
  - 写入 user / assistant 消息；模型失败写 error 并返回 503「会话不可用，无法连接模型」
  - 正常返回采用流式（text/plain），前端打字机式渲染，避免回答整段突兀出现
"""

from __future__ import annotations

import asyncio
import json
import logging
import queue
import re
import threading
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from taiwu_agent.config import get_settings
from taiwu_agent.core import files as file_utils
from taiwu_agent.core.llm.client import LLMClient
from taiwu_agent.core.llm.embeddings import EmbeddingClient
from taiwu_agent.core.llm.tools_lanhu import (
    find_lanhu_url,
    lanhu_tools_to_openai,
    looks_like_lanhu,
)
from taiwu_agent.core.mcp.client import get_lanhu_client
from taiwu_agent.core.mcp.manager import get_manager
from taiwu_agent.core.rag import retrieve as rag_retrieve
from taiwu_agent.db.models import Conversation, ConversationMessage
from taiwu_agent.db.session import make_session, get_db

logger = logging.getLogger("taiwu_agent.chat")

router = APIRouter()

_settings = get_settings()
_client = LLMClient(_settings)
_embedding_client = EmbeddingClient(_settings)

# 蓝湖强约束提示词：同时用于「确定性链接路径」与「工具决策汇总路径」，
# 确保两条路径输出一致（结构化需求文档、禁分阶段 / 禁询问视角 / 禁扮演角色）。
_LANHU_BEHAVIOR_CONSTRAINTS = (
    "请基于蓝湖实据**直接、完整**地回答用户，输出一份结构化的需求梳理文档：\n\n"
    "# 输出结构要求\n"
    "- 使用 Markdown；先按「模块 / 页面」分组，每个模块下用清单或表格列出功能点；\n"
    "- 每个功能点尽量包含：字段/元素、业务规则、状态、边界与异常；\n"
    "- 文末单列「注意事项」一节，覆盖：边界/异常、权限、性能、兼容性、安全性；\n"
    "- 若必须向用户澄清，集中在末尾「需补充信息」一节，用陈述句列出；\n"
    "  正文**不要**出现「请选择 / 请确认视角」等提问式打断。\n\n"
    "# 行为约束\n"
    "- 一次性输出完整结果，不要分阶段，不要出现「阶段一 / 二」等渐进框架；\n"
    "- 不要询问用户选择分析视角或要求追加确认后再生效，直接给出详尽答案；\n"
    "- 基于实据逐项展开，不要泛泛而谈；\n"
    "- 实据不足以回答的部分，可基于通用产品经验补充，并明确标注「推断」；\n"
    "- 保持助手机器人身份，不要扮演原型文档中描述的产品角色（如「二狗」等）。\n"
)


def _lanhu_system_prompt(lanhu_block: str) -> str:
    """构造确定性链接路径的蓝湖 system 提示词（约束 + 实据）。"""
    return (
        "以下是用户提供的蓝湖链接经工具解析得到的实据（项目/文档标识与页面内容）。\n"
        + _LANHU_BEHAVIOR_CONSTRAINTS
        + "\n【实据】\n"
        + lanhu_block
    )


# ------------------------------------------------------------------ #
#  通用 MCP 工具增强（非蓝湖路径）
# ------------------------------------------------------------------ #
def _mcp_tools() -> list[dict[str, Any]]:
    """聚合通用 MCP 工具（OpenAI 格式）；未启用或聚合失败时返回空列表降级为普通对话。"""
    if not _settings.mcp_enabled:
        return []
    try:
        return get_manager().list_tools()
    except Exception as e:  # noqa: BLE001
        logger.warning("MCP 工具聚合失败，降级为普通对话: %s", e)
        return []


def _run_mcp_tool_loop(
    context: list[dict[str, str]],
    tools: list[dict[str, Any]],
    req: "ChatRequest",
):
    """通用 MCP 工具循环（ReAct）：让模型自主决定调用工具，执行后汇总最终答案并流式输出。

    返回可供 _start_generation 消费的生成器（流式）或可迭代对象。
    行为：
      - 首轮模型即判断无需工具 → 直接以返回内容作答（避免多余模型调用）；
      - 模型决定调用工具 → 执行并把结果回填上下文，再次让模型决定，直到无需工具；
      - 末轮用 chat_stream 流式输出含工具结果的最终答案；
      - 工具调用/决策异常 → 降级为普通流式，不中断对话。
    """
    manager = get_manager()
    messages: list[dict[str, Any]] = list(context)
    max_rounds = 6

    for i in range(max_rounds):
        try:
            decision = _client.chat_with_tools(
                messages,
                tools=tools,
                model=req.model,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("MCP 工具决策失败，降级为普通流式: %s", e)
            return _client.chat_stream(
                messages, model=req.model, max_tokens=req.max_tokens, temperature=req.temperature
            )

        tool_calls = getattr(decision, "tool_calls", None)
        if not tool_calls:
            # 模型判断无需工具：首轮直接以返回内容作答，避免多余调用
            text = decision.content or ""
            if text:
                return iter([text])
            return _client.chat_stream(
                messages, model=req.model, max_tokens=req.max_tokens, temperature=req.temperature
            )

        # 把助手的工具调用与每个工具的执行结果回填上下文
        messages.append(
            {
                "role": "assistant",
                "content": decision.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ],
            }
        )
        for tc in tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except Exception:  # noqa: BLE001
                args = {}
            try:
                result = manager.call_tool(tc.function.name, args)
            except Exception as e:  # noqa: BLE001
                result = f"[MCP 工具 {tc.function.name} 调用失败: {type(e).__name__}: {e}]"
                logger.warning(result)
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    # 超过最大轮次：用已积累的工具结果让模型直接汇总流式输出
    return _client.chat_stream(
        messages, model=req.model, max_tokens=req.max_tokens, temperature=req.temperature
    )


class AttachmentRef(BaseModel):
    """聊天请求中携带的附件引用（来自 /api/upload 返回的 id）。"""

    id: str = Field(..., description="上传返回的附件 id")
    filename: str = Field("", description="附件原始文件名（展示用）")


class ChatRequest(BaseModel):
    """对话请求体。"""

    conversation_id: int = Field(..., description="目标会话 ID")
    content: str = Field("", description="用户本轮输入（可空，但不可与附件同时为空）")
    model: str | None = Field(None, description="指定模型（留空用默认配置）")
    max_tokens: int | None = Field(None, description="最大输出 token")
    temperature: float | None = Field(None, description="采样温度")
    use_rag: bool = Field(
        False,
        description="是否启用 RAG 检索增强（需服务端 RAG_ENABLED=true 且已加载 embedding 模型）",
    )
    use_lanhu: bool = Field(
        False,
        description="是否启用蓝湖 MCP 工具（需服务端 LANHU_MCP_ENABLED=true 且已安装 lanhu-mcp）",
    )
    regenerate_assistant_id: int | None = Field(
        None,
        description="重新回答：指定要替换的 assistant 消息 id；提供时复用其上一条 user 消息内容、删除该 assistant 并生成新回答（不再新建 user 消息）",
    )
    attachments: list[AttachmentRef] = Field(
        default_factory=list, description="本轮附件引用（来自 /api/upload）"
    )


def _attachment_metas(refs: list[AttachmentRef]) -> list[dict]:
    """按引用读取上传元数据；任一 id 缺失即抛 400。"""
    metas: list[dict] = []
    for ref in refs:
        meta = file_utils.read_upload_meta(_settings.upload_path, ref.id)
        if meta is None:
            raise HTTPException(status_code=400, detail=f"附件不存在或已过期：{ref.id}")
        metas.append(meta)
    return metas


def _user_content_with_attachments(content: str, metas: list[dict]) -> str:
    """把附件文本拼到用户消息末尾，供模型阅读。"""
    if not metas:
        return content
    block = file_utils.build_attachment_context(metas)
    return (content + "\n\n" + block).strip()


def _load_context(db: Session, conversation_id: int) -> list[dict[str, str]]:
    """读取最近 N 条历史消息（user/assistant）按正序拼成上下文。

    - user 消息全部加载；
    - assistant 消息加载 success 或 pending，避免用户在上一条回复尚未完全收尾时发送新消息，
      导致上下文缺一条 assistant，从而出现模型"回答晚一步"的错位现象；
    - 按自增 id 降序取最近 N 条再反转，避免 created_at 相同导致顺序不确定。

    用户消息若带附件，则从上传元数据读出文本一并拼入，保证多轮对话中模型仍能看到附件内容。
    """
    rows = (
        db.execute(
            select(ConversationMessage)
            .where(
                ConversationMessage.conversation_id == conversation_id,
                or_(
                    ConversationMessage.role == "user",
                    (ConversationMessage.role == "assistant")
                    & (ConversationMessage.status.in_(["success", "pending"])),
                ),
            )
            .order_by(ConversationMessage.id.desc())
            .limit(_settings.llm_context_messages)
        )
        .scalars()
        .all()
    )
    rows.reverse()
    out: list[dict[str, str]] = []
    for r in rows:
        if r.role == "user" and r.attachments and r.attachments != "[]":
            metas = [m for m in r.get_attachments()
                     if file_utils.read_upload_meta(_settings.upload_path, m.get("id", ""))]
            content = _user_content_with_attachments(r.content, metas)
        else:
            content = r.content
        out.append({"role": r.role, "content": content})
    return out


@router.post("/chat")
def chat(req: ChatRequest) -> StreamingResponse:
    """与百炼模型对话（流式），并持久化 user / assistant 消息。"""

    # 内容为空时必须有附件，否则无意义
    if not req.content.strip() and not req.attachments:
        raise HTTPException(status_code=400, detail="content 与附件不能同时为空")

    # 校验附件引用：任一不存在即 400（在落库前拦截，避免半截状态）
    try:
        attachment_metas = _attachment_metas(req.attachments)
    except HTTPException:
        raise

    # ---- 1) 落库：读取上下文 + RAG 检索 + 写入 user / assistant 占位 ----
    db = make_session()
    try:
        conv = db.get(Conversation, req.conversation_id)
        if conv is None:
            raise HTTPException(status_code=404, detail="会话不存在")

        # ---- 1.0) 重新回答（regenerate）：复用上一条 user 消息，重置待替换的 assistant 为 pending 重新生成 ----
        regen_user_msg = None
        regen_assistant = None
        if req.regenerate_assistant_id is not None:
            a_msg = db.get(ConversationMessage, req.regenerate_assistant_id)
            if a_msg is None or a_msg.conversation_id != conv.id or a_msg.role != "assistant":
                raise HTTPException(status_code=404, detail="待重新生成的消息不存在或不属于本会话")
            u_msg = (
                db.execute(
                    select(ConversationMessage)
                    .where(
                        ConversationMessage.conversation_id == conv.id,
                        ConversationMessage.role == "user",
                        ConversationMessage.id < a_msg.id,
                    )
                    .order_by(ConversationMessage.id.desc())
                )
                .scalars()
                .first()
            )
            if u_msg is None:
                raise HTTPException(status_code=400, detail="找不到对应的用户消息，无法重新回答")
            req.content = u_msg.content or ""
            req.attachments = [
                AttachmentRef(id=a.get("id"), filename=a.get("filename", ""))
                for a in (u_msg.get_attachments() or [])
            ]
            # 重新校验附件引用（用户消息携带的附件可能已过期）
            try:
                attachment_metas = _attachment_metas(req.attachments)
            except HTTPException:
                raise
            # 复用同一 assistant 消息 id：重置为 pending 重新生成（保持前后端 id 一致，
            # 便于前端用 regenerate_assistant_id 定位、以及停止时 PATCH 同一消息）。
            a_msg.content = ""
            a_msg.status = "pending"
            a_msg.error = None
            a_msg.model = None
            db.flush()
            regen_user_msg = u_msg       # 标记：本轮不再新建 user 消息
            regen_assistant = a_msg      # 标记：本轮复用该 assistant 消息，不再新建

        context = _load_context(db, conv.id)

        # RAG 增强：仅当用户勾选且服务端已启用时执行。
        # 用户勾选但服务端未启用（未加载 embedding 模型）→ 明确 503，不静默降级。
        # 服务端已启用但检索中途异常（向量化失败 / 无知识）→ 降级为历史上下文，不报错。
        if req.use_rag:
            if not _settings.rag_enabled:
                raise HTTPException(
                    status_code=503,
                    detail="RAG 未启用（服务端未加载 embedding 模型，请设置 RAG_ENABLED=true）",
                )
            try:
                q_emb = _embedding_client.embed(req.content)
                # 会话隔离尚未落地，user_id 暂传 None（检索 scope 内全部公共知识）
                chunks = rag_retrieve(q_emb, _settings.rag_scope, _settings.vector_top_k)
                if chunks:
                    kb = "\n\n".join(f"[知识片段 {i + 1}] {c}" for i, c in enumerate(chunks))
                    context = [
                        {
                            "role": "system",
                            "content": (
                                "以下是与用户问题相关的参考知识，请在回答时优先参考其中的事实，"
                                "但不必复述原文；若知识不足以回答，可基于自身能力作答：\n" + kb
                            ),
                        }
                    ] + context
            except Exception as e:  # noqa: BLE001
                logger.warning("RAG 检索失败，降级为仅用历史上下文: %s", e)

        # 把附件文本拼到本轮用户消息末尾（注入模型上下文）
        user_content = _user_content_with_attachments(req.content, attachment_metas)
        context.append({"role": "user", "content": user_content})

        # 首次对话用首条用户输入（或首个附件名）作为会话标题
        if not conv.title or conv.title == "新会话":
            seed = req.content.strip() or (req.attachments[0].filename if req.attachments else "")
            if seed:
                conv.title = seed[:20]

        # 重新回答时复用上一条 user 消息（已在 1.0 加载），不再新建
        if regen_user_msg is not None:
            user_msg = regen_user_msg
        else:
            user_msg = ConversationMessage(
                conversation_id=conv.id, role="user", content=req.content, status="success"
            )
            if attachment_metas:
                user_msg.set_attachments([
                    {
                        "id": m["id"],
                        "filename": m.get("filename", "file"),
                        "kind": "text" if m.get("is_text") else "binary",
                        "size": m.get("size", 0),
                    }
                    for m in attachment_metas
                ])
            db.add(user_msg)
        # 重新回答时复用同一 assistant 消息（已在 1.0 重置为 pending），保持消息 id 稳定
        if regen_assistant is not None:
            assistant = regen_assistant
        else:
            assistant = ConversationMessage(
                conversation_id=conv.id, role="assistant", content="", status="pending"
            )
            db.add(assistant)
        db.flush()
        assistant_id = assistant.id
        db.commit()

        # ---- 1.5) 蓝湖 MCP 工具调用阶段 ----
        # 显式开启但未启用 → 明确 503（与 RAG 一致，不静默降级）。
        if req.use_lanhu and not _settings.lanhu_mcp_enabled:
            raise HTTPException(
                status_code=503,
                detail="蓝湖 MCP 未启用（请设置 LANHU_MCP_ENABLED=true 并安装 lanhu-mcp）",
            )
        lanhu_active = (req.use_lanhu or looks_like_lanhu(req.content)) and _settings.lanhu_mcp_enabled
        # 蓝湖抽取默认用更低温度（提升确定性 / 详尽度）；请求显式传 temperature 时以请求为准
        lanhu_temp = req.temperature if req.temperature is not None else _settings.lanhu_temperature
        if lanhu_active:
            lanhu_client = get_lanhu_client()
            if lanhu_client is None:
                # 自动识别模式下客户端不可用 → 降级为普通流式；显式开启则报错。
                if req.use_lanhu:
                    raise HTTPException(
                        status_code=503,
                        detail="蓝湖 MCP 连接失败（请检查 lanhu-mcp 安装与 LANHU_COOKIE）",
                    )
                logger.warning("蓝湖 MCP 客户端不可用，降级为普通对话")
            else:
                link = find_lanhu_url(req.content)
                if link:
                    # 确定性路径：消息含蓝湖链接时，直接解析并取内容，
                    # 不依赖模型「是否决定调工具」，确保链接一定被识别/提取。
                    try:
                        lanhu_block = _lanhu_fetch(link, lanhu_client)
                    except Exception as e:  # noqa: BLE001
                        lanhu_block = f"[蓝湖链接解析失败: {type(e).__name__}: {e}]"
                    augmented: list[dict[str, Any]] = list(context)
                    augmented.append(
                        {"role": "system", "content": _lanhu_system_prompt(lanhu_block)}
                    )
                    try:
                        gen = _client.chat_stream(
                            augmented,
                            model=req.model,
                            max_tokens=req.max_tokens,
                            temperature=lanhu_temp,
                        )
                    except Exception as e:  # noqa: BLE001  # 含客户端中断等，统一落库 error，避免悬挂 pending
                        _write_assistant_error(assistant_id, str(e))
                        raise HTTPException(status_code=503, detail="会话不可用，无法连接模型")
                    return _start_generation(gen, assistant_id)
                else:
                    # 无具体链接、仅蓝湖关键字：交给模型用工具决策（两阶段：决策 → 执行 → 汇总）
                    try:
                        tools = lanhu_tools_to_openai(lanhu_client.list_tools())
                        decision = _client.chat_with_tools(
                            context,
                            tools=tools,
                            model=req.model,
                            temperature=lanhu_temp,
                            max_tokens=req.max_tokens,
                        )
                    except Exception as e:  # noqa: BLE001  # 含客户端中断等，统一落库 error，避免悬挂 pending
                        _write_assistant_error(assistant_id, str(e))
                        raise HTTPException(status_code=503, detail="会话不可用，无法连接模型")

                    if getattr(decision, "tool_calls", None):
                        # 构造带 tool_calls / tool 结果的增强上下文，再流式汇总
                        augmented2: list[dict[str, Any]] = list(context)
                        # 工具路径汇总同样注入蓝湖强约束，保证与确定性路径输出一致
                        # （结构化需求文档、禁分阶段 / 禁询问视角 / 禁扮演角色）
                        augmented2.insert(0, {"role": "system", "content": _LANHU_BEHAVIOR_CONSTRAINTS})
                        augmented2.append(
                            {
                                "role": "assistant",
                                "content": decision.content or "",
                                "tool_calls": [
                                    {
                                        "id": tc.id,
                                        "type": "function",
                                        "function": {
                                            "name": tc.function.name,
                                            "arguments": tc.function.arguments,
                                        },
                                    }
                                    for tc in decision.tool_calls
                                ],
                            }
                        )
                        for tc in decision.tool_calls:
                            try:
                                args = json.loads(tc.function.arguments or "{}")
                            except Exception:  # noqa: BLE001
                                args = {}
                            try:
                                result_text = _call_lanhu_tool(lanhu_client, tc.function.name, args)
                            except Exception as e:  # noqa: BLE001
                                result_text = f"[蓝湖工具调用失败: {type(e).__name__}: {e}]"
                            augmented2.append(
                                {"role": "tool", "tool_call_id": tc.id, "content": result_text}
                            )

                        try:
                            gen = _client.chat_stream(
                                augmented2,
                                model=req.model,
                                max_tokens=req.max_tokens,
                                temperature=lanhu_temp,
                            )
                        except Exception as e:  # noqa: BLE001  # 含客户端中断等，统一落库 error，避免悬挂 pending
                            _write_assistant_error(assistant_id, str(e))
                            raise HTTPException(status_code=503, detail="会话不可用，无法连接模型")
                        return _start_generation(gen, assistant_id)
                    # 模型判断无需调用工具：直接把 decision.content 作为最终回答（后台生成，落库与连接解耦）
                    if decision.content:
                        return _start_generation(iter([decision.content]), assistant_id)

    finally:
        db.close()

    # ---- 2) 通用 MCP 工具增强（非蓝湖路径）----
    # 模型可自主发现并调用 filesystem/sequential-thinking/fetch/firecrawl/bruno/postman/jmeter 等工具，
    # 经 ReAct 工具循环执行后流式汇总答案。蓝湖路径已单独处理，此处跳过避免重复调用。
    if not lanhu_active:
        mcp_tools = _mcp_tools()
        if mcp_tools:
            try:
                gen = _run_mcp_tool_loop(context, mcp_tools, req)
                return _start_generation(gen, assistant_id)
            except Exception as e:  # noqa: BLE001
                _write_assistant_error(assistant_id, str(e))
                raise HTTPException(status_code=503, detail="会话不可用，无法连接模型")

    # ---- 3) 普通流式（无 MCP 或 MCP 工具为空）----
    try:
        gen = _client.chat_stream(
            context,
            model=req.model,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
        )
    except Exception as e:  # noqa: BLE001  # 含客户端中断等，统一落库 error，避免悬挂 pending
        # 所有已配置模型均不可用 → 写 error 并返回 503
        _write_assistant_error(assistant_id, str(e))
        raise HTTPException(status_code=503, detail="会话不可用，无法连接模型")

    # ---- 4) 流式返回（生成在后台线程独立运行，客户端断开不影响生成；手动停止走 /stop 端点）----
    return _start_generation(gen, assistant_id)


def _resolve_lanhu_url(client, url: str) -> str:
    """将蓝湖邀请/解析链接解析为可直接调用的项目 url（含 pid/docId）。

    蓝湖多数工具（get_pages / get_designs / get_ai_analyze_page_result）的 url 参数必须是
    解析后的项目地址（含 pid），直接传邀请链接（仅 sid）会报
    'missing required param pid (project_id)'。故调用前统一先 resolve 一次。
    """
    if not url or ("/invite" not in url and "sid=" not in url):
        return url
    try:
        r = client.call_tool("lanhu_resolve_invite_link", {"invite_url": url})
        try:
            obj = json.loads(r)
            ru = obj.get("resolved_url")
            if ru:
                return ru
        except Exception:  # noqa: BLE001
            pass
        # 退化路径：从返回文本里抠出非邀请链接（已含 pid/docId）
        m = re.search(r"https?://[^\s\"'<>]+", r)
        if m:
            cand = m.group(0)
            if "/invite" not in cand and "sid=" not in cand:
                return cand
    except Exception as e:  # noqa: BLE001
        logger.warning("蓝湖链接 resolve 失败，回退原始链接: %s", e)
    return url


def _call_lanhu_tool(client, name: str, args: dict) -> str:
    """调用蓝湖工具，并对 url 参数做归一化（邀请/sid 链接 → 解析后含 pid 的项目 url）。

    根治模型决策分支把原始 sid 链接直接传给 get_designs/get_pages 等工具时
    报 'missing required param pid' 的问题。
    """
    if isinstance(args, dict) and isinstance(args.get("url"), str):
        url = args["url"]
        if "/invite" in url or "sid=" in url:
            resolved = _resolve_lanhu_url(client, url)
            if resolved != url:
                args = dict(args)
                args["url"] = resolved
    return client.call_tool(name, args)


def _lanhu_fetch(link: str, client) -> str:
    """确定性解析蓝湖链接并取回内容（不依赖模型决策）。

    流程：邀请链接先 resolve 得到 resolved_url（含 pid/docId）→ 按文档类型取页面/设计稿。
    返回合并后的文本块，供模型基于实据总结。
    """
    parts: list[str] = []
    if "/invite" in link or "sid=" in link:
        resolved = client.call_tool("lanhu_resolve_invite_link", {"invite_url": link})
        parts.append("【邀请链接解析】\n" + resolved)
        doc_type = None
        try:
            obj = json.loads(resolved)
            rurl = obj.get("resolved_url")
            doc_type = obj.get("docType")
        except Exception:  # noqa: BLE001
            rurl = None
        # 双重保险：若 JSON 未解析出 resolved_url，再走一次归一化（仍是邀请链接时解析为含 pid 的地址）
        target = rurl or _resolve_lanhu_url(client, link)
    else:
        target = link
        doc_type = None

    if target and ("docId" in target or doc_type in ("axure", "doc")):
        content = _call_lanhu_tool(client, "lanhu_get_pages", {"url": target})
        parts.append("【原型/PRD 页面内容】\n" + content)
    elif target:
        content = _call_lanhu_tool(client, "lanhu_get_designs", {"url": target})
        parts.append("【设计稿内容】\n" + content)

    return "\n\n".join(parts)


# ===== 后台生成任务（与客户端连接解耦）=====
# 关键需求：会话正在回答时，用户切换会话或刷新页面不应中断生成；只有手动「停止」才终止。
# 实现：每条助手消息对应一个后台线程，独立消费模型流、增量落库并广播给前端；HTTP 流式响应
# 只是该广播的一个「观众」，客户端断开仅关闭该响应，后台线程继续生成直到模型结束或被手动停止。
_GENS: "dict[int, _GenTask]" = {}


class _GenTask:
    """单条助手消息的后台生成任务。"""

    def __init__(self, assistant_id: int) -> None:
        self.assistant_id = assistant_id
        self.stop_event = threading.Event()      # 手动停止信号
        self.q: "queue.Queue" = queue.Queue()      # 广播通道：("chunk", text)|("done",_)|("err",_)
        self.full: list[str] = []                  # 累积文本（镜像）
        self.thread: "threading.Thread | None" = None
        self.done = False                           # 是否已收尾（成功/失败/停止）
        self._last_persist = 0.0                    # 增量落库节流时间戳


def _persist_partial(message_id: int, content: str) -> None:
    """流式进行中增量落库：status 保持 pending，供刷新/切换后轮询恢复进度。"""
    db = make_session()
    try:
        msg = db.get(ConversationMessage, message_id)
        if msg is not None and msg.status == "pending":
            msg.content = content
            db.commit()
    finally:
        db.close()


def _gen_worker(task: "_GenTask", gen) -> None:
    """后台生成线程：消费模型同步流，逐片广播并节流增量落库；与客户端连接完全解耦。

    仅两种收尾：模型正常结束（写 success）或用户手动停止 stop_event（写部分内容 success）。
    客户端断开（刷新/切走）不在此处处理——它不影响本线程，生成照常继续并落库。
    """
    assistant_id = task.assistant_id
    try:
        for chunk in gen:
            if task.stop_event.is_set():
                break
            task.full.append(chunk)
            task.q.put(("chunk", chunk))
            now = time.monotonic()
            if now - task._last_persist >= 0.4:
                task._last_persist = now
                _persist_partial(assistant_id, "".join(task.full))
        # 收尾落库（先落库再广播 done，确保观众收到 done 时 DB 已是最新）
        content = "".join(task.full)
        if task.stop_event.is_set() and not content:
            content = "（已停止生成）"
        _write_assistant_success(assistant_id, content, _client.last_model)
        task.q.put(("done", None))
    except BaseException as e:  # noqa: BLE001  流式中途异常：落库 error
        _write_assistant_error(assistant_id, f"{type(e).__name__}: {e}")
        task.q.put(("err", None))
    finally:
        task.done = True
        _GENS.pop(assistant_id, None)


def _start_generation(gen, assistant_id: int) -> StreamingResponse:
    """启动后台生成任务并立即返回一个读取广播队列的流式响应。

    客户端断开时该响应随之结束，但后台线程继续生成并落库——从而保证刷新/切换会话不中断回答。
    """
    task = _GenTask(assistant_id)
    _GENS[assistant_id] = task
    task.thread = threading.Thread(target=_gen_worker, args=(task, gen), daemon=True)
    task.thread.start()
    return StreamingResponse(_stream_view(task), media_type="text/plain; charset=utf-8")


async def _stream_view(task: "_GenTask"):
    """流式响应视图：仅转发广播队列里的 chunk；客户端断开即退出，不影响后台线程。"""
    yield f"<!--aid:{task.assistant_id}-->\n"
    try:
        while True:
            item = await asyncio.to_thread(task.q.get)
            kind, payload = item
            if kind == "chunk":
                yield payload
            else:  # done / err：本视图结束（落库已由后台线程完成）
                return
    except (GeneratorExit, asyncio.CancelledError):
        # 客户端断开（刷新/切走）：不落库、不中断后台生成线程，仅退出本视图。
        return
    except BaseException:
        return


@router.post("/chat/{message_id}/stop")
def stop_generation(message_id: int, db: Session = Depends(get_db)) -> dict:
    """手动终止某条助手消息的生成（刷新/切换后若想停止可用）。仅当仍在生成时有效。"""
    msg = db.get(ConversationMessage, message_id)
    if msg is None or msg.role != "assistant":
        raise HTTPException(status_code=404, detail="消息不存在")
    task = _GENS.get(message_id)
    if task is not None and not task.done:
        task.stop_event.set()
        return {"ok": True, "stopped": True}
    return {"ok": True, "stopped": False}


@router.get("/mcp/status")
def mcp_status() -> dict:
    """调试：查看通用 MCP 各 server 连接状态与工具数。"""
    return {
        "enabled": _settings.mcp_enabled,
        "servers": get_manager().status() if _settings.mcp_enabled else {},
    }


@router.get("/mcp/tools")
def mcp_tools_endpoint() -> dict:
    """调试：列出当前已聚合的通用 MCP 工具名。"""
    if not _settings.mcp_enabled:
        return {"enabled": False, "count": 0, "tools": []}
    tools = get_manager().list_tools()
    return {
        "enabled": True,
        "count": len(tools),
        "tools": [t["function"]["name"] for t in tools],
    }


def _write_assistant_success(message_id: int, content: str, model: str | None) -> None:
    """流式完成后写入 assistant 成功结果。"""
    db = make_session()
    try:
        msg = db.get(ConversationMessage, message_id)
        if msg is not None:
            msg.content = content
            msg.status = "success"
            msg.model = model
            db.commit()
    finally:
        db.close()


def _write_assistant_error(message_id: int, error: str) -> None:
    """模型失败时写入 assistant error。"""
    db = make_session()
    try:
        msg = db.get(ConversationMessage, message_id)
        if msg is not None:
            msg.status = "error"
            msg.error = error
            db.commit()
    finally:
        db.close()
