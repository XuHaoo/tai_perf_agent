# -*- coding: utf-8 -*-
# @Time    : 2026/09/02
# @Author  : xuhaoo
# @File    : app.py
# @Software: PyCharm
"""FastAPI 应用入口。

启动：taiwu serve --port 8080
（或：PYTHONPATH=src python -m taiwu_agent.cli serve --port 8080）
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from taiwu_agent.api.routes import (
    chat,
    conversations,
    health,
    knowledge,
    settings as settings_router,
    upload,
)
from taiwu_agent.config import PROJECT_ROOT, get_settings

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时建表（表已存在则跳过）。"""
    try:
        from taiwu_agent.db.session import init_db

        init_db()
    except Exception as e:  # noqa: BLE001
        # 建表失败不应阻断启动（例如测试用 sqlite 已建好，或 MySQL 暂未就绪）
        import logging

        logging.getLogger("taiwu_agent").warning("init_db 失败（可忽略，服务仍启动）: %s", e)
    yield
    # 关闭时回收蓝湖 MCP 子进程（若已启动）
    try:
        from taiwu_agent.core.mcp.client import close_lanhu_client

        close_lanhu_client()
    except Exception:  # noqa: BLE001
        pass


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="轻量 Web 助手：阿里云百炼模型聊天 + MySQL 持久化 + 多会话",
    lifespan=lifespan,
)

# 开发期放开跨域（前端与后端同源时无需；保留以便独立调试）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def no_cache_static(request: Request, call_next):
    """对前端页面与静态资源禁用强缓存，避免改完代码后浏览器仍加载旧的 index.html。"""
    response = await call_next(request)
    path = request.url.path
    if path in ("/", "/static/index.html") or path.endswith(".html") or path.startswith("/static/") or path.startswith("/vendor/"):
        response.headers["Cache-Control"] = "no-store"
    return response


app.include_router(conversations.router, prefix="/api")
app.include_router(chat.router, prefix="/api")
app.include_router(health.router, prefix="/api")
app.include_router(knowledge.router, prefix="/api")
app.include_router(upload.router, prefix="/api")
app.include_router(settings_router.router, prefix="/api")


@app.get("/api")
def api_root() -> dict:
    """API 元信息。"""
    return {
        "app": settings.app_name,
        "provider": settings.provider,
        "model": settings.model,
        "rag_enabled": settings.rag_enabled,
        "lanhu_mcp_enabled": settings.lanhu_mcp_enabled,
        "endpoints": [
            "POST   /api/conversations",
            "GET    /api/conversations",
            "GET    /api/conversations/{id}",
            "PATCH  /api/conversations/{id}",
            "DELETE /api/conversations/{id}",
            "POST /api/chat",
            "GET  /api/health/llm",
            "GET  /api/health/db",
            "POST /api/upload",
            "GET  /api/upload/{id}",
            "POST /api/knowledge",
            "GET  /api/knowledge",
            "GET  /api/settings",
            "PUT  /api/settings",
            "POST /api/chat/{message_id}/stop",
        ],
    }


# 挂载前端静态目录（放在最后，确保 /api 路由优先匹配，不被静态挂载吞掉）
_static_dir = PROJECT_ROOT / "static"
if _static_dir.is_dir():
    app.mount("/", StaticFiles(directory=str(_static_dir), html=True), name="static")
