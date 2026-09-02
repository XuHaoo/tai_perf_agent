# -*- coding: utf-8 -*-
# @Time    : 2026/09/02
# @Author  : xuhaoo
# @File    : manager.py
# @Software: PyCharm
"""通用 MCP 管理器：在 taiwu 应用进程内拉起多个 stdio MCP server，并聚合其工具供对话 LLM 调用。

设计要点：
  - 懒加载：仅当某个 server 实际被需要（列工具 / 调工具）时才启动其子进程，且每个 server 单例复用；
  - 失败隔离：单个 server 启动失败仅记录并跳过，不影响其它 server 与基础对话；
  - 工具命名：``<server>__<tool>``，避免跨 server 重名冲突；call_tool 时再拆回 (server, tool)；
  - 复用 MCPStdioClient（同步 JSON-RPC 驱动）与 tools_lanhu.lanhu_tools_to_openai（格式转换）。
"""

from __future__ import annotations

import logging
import os
import platform
import threading
from typing import Any

from taiwu_agent.config import get_settings
from taiwu_agent.core.llm.tools_lanhu import lanhu_tools_to_openai
from taiwu_agent.core.mcp.client import MCPStdioClient
from taiwu_agent.core.mcp.servers import _platform_command, _NODE_WIN_CACHE, build_specs

logger = logging.getLogger("taiwu_agent.mcp_manager")


def _tool_to_openai(server_name: str, tool: dict[str, Any]) -> dict[str, Any]:
    """把单条 MCP 工具转 OpenAI 格式，并以 ``<server>__<tool>`` 命名。"""
    converted = lanhu_tools_to_openai([tool])[0]
    converted["function"]["name"] = f"{server_name}__{tool['name']}"
    return converted


class MCPManager:
    """管理一组通用 MCP stdio server。"""

    def __init__(self) -> None:
        self._servers: dict[str, MCPStdioClient] = {}
        self._failed: dict[str, str] = {}
        self._owner: dict[str, str] = {}  # OpenAI 工具名 -> server 名
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #
    #  规格过滤（受 config 开关约束）
    # ------------------------------------------------------------------ #
    def _enabled_specs(self) -> list:
        s = get_settings()
        if not s.mcp_enabled:
            return []
        out = []
        for spec in build_specs():
            if not getattr(s, f"mcp_{spec.name}_enabled", True):
                continue
            if spec.require_key_env and not spec.env_extra.get(spec.require_key_env):
                logger.info("MCP server %s 跳过：缺少 %s", spec.name, spec.require_key_env)
                continue
            out.append(spec)
        return out

    # ------------------------------------------------------------------ #
    #  生命周期：懒启动单例
    # ------------------------------------------------------------------ #
    def _ensure(self, spec) -> MCPStdioClient | None:
        with self._lock:
            if spec.name in self._servers:
                return self._servers[spec.name]
            if spec.name in self._failed:
                return None

        # 锁外启动，避免慢 server 阻塞其它 server 的初始化
        try:
            env = dict(os.environ)
            env.update(spec.env_extra)
            if platform.system() == "Windows":
                env["npm_config_cache"] = _NODE_WIN_CACHE
            client = MCPStdioClient(
                _platform_command(spec.package, spec.args), env=env, timeout=180.0
            )
            client.connect()
            with self._lock:
                self._servers[spec.name] = client
            logger.info("MCP server %s 已连接，工具数=%d", spec.name, len(client.list_tools()))
            return client
        except Exception as e:  # noqa: BLE001
            logger.warning("MCP server %s 启动失败: %s", spec.name, e)
            with self._lock:
                self._failed[spec.name] = str(e)
            return None

    # ------------------------------------------------------------------ #
    #  工具接口
    # ------------------------------------------------------------------ #
    def list_tools(self) -> list[dict[str, Any]]:
        """聚合所有已启用且成功连接的 server 的工具（OpenAI 格式）。"""
        tools: list[dict[str, Any]] = []
        for spec in self._enabled_specs():
            client = self._ensure(spec)
            if client is None:
                continue
            try:
                for t in client.list_tools():
                    oname = f"{spec.name}__{t['name']}"
                    tools.append(_tool_to_openai(spec.name, t))
                    self._owner[oname] = spec.name
            except Exception as e:  # noqa: BLE001
                logger.warning("MCP server %s 列工具失败: %s", spec.name, e)
        return tools

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """按 ``<server>__<tool>`` 名称路由到对应 server 执行。"""
        server_name, _, tname = tool_name.partition("__")
        client = self._servers.get(server_name)
        if client is None:
            for spec in self._enabled_specs():
                if spec.name == server_name:
                    client = self._ensure(spec)
                    break
        if client is None:
            raise RuntimeError(f"MCP server {server_name} 不可用（未启用或启动失败）")
        return client.call_tool(tname, arguments)

    def status(self) -> dict[str, Any]:
        """返回各 server 的连接状态，供调试端点使用。"""
        out: dict[str, Any] = {}
        for spec in self._enabled_specs():
            if spec.name in self._servers:
                out[spec.name] = {
                    "status": "connected",
                    "tools": len(self._servers[spec.name].list_tools()),
                }
            elif spec.name in self._failed:
                out[spec.name] = {"status": "failed", "error": self._failed[spec.name]}
            else:
                out[spec.name] = {"status": "pending"}
        return out

    def stop_all(self) -> None:
        """关闭所有 server 子进程（应用退出时回收）。"""
        with self._lock:
            for client in self._servers.values():
                try:
                    client.close()
                except Exception:  # noqa: BLE001
                    pass
            self._servers.clear()
            self._failed.clear()
            self._owner.clear()


_manager: MCPManager | None = None
_manager_lock = threading.Lock()


def get_manager() -> MCPManager:
    """返回通用 MCP 管理器单例。"""
    global _manager
    if _manager is None:
        with _manager_lock:
            if _manager is None:
                _manager = MCPManager()
    return _manager
