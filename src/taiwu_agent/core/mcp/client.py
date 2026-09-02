# -*- coding: utf-8 -*-
# @Time    : 2026/09/02
# @Author  : xuhaoo
# @File    : client.py
# @Software: PyCharm
"""轻量 MCP stdio 客户端（同步）。

本模块不依赖官方 mcp 异步 SDK：MCP 的 stdio 传输本质是「按行分隔的 JSON-RPC 2.0」，
直接用子进程 + 管道即可驱动任意 stdio 型 MCP server（如项目内的 lanhu-mcp）。

仅实现本项目所需最小子集：
  initialize -> notifications/initialized -> tools/list / tools/call

设计约束（见需求）：
  - 同步实现，兼容现有 chat 路由的同步流式代码风格；
  - 单例连接复用（同一 server 进程），避免每次对话都冷启动浏览器；
  - 失败安全：连接/调用异常向上抛出或由调用方降级处理，绝不静默吞掉导致卡死。
"""

from __future__ import annotations

import json
import logging
import os
import platform
import subprocess
import sys
import threading
from typing import Any

from taiwu_agent.config import get_settings

logger = logging.getLogger("taiwu_agent.mcp")


class MCPStdioClient:
    """同步 MCP stdio 客户端：一次连接驱动一个 server 子进程。"""

    def __init__(
        self,
        command: list[str],
        env: dict[str, str] | None = None,
        timeout: float = 120.0,
    ) -> None:
        self._command = command
        self._env = env
        self._timeout = timeout
        self._proc: subprocess.Popen | None = None
        self._req_id = 0
        self._lock = threading.Lock()
        self._tools: list[dict[str, Any]] | None = None

    # ------------------------------------------------------------------ #
    #  生命周期
    # ------------------------------------------------------------------ #
    def connect(self) -> None:
        """启动子进程并完成 MCP 握手。"""
        if self._proc is not None:
            return
        self._proc = subprocess.Popen(
            self._command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            # 关键：浏览器类工具（如蓝湖）会向 stderr 大量输出；若用 PIPE 且父进程不读取，
            # Windows 管道缓冲区打满会导致子进程阻塞写、进而卡死整个请求。直接丢弃服务端日志，
            # 启动/调用失败仍会通过 stdout 的 JSON-RPC 正常暴露。
            stderr=subprocess.DEVNULL,
            # 关键修复：Windows 上 text=True 会按系统 locale(cp936/GBK) 解码子进程 stdout，
            # 而蓝湖 server 输出 UTF-8 中文 JSON，含 GBK 非法字节即抛 UnicodeDecodeError。
            # 故用二进制模式：写入显式 encode('utf-8')，读取显式 decode('utf-8', errors='replace')。
            bufsize=0,
            env=self._env,
        )
        result = self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "taiwu_perf_agent", "version": "0.1.0"},
            },
        )
        if not result:
            self.close()
            raise RuntimeError("MCP initialize 失败（服务端未返回结果）")
        # 通知服务端已进入就绪状态（无需响应）
        self._notify("notifications/initialized")

    # ------------------------------------------------------------------ #
    #  JSON-RPC 收发
    # ------------------------------------------------------------------ #
    def _rpc(self, method: str, params: dict | None) -> dict | None:
        """发送请求并同步等待匹配 id 的响应。"""
        with self._lock:
            self._req_id += 1
            rid = self._req_id
            msg = {"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}}
            assert self._proc is not None and self._proc.stdin is not None
            self._proc.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
            self._proc.stdin.flush()
            while True:
                raw = self._proc.stdout.readline()
                if not raw:
                    raise RuntimeError("MCP 连接中断（服务端进程已退出）")
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    # 忽略服务端可能打印的非 JSON 日志行
                    continue
                if obj.get("id") == rid:
                    if "error" in obj:
                        raise RuntimeError(f"MCP 调用错误: {obj['error']}")
                    return obj.get("result")

    def _notify(self, method: str, params: dict | None = None) -> None:
        """发送通知（无需响应）。"""
        with self._lock:
            assert self._proc is not None and self._proc.stdin is not None
            self._proc.stdin.write(
                (json.dumps({"jsonrpc": "2.0", "method": method, "params": params or {}}) + "\n").encode("utf-8")
            )
            self._proc.stdin.flush()

    # ------------------------------------------------------------------ #
    #  工具接口
    # ------------------------------------------------------------------ #
    def list_tools(self) -> list[dict[str, Any]]:
        """列出服务端工具（带缓存）。"""
        if self._tools is None:
            res = self._rpc("tools/list", {})
            self._tools = res.get("tools", []) if res else []
        return self._tools

    def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """调用工具并返回拼接后的文本内容。

        MCP 工具结果由若干 content 块组成（通常为 text）；本方法提取文本块合并返回，
        非文本块以 JSON 兜底。isError 时记录告警但不抛错（交由上层决定如何展示）。
        """
        res = self._rpc("tools/call", {"name": name, "arguments": arguments})
        if not res:
            return ""
        parts: list[str] = []
        for item in res.get("content", []):
            if item.get("type") == "text":
                parts.append(item.get("text", ""))
            else:
                parts.append(json.dumps(item, ensure_ascii=False))
        if res.get("isError"):
            logger.warning("MCP 工具 %s 返回错误: %s", name, "".join(parts))
        return "\n".join(parts)

    # ------------------------------------------------------------------ #
    def close(self) -> None:
        """终止子进程并释放资源。"""
        if self._proc is None:
            return
        try:
            if self._proc.stdin:
                self._proc.stdin.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self._proc.terminate()
        except Exception:  # noqa: BLE001
            pass
        try:
            self._proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            try:
                self._proc.kill()
            except Exception:  # noqa: BLE001
                pass
        self._proc = None


# ---------------------------------------------------------------------- #
#  单例管理：供 chat 路由按需懒加载（仅当 LANHU_MCP_ENABLED=true）
# ---------------------------------------------------------------------- #
_lanhu_client: MCPStdioClient | None = None
_lanhu_client_err: str | None = None


def get_lanhu_client() -> MCPStdioClient | None:
    """返回 lanhu-mcp 单例；未启用或启动失败时返回 None（由调用方降级）。

    失败结果会被缓存（置 _lanhu_client_err），避免每次对话都重试冷启动浏览器。
    如需重试，调用 close_lanhu_client() 复位。
    """
    global _lanhu_client, _lanhu_client_err
    if _lanhu_client is not None or _lanhu_client_err is not None:
        return _lanhu_client

    settings = get_settings()
    if not settings.lanhu_mcp_enabled:
        _lanhu_client_err = "disabled"
        return None

    try:
        env = dict(os.environ)
        env["LANHU_USER_NAME"] = settings.lanhu_mcp_user_name
        env["LANHU_USER_ROLE"] = settings.lanhu_mcp_user_role
        env["MCP_TRANSPORT"] = "stdio"
        if platform.system() == "Windows":
            # Windows：仓库自带 venv 的 run-stdio.bat
            cmd = ["cmd", "/c", str(settings.lanhu_mcp_script_path)]
        else:
            # Linux 容器：用镜像 python 直跑 lanhu_mcp_server.py（与 run-stdio.bat 同目录）
            server_py = settings.lanhu_mcp_script_path.parent / "lanhu_mcp_server.py"
            if not server_py.exists():
                raise RuntimeError(f"lanhu_mcp_server.py 不存在: {server_py}")
            cmd = [sys.executable, str(server_py)]
        client = MCPStdioClient(cmd, env=env, timeout=settings.lanhu_mcp_timeout)
        client.connect()
        _lanhu_client = client
        logger.info("lanhu-mcp 已连接，工具数=%d", len(client.list_tools()))
        return client
    except Exception as e:  # noqa: BLE001
        logger.warning("lanhu-mcp 启动失败: %s", e)
        _lanhu_client_err = str(e)
        return None


def close_lanhu_client() -> None:
    """关闭并复位 lanhu-mcp 单例（用于应用关闭时回收子进程）。"""
    global _lanhu_client, _lanhu_client_err
    if _lanhu_client is not None:
        try:
            _lanhu_client.close()
        except Exception:  # noqa: BLE001
            pass
    _lanhu_client = None
    _lanhu_client_err = None
