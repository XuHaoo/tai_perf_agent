# -*- coding: utf-8 -*-
# @Time    : 2026/09/02
# @Author  : xuhaoo
# @File    : servers.py
# @Software: PyCharm
"""通用 MCP 服务器清单（容器内直接调用，不依赖外部连接器）。

这些 server 由 taiwu 应用进程在容器内以 stdio 方式拉起，对话 LLM 可自动发现并调用其工具
（filesystem 读文件 / sequential-thinking 推理 / fetch 抓网页 / firecrawl 抓取 / bruno 跑接口 /
postman 调接口 / jmeter 压测）。

启动命令按平台生成：
  - Linux 容器：``npx --no-install <pkg>``（镜像已在 /app/node_modules 预装，运行时免联网下载）
  - Windows 本地：``npx -y <pkg>``（带 npm_config_cache 绕开默认缓存 EPERM）
"""

from __future__ import annotations

import platform
from dataclasses import dataclass, field

from taiwu_agent.config import get_settings

# Windows 本机 npx 路径（从 PATH 解析）与可写缓存（绕开默认缓存 EPERM）
_NODE_WIN_NPX = "npx.cmd"
_NODE_WIN_CACHE = ".mcp-npm-cache"


@dataclass
class MCPServerSpec:
    """单个通用 MCP server 的启动规格。"""

    name: str
    package: str
    args: list[str] = field(default_factory=list)
    env_extra: dict[str, str] = field(default_factory=dict)
    # 需要密钥才能启动（无密钥则跳过，避免启动即崩）；值为 env 名
    require_key_env: str | None = None


def _platform_command(package: str, args: list[str]) -> list[str]:
    """按平台生成 stdio 启动命令。"""
    if platform.system() == "Windows":
        return [_NODE_WIN_NPX, "-y", package, *args]
    # Linux 容器：本地预装，--no-install 禁止联网，直接复用镜像内包
    return ["npx", "--no-install", package, *args]


def build_specs() -> list[MCPServerSpec]:
    """依据当前配置构造 7 个通用 MCP server 规格。

    密钥类 server（postman/firecrawl）在缺少密钥时由 manager 跳过，这里只负责组装 env。
    """
    s = get_settings()
    allow_dirs = [d.strip() for d in (s.mcp_allow_dirs or "/app,/data,/tmp").split(",") if d.strip()]

    return [
        MCPServerSpec(
            name="filesystem",
            package="@modelcontextprotocol/server-filesystem",
            args=allow_dirs,  # filesystem 第一个参数为允许访问的根目录列表
        ),
        MCPServerSpec(
            name="sequential_thinking",
            package="@modelcontextprotocol/server-sequential-thinking",
        ),
        MCPServerSpec(
            name="fetch",
            package="@mokei/mcp-fetch",
        ),
        MCPServerSpec(
            name="firecrawl",
            package="firecrawl-mcp",
            env_extra={"FIRECRAWL_API_KEY": s.firecrawl_api_key},
            require_key_env="FIRECRAWL_API_KEY",
        ),
        MCPServerSpec(
            name="bruno",
            package="bruno-mcp-server",
        ),
        MCPServerSpec(
            name="postman",
            package="postman-mcp-server",
            env_extra={"POSTMAN_API_KEY": s.postman_api_key},
            require_key_env="POSTMAN_API_KEY",
        ),
        MCPServerSpec(
            name="jmeter",
            package="@chenyingxian/jmeter-mcp",
            env_extra={"JMETER_HOME": s.jmeter_home},
        ),
    ]
