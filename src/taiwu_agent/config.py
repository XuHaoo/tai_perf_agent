# -*- coding: utf-8 -*-
# @Time    : 2026/09/02
# @Author  : xuhaoo
# @File    : config.py
# @Software: PyCharm
"""应用配置 — 基于 pydantic-settings，从 .env 注入。

纯阿里云百炼（DashScope，OpenAI 兼容）模板：
  - 聊天与 embedding 均走百炼兼容端点，无需本地模型。
  - 多模型故障转移通过 BAILIAN_MODEL 逗号分隔实现（首个为默认）。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from urllib.parse import quote_plus

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# 项目根目录（src/ 的上一级）
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """全局配置，从 .env 文件读取。"""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ===== 应用 =====
    app_name: str = "taiwu_perf_agent"
    app_env: str = "dev"
    app_debug: bool = True
    log_level: str = "INFO"

    # ===== 数据库 =====
    # 优先使用 DATABASE_URL 完整连接串（测试可用 sqlite:///./test.db）；
    # 留空时由 DB_HOST/PORT/USER/PASSWORD/NAME 拼接成 MySQL 8 连接串。
    database_url: str = Field("", description="完整数据库连接串，设置后优先于 DB_* 拆分配置")
    db_host: str = "localhost"
    db_port: int = 3306
    db_user: str = "root"
    db_password: str = ""
    db_name: str = "taiwu"

    # ===== 阿里云百炼（DashScope，OpenAI 兼容）=====
    bailian_api_key: str = ""
    bailian_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    # 默认模型；支持逗号分隔配置多个（首个为默认，调用失败按顺序故障转移）
    bailian_model: str = "qwen3.7-plus"

    # ===== 调用参数 =====
    llm_timeout: int = 120
    llm_max_retries: int = 1
    llm_temperature: float = 0.7
    # 拼上下文时取最近 N 条历史消息
    llm_context_messages: int = 20

    # ===== RAG 语义检索（可选，默认关闭）=====
    # 仅当 RAG_ENABLED=true 时启用检索增强；关闭时聊天完全走最近 N 条历史上下文。
    rag_enabled: bool = False
    # embedding 模型（留空则复用聊天默认模型，如百炼 text-embedding-v2/v3）
    embedding_model: str = ""
    # 每次检索返回的相似片段数
    vector_top_k: int = 3
    # 知识分区（不同业务可隔离知识库）
    rag_scope: str = "default"

    prompts_dir: str = "data/prompts"

    # ===== 附件上传 =====
    # 上传文件落盘目录（相对 PROJECT_ROOT，或绝对路径）
    upload_dir: str = "data/uploads"
    # 单文件大小上限（MB），超限拒绝
    max_upload_size_mb: int = 20

    # ===== 向量库（Qdrant）=====
    # 服务器模式（生产/Docker 推荐）：设置 QDRANT_URL 或 QDRANT_HOST/PORT 即连接独立 Qdrant 服务。
    qdrant_url: str = ""          # 例: http://qdrant:6333 或 http://localhost:6333
    qdrant_host: str = ""         # 仅未设 QDRANT_URL 时生效，例: qdrant
    qdrant_port: int = 6333
    qdrant_api_key: str = ""      # 启用鉴权时填写；默认空（无鉴权）
    # 本地嵌入模式（开发/测试回退）：未配置服务器时使用，落盘到 QDRANT_DIR，无需另起服务。
    qdrant_dir: str = "data/qdrant"

    # ===== 蓝湖 MCP 工具（可选，默认关闭）=====
    # 启用后，聊天中提及蓝湖链接/关键字或显式 use_lanhu=true 时，
    # 服务会拉起 lanhu-mcp（stdio）并让模型按需调用其工具（解析链接/取需求/取设计等）。
    lanhu_mcp_enabled: bool = False
    # lanhu-mcp 的 stdio 启动脚本（相对项目根，或绝对路径）
    lanhu_mcp_script: str = "lanhu-mcp/run-stdio.bat"
    lanhu_mcp_user_name: str = ""
    lanhu_mcp_user_role: str = "Developer"
    # 单次工具调用超时（秒）
    lanhu_mcp_timeout: float = 120.0
    # 蓝湖抽取默认温度（低于通用 0.7，提升需求整理确定性与详尽度；请求可覆盖）
    lanhu_temperature: float = 0.3

    # ===== 通用 MCP 工具（容器内直接调用，不依赖外部连接器）=====
    # 主开关：true 时对话 LLM 可自动发现并调用下列通用 MCP 工具
    # （filesystem / sequential-thinking / fetch / firecrawl / bruno / postman / jmeter）。
    # 这些 server 由 taiwu 进程在容器内以 stdio 拉起（镜像已预装对应 npm 包）。
    mcp_enabled: bool = False
    mcp_filesystem_enabled: bool = True
    mcp_sequential_thinking_enabled: bool = True
    mcp_fetch_enabled: bool = True
    mcp_firecrawl_enabled: bool = True
    mcp_bruno_enabled: bool = True
    mcp_postman_enabled: bool = True
    mcp_jmeter_enabled: bool = True
    # filesystem 允许访问的根目录（逗号分隔）；容器内默认 /app,/data,/tmp
    mcp_allow_dirs: str = "/app,/data,/tmp"
    # 下列服务所需密钥（留空则该服务自动跳过：postman/firecrawl 缺密钥无法启动）
    firecrawl_api_key: str = ""
    postman_api_key: str = ""
    jmeter_home: str = ""

    # ===== 欢迎语（后台可自定义，空会话时展示）=====
    # 默认欢迎语；仅后台可改（PUT /api/settings 接口或 .env），写入数据库 settings 表覆盖，无需重启服务。前端不暴露编辑入口。
    welcome_message: str = (
        "👋 你好，我是助手机器人。\n\n"
        "你可以直接向我提问，或点击 📎 上传文件让我分析。\n"
        "需要我结合知识库回答时，可在输入框下方勾选「启用 RAG 检索增强」。"
    )

    @model_validator(mode="after")
    def _build_database_url(self) -> "Settings":
        """DATABASE_URL 为空时用 DB_* 拆分字段拼接 MySQL 8 连接串（密码做 URL 编码）。"""
        if not self.database_url:
            pwd = quote_plus(self.db_password)
            self.database_url = (
                f"mysql+pymysql://{self.db_user}:{pwd}"
                f"@{self.db_host}:{self.db_port}/{self.db_name}?charset=utf8mb4"
            )
        return self

    # ------------------------------------------------------------------ #
    #  百炼（DashScope）端点 / 密钥 / 模型
    # ------------------------------------------------------------------ #
    @property
    def provider(self) -> str:
        """当前 LLM 提供方（纯百炼模板固定为 bailian）。"""
        return "bailian"

    @property
    def base_url(self) -> str:
        """OpenAI 兼容聊天端点。"""
        return self.bailian_base_url

    @property
    def api_key(self) -> str:
        """百炼 API Key。"""
        return self.bailian_api_key

    @property
    def model_list(self) -> list[str]:
        """可用模型列表（BAILIAN_MODEL 逗号分隔，首个为默认）。"""
        return [m.strip() for m in self.bailian_model.split(",") if m.strip()]

    @property
    def model(self) -> str:
        """默认模型。"""
        lst = self.model_list
        return lst[0] if lst else ""

    # ------------------------------------------------------------------ #
    #  Embedding 端点（默认复用聊天同端；RAG 开启时向量化用）
    # ------------------------------------------------------------------ #
    @property
    def embedding_base_url(self) -> str:
        """embedding 端点 URL（与聊天同端）。"""
        return self.bailian_base_url

    @property
    def embedding_api_key(self) -> str:
        """embedding 端点 API Key（与聊天同端）。"""
        return self.bailian_api_key

    @property
    def embedding_active_model(self) -> str:
        """实际使用的 embedding 模型；留空则复用聊天默认模型。"""
        return self.embedding_model or self.model

    @property
    def prompts_path(self) -> Path:
        """提示词模板目录的绝对路径。"""
        p = Path(self.prompts_dir)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def upload_path(self) -> Path:
        """上传文件落盘目录的绝对路径。"""
        p = Path(self.upload_dir)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def qdrant_path(self) -> Path:
        """Qdrant 向量库落盘目录的绝对路径（仅本地嵌入模式使用）。"""
        p = Path(self.qdrant_dir)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def qdrant_server_configured(self) -> bool:
        """是否配置了 Qdrant 服务器模式（设置了 QDRANT_URL 或 QDRANT_HOST）。"""
        return bool(self.qdrant_url or self.qdrant_host)

    @property
    def lanhu_mcp_script_path(self) -> Path:
        """lanhu-mcp 启动脚本的绝对路径。"""
        p = Path(self.lanhu_mcp_script)
        return p if p.is_absolute() else PROJECT_ROOT / p


@lru_cache
def get_settings() -> Settings:
    """获取全局配置单例。"""
    return Settings()
