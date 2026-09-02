# taiwu_perf_agent

轻量级 Web 聊天助手：浏览器打开即可与阿里云百炼（DashScope，OpenAI 兼容）模型对话，支持多会话、MySQL 8 持久化、可选 RAG 检索增强、附件上传，以及可选的通用 MCP 工具调用与蓝湖（Lanhu）设计协作工具。

> 本项目已做隐私清理：**不含有任何密钥、内网 IP、个人路径或聊天记录**。所有敏感配置均通过 `.env` 注入（`.env` 已 gitignore，见 `.env.example`）。

## 功能特性

- **多模型对话**：聊天与 embedding 均走百炼兼容端点；支持逗号分隔配置多个模型，调用失败时自动按顺序故障转移。
- **多会话 + 持久化**：会话/消息存 MySQL 8（SQLAlchemy 2.0），刷新或切换会话不丢失。
- **流式输出 + 手动停止/重新生成**：后台线程独立生成、增量落库；前端支持「停止」与「重新回答」。
- **可选 RAG**：接入向量库（Qdrant）做语义检索增强（默认关闭）。
- **附件上传**：文本/表格类附件抽取后随上下文一并送给模型。
- **可选通用 MCP 工具**：对话 LLM 可自动发现并调用 filesystem / sequential-thinking / fetch / firecrawl / bruno / postman / jmeter（由应用进程在容器内以 stdio 直拉，无需本机连接器）。
- **可选蓝湖 MCP**：聊天中提及蓝湖链接/关键字时，拉起 lanhu-mcp 解析需求/设计（需自行准备 lanhu-mcp 与登录 Cookie）。

## 架构

```
浏览器 (static/index.html)
   │  HTTP 流式 + JSON
   ▼
FastAPI 应用 (uvicorn)
   ├─ 对话路由（流式生成 / 停止 / 重新回答）
   ├─ MySQL 持久化 (SQLAlchemy)
   ├─ LLM 客户端（百炼 OpenAI 兼容，多模型故障转移）
   ├─ 可选 RAG（Qdrant 向量检索）
   └─ 可选 MCP 管理器（通用 MCP + 蓝湖 MCP，stdio 直拉）
```

技术栈：Python 3.12 + FastAPI + Uvicorn + MySQL 8 + 前端原生单页（无构建步骤）。

## 快速开始

### 方式一：Docker（推荐）

```bash
# 1) 准备配置
cp .env.example .env
# 编辑 .env，至少填 BAILIAN_API_KEY

# 2) 仅启动应用（mysql/qdrant 已在宿主机以容器常驻时）
docker compose up -d --build

# 或一条命令拉起全套（app + mysql + qdrant）
docker compose -f docker-compose.full.yml up -d --build
```

应用默认监听 `http://localhost:8080`。

### 方式二：本地运行

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
cp .env.example .env          # 填 BAILIAN_API_KEY
taiwu init-db                 # 建库建表（MySQL 需先就绪）
taiwu serve --port 8080       # 启动；浏览器打开 http://localhost:8080
```

校验：`taiwu check` 可测试百炼模型连通性。

## 配置说明（`.env`）

所有密钥/连接信息通过 `.env` 提供，参考 `.env.example`（已脱敏，不含真实值）：

| 配置 | 说明 |
|---|---|
| `BAILIAN_API_KEY` | 百炼 API Key（必填） |
| `BAILIAN_BASE_URL` / `BAILIAN_MODEL` | 兼容端点与模型（逗号分隔多模型故障转移） |
| `DB_*` / `DATABASE_URL` | MySQL 连接（Docker 内用服务名 `mysql`） |
| `QDRANT_URL` / `QDRANT_DIR` | 向量库（服务器模式 / 本地嵌入模式） |
| `RAG_ENABLED` / `EMBEDDING_MODEL` | 可选 RAG 开关 |
| `MCP_ENABLED` + 各 server 密钥 | 可选通用 MCP 工具 |
| `LANHU_MCP_ENABLED` + `LANHU_COOKIE` | 可选蓝湖 MCP（需自行准备 lanhu-mcp） |

> 生产部署务必修改所有默认密码，并限制 `.env` 文件权限。

## 可选能力

- **通用 MCP 工具**：在 `docker-compose*.yml` 设置 `MCP_ENABLED=true` 并填对应密钥（缺密钥的服务会自动跳过）。应用进程以 stdio 直拉 `npx` 启动各 MCP server，不依赖任何本机连接器。
- **蓝湖 MCP**：需自行将 `lanhu-mcp` 放到项目内并填 `LANHU_COOKIE`（详见其官方仓库）。镜像构建时可一并打包。
- **diagram-design 技能**：第三方图表生成技能，默认不随仓库分发；如需启用请自行放置到 `vendor/diagram-design` 并按需接入。

## 隐私说明

本仓库**不含任何密钥、内网地址、个人用户名或聊天数据**：

- `.env`、`lanhu-mcp/.env`、`.workbuddy/` 均 gitignore；
- `data/`（聊天记录/知识库/上传附件）、`vendor/`、`lanhu-mcp/data/` 均不入库；
- 源码与示例配置中的 IP/密码均为 `localhost` / 占位符。

## 许可证

详见仓库 LICENSE（如需开源请补充）。
