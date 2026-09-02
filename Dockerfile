# taiwu_perf_agent 应用镜像
# 设计要点：应用按「源码运行」部署（PROJECT_ROOT 依赖源码位置），故用 editable 安装，
# 代码留在 /app/src，PROJECT_ROOT 解析为 /app，前端静态目录 /app/static 才能被找到。
# 蓝湖 MCP：同容器打包（lanhu-mcp/ + Chromium），client.py 跨平台启动；
#   Windows 走 cmd /c run-stdio.bat（仓库 venv），Linux 容器内用 python 直跑 lanhu_mcp_server.py。

# 基础镜像可参数化：默认 docker.io 官方；国内构建可在 compose 用
#   build.args.PYTHON_BASE=docker.m.daocloud.io/library/python:3.12-slim
# 或 docker build --build-arg PYTHON_BASE=... 避免 docker.io 拉取受阻。
ARG PYTHON_BASE=python:3.12-slim
FROM ${PYTHON_BASE}

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MCP_TRANSPORT=stdio

# 先拷贝依赖描述与源码，安装依赖 + 以 editable 方式注册包（指向 /app/src）
# 国内构建用清华 PyPI 源加速；如直连 PyPI 可去掉 -i 参数。
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e . -i https://pypi.tuna.tsinghua.edu.cn/simple

# ===== 通用 MCP 工具服务器（容器内直接调用，对话 LLM 自动发现）=====
# 安装 Node.js（供 npx 拉起 filesystem/sequential-thinking/fetch/firecrawl/bruno/postman/jmeter 等 stdio MCP server）
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates xz-utils \
    && rm -rf /var/lib/apt/lists/*
# 注意：必须用真实存在的 Node LTS 版本（如 22.11.0）。
# 自定义运行时版本号（如 22.22.2）在镜像源上不存在会 404。
# 注意：npmmirror/nodejs.org 的 Node 包命名用 x64/arm64（与 Node 官方一致），
# 而 dpkg 架构是 amd64/arm64，需做映射，否则拼出 linux-amd64 会 404。
RUN set -eux; \
    arch=$(dpkg --print-architecture); \
    case "$arch" in \
        amd64) node_arch=x64 ;; \
        arm64) node_arch=arm64 ;; \
        *) node_arch="$arch" ;; \
    esac; \
    node_ver=22.11.0; \
    curl -fsSL "https://cdn.npmmirror.com/binaries/node/v${node_ver}/node-v${node_ver}-linux-${node_arch}.tar.xz" -o /tmp/node.tar.xz; \
    tar -xJf /tmp/node.tar.xz -C /usr/local --strip-components=1; \
    rm -f /tmp/node.tar.xz; \
    node -v; npm -v

# 预装 7 个通用 MCP server 到 /app/node_modules（npx --no-install 复用，运行时免联网下载）
RUN set -eux; \
    npm config set registry https://registry.npmmirror.com; \
    npm install --no-audit --no-fund --prefix /app \
        @modelcontextprotocol/server-filesystem \
        @modelcontextprotocol/server-sequential-thinking \
        @mokei/mcp-fetch \
        firecrawl-mcp \
        bruno-mcp-server \
        postman-mcp-server \
        @chenyingxian/jmeter-mcp; \
    npm config delete registry || true

ENV PATH="/app/node_modules/.bin:${PATH}"

# 蓝湖 MCP：装依赖 + Chromium（playwright）。--with-deps 自动 apt 安装浏览器系统库。
# 国内加速：apt 源换清华、Chromium 走 npmmirror；如海外构建可去掉这两项。
COPY lanhu-mcp ./lanhu-mcp
RUN pip install --no-cache-dir -r lanhu-mcp/requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple \
    && (sed -i 's|deb.debian.org|mirrors.tuna.tsinghua.edu.cn|g; s|security.debian.org|mirrors.tuna.tsinghua.edu.cn|g' /etc/apt/sources.list.d/debian.sources 2>/dev/null; \
        sed -i 's|deb.debian.org|mirrors.tuna.tsinghua.edu.cn|g; s|security.debian.org|mirrors.tuna.tsinghua.edu.cn|g' /etc/apt/sources.list 2>/dev/null; true) \
    && PLAYWRIGHT_DOWNLOAD_HOST=https://cdn.npmmirror.com/binaries/playwright playwright install --with-deps chromium

# 前端静态资源（前端单页 + vendor）
COPY static ./static

# 运行时上传目录（compose 用 named volume 持久化；此处仅占位）
RUN mkdir -p data/uploads

EXPOSE 8080

# 直接从源码启动（PYTHONPATH 由 editable .pth 注入指向 /app/src）
CMD ["python", "-m", "taiwu_agent.cli", "serve", "--port", "8080"]
