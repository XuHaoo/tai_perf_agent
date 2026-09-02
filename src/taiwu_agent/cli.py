# -*- coding: utf-8 -*-
# @Time    : 2026/09/02
# @Author  : xuhaoo
# @File    : cli.py
# @Software: PyCharm
"""命令行入口。

用法：
  taiwu serve --port 8080          # 启动 Web 服务（默认 0.0.0.0:8080）
  taiwu check                       # 检查阿里云百炼模型是否可用
  taiwu init-db                     # 建表（MySQL 会自动 CREATE DATABASE）
"""

from __future__ import annotations

import socket

import typer

from taiwu_agent.config import get_settings
from taiwu_agent.core.llm.client import LLMClient

app = typer.Typer(help="taiwu_perf_agent 命令行工具")


def _lan_ips() -> list[str]:
    """获取本机可用于局域网访问的 IPv4 地址（不含回环）。

    优先通过 UDP「伪连接」让路由表选出出口网卡 IP（不发真实数据包，
    离线也可用）；再用 gethostbyname_ex 兜底枚举所有本机 IP。
    """
    ips: list[str] = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))  # 不会真正发包，仅用于选路
            ips.append(s.getsockname()[0])
        finally:
            s.close()
    except Exception:
        pass
    try:
        for ip in socket.gethostbyname_ex(socket.gethostname())[2]:
            if ip not in ips and ip != "127.0.0.1":
                ips.append(ip)
    except Exception:
        pass
    return [ip for ip in ips if ip]


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host", help="监听地址（0.0.0.0 允许局域网/他人访问）"),
    port: int = typer.Option(8080, "--port", "-p", help="监听端口"),
    reload: bool = typer.Option(False, "--reload", help="开发热重载"),
) -> None:
    """启动 Web 服务（uvicorn）。"""
    import uvicorn

    name = get_settings().app_name
    typer.echo("✅ " + name + " 已启动")
    typer.echo("   本机访问:        http://127.0.0.1:" + str(port))
    if host in ("0.0.0.0", ""):
        for ip in _lan_ips():
            typer.echo("   他人/局域网访问:  http://" + ip + ":" + str(port))
        typer.echo("   （监听 0.0.0.0:" + str(port) + "，请确保防火墙放行该端口）")
    else:
        typer.echo("   监听 " + host + ":" + str(port) + "（非 0.0.0.0，仅本机可访问）")
    uvicorn.run("taiwu_agent.api.app:app", host=host, port=port, reload=reload)


@app.command()
def check() -> None:
    """检查阿里云百炼模型是否可用。"""
    ok, model, err = LLMClient().health_check()
    if ok:
        typer.echo(f"✅ 可用  provider={get_settings().provider}  model={model}")
    else:
        typer.echo(f"❌ 不可用  {err}")
        raise typer.Exit(code=1)


@app.command()
def init_db() -> None:
    """创建数据库表（MySQL 会自动建库，无需手动 CREATE DATABASE）。"""
    from taiwu_agent.db.session import init_db as _init

    _init()
    typer.echo("✅ 数据库表已就绪")


if __name__ == "__main__":
    app()
