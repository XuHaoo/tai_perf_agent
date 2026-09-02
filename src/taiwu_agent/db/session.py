# -*- coding: utf-8 -*-
# @Time    : 2026/09/02
# @Author  : xuhaoo
# @File    : session.py
# @Software: PyCharm
"""数据库会话管理（SQLAlchemy 2.0 同步引擎）。

- 生产：MySQL 8（mysql+pymysql）
- 测试：通过 DATABASE_URL=sqlite:///... 覆盖，无需真实 MySQL
引擎延迟创建，确保测试在 import 前设置 DATABASE_URL 即可生效。
"""

from __future__ import annotations

import re

from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.schema import CreateColumn

from taiwu_agent.config import get_settings
from taiwu_agent.db.models import Base, ConversationMessage

_engine = None
_SessionLocal: sessionmaker | None = None


def get_engine():
    """获取（延迟创建并缓存）数据库引擎。"""
    global _engine, _SessionLocal
    if _engine is None:
        settings = get_settings()
        _engine = create_engine(
            settings.database_url,
            future=True,
            pool_pre_ping=True,
            connect_args=(
                {"check_same_thread": False}
                if settings.database_url.startswith("sqlite")
                else {}
            ),
        )
        _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False, future=True)
    return _engine


def make_session() -> Session:
    """创建一个新的数据库会话。"""
    return Session(get_engine(), expire_on_commit=False)


def get_db():
    """FastAPI 依赖：提供请求级会话并在结束时关闭。"""
    db = make_session()
    try:
        yield db
    finally:
        db.close()


def ensure_database() -> None:
    """MySQL 专用：若目标数据库不存在则自动创建（一键启动免手动建库）。

    仅对 mysql:// 类 URL 生效；sqlite 或其他引擎直接跳过。
    """
    settings = get_settings()
    url = settings.database_url
    if not url.startswith("mysql"):
        return

    m = re.match(r"^(mysql\+[a-z]+://[^/]+/)([^?/]+)(.*)$", url)
    if not m:
        return
    base = m.group(1)            # 去掉库名，连到 server 级
    db_name = m.group(2)
    srv = create_engine(base, pool_pre_ping=True, future=True)
    try:
        with srv.connect() as conn:
            conn.execute(
                text(f"CREATE DATABASE IF NOT EXISTS `{db_name}` CHARACTER SET utf8mb4")
            )
        print(f"[db] 已确保数据库存在: {db_name}")
    finally:
        srv.dispose()


def ensure_columns(engine) -> None:
    """对已存在的表补齐模型中新增的列。

    ``Base.metadata.create_all()`` 只会创建「不存在的表」，不会给已存在的表
    ALTER 新增列。本项目迭代中给 ``conversation_messages`` 之类旧表加过字段，
    若只靠 create_all，真实库里会缺列、查询时抛 1054 (Unknown column)。

    这里用 inspector 对比模型列与库内列，对缺失列执行 ALTER TABLE ADD COLUMN。
    SQLite / MySQL 通用；逐列容错（单列出错只告警，不影响其它列与启动）。
    """
    inspector = inspect(engine)
    for table_name, table in Base.metadata.tables.items():
        if not inspector.has_table(table_name):
            continue
        existing = {c["name"] for c in inspector.get_columns(table_name)}
        for col in table.columns:
            if col.name in existing:
                continue
            ddl = str(CreateColumn(col).compile(dialect=engine.dialect))
            try:
                with engine.begin() as conn:
                    conn.execute(text(f"ALTER TABLE `{table_name}` ADD COLUMN {ddl}"))
                print(f"[db] 已补齐列: {table_name}.{col.name}")
            except Exception as e:  # noqa: BLE001
                print(f"[db] 补齐列失败（已跳过）: {table_name}.{col.name} -> {e}")


def init_db() -> None:
    """创建所有表，并补齐已存在表缺失的列。MySQL 会先确保数据库存在。"""
    ensure_database()           # 生产：自动 CREATE DATABASE（若不存在）
    engine = get_engine()        # 确保引擎已初始化
    Base.metadata.create_all(bind=engine)
    ensure_columns(engine)       # 关键：旧表补列，避免 Unknown column 报错
    reap_orphaned_pending()      # 启动清理：上轮进程残留的 pending 助手消息标记中断，避免前端轮询卡死


def reap_orphaned_pending() -> None:
    """把历史遗留的 pending 助手消息标记为 error（服务重启/崩溃后，后台生成线程已不存在）。

    这些消息若仍是 pending，前端刷新后会一直轮询等待一个永远不会到来的完成信号，故重启时统一收尾。
    """
    try:
        db = make_session()
        try:
            rows = (
                db.execute(
                    select(ConversationMessage)
                    .where(ConversationMessage.role == "assistant", ConversationMessage.status == "pending")
                )
                .scalars()
                .all()
            )
            for m in rows:
                m.status = "error"
                m.error = "服务重启，生成已中断（可重新回答）"
            if rows:
                db.commit()
                print(f"[db] 已收尾 {len(rows)} 条遗留 pending 消息")
        finally:
            db.close()
    except Exception as e:  # noqa: BLE001
        print(f"[db] 收尾 pending 消息失败（可忽略）: {e}")


def ping_db() -> tuple[bool, str | None]:
    """探测数据库连通性（SELECT 1）。

    Returns
    -------
    (ok, error) : ok=True 表示连通；否则 error 为可读的错误描述。
    该函数永不抛异常，便于健康检查时安全调用。
    """
    try:
        db = make_session()
        try:
            db.execute(text("SELECT 1"))
        finally:
            db.close()
        return True, None
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"
