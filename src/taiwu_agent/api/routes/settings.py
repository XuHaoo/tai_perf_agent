# -*- coding: utf-8 -*-
# @Time    : 2026/09/02
# @Author  : xuhaoo
# @File    : settings.py
# @Software: PyCharm
"""全局设置路由：

  - GET  /api/settings   读取设置（欢迎语等；库内值优先，否则回退 .env 默认）—— 前端只读，用于空会话展示欢迎语
  - PUT  /api/settings   更新设置（后台配置入口：写入 settings 表，无需重启；前端不暴露编辑 UI）
"""

from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from taiwu_agent.config import get_settings
from taiwu_agent.db.models import Setting
from taiwu_agent.db.session import get_db

router = APIRouter()

WELCOME_KEY = "welcome_message"


class SettingsOut(BaseModel):
    """当前生效的设置。"""

    welcome_message: str


class SettingsUpdate(BaseModel):
    """更新设置（字段可单独提供；全空视为无操作，返回当前值）。"""

    welcome_message: str | None = None


def _read_welcome(db: Session) -> str:
    """读取欢迎语：库内 settings 表优先，缺省回退到 config 默认值。"""
    row = db.execute(select(Setting).where(Setting.key == WELCOME_KEY)).scalars().first()
    if row is not None:
        return row.value
    return get_settings().welcome_message


@router.get("/settings", response_model=SettingsOut)
def get_settings_endpoint(db: Session = Depends(get_db)) -> SettingsOut:
    """读取当前设置（欢迎语等）。"""
    return SettingsOut(welcome_message=_read_welcome(db))


@router.put("/settings", response_model=SettingsOut)
def update_settings(body: SettingsUpdate, db: Session = Depends(get_db)) -> SettingsOut:
    """更新设置（运行期可改，写入数据库 settings 表，覆盖 .env 默认值）。"""
    if body.welcome_message is None:
        # 未提供任何字段：无操作，返回当前值
        return SettingsOut(welcome_message=_read_welcome(db))
    row = db.execute(select(Setting).where(Setting.key == WELCOME_KEY)).scalars().first()
    if row is None:
        row = Setting(key=WELCOME_KEY, value=body.welcome_message)
        db.add(row)
    else:
        row.value = body.welcome_message
    db.commit()
    db.refresh(row)
    return SettingsOut(welcome_message=row.value)
