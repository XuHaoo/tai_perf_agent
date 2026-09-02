# -*- coding: utf-8 -*-
# @Time    : 2026/09/02
# @Author  : xuhaoo
# @File    : conftest.py
# @Software: PyCharm
"""pytest 全局配置。

在导入任何项目模块前设置 DATABASE_URL=sqlite，使测试无需真实 MySQL 即可跑通；
每个测试用例清空表，保证相互独立。
"""

import os
import tempfile

# 必须在 import 项目模块之前设置，否则 get_settings() 缓存的是 MySQL URL
os.environ["DATABASE_URL"] = "sqlite:///./test_taiwu.db"
# 向量库测试用临时目录（避免污染项目 data/qdrant，且进程内隔离）
os.environ["QDRANT_PATH"] = tempfile.mkdtemp(prefix="taiwu_qdrant_")

import pytest
from fastapi.testclient import TestClient

from taiwu_agent.db.models import Base
from taiwu_agent.db.session import get_engine
from taiwu_agent.api.app import app


@pytest.fixture
def client():
    """提供 TestClient，并为每个用例重置数据库表。"""
    engine = get_engine()
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    with TestClient(app) as c:
        yield c
