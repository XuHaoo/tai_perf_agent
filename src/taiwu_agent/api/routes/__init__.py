# -*- coding: utf-8 -*-
# @Time    : 2026/09/02
# @Author  : xuhaoo
# @File    : __init__.py
# @Software: PyCharm
"""API 路由包。"""

from taiwu_agent.api.routes import chat, conversations, health, knowledge, upload

__all__ = ["chat", "conversations", "health", "knowledge", "upload"]
