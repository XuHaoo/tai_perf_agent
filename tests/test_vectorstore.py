# -*- coding: utf-8 -*-
# @Time    : 2026/09/02
# @Author  : xuhaoo
# @File    : test_vectorstore.py
# @Software: PyCharm
"""Qdrant 向量库单测：不依赖 Web 栈，直接验证写入 / 检索 / 隔离过滤。

使用确定性假向量（同值向量互为最近邻），聚焦检索与 payload 过滤逻辑。
"""

from __future__ import annotations

import tempfile

from taiwu_agent.core.vectorstore import Chunk, QdrantVectorStore


def _vec(seed: float, dim: int = 8) -> list[float]:
    """确定性假向量：全部元素相同，便于控制最近邻关系。"""
    return [seed] * dim


def _new_store() -> QdrantVectorStore:
    return QdrantVectorStore(path=tempfile.mkdtemp(prefix="vs_"))


def test_add_and_retrieve_basic():
    store = _new_store()
    assert store.count("default") == 0
    store.add_chunks(
        [Chunk(text="公共知识 A", scope="default"), Chunk(text="公共知识 B", scope="default")],
        [_vec(1.0), _vec(2.0)],
    )
    assert store.count("default") == 2
    # 空库不存在时检索安全返回 []
    # 用最接近 A 的向量查询，应取回 A（可能含 B，按相似度排序）
    res = store.retrieve(_vec(1.0), scope="default", top_k=5)
    assert "公共知识 A" in res


def test_scope_isolation():
    store = _new_store()
    store.add_chunks(
        [Chunk(text="scope-X 内容", scope="x"), Chunk(text="scope-Y 内容", scope="y")],
        [_vec(1.0), _vec(1.0)],
    )
    # 跨 scope 查询不应串台
    assert store.retrieve(_vec(1.0), scope="x", top_k=5) == ["scope-X 内容"]
    assert store.retrieve(_vec(1.0), scope="y", top_k=5) == ["scope-Y 内容"]
    # 不存在的 scope 返回空
    assert store.retrieve(_vec(1.0), scope="z", top_k=5) == []


def test_user_id_isolation():
    store = _new_store()
    store.add_chunks(
        [
            Chunk(text="全局公开", scope="default", user_id=""),
            Chunk(text="用户1私有", scope="default", user_id="u1"),
            Chunk(text="用户2私有", scope="default", user_id="u2"),
        ],
        [_vec(5.0), _vec(5.0), _vec(5.0)],
    )
    # 不传 user_id：检索 scope 内全部，应包含全局与两者私有
    all_res = store.retrieve(_vec(5.0), scope="default", top_k=10)
    assert len(all_res) == 3

    # 传 user_id=u1：仅返回该用户片段，排除全局与其他用户
    u1 = store.retrieve(_vec(5.0), scope="default", top_k=10, user_id="u1")
    assert u1 == ["用户1私有"]

    # 传 user_id=u2
    u2 = store.retrieve(_vec(5.0), scope="default", top_k=10, user_id="u2")
    assert u2 == ["用户2私有"]


def test_retrieve_on_empty_collection_returns_empty():
    store = _new_store()
    # 集合尚未创建，不应抛错
    assert store.retrieve(_vec(1.0), scope="default", top_k=3) == []
