# -*- coding: utf-8 -*-
# @Time    : 2026/09/02
# @Author  : xuhaoo
# @File    : test_lanhu_mcp.py
# @Software: PyCharm
"""蓝湖 MCP 集成测试。

覆盖三部分：
  1) MCP 工具 schema → OpenAI function 定义转换（纯函数）；
  2) MCPStdioClient 的 call_tool / list_tools 文本解析（用假 _rpc，不启真进程）；
  3) chat 路由：显式开启但未启用 → 503；启用后用假 client 跑通「决策→执行→流式」两阶段循环。

LLM 客户端与 lanhu-mcp 子进程均为假实现，无需真实百炼 / 网络 / 浏览器。
"""

from __future__ import annotations

import taiwu_agent.api.routes.chat as chat_route


# --------------------------------------------------------------------------- #
#  1) schema 转换
# --------------------------------------------------------------------------- #
def test_lanhu_tools_to_openai():
    from taiwu_agent.core.llm.tools_lanhu import lanhu_tools_to_openai

    tools = [
        {
            "name": "lanhu_get_pages",
            "description": "获取蓝湖页面列表",
            "inputSchema": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        }
    ]
    out = lanhu_tools_to_openai(tools)
    assert out[0]["type"] == "function"
    assert out[0]["function"]["name"] == "lanhu_get_pages"
    assert out[0]["function"]["description"] == "获取蓝湖页面列表"
    assert out[0]["function"]["parameters"]["properties"]["url"]["type"] == "string"


def test_looks_like_lanhu():
    from taiwu_agent.core.llm.tools_lanhu import looks_like_lanhu

    assert looks_like_lanhu("看下这个 https://lanhuapp.com/link/abc")
    assert looks_like_lanhu("分析蓝湖需求文档")
    assert looks_like_lanhu("lanhu invite")
    assert not looks_like_lanhu("今天天气不错")


# --------------------------------------------------------------------------- #
#  2) MCPStdioClient 文本解析（假 _rpc）
# --------------------------------------------------------------------------- #
def test_mcp_client_call_tool_parses_text():
    from taiwu_agent.core.mcp.client import MCPStdioClient

    c = MCPStdioClient(["echo", "noop"])

    def fake_rpc(method, params):
        assert method == "tools/call"
        assert params["name"] == "lanhu_say"
        return {
            "content": [
                {"type": "text", "text": "hello"},
                {"type": "text", "text": "world"},
            ],
            "isError": False,
        }

    c._rpc = fake_rpc
    out = c.call_tool("lanhu_say", {"text": "hi"})
    assert out == "hello\nworld"


def test_mcp_client_list_tools_caches():
    from taiwu_agent.core.mcp.client import MCPStdioClient

    c = MCPStdioClient(["echo", "noop"])
    calls = {"n": 0}

    def fake_rpc(method, params):
        calls["n"] += 1
        if method == "tools/list":
            return {"tools": [{"name": "a", "description": "d", "inputSchema": {"type": "object"}}]}
        return {}

    c._rpc = fake_rpc
    assert c.list_tools()[0]["name"] == "a"
    # 第二次应走缓存，不再调用 tools/list
    assert c.list_tools()[0]["name"] == "a"
    assert calls["n"] == 1


# --------------------------------------------------------------------------- #
#  3) chat 路由集成
# --------------------------------------------------------------------------- #
def test_chat_use_lanhu_disabled_returns_503(client, monkeypatch):
    """显式 use_lanhu=true 但服务端未启用 → 明确 503（与 RAG 一致）。"""
    # 显式模拟「服务端未启用」场景（真实 .env 可能为 true，故这里强制 False）
    monkeypatch.setattr(chat_route._settings, "lanhu_mcp_enabled", False)
    cid = client.post("/api/conversations", json={}).json()["id"]
    r = client.post(
        "/api/chat",
        json={"conversation_id": cid, "content": "分析蓝湖需求链接", "use_lanhu": True},
    )
    assert r.status_code == 503
    assert "蓝湖" in r.json()["detail"]


def test_chat_lanhu_tool_loop_runs(client, monkeypatch):
    """启用 lanhu + 假 client + 假 LLM：跑通「决策→执行工具→流式汇总」。"""
    # 启用
    monkeypatch.setattr(chat_route._settings, "lanhu_mcp_enabled", True)

    # 假「工具调用决策」：返回会让模型去调 lanhu_say 的 tool_calls
    class _Fn:
        name = "lanhu_say"
        arguments = '{"text": "请分析"}'

    class _TC:
        id = "call_1"
        function = _Fn()

    class _Msg:
        content = None
        tool_calls = [_TC()]

    def fake_decision(messages, **kw):
        chat_route._client.last_model = "mock-model"
        return _Msg()

    monkeypatch.setattr(chat_route._client, "chat_with_tools", fake_decision)

    # 假 lanhu-mcp 单例
    class _FakeLanhu:
        def list_tools(self):
            return [{"name": "lanhu_say", "description": "留言", "inputSchema": {"type": "object"}}]

        def call_tool(self, name, args):
            return "工具结果：已读取蓝湖内容"

    monkeypatch.setattr(chat_route, "get_lanhu_client", lambda: _FakeLanhu())

    # 假最终流式回答
    def fake_stream(messages, **kw):
        chat_route._client.last_model = "mock-model"
        yield "基于蓝湖工具结果："
        yield "报销流程如下"

    monkeypatch.setattr(chat_route._client, "chat_stream", fake_stream)

    cid = client.post("/api/conversations", json={}).json()["id"]
    r = client.post(
        "/api/chat",
        json={
            "conversation_id": cid,
            "content": "分析这个蓝湖链接 https://lanhuapp.com/link/abc",
            "use_lanhu": True,
        },
    )
    assert r.status_code == 200
    assert "基于蓝湖工具结果" in r.text
