# -*- coding: utf-8 -*-
# @Time    : 2026/09/02
# @Author  : xuhaoo
# @File    : test_mcp_tools.py
# @Software: PyCharm
"""通用 MCP 工具循环（ReAct）的单元校验：不依赖真实 MCP server 或模型联网。"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import taiwu_agent.api.routes.chat as chat_route


class _Msg:
    def __init__(self, content, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


def _tc(name, args, tid="call_1"):
    tc = MagicMock()
    tc.id = tid
    tc.function.name = name
    tc.function.arguments = args
    return tc


def _req():
    req = MagicMock()
    req.model = None
    req.max_tokens = None
    req.temperature = None
    return req


def test_mcp_tools_disabled_when_switch_off(monkeypatch):
    monkeypatch.setattr(chat_route, "_settings", SimpleNamespace(mcp_enabled=False))
    assert chat_route._mcp_tools() == []


def test_mcp_tool_loop_no_tools_first_round(monkeypatch):
    # 模型首轮即判断无需工具 → 直接以返回内容作答（不二次调用模型）
    fake_client = MagicMock()
    fake_client.chat_with_tools.return_value = _Msg("直接回答", None)
    monkeypatch.setattr(chat_route, "_client", fake_client)

    gen = chat_route._run_mcp_tool_loop(
        [{"role": "user", "content": "hi"}], [], _req()
    )
    assert list(gen) == ["直接回答"]
    fake_client.chat_stream.assert_not_called()


def test_mcp_tool_loop_executes_tool(monkeypatch):
    # 第一轮返工具调用 → 执行并回填 → 第二轮返回最终答案（经 chat_stream 流式）
    state = {"n": 0}

    def chat_with_tools(messages, **kw):
        state["n"] += 1
        if state["n"] == 1:
            return _Msg("", [_tc("filesystem__read_file", '{"path":"/x"}')])
        return _Msg("已读取文件", None)

    fake_client = MagicMock()
    fake_client.chat_with_tools.side_effect = chat_with_tools
    fake_client.chat_stream.return_value = iter(["已读取文件"])
    monkeypatch.setattr(chat_route, "_client", fake_client)

    manager = MagicMock()
    manager.call_tool.return_value = "文件内容"
    monkeypatch.setattr(chat_route, "get_manager", lambda: manager)

    tools = [
        {
            "type": "function",
            "function": {"name": "filesystem__read_file", "description": "", "parameters": {}},
        }
    ]
    gen = chat_route._run_mcp_tool_loop(
        [{"role": "user", "content": "读/x"}], tools, _req()
    )
    assert list(gen) == ["已读取文件"]
    manager.call_tool.assert_called_once_with("filesystem__read_file", {"path": "/x"})
    # 首轮决策 + 末轮流式，共 1 次 chat_with_tools 调用（决策）+ 1 次 chat_stream（汇总）
    assert state["n"] == 2
