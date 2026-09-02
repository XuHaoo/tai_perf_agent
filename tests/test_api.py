# -*- coding: utf-8 -*-
# @Time    : 2026/09/02
# @Author  : xuhaoo
# @File    : test_api.py
# @Software: PyCharm
"""端到端接口测试：覆盖新建会话、连续对话、历史持久化、模型挂掉返回 503。

LLM 客户端在测试中用 monkeypatch 替换为本地假实现，无需真实百炼 / 网络。
"""

from __future__ import annotations

import re
import time

import taiwu_agent.api.routes.chat as chat_route
import taiwu_agent.api.routes.health as health_route
import taiwu_agent.api.routes.knowledge as knowledge_route


def _strip_aid(text: str) -> str:
    """去掉流式首包中的助手消息 id 注释（<!--aid:N-->），仅用于断言正文内容。"""
    return re.sub(r"<!--aid:\d+-->\s*", "", text)


# --------------------------------------------------------------------------- #
#  LLM 客户端假实现
# --------------------------------------------------------------------------- #
def _patch_stream_success(monkeypatch, chunks, model="mock-model"):
    def fake_stream(messages, **kw):
        chat_route._client.last_model = model

        def gen():
            for c in chunks:
                yield c

        return gen()

    monkeypatch.setattr(chat_route._client, "chat_stream", fake_stream)


def _patch_stream_fail(monkeypatch):
    def fake_stream(messages, **kw):
        raise RuntimeError("会话不可用，无法连接模型（已尝试: deepseek-coder-v2-lite-instruct）。最后错误: Connection error")

    monkeypatch.setattr(chat_route._client, "chat_stream", fake_stream)


def _patch_health(monkeypatch, ok: bool):
    def fake_health():
        return (ok, "mock-model", "" if ok else "连接失败")

    monkeypatch.setattr(health_route._client, "health_check", fake_health)


# --------------------------------------------------------------------------- #
#  测试
# --------------------------------------------------------------------------- #
def test_create_and_list_conversation(client):
    r = client.post("/api/conversations", json={})
    assert r.status_code == 201, r.text
    cid = r.json()["id"]
    assert isinstance(cid, int)

    lst = client.get("/api/conversations").json()
    assert any(c["id"] == cid for c in lst)


def test_chat_persists_and_streams(client, monkeypatch):
    cid = client.post("/api/conversations", json={}).json()["id"]
    _patch_stream_success(monkeypatch, ["你好", "，", "我是助手"])

    r = client.post("/api/chat", json={"conversation_id": cid, "content": "hi"})
    assert r.status_code == 200, r.text
    assert _strip_aid(r.text) == "你好，我是助手"

    # 历史应已落库：user + assistant 各一条，且 assistant 内容完整、status=success
    detail = client.get(f"/api/conversations/{cid}").json()
    assert len(detail["messages"]) == 2
    assert detail["messages"][0]["role"] == "user"
    assert detail["messages"][0]["content"] == "hi"
    assert detail["messages"][0]["status"] == "success"
    assert detail["messages"][1]["role"] == "assistant"
    assert detail["messages"][1]["content"] == "你好，我是助手"
    assert detail["messages"][1]["status"] == "success"
    assert detail["messages"][1]["model"] == "mock-model"


def test_history_persists_after_refresh(client, monkeypatch):
    """模拟「刷新后历史还在」：用全新 client 视角重新拉取，数据来自服务端。"""
    cid = client.post("/api/conversations", json={}).json()["id"]
    _patch_stream_success(monkeypatch, ["第一条回复"])
    client.post("/api/chat", json={"conversation_id": cid, "content": "问题一"})

    # 重新拉取（等价於刷新页面后再打开该会话）
    detail = client.get(f"/api/conversations/{cid}").json()
    contents = [m["content"] for m in detail["messages"]]
    assert "问题一" in contents
    assert "第一条回复" in contents


def test_continuous_dialogue(client, monkeypatch):
    cid = client.post("/api/conversations", json={}).json()["id"]
    _patch_stream_success(monkeypatch, ["回复A"])
    client.post("/api/chat", json={"conversation_id": cid, "content": "问题一"})
    _patch_stream_success(monkeypatch, ["回复B"])
    r = client.post("/api/chat", json={"conversation_id": cid, "content": "问题二"})
    assert r.status_code == 200

    detail = client.get(f"/api/conversations/{cid}").json()
    # 连续两轮：2 条 user + 2 条 assistant，按时间正序
    roles = [m["role"] for m in detail["messages"]]
    assert roles == ["user", "assistant", "user", "assistant"]
    assert [m["content"] for m in detail["messages"]] == [
        "问题一", "回复A", "问题二", "回复B",
    ]


def test_chat_model_down_returns_503(client, monkeypatch):
    cid = client.post("/api/conversations", json={}).json()["id"]
    _patch_stream_fail(monkeypatch)

    r = client.post("/api/chat", json={"conversation_id": cid, "content": "hi"})
    assert r.status_code == 503, r.text
    assert r.json()["detail"] == "会话不可用，无法连接模型"

    # 失败也应落库：user 成功，assistant 标记 error（不做规则降级）
    detail = client.get(f"/api/conversations/{cid}").json()
    assert detail["messages"][0]["role"] == "user"
    assert detail["messages"][0]["status"] == "success"
    assert detail["messages"][1]["role"] == "assistant"
    assert detail["messages"][1]["status"] == "error"
    assert detail["messages"][1]["error"]


def test_chat_unknown_conversation_404(client, monkeypatch):
    _patch_stream_success(monkeypatch, ["x"])
    r = client.post("/api/chat", json={"conversation_id": 99999, "content": "hi"})
    assert r.status_code == 404


def test_regenerate_reuses_same_message_id(client, monkeypatch):
    """重新回答必须复用同一 assistant 消息 id（不新建），且内容被新回答覆盖、消息数不变。"""
    cid = client.post("/api/conversations", json={}).json()["id"]
    _patch_stream_success(monkeypatch, ["回复A"])
    client.post("/api/chat", json={"conversation_id": cid, "content": "问题一"})

    before = client.get(f"/api/conversations/{cid}").json()["messages"]
    assert [m["role"] for m in before] == ["user", "assistant"]
    aid = before[1]["id"]
    assert before[1]["content"] == "回复A"

    # 重新回答：复用上一条 user 消息，覆盖该 assistant
    _patch_stream_success(monkeypatch, ["回复B"])
    r = client.post(
        "/api/chat",
        json={"conversation_id": cid, "content": "问题一", "regenerate_assistant_id": aid},
    )
    assert r.status_code == 200, r.text

    after = client.get(f"/api/conversations/{cid}").json()["messages"]
    # 消息数不变（不再新建 assistant），且该 id 的内容被新回答覆盖
    assert [m["role"] for m in after] == ["user", "assistant"]
    assert after[1]["id"] == aid
    assert after[1]["content"] == "回复B"
    assert after[1]["status"] == "success"


def test_health_llm(client, monkeypatch):
    _patch_health(monkeypatch, ok=True)
    r = client.get("/api/health/llm")
    assert r.status_code == 200
    assert r.json()["ok"] is True


# --------------------------------------------------------------------------- #
#  RAG 语义检索（默认关闭；开启后检索增强、失败降级）
# --------------------------------------------------------------------------- #
def _fake_embed(text: str) -> list[float]:
    """确定性假向量：按字符哈希分桶，便于中文共享字命中（仅测试用）。"""
    vec = [0.0] * 16
    for ch in text:
        vec[ord(ch) % 16] += 1.0
    return vec


def _enable_rag(monkeypatch):
    """开启 RAG 并用确定性假向量替换两端的 embedding 客户端。"""
    monkeypatch.setattr(chat_route._settings, "rag_enabled", True)
    monkeypatch.setattr(knowledge_route._settings, "rag_enabled", True)
    monkeypatch.setattr(chat_route._embedding_client, "embed", _fake_embed)
    monkeypatch.setattr(knowledge_route._embedding_client, "embed", _fake_embed)


def test_knowledge_disabled_returns_503(client):
    """默认 RAG_ENABLED=false：知识写入/列举接口应返回 503「未启用」。"""
    r = client.post("/api/knowledge", data={"text": "随便写点知识"})
    assert r.status_code == 503
    assert r.json()["detail"] == "未启用"
    r2 = client.get("/api/knowledge")
    assert r2.status_code == 503
    assert r2.json()["detail"] == "未启用"


def test_rag_disabled_chat_identical_to_baseline(client, monkeypatch):
    """RAG 关闭时聊天链路与基线一致（不触发任何向量化）。"""
    cid = client.post("/api/conversations", json={}).json()["id"]
    _patch_stream_success(monkeypatch, ["基线回复"])
    r = client.post("/api/chat", json={"conversation_id": cid, "content": "你好"})
    assert r.status_code == 200
    assert _strip_aid(r.text) == "基线回复"
    # 历史应正常落库
    detail = client.get(f"/api/conversations/{cid}").json()
    assert [m["content"] for m in detail["messages"]] == ["你好", "基线回复"]


def test_rag_enabled_cites_knowledge(client, monkeypatch):
    """开启 RAG 并导入知识后，相关问题上下文中应包含知识片段。"""
    _enable_rag(monkeypatch)
    # 导入一条知识
    fact = "太吾绘卷是一款武侠 RPG 游戏，由螺舟工作室开发。"
    r = client.post("/api/knowledge", data={"text": fact})
    assert r.status_code == 200, r.text
    assert r.json()["stored"] >= 1

    captured: dict = {}

    def fake_stream(messages, **kw):
        captured["messages"] = messages
        chat_route._client.last_model = "mock-model"

        def gen():
            yield "据知识库：太吾绘卷由螺舟工作室开发。"

        return gen()

    monkeypatch.setattr(chat_route._client, "chat_stream", fake_stream)

    cid = client.post("/api/conversations", json={}).json()["id"]
    resp = client.post("/api/chat", json={"conversation_id": cid, "content": "太吾绘卷是谁开发的？", "use_rag": True})
    assert resp.status_code == 200

    # 上下文里应出现带知识片段的 system 消息
    sys_msgs = [m for m in captured["messages"] if m["role"] == "system"]
    assert sys_msgs, "应注入 RAG system 消息"
    assert fact in sys_msgs[0]["content"]


def test_rag_embedding_down_degrades_gracefully(client, monkeypatch):
    """embedding 不可用时：聊天不崩，降级为仅历史上下文（不注入知识）。"""
    _enable_rag(monkeypatch)

    def boom(text):
        raise RuntimeError("embedding 不可用：Connection error")

    monkeypatch.setattr(chat_route._embedding_client, "embed", boom)
    monkeypatch.setattr(knowledge_route._embedding_client, "embed", boom)

    captured: dict = {}

    def fake_stream(messages, **kw):
        captured["messages"] = messages
        chat_route._client.last_model = "mock-model"

        def gen():
            yield "降级回复"

        return gen()

    monkeypatch.setattr(chat_route._client, "chat_stream", fake_stream)

    cid = client.post("/api/conversations", json={}).json()["id"]
    resp = client.post("/api/chat", json={"conversation_id": cid, "content": "你好", "use_rag": True})
    # 关键：embedding 挂了但聊天仍 200，不报错、不中断
    assert resp.status_code == 200
    assert _strip_aid(resp.text) == "降级回复"
    # 上下文中不应出现任何 system 知识消息
    assert not any(m["role"] == "system" for m in captured["messages"])


# --------------------------------------------------------------------------- #
#  会话删除 / 重命名
# --------------------------------------------------------------------------- #
def test_rename_conversation(client):
    cid = client.post("/api/conversations", json={}).json()["id"]
    r = client.patch(f"/api/conversations/{cid}", json={"title": "重命名后的标题"})
    assert r.status_code == 200, r.text
    assert r.json()["title"] == "重命名后的标题"

    detail = client.get(f"/api/conversations/{cid}").json()
    assert detail["title"] == "重命名后的标题"


def test_rename_conversation_empty_title_400(client):
    cid = client.post("/api/conversations", json={}).json()["id"]
    r = client.patch(f"/api/conversations/{cid}", json={"title": "   "})
    assert r.status_code == 400


def test_rename_unknown_conversation_404(client):
    r = client.patch("/api/conversations/99999", json={"title": "x"})
    assert r.status_code == 404


def test_delete_conversation_cascades_messages(client, monkeypatch):
    cid = client.post("/api/conversations", json={}).json()["id"]
    _patch_stream_success(monkeypatch, ["回复"])
    client.post("/api/chat", json={"conversation_id": cid, "content": "hi"})
    assert len(client.get(f"/api/conversations/{cid}").json()["messages"]) == 2

    r = client.delete(f"/api/conversations/{cid}")
    assert r.status_code == 204

    # 会话与消息应一并消失
    assert client.get(f"/api/conversations/{cid}").status_code == 404


def test_delete_unknown_conversation_404(client):
    r = client.delete("/api/conversations/99999")
    assert r.status_code == 404


# --------------------------------------------------------------------------- #
#  前端 RAG 勾选（use_rag）门控
# --------------------------------------------------------------------------- #
def test_chat_use_rag_off_is_baseline(client, monkeypatch):
    """不勾选 RAG：即便服务端已启用，也不应触发检索（与基线一致）。"""
    _enable_rag(monkeypatch)
    cid = client.post("/api/conversations", json={}).json()["id"]
    _patch_stream_success(monkeypatch, ["基线回复"])
    r = client.post("/api/chat", json={"conversation_id": cid, "content": "你好", "use_rag": False})
    assert r.status_code == 200
    assert _strip_aid(r.text) == "基线回复"


def test_chat_use_rag_without_server_rag_returns_503(client):
    """勾选 RAG 但服务端 RAG_ENABLED=false（无 embedding 模型）：明确 503 而非静默失败。"""
    # 默认 rag_enabled=False；发送 use_rag=True 应被拒
    cid = client.post("/api/conversations", json={}).json()["id"]
    r = client.post("/api/chat", json={"conversation_id": cid, "content": "你好", "use_rag": True})
    assert r.status_code == 503, r.text
    assert "RAG 未启用" in r.json()["detail"]


# --------------------------------------------------------------------------- #
#  启动自检：数据库连通性探测
# --------------------------------------------------------------------------- #
def test_health_db(client):
    r = client.get("/api/health/db")
    assert r.status_code == 200
    assert "ok" in r.json()


# --------------------------------------------------------------------------- #
#  附件上传 / 下载 / 聊天注入
# --------------------------------------------------------------------------- #
def test_upload_text_file_and_download(client):
    """上传文本附件应返回元数据（is_text=true 且带抽取文本），并能按 id 下载原文。"""
    content = "这是一份测试附件内容：项目计划书。"
    r = client.post(
        "/api/upload",
        files={"file": ("plan.txt", content.encode("utf-8"), "text/plain")},
    )
    assert r.status_code == 200, r.text
    meta = r.json()
    assert meta["filename"] == "plan.txt"
    assert meta["is_text"] is True
    assert content in meta["text"]

    # 下载原文应一致
    dl = client.get(f"/api/upload/{meta['id']}")
    assert dl.status_code == 200
    assert dl.content.decode("utf-8") == content
    assert dl.headers["content-disposition"].find("plan.txt") >= 0


def test_upload_empty_file_400(client):
    r = client.post(
        "/api/upload",
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert r.status_code == 400


def test_download_unknown_attachment_404(client):
    assert client.get("/api/upload/does-not-exist").status_code == 404


def test_chat_injects_attachment_text(client, monkeypatch):
    """聊天携带文本附件时，附件内容应拼进模型上下文（捕获发给 LLM 的 messages）。"""
    up = client.post(
        "/api/upload",
        files={"file": ("note.txt", "附件里的关键事实：地球是圆的。".encode("utf-8"), "text/plain")},
    ).json()
    assert up["is_text"] is True

    captured: dict = {}

    def fake_stream(messages, **kw):
        captured["messages"] = messages
        chat_route._client.last_model = "mock-model"

        def gen():
            yield "已阅读附件。"

        return gen()

    monkeypatch.setattr(chat_route._client, "chat_stream", fake_stream)

    cid = client.post("/api/conversations", json={}).json()["id"]
    r = client.post(
        "/api/chat",
        json={"conversation_id": cid, "content": "总结附件", "attachments": [{"id": up["id"], "filename": "note.txt"}]},
    )
    assert r.status_code == 200
    # 上下文里应出现附件文本
    user_msgs = [m for m in captured["messages"] if m["role"] == "user"]
    assert user_msgs, "应有用户消息"
    assert "地球是圆的" in user_msgs[-1]["content"]

    # 用户消息应持久化附件元数据，且可被详情接口带回
    detail = client.get(f"/api/conversations/{cid}").json()
    um = detail["messages"][0]
    assert um["role"] == "user"
    assert um["attachments"] and um["attachments"][0]["id"] == up["id"]


def test_chat_attachment_not_found_400(client):
    """引用不存在的附件 id 应被拒（400），避免半截状态。"""
    cid = client.post("/api/conversations", json={}).json()["id"]
    r = client.post(
        "/api/chat",
        json={"conversation_id": cid, "content": "hi", "attachments": [{"id": "nope", "filename": "x.txt"}]},
    )
    assert r.status_code == 400


def test_chat_empty_content_with_attachment_allowed(client, monkeypatch):
    """仅附件、无文字也应成功（模型能看到附件内容）。"""
    up = client.post(
        "/api/upload",
        files={"file": ("only.txt", "纯附件无文字输入。".encode("utf-8"), "text/plain")},
    ).json()

    captured: dict = {}

    def fake_stream(messages, **kw):
        captured["messages"] = messages
        chat_route._client.last_model = "mock-model"

        def gen():
            yield "ok"

        return gen()

    monkeypatch.setattr(chat_route._client, "chat_stream", fake_stream)

    cid = client.post("/api/conversations", json={}).json()["id"]
    r = client.post(
        "/api/chat",
        json={"conversation_id": cid, "content": "", "attachments": [{"id": up["id"], "filename": "only.txt"}]},
    )
    assert r.status_code == 200
    assert "纯附件无文字输入" in captured["messages"][-1]["content"]


# --------------------------------------------------------------------------- #
#  欢迎语设置端点（GET 默认 / PUT 持久化覆盖）
# --------------------------------------------------------------------------- #
def test_settings_get_default_and_put_persists(client):
    """GET 返回（含）欢迎语；PUT 写入后再次 GET 应返回更新值（库内持久化覆盖默认）。"""
    r = client.get("/api/settings")
    assert r.status_code == 200
    body = r.json()
    assert "welcome_message" in body

    original = body["welcome_message"]
    r2 = client.put("/api/settings", json={"welcome_message": "自定义欢迎语：你好呀"})
    assert r2.status_code == 200
    assert r2.json()["welcome_message"] == "自定义欢迎语：你好呀"

    # 再次读取应返回刚写入的值（覆盖 .env 默认）
    r3 = client.get("/api/settings")
    assert r3.json()["welcome_message"] == "自定义欢迎语：你好呀"

    # 清理：恢复为原默认值，避免影响其余用例/人工体验
    if original:
        client.put("/api/settings", json={"welcome_message": original})



def test_chat_empty_content_without_attachment_400(client):
    """既无文字又无附件应被拒（400）。"""
    cid = client.post("/api/conversations", json={}).json()["id"]
    r = client.post("/api/chat", json={"conversation_id": cid, "content": ""})
    assert r.status_code == 400


# --------------------------------------------------------------------------- #
#  启动自检：旧表自动补列（避免 Unknown column 报错）
# --------------------------------------------------------------------------- #
def test_ensure_columns_adds_missing_column():
    """模拟「旧表缺列」：ensure_columns 应自动 ALTER 补齐，使其与模型一致。"""
    from sqlalchemy import create_engine, inspect, text

    from taiwu_agent.db.session import ensure_columns

    # 用内存库模拟旧版 conversation_messages（缺 attachments 列）
    eng = create_engine("sqlite:///:memory:")
    with eng.begin() as c:
        c.execute(
            text(
                "CREATE TABLE conversation_messages ("
                "id INTEGER PRIMARY KEY, conversation_id INTEGER, role VARCHAR(32), "
                "content TEXT, model VARCHAR(128), status VARCHAR(32), "
                "error TEXT, created_at DATETIME)"
            )
        )
    assert "attachments" not in [col["name"] for col in inspect(eng).get_columns("conversation_messages")]

    ensure_columns(eng)

    cols = [col["name"] for col in inspect(eng).get_columns("conversation_messages")]
    assert "attachments" in cols, "旧表应被补齐 attachments 列"
    # 补齐后查询不应再报 Unknown column
    with eng.connect() as c:
        rows = c.execute(text("SELECT id, attachments FROM conversation_messages")).fetchall()
    assert rows == []


# --------------------------------------------------------------------------- #
#  生成与连接解耦（Request E）：刷新 / 切换会话不中断，手动停止才终止
# --------------------------------------------------------------------------- #
# 注意：httpx TestClient 会立即消费完整响应体，无法真实模拟「慢客户端中途断开」。
# 故用 monkeypatch 把流式视图改成「发出首包（含 aid）后立即断开」，精准复现
# 浏览器刷新 / 切走会话那一刻的客户端断开；后台生成线程应不受影响继续跑完。
import asyncio


def _patch_stream_slow(monkeypatch, chunks, delay=0.15, model="mock-model"):
    """慢速假流：每个分片 sleep 一下，给「客户端中途断开」留出时间窗口。"""

    def fake_stream(messages, **kw):
        chat_route._client.last_model = model

        def gen():
            for c in chunks:
                time.sleep(delay)
                yield c

        return gen()

    monkeypatch.setattr(chat_route._client, "chat_stream", fake_stream)


def _patch_viewer_disconnect(monkeypatch):
    """把流式视图替换为：发出首包后立即以 CancelledError 结束（模拟客户端断开）。"""

    async def _view(task):
        yield f"<!--aid:{task.assistant_id}-->\n"
        raise asyncio.CancelledError()

    monkeypatch.setattr(chat_route, "_stream_view", _view)


def _latest_pending_assistant_id(cid):
    """读取会话最新一条 pending 的 assistant 消息 id（生成刚开始、尚未收尾时）。"""
    from sqlalchemy import select

    from taiwu_agent.db.models import ConversationMessage
    from taiwu_agent.db.session import make_session

    db = make_session()
    try:
        m = (
            db.execute(
                select(ConversationMessage)
                .where(
                    ConversationMessage.conversation_id == cid,
                    ConversationMessage.role == "assistant",
                    ConversationMessage.status == "pending",
                )
                .order_by(ConversationMessage.id.desc())
            )
            .scalars()
            .first()
        )
        return m.id if m is not None else None
    finally:
        db.close()


def _wait_for_assistant_status(client, cid, wanted, timeout=15.0):
    """轮询会话详情，直到最新一条 assistant 消息进入 wanted 状态之一。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        data = client.get(f"/api/conversations/{cid}").json()
        msgs = data.get("messages", [])
        a = next((m for m in reversed(msgs) if m["role"] == "assistant"), None)
        if a is not None and a["status"] in wanted:
            return a
        time.sleep(0.1)
    return None


def test_disconnect_does_not_interrupt_generation(client, monkeypatch):
    """客户端在首包后断开（模拟刷新 / 切走会话），后台线程仍继续生成至 success 且内容完整。"""
    chunks = ["你好", "，", "世界", "！", "这是", "完整", "回答"]
    _patch_stream_slow(monkeypatch, chunks, delay=0.15)
    _patch_viewer_disconnect(monkeypatch)
    cid = client.post("/api/conversations", json={"title": "t"}).json()["id"]

    # 发出请求后客户端立即「断开」（视图在首包后取消），但请求已启动后台生成线程
    client.send(client.build_request("POST", "/api/chat", json={"conversation_id": cid, "content": "hi"})).close()

    mid = _latest_pending_assistant_id(cid)
    assert mid is not None, "生成应已启动并写入 pending 助手消息"
    # 断开后不应中断：后台生成线程继续，消息最终 success 且内容完整
    a = _wait_for_assistant_status(client, cid, wanted=("success", "error"), timeout=15)
    assert a is not None, "后台生成线程应在客户端断开后仍将消息收尾"
    assert a["status"] == "success"
    assert a["content"] == "".join(chunks)


def test_manual_stop_terminates_generation(client, monkeypatch):
    """手动 POST /stop 终止生成：部分内容被保留为 success（不丢弃、不悬 pending）。"""
    chunks = [f"块{i}" for i in range(20)]
    full = "".join(chunks)
    _patch_stream_slow(monkeypatch, chunks, delay=0.2)
    _patch_viewer_disconnect(monkeypatch)
    cid = client.post("/api/conversations", json={"title": "t"}).json()["id"]

    # 启动生成并模拟客户端立即断开（视图首包后取消）→ 后台线程仍在跑
    client.send(client.build_request("POST", "/api/chat", json={"conversation_id": cid, "content": "hi"})).close()
    mid = _latest_pending_assistant_id(cid)
    assert mid is not None
    # 手动停止（此时后台线程仍在生成）
    resp = client.post(f"/api/chat/{mid}/stop")
    assert resp.status_code == 200 and resp.json()["stopped"] is True
    a = _wait_for_assistant_status(client, cid, wanted=("success",), timeout=15)
    assert a is not None and a["status"] == "success"
    # 应少于完整 20 块（提前终止），但保留已生成的部分（或占位提示），不为空
    assert a["content"] != full
    assert a["content"] != ""


def test_stop_unknown_or_finished_message(client):
    """未知消息停止应返回 404；已完成消息停止返回 stopped=False。"""
    r1 = client.post("/api/chat/999999/stop")
    assert r1.status_code == 404
    # 一条已完成的 assistant 消息（无后台任务）停止应返回 stopped=False
    from taiwu_agent.db.models import ConversationMessage
    from taiwu_agent.db.session import make_session

    cid = client.post("/api/conversations", json={"title": "t"}).json()["id"]
    db = make_session()
    try:
        m = ConversationMessage(conversation_id=cid, role="assistant", content="done", status="success")
        db.add(m)
        db.commit()
        mid = m.id
    finally:
        db.close()
    r2 = client.post(f"/api/chat/{mid}/stop")
    assert r2.status_code == 200 and r2.json()["stopped"] is False

