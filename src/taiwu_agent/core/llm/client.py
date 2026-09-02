# -*- coding: utf-8 -*-
# @Time    : 2026/09/02
# @Author  : xuhaoo
# @File    : client.py
# @Software: PyCharm
"""LLM 客户端 — 封装阿里云百炼（DashScope，OpenAI 兼容）端点。

设计原则：
- 直接调用 openai SDK（不在嵌套线程中执行，避免 uvicorn 下阻塞挂起）
- 模型不可用时直接抛错（公开文案：「会话不可用，无法连接模型」），不静默降级
- 支持多模型 fallback（BAILIAN_MODEL 逗号分隔，首个为默认，失败后依次尝试备选）
"""

from __future__ import annotations

import logging
import time
from typing import Any

from openai import OpenAI

from taiwu_agent.config import Settings, get_settings

logger = logging.getLogger("taiwu_agent.llm")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


class LLMClient:
    """LLM 客户端，指向阿里云百炼 DashScope 的 OpenAI 兼容端点。"""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.last_model: str | None = None
        self._client = OpenAI(
            base_url=self.settings.base_url,
            # 未配置密钥时给占位符，避免模块导入即崩溃；真实调用会鉴权失败，
            # 由 health_check 捕获并作为「模型未就绪」在自检中红字提示。
            api_key=self.settings.api_key or "sk-missing",
            timeout=self.settings.llm_timeout,
        )
        logger.info(
            "LLMClient 初始化: provider=%s base_url=%s model=%s",
            self.settings.provider,
            self.settings.base_url,
            self.settings.model,
        )

    @property
    def model_list(self) -> list[str]:
        """可用模型列表（BAILIAN_MODEL 逗号分隔，首个为默认）。"""
        return self.settings.model_list

    # ------------------------------------------------------------------ #
    #  健康检查：真实推理探测
    # ------------------------------------------------------------------ #
    def health_check(self) -> tuple[bool, str, str]:
        """探测百炼模型是否可用（真实推理，不依赖 models.list）。

        Returns
        -------
        (是否可用, 可用模型, 错误信息)
        """
        models = self.model_list
        if not models:
            return False, "", "未配置模型（请设置 BAILIAN_MODEL）"

        last_err = ""
        for model in models:
            try:
                probe = OpenAI(
                    base_url=self.settings.base_url,
                    api_key=self.settings.api_key or "sk-missing",
                    timeout=10,
                )
                probe.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": "ping"}],
                    max_tokens=1,
                )
                return True, model, ""
            except Exception as e:  # noqa: BLE001
                last_err = f"{type(e).__name__}: {e}"
        return False, "", f"所有模型均不可用（已尝试: {', '.join(models)}）。{last_err}"

    # ------------------------------------------------------------------ #
    #  对外接口
    # ------------------------------------------------------------------ #
    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        model: str | None = None,
    ) -> str:
        """普通对话，返回文本。model 不传则用默认模型（失败依次 fallback）。"""
        return self._call(messages, max_tokens=max_tokens, temperature=temperature, model=model)

    def chat_structured(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = 4096,
        temperature: float | None = None,
        model: str | None = None,
    ) -> str:
        """结构化输出（JSON 模式），返回原始 JSON 文本。"""
        return self._call(
            messages, max_tokens=max_tokens, temperature=temperature, model=model, json_mode=True
        )

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]],
        max_tokens: int | None = None,
        temperature: float | None = None,
        model: str | None = None,
    ):
        """非流式工具调用决策：返回含 tool_calls 的 OpenAI Message 对象。

        用于「先让模型决定调哪个工具 → 执行 → 再让模型汇总」的两阶段模式。
        返回的 message 含 .tool_calls（每个有 id / function.name / function.arguments JSON 字符串）。
        多模型 fallback 与 _call 一致；全部失败抛 RuntimeError。
        """
        temp = temperature if temperature is not None else self.settings.llm_temperature
        candidates = [model] if model else self.model_list
        last_error: str | None = None

        for model_name in candidates:
            try:
                resp = self._client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    tools=tools,
                    temperature=temp,
                    timeout=self.settings.llm_timeout,
                )
                msg = resp.choices[0].message
                self.last_model = model_name
                return msg
            except Exception as e:  # noqa: BLE001
                last_error = f"{type(e).__name__}: {e}"
                logger.warning("工具调用决策失败 model=%s: %s", model_name, last_error)
                continue

        raise RuntimeError(
            f"会话不可用，无法连接模型（已尝试: {', '.join(candidates)}）。"
            f"最后错误: {last_error}"
        )

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        model: str | None = None,
    ):
        """流式对话，逐块 yield 文本片段（生成器）。

        用于前端打字机式渲染，避免回答整段突兀出现。
        多模型 fallback：首个模型开始产出即锁定；全部失败抛 RuntimeError。
        """
        temp = temperature if temperature is not None else self.settings.llm_temperature
        candidates = [model] if model else self.model_list
        last_error: str | None = None

        for model_name in candidates:
            try:
                kwargs: dict[str, Any] = {
                    "model": model_name,
                    "messages": messages,
                    "temperature": temp,
                    "stream": True,
                    "timeout": self.settings.llm_timeout,
                }
                if max_tokens is not None:
                    kwargs["max_tokens"] = max_tokens

                stream = self._client.chat.completions.create(**kwargs)
                yielded = False
                for chunk in stream:
                    delta = chunk.choices[0].delta.content if chunk.choices else None
                    if delta:
                        yielded = True
                        self.last_model = model_name
                        yield delta
                if yielded:
                    return
                last_error = f"模型 {model_name} 返回空内容"
            except Exception as e:  # noqa: BLE001
                last_error = f"{type(e).__name__}: {e}"
                logger.warning("LLM 流式调用失败 model=%s: %s", model_name, last_error)
                continue

        raise RuntimeError(
            f"会话不可用，无法连接模型（已尝试: {', '.join(candidates)}）。"
            f"最后错误: {last_error}"
        )

    # ------------------------------------------------------------------ #
    #  底层调用（多模型 fallback + SDK 自带超时）
    # ------------------------------------------------------------------ #
    def _call(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None,
        temperature: float | None,
        model: str | None,
        json_mode: bool = False,
    ) -> str:
        temp = temperature if temperature is not None else self.settings.llm_temperature
        candidates = [model] if model else self.model_list
        last_error: str | None = None

        for model_name in candidates:
            for attempt in range(1, self.settings.llm_max_retries + 1):
                start = time.time()
                try:
                    kwargs: dict[str, Any] = {
                        "model": model_name,
                        "messages": messages,
                        "temperature": temp,
                        "timeout": self.settings.llm_timeout,
                    }
                    if max_tokens is not None:
                        kwargs["max_tokens"] = max_tokens
                    if json_mode:
                        kwargs["response_format"] = {"type": "json_object"}

                    resp = self._client.chat.completions.create(**kwargs)
                    content = resp.choices[0].message.content or ""
                    latency = int((time.time() - start) * 1000)
                    if not content.strip():
                        raise RuntimeError(f"模型 {model_name} 返回空内容")
                    self.last_model = model_name
                    logger.info("LLM 调用成功 model=%s attempt=%d %dms", model_name, attempt, latency)
                    return content
                except Exception as e:  # noqa: BLE001
                    last_error = f"{type(e).__name__}: {e}"
                    logger.warning(
                        "LLM 调用失败 model=%s attempt=%d/%d: %s",
                        model_name,
                        attempt,
                        self.settings.llm_max_retries,
                        last_error,
                    )
                    if attempt < self.settings.llm_max_retries:
                        time.sleep(2 ** (attempt - 1))

        raise RuntimeError(
            f"会话不可用，无法连接模型（已尝试: {', '.join(candidates)}）。"
            f"最后错误: {last_error}"
        )
