# -*- coding: utf-8 -*-
# @Time    : 2026/09/02
# @Author  : xuhaoo
# @File    : files.py
# @Software: PyCharm
"""附件文件处理工具（零依赖纯标准库）。

职责：
- 判断文件是否为「可抽取文本」类型（按扩展名白名单 + 小文件尝试解码）
- 抽取文本（截断到上限，避免 token 爆炸）
- 读写上传元数据（<id>.json），供 chat 路由按 id 取回文本注入模型上下文
- 生成给模型看的附件内容块
"""

from __future__ import annotations

import json
import re
from pathlib import Path

# 可按文本抽取并喂给模型的扩展名白名单
TEXT_EXT = {
    "txt", "md", "markdown", "csv", "log", "tsv", "json", "jsonl",
    "yaml", "yml", "toml", "ini", "cfg", "conf", "env",
    "py", "js", "ts", "jsx", "tsx", "java", "c", "cpp", "cc", "h", "hpp",
    "go", "rs", "rb", "php", "swift", "kt", "scala", "pl", "lua", "sh",
    "bat", "ps1", "sql", "xml", "html", "htm", "css", "tex", "r", "vim",
    "gitignore", "dockerfile", "properties", "gradle", "lock",
}

# 抽取文本时单个附件最大字符数（约 50k 中文字，足够模型理解，又不爆 token）
MAX_TEXT_CHARS = 50_000

# 非打印字符比例阈值：超过则判定为二进制
_BINARY_RATIO = 0.30


def _ext(name: str) -> str:
    return Path(name).suffix.lower().lstrip(".")


def is_text_filename(name: str) -> bool:
    """按扩展名判断是否为可抽取文本类型。"""
    return _ext(name) in TEXT_EXT


def extract_text(path: Path, max_chars: int = MAX_TEXT_CHARS) -> str:
    """尝试从文件中抽取 UTF-8 文本，失败返回空串。

    对白名单扩展名或较小文件尝试解码；若解码出的非打印字符比例过高，
    视作二进制，返回空串（由调用方标记为 is_text=False）。
    """
    try:
        raw = path.read_bytes()
    except OSError:
        return ""
    if not raw:
        return ""

    # 白名单扩展名直接按 UTF-8 读取（替换错误字符，保证不崩）
    if is_text_filename(path.name):
        text = raw.decode("utf-8", errors="replace")
    else:
        # 非白名单：仅在小文件且能干净解码时视为文本
        if len(raw) > 1_000_000:
            return ""
        try:
            sample = raw.decode("utf-8")
        except UnicodeDecodeError:
            return ""
        if _looks_binary(sample):
            return ""
        text = sample

    if len(text) > max_chars:
        text = text[:max_chars] + "\n…（内容过长已截断）"
    return text


def _looks_binary(text: str) -> bool:
    """粗略判断文本是否实为二进制（大量不可打印字符）。"""
    if not text:
        return False
    non_printable = len(re.findall(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", text))
    return (non_printable / len(text)) > _BINARY_RATIO


def meta_path(upload_dir: Path, file_id: str) -> Path:
    return upload_dir / f"{file_id}.json"


def read_upload_meta(upload_dir: Path, file_id: str) -> dict | None:
    """读取上传元数据；不存在或解析失败返回 None。"""
    p = meta_path(upload_dir, file_id)
    try:
        with p.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def attachment_block(meta: dict) -> str:
    """把一条附件元数据拼成给模型看的内容块。

    文本附件：直接贴内容；非文本附件：仅记录文件名与大小，提示模型无法直接读取。
    """
    name = meta.get("filename", "未命名文件")
    if meta.get("is_text") and meta.get("text"):
        return f"[附件：{name}]\n{meta['text']}"
    size = meta.get("size", 0)
    return f"[附件：{name}]（模型暂无法直接读取该类型文件的内容，仅记录文件名，大小 {size} 字节）"


def build_attachment_context(metas: list[dict]) -> str:
    """将多条附件拼成追加到用户消息末尾的上下文块。"""
    blocks = [attachment_block(m) for m in metas if m]
    return "\n\n".join(blocks)
