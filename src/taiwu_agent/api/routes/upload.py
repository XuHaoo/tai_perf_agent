# -*- coding: utf-8 -*-
# @Time    : 2026/09/02
# @Author  : xuhaoo
# @File    : upload.py
# @Software: PyCharm
"""附件上传 / 下载路由：

  - POST /api/upload        multipart 上传单个文件，落盘并返回元数据（含抽取的文本）
  - GET  /api/upload/{id}   按 id 下载原始文件（回复附件气泡的下载链接）

设计（内部使用、零依赖、简单优先）：
- 文件落盘到 settings.upload_path/<uuid>，并写同目录 <uuid>.json 存元数据；
  id 即文件名，省去额外数据库表。
- 文本类文件在上传时即抽取文本（截断到上限），chat 路由按 id 读元数据即可注入模型上下文。
- 不做登录鉴权（与现有会话接口一致）；如后续接入身份认证，上传/下载应一并加 Depends。
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from taiwu_agent.config import get_settings
from taiwu_agent.core import files as file_utils

router = APIRouter()

_settings = get_settings()


def _safe_filename(name: str) -> str:
    """去掉路径分隔符等危险字符，仅保留基名。"""
    base = Path(name or "file").name.strip()
    return base or "file"


@router.post("/upload")
async def upload_file(file: UploadFile = File(...)) -> dict:
    """上传单个附件，返回元数据。

    Returns
    -------
    { id, filename, size, content_type, is_text, text }
    text 仅对文本类文件返回（已截断），其余为 ""。
    """
    # 大小校验：流式读取前先检查 Content-Length 头（不可靠时再读后校验）
    limit = _settings.max_upload_size_mb * 1024 * 1024
    declared = file.size if hasattr(file, "size") and file.size else None
    if declared is not None and declared > limit:
        raise HTTPException(
            status_code=413, detail=f"文件过大（上限 {_settings.max_upload_size_mb} MB）"
        )

    raw = await file.read()
    if len(raw) > limit:
        raise HTTPException(
            status_code=413, detail=f"文件过大（上限 {_settings.max_upload_size_mb} MB）"
        )
    if not raw:
        raise HTTPException(status_code=400, detail="空文件")

    filename = _safe_filename(file.filename)
    file_id = uuid.uuid4().hex
    upload_dir: Path = _settings.upload_path
    upload_dir.mkdir(parents=True, exist_ok=True)

    # 落盘原始文件 + 元数据
    file_path = upload_dir / file_id
    file_path.write_bytes(raw)
    is_text = file_utils.is_text_filename(filename) or bool(
        file_utils.extract_text(file_path)
    )
    text = file_utils.extract_text(file_path) if is_text else ""
    meta = {
        "id": file_id,
        "filename": filename,
        "size": len(raw),
        "content_type": file.content_type or "application/octet-stream",
        "is_text": is_text,
        "text": text,
    }
    (upload_dir / f"{file_id}.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8"
    )

    return meta


@router.get("/upload/{file_id}")
def download_file(file_id: str) -> FileResponse:
    """按 id 下载原始附件。"""
    upload_dir: Path = _settings.upload_path
    meta = file_utils.read_upload_meta(upload_dir, file_id)
    if meta is None:
        raise HTTPException(status_code=404, detail="附件不存在")

    file_path = upload_dir / file_id
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="附件文件已丢失")

    return FileResponse(
        str(file_path),
        filename=meta.get("filename", "file"),
        media_type=meta.get("content_type", "application/octet-stream"),
    )
