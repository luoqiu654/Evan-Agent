"""tools_impl/file_system.py — 普通本地文件读写工具（不做沙箱，进程内直接读写）。

说明：普通本地文件 IO 工具；仅做基本的路径参数约束
（路径需位于工作目录 workspace/ 内、禁止路径穿越），不属于沙箱实现。
"""

import os
from typing import Any, Dict

from core.exceptions import ToolExecutionError
from core.tools.registry import tool_registry

# 工具工作目录：可用环境变量 AGENT_WORKSPACE_DIR 覆盖
_WORKSPACE_DIR = os.getenv("AGENT_WORKSPACE_DIR") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workspace"
)


def _resolve_in_workspace(path: str) -> str:
    """将相对路径解析到工作目录内，拒绝路径穿越。"""
    if not isinstance(path, str) or not path.strip():
        raise ToolExecutionError("文件路径不能为空")
    path = path.strip().replace("\\", "/")
    if os.path.isabs(path) or path.startswith("..") or "/../" in path:
        raise ToolExecutionError(
            f"仅支持工作目录内的相对路径，拒绝路径: {path!r}（工作目录: {_WORKSPACE_DIR}）"
        )
    base = os.path.abspath(_WORKSPACE_DIR)
    target = os.path.abspath(os.path.join(base, path))
    if not (target == base or target.startswith(base + os.sep)):
        raise ToolExecutionError(f"路径越界，拒绝访问: {path!r}")
    return target


@tool_registry.tool(
    name="file_read",
    description="读取工作目录内指定文本文件的内容。path 为相对工作目录的路径，如 'notes/a.txt'。",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "相对工作目录的文件路径"}
        },
        "required": ["path"],
        "additionalProperties": False,
    },
)
def file_read(path: str) -> Dict[str, Any]:
    """读取本地文本文件。"""
    target = _resolve_in_workspace(path)
    if not os.path.exists(target):
        raise ToolExecutionError(f"文件读取失败: 文件不存在 {path!r}")
    if os.path.isdir(target):
        raise ToolExecutionError(f"文件读取失败: 目标是目录而非文件 {path!r}")
    try:
        with open(target, "r", encoding="utf-8") as f:
            content = f.read()
    except OSError as e:
        raise ToolExecutionError(f"文件读取失败: {e}") from e
    except UnicodeDecodeError as e:
        raise ToolExecutionError(f"文件读取失败: 非 UTF-8 文本文件 ({e})") from e
    return {"path": path, "content": content, "size_chars": len(content)}


@tool_registry.tool(
    name="file_write",
    description="将文本内容写入工作目录内指定文件（父目录不存在会自动创建，覆盖已有文件）。",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "相对工作目录的文件路径"},
            "content": {"type": "string", "description": "要写入的文本内容"},
        },
        "required": ["path", "content"],
        "additionalProperties": False,
    },
)
def file_write(path: str, content: str) -> Dict[str, Any]:
    """写入本地文本文件。"""
    target = _resolve_in_workspace(path)
    try:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            f.write(content)
    except OSError as e:
        raise ToolExecutionError(f"文件写入失败: {e}") from e
    return {
        "path": path,
        "bytes_written": len(content.encode("utf-8")),
        "message": "写入成功",
    }
