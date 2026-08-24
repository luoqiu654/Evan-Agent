"""tools_impl/dir_tool.py — 目录树列表工具（Coding Agent P0）。

列出指定目录的树形结构，自动过滤 .venv、__pycache__、.git 等噪声目录，
支持深度参数。返回标准化结果 {"success", "content", "error", ...}，
异常抛 ToolExecutionError，由 core executor 统一转为标准化 observation。
"""

import os
from typing import Any, Dict, List, Optional

from core.exceptions import ToolExecutionError
from core.tools.registry import tool_registry

# 过滤的噪声目录（至少包含 .venv / __pycache__）
IGNORED_DIRS = {".venv", "__pycache__", ".git", "node_modules", ".pytest_cache", ".idea", ".vscode"}

_MAX_TREE_LINES = 400


def _walk_tree(root: str, prefix: str, depth: int, max_depth: int, lines: List[str]) -> int:
    """递归构建目录树文本；返回纳入统计的条目数。"""
    if depth > max_depth or len(lines) >= _MAX_TREE_LINES:
        return 0
    try:
        entries = sorted(os.listdir(root), key=lambda n: (not os.path.isdir(os.path.join(root, n)), n.lower()))
    except OSError:
        return 0
    entries = [e for e in entries if e not in IGNORED_DIRS]
    count = 0
    for i, name in enumerate(entries):
        if len(lines) >= _MAX_TREE_LINES:
            lines.append(prefix + "……（输出已达上限，截断）")
            break
        full = os.path.join(root, name)
        is_dir = os.path.isdir(full)
        connector = "└── " if i == len(entries) - 1 else "├── "
        lines.append(f"{prefix}{connector}{name}{os.sep if is_dir else ''}")
        count += 1
        if is_dir:
            extension = "    " if i == len(entries) - 1 else "│   "
            count += _walk_tree(full, prefix + extension, depth + 1, max_depth, lines)
    return count


@tool_registry.tool(
    name="dir_list",
    description=(
        "列出目录树结构。自动过滤 .venv、__pycache__、.git、node_modules 等噪声目录，"
        "支持 max_depth 控制遍历深度。path 为绝对路径或相对当前工作目录的路径。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "目标目录路径（默认当前目录 '.'）"},
            "max_depth": {"type": "integer", "minimum": 1, "maximum": 8,
                          "description": "遍历最大深度（1-8，默认3）", "default": 3},
        },
        "required": [],
        "additionalProperties": False,
    },
)
def dir_list(path: str = ".", max_depth: int = 3) -> Dict[str, Any]:
    """列出目录树（过滤噪声目录）。"""
    if not isinstance(path, str) or not path.strip():
        raise ToolExecutionError("path 不能为空")
    root = os.path.abspath(path.strip())
    if not os.path.exists(root):
        raise ToolExecutionError(f"目录不存在: {path!r}（解析为 {root}）")
    if not os.path.isdir(root):
        raise ToolExecutionError(f"目标不是目录: {path!r}")

    max_depth = max(1, min(int(max_depth), 8))
    lines = [root + os.sep]
    total = _walk_tree(root, "", 1, max_depth, lines)
    tree_text = "\n".join(lines)

    return {
        "success": True,
        "content": tree_text,
        "error": "",
        "root": root,
        "max_depth": max_depth,
        "entries": total,
    }
