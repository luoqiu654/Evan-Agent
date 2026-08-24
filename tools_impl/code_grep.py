"""tools_impl/code_grep.py — 项目关键词检索工具（Coding Agent P1）。

- 递归检索项目目录中包含关键词的文本行，返回 匹配文件+行号+内容；
- 支持 include glob 过滤（如 *.py）、大小写开关、结果数上限；
- 自动跳过 .venv / __pycache__ / .git 等目录与二进制文件；
- 返回标准化结果 {"success", "content", "error", ...}，参数类异常抛
  ToolExecutionError，由 core executor 统一转为标准化 observation。
"""

import fnmatch
import os
from typing import Any, Dict, List

from core.exceptions import ToolExecutionError
from core.tools.registry import tool_registry

IGNORED_DIRS = {".venv", "__pycache__", ".git", "node_modules", ".pytest_cache", ".idea", ".vscode"}
_BINARY_MARKERS = b"\x00"
_MAX_TEXT_LEN = 200


@tool_registry.tool(
    name="code_search",
    description=(
        "在项目目录中递归检索关键词，返回匹配的 文件:行号: 内容 列表。"
        "支持 include 参数按文件名 glob 过滤（如 '*.py'），自动跳过 .venv/__pycache__/.git 与二进制文件。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "待检索的关键词（字面文本）"},
            "path": {"type": "string", "description": "检索根目录（默认当前目录 '.'）"},
            "include": {"type": "string", "description": "文件名 glob 过滤（如 '*.py'，默认 '*' 全部）"},
            "max_results": {"type": "integer", "minimum": 1, "maximum": 200,
                            "description": "最大返回匹配条数（默认50）", "default": 50},
            "case_sensitive": {"type": "boolean", "description": "是否区分大小写（默认false）",
                               "default": False},
        },
        "required": ["pattern"],
        "additionalProperties": False,
    },
)
def code_search(
    pattern: str,
    path: str = ".",
    include: str = "*",
    max_results: int = 50,
    case_sensitive: bool = False,
) -> Dict[str, Any]:
    """项目关键词检索：返回匹配文件+行号。"""
    if not isinstance(pattern, str) or pattern == "":
        raise ToolExecutionError("pattern 不能为空")
    root = os.path.abspath(path.strip() if isinstance(path, str) and path.strip() else ".")
    if not os.path.isdir(root):
        raise ToolExecutionError(f"检索根目录不存在: {path!r}（解析为 {root}）")

    max_results = max(1, min(int(max_results), 200))
    needle = pattern if case_sensitive else pattern.lower()

    matches: List[Dict[str, Any]] = []
    files_searched = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in IGNORED_DIRS]
        for filename in filenames:
            if not fnmatch.fnmatch(filename, include or "*"):
                continue
            full = os.path.join(dirpath, filename)
            try:
                with open(full, "rb") as f:
                    raw = f.read()
            except OSError:
                continue  # 无权限/占用等：跳过该文件
            if _BINARY_MARKERS in raw[:4096]:
                continue  # 二进制文件跳过
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue  # 非 UTF-8 文本跳过
            files_searched += 1
            rel = os.path.relpath(full, root)
            for lineno, line in enumerate(text.splitlines(), start=1):
                hay = line if case_sensitive else line.lower()
                if needle in hay:
                    matches.append(
                        {"file": rel.replace(os.sep, "/"), "line": lineno, "text": line.strip()[:_MAX_TEXT_LEN]}
                    )
                    if len(matches) >= max_results:
                        break
            if len(matches) >= max_results:
                break
        if len(matches) >= max_results:
            break

    content = "\n".join(f"{m['file']}:{m['line']}: {m['text']}" for m in matches) or "无匹配结果"

    return {
        "success": True,
        "content": content,
        "error": "",
        "match_count": len(matches),
        "files_searched": files_searched,
        "matches": matches,
    }
