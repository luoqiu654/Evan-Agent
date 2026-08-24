"""tools_impl/edit_file.py — 精确字符串替换编辑工具（Coding Agent P0）。

对标 Claude-Code 的 Edit 语义：
- 基于 old_string / new_string 精确替换，输出 unified diff；
- 找不到 old_string 返回错误且不修改文件（禁止全量覆盖）；
- 多处匹配且未指定 replace_all 时报错（要求提供唯一上下文）；
- 异常抛 ToolExecutionError，由 core executor 统一转为标准化 observation。
"""

import difflib
import os
from typing import Any, Dict

from core.exceptions import ToolExecutionError
from core.tools.registry import tool_registry


@tool_registry.tool(
    name="file_edit",
    description=(
        "精确字符串替换编辑文件：将文件内 old_string 替换为 new_string，返回替换后的 diff。"
        "old_string 必须与文件内容精确匹配；未匹配到则报错且不做任何修改（禁止全量覆盖）；"
        "存在多处匹配时必须显式指定 replace_all=true。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "目标文件路径（绝对或相对当前工作目录）"},
            "old_string": {"type": "string", "description": "待替换的原始文本（须精确匹配）"},
            "new_string": {"type": "string", "description": "替换后的新文本（空串表示删除）"},
            "replace_all": {"type": "boolean", "description": "是否替换全部匹配（默认false）",
                            "default": False},
        },
        "required": ["path", "old_string", "new_string"],
        "additionalProperties": False,
    },
)
def file_edit(path: str, old_string: str, new_string: str, replace_all: bool = False) -> Dict[str, Any]:
    """精确字符串替换并返回 diff。"""
    if not isinstance(path, str) or not path.strip():
        raise ToolExecutionError("path 不能为空")
    if not isinstance(old_string, str) or old_string == "":
        raise ToolExecutionError("old_string 不能为空（禁止无锚点修改/全量覆盖）")
    if old_string == new_string:
        raise ToolExecutionError("old_string 与 new_string 相同，无需修改")

    target = os.path.abspath(path.strip())
    if not os.path.exists(target):
        raise ToolExecutionError(f"文件不存在: {path!r}")
    if os.path.isdir(target):
        raise ToolExecutionError(f"目标是目录而非文件: {path!r}")

    try:
        with open(target, "r", encoding="utf-8") as f:
            original = f.read()
    except OSError as e:
        raise ToolExecutionError(f"文件读取失败: {e}") from e
    except UnicodeDecodeError as e:
        raise ToolExecutionError(f"文件不是 UTF-8 文本，无法编辑: {e}") from e

    occurrences = original.count(old_string)
    if occurrences == 0:
        raise ToolExecutionError(
            f"在 {path!r} 中找不到 old_string，未做任何修改（请核对原文，禁止全量覆盖）"
        )
    if occurrences > 1 and not replace_all:
        raise ToolExecutionError(
            f"old_string 在 {path!r} 中出现 {occurrences} 处；请提供更长且唯一的上下文，"
            "或显式设置 replace_all=true"
        )

    updated = original.replace(old_string, new_string) if replace_all else original.replace(
        old_string, new_string, 1
    )

    try:
        with open(target, "w", encoding="utf-8") as f:
            f.write(updated)
    except OSError as e:
        raise ToolExecutionError(f"文件写入失败: {e}") from e

    diff_lines = list(
        difflib.unified_diff(
            original.splitlines(keepends=False),
            updated.splitlines(keepends=False),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            lineterm="",
        )
    )
    diff_text = "\n".join(diff_lines[:200])

    return {
        "success": True,
        "content": diff_text,
        "error": "",
        "path": path,
        "replaced": occurrences if replace_all else 1,
    }
