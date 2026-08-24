"""tools_impl/shell_tool.py — Shell 命令执行工具（Coding Agent P0）。

- subprocess 执行命令（Windows 下经 cmd，其他平台经 /bin/sh）；
- 超时防护：超过 timeout_seconds 强制终止并返回错误结果（不崩溃）；
- 基础危险命令黑名单过滤（rm -rf /、format、shutdown 等）；
- 捕获 stdout / stderr / 退出码；GBK/UTF-8 自动解码；
- 返回标准化结果 {"success", "content", "error", ...}，参数/路径类异常抛
  ToolExecutionError，由 core executor 统一转为标准化 observation。
"""

import os
import re
import subprocess
import time
from typing import Any, Dict

from core.exceptions import ToolExecutionError
from core.tools.registry import tool_registry

_MAX_OUTPUT_CHARS = 8000

# 基础危险命令黑名单（大小写不敏感；命中即拒绝执行）
_DANGEROUS_PATTERNS = [
    (r"rm\s+(-[a-z]*r[a-z]*f|-[a-z]*f[a-z]*r)\s+/*(?:\s|$)", "rm -rf 根目录/强制递归删除"),
    (r"rd\s+/[sq]", "rd /s /q 递归删除"),
    (r"del\s+/[fsq]", "del /f /s 强制删除"),
    (r"\bformat\s+[a-z]:", "format 格式化磁盘"),
    (r"\bshutdown\b", "关机/重启命令"),
    (r"\bmkfs(\.\w+)?\b", "mkfs 创建文件系统"),
    (r"\bdd\s+if=", "dd 磁盘底层写入"),
    (r"\bdiskpart\b", "diskpart 磁盘分区"),
    (r":\(\)\s*\{.*\};\s*:", "fork 炸弹"),
    (r"remove-item\s+.*-recurse\s+.*[a-z]:\\?\s*$", "Remove-Item 递归删除根路径"),
    (r"reg\s+delete\s+/f", "注册表强制删除"),
]
_DANGEROUS_COMPILED = [(re.compile(p, re.IGNORECASE), label) for p, label in _DANGEROUS_PATTERNS]


def _decode_stream(data) -> str:
    """解码子进程输出字节：优先 UTF-8，失败回退 GBK，再失败 replace。"""
    if data is None:
        return ""
    if isinstance(data, str):
        return data
    for encoding in ("utf-8", "gbk"):
        try:
            return data.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace")


def _cap(text: str, limit: int = _MAX_OUTPUT_CHARS) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n……（输出超过 {limit} 字符，已截断）"


def check_dangerous(command: str) -> None:
    """危险命令检测；命中抛 ToolExecutionError。"""
    for pattern, label in _DANGEROUS_COMPILED:
        if pattern.search(command):
            raise ToolExecutionError(
                f"危险命令已被拦截（{label}），拒绝执行: {command!r}",
                detail={"rule": label},
            )


@tool_registry.tool(
    name="shell_run",
    description=(
        "在本地 Shell 中执行命令（Windows 经 cmd，类Unix 经 /bin/sh），捕获 stdout/stderr 与退出码。"
        "内置超时防护（默认30秒，超时强制终止）与基础危险命令过滤（格式化磁盘、递归删根目录、关机等直接拒绝）。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "要执行的命令字符串"},
            "timeout_seconds": {"type": "number", "minimum": 1, "maximum": 120,
                                "description": "超时秒数（1-120，默认30）", "default": 30},
            "cwd": {"type": "string", "description": "工作目录（可选，默认当前目录）"},
        },
        "required": ["command"],
        "additionalProperties": False,
    },
)
def shell_run(command: str, timeout_seconds: float = 30.0, cwd: str = "") -> Dict[str, Any]:
    """执行 Shell 命令并捕获输出。"""
    if not isinstance(command, str) or not command.strip():
        raise ToolExecutionError("command 不能为空")
    check_dangerous(command)

    try:
        timeout_seconds = max(1.0, min(float(timeout_seconds), 120.0))
    except (TypeError, ValueError):
        timeout_seconds = 30.0

    work_dir = cwd.strip() if isinstance(cwd, str) and cwd.strip() else None
    if work_dir is not None and not os.path.isdir(work_dir):
        raise ToolExecutionError(f"cwd 工作目录不存在: {cwd!r}")

    started = time.time()
    try:
        proc = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            timeout=timeout_seconds,
            cwd=work_dir,
        )
    except subprocess.TimeoutExpired as e:
        partial = _cap(_decode_stream(e.stdout if hasattr(e, "stdout") else None))
        return {
            "success": False,
            "content": partial,
            "error": f"命令执行超时（>{timeout_seconds:.0f}s），已强制终止: {command[:120]}",
            "exit_code": -1,
            "duration_ms": round((time.time() - started) * 1000, 1),
        }

    stdout = _cap(_decode_stream(proc.stdout))
    stderr = _cap(_decode_stream(proc.stderr))
    exit_code = proc.returncode
    duration_ms = round((time.time() - started) * 1000, 1)

    return {
        "success": exit_code == 0,
        "content": stdout,
        "error": stderr if exit_code != 0 else "",
        "exit_code": exit_code,
        "duration_ms": duration_ms,
    }
