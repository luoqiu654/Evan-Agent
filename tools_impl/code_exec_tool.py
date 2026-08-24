"""tools_impl/code_exec_tool.py — Python 代码片段隔离执行工具（Coding Agent P1）。

- 将代码片段写入临时文件，subprocess 以独立进程执行（与主进程隔离）；
- 时间超时防护：超过 timeout_seconds 强制终止并返回错误结果（不崩溃）；
- 捕获 stdout / stderr / 退出码 / 异常堆栈；不做复杂沙箱（主线约束）；
- 返回标准化结果 {"success", "content", "error", ...}，参数类异常抛
  ToolExecutionError，由 core executor 统一转为标准化 observation。
"""

import os
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict

from core.exceptions import ToolExecutionError
from core.tools.registry import tool_registry

_MAX_OUTPUT_CHARS = 8000


def _decode_stream(data) -> str:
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


@tool_registry.tool(
    name="code_run",
    description=(
        "在独立 Python 子进程中执行代码片段并捕获输出（stdout/stderr/退出码/异常堆栈）。"
        "内置超时防护（默认15秒，超时强制终止）。适用于计算、数据处理与快速验证；不做复杂沙箱。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "要执行的 Python 代码片段"},
            "timeout_seconds": {"type": "number", "minimum": 1, "maximum": 60,
                                "description": "超时秒数（1-60，默认15）", "default": 15},
        },
        "required": ["code"],
        "additionalProperties": False,
    },
)
def code_run(code: str, timeout_seconds: float = 15.0) -> Dict[str, Any]:
    """隔离执行 Python 代码片段。"""
    if not isinstance(code, str) or not code.strip():
        raise ToolExecutionError("code 不能为空")

    try:
        timeout_seconds = max(1.0, min(float(timeout_seconds), 60.0))
    except (TypeError, ValueError):
        timeout_seconds = 15.0

    tmp_path = None
    started = time.time()
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", encoding="utf-8", delete=False
        ) as tmp:
            tmp.write(code)
            tmp_path = tmp.name

        try:
            proc = subprocess.run(
                [sys.executable, tmp_path],
                capture_output=True,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "content": "",
                "error": f"代码执行超时（>{timeout_seconds:.0f}s），子进程已强制终止",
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
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass  # 临时文件清理失败不影响主流程
