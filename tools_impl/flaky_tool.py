"""tools_impl/flaky_tool.py — 容错演示工具（配合 core/tools/resilience.py 演示主线实质性改进）。

- flaky_tool：按 run_tag 记录已失败次数，前 fail_times 次抛可重试异常
  ToolRetryableError，之后成功 —— 演示「重试 + 指数退避后恢复」；
- flaky_tool_degraded：永远失败但注册了降级 fallback —— 演示「重试耗尽后自动降级」。

run_tag 由调用方（MockLLM 按任务文本哈希）提供，保证同一任务内失败次数累计、
不同任务之间互不影响，行为完全确定、可复现。
"""

import threading
from typing import Any, Dict

from core.exceptions import ToolRetryableError
from core.tools.registry import tool_registry

_lock = threading.Lock()
_fail_counts: Dict[str, int] = {}


def _flaky_impl(fail_times: int = 0, always_fail: bool = False, run_tag: str = "default") -> Dict[str, Any]:
    fail_times = max(0, int(fail_times))
    with _lock:
        called = _fail_counts.get(run_tag, 0) + 1
        _fail_counts[run_tag] = called
    if always_fail or called <= fail_times:
        raise ToolRetryableError(
            f"模拟瞬时故障（第 {called} 次调用失败，run_tag={run_tag}）",
            detail={"run_tag": run_tag, "called": called, "fail_times": fail_times},
        )
    return {
        "status": "success",
        "failed_attempts": fail_times,
        "total_calls": called,
        "message": f"工具在第 {called} 次尝试时成功（前 {fail_times} 次为模拟瞬时故障）",
    }


def _degraded_fallback(**params) -> Dict[str, Any]:
    """flaky_tool_degraded 的降级函数：重试耗尽后返回降级结果。"""
    return {
        "status": "degraded",
        "message": "降级结果：精确计算暂时不可用，已返回缓存/默认结果（降级策略生效）",
        "requested_params": {k: v for k, v in params.items() if k != "always_fail"},
    }


@tool_registry.tool(
    name="flaky_tool",
    description=(
        "容错演示工具：模拟不稳定的下游服务。参数 fail_times 指定前 N 次调用抛出"
        "可重试瞬时异常，之后成功；always_fail=true 时永远失败。用于验证重试/退避机制。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "fail_times": {"type": "integer", "description": "前 N 次调用失败（默认0）", "minimum": 0},
            "always_fail": {"type": "boolean", "description": "是否永远失败（默认false）"},
            "run_tag": {"type": "string", "description": "调用批次标识，用于隔离不同任务的失败计数"},
        },
        "additionalProperties": False,
    },
)
def flaky_tool(fail_times: int = 0, always_fail: bool = False, run_tag: str = "default") -> Dict[str, Any]:
    return _flaky_impl(fail_times=fail_times, always_fail=always_fail, run_tag=run_tag)


@tool_registry.tool(
    name="flaky_tool_degraded",
    description=(
        "容错演示工具（降级）：模拟永远失败但具备降级方案的服务，"
        "重试耗尽后自动返回降级结果，验证降级机制。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "fail_times": {"type": "integer", "description": "前 N 次调用失败", "minimum": 0},
            "always_fail": {"type": "boolean", "description": "是否永远失败（默认true）"},
            "run_tag": {"type": "string", "description": "调用批次标识"},
        },
        "additionalProperties": False,
    },
    fallback=_degraded_fallback,
)
def flaky_tool_degraded(
    fail_times: int = 0, always_fail: bool = True, run_tag: str = "default"
) -> Dict[str, Any]:
    return _flaky_impl(fail_times=fail_times, always_fail=always_fail, run_tag=run_tag)
