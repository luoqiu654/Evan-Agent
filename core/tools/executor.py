"""core/tools/executor.py — 工具执行器。

职责：
1. 校验工具存在（ToolNotFoundError）；
2. 校验当前角色权限：工具必须在 profile 工具白名单内（ToolPermissionError）；
3. jsonschema 参数校验（ToolParamError，携带具体校验错误信息）；
4. 通过 resilience 组件执行（可重试异常自动重试/退避/降级）；
5. 捕获一切异常，返回标准化 observation（程序不崩溃）：
   {"tool", "params", "success", "result", "error", "error_type",
    "degraded", "attempts", "duration_ms", "source"}
"""

import json
import time
from typing import Any, Dict, List, Optional

from core.exceptions import (
    AgentRuntimeError,
    ToolParamError,
    ToolPermissionError,
)
from core.tools.registry import ToolRegistry, tool_registry
from core.tools.resilience import RetryPolicy, execute_with_retry
from core.trace import trace_manager

try:  # jsonschema 为主线路径依赖；缺失时降级为仅类型检查
    import jsonschema

    _HAS_JSONSCHEMA = True
except ImportError:  # pragma: no cover
    jsonschema = None
    _HAS_JSONSCHEMA = False


class ToolExecutor:
    """统一工具执行器：本地工具与（经适配器注册的）远程工具走同一执行路径。"""

    def __init__(
        self,
        registry: Optional[ToolRegistry] = None,
        retry_policy: Optional[RetryPolicy] = None,
    ):
        self.registry = registry or tool_registry
        self.retry_policy = retry_policy or RetryPolicy()

    # ------------------------------------------------------------------
    # 参数校验
    # ------------------------------------------------------------------
    def _validate_params(self, tool_name: str, params: Any, schema: dict) -> Dict[str, Any]:
        if not isinstance(params, dict):
            raise ToolParamError(
                f"工具「{tool_name}」参数必须是 JSON 对象，实际为 {type(params).__name__}",
                detail={"tool": tool_name, "params": str(params)[:200]},
            )
        if not _HAS_JSONSCHEMA:  # pragma: no cover
            return params
        try:
            jsonschema.validate(instance=params, schema=schema)
        except jsonschema.exceptions.ValidationError as e:
            location = "$" + "".join(f"[{p!r}]" if isinstance(p, str) else f"[{p}]" for p in e.absolute_path)
            raise ToolParamError(
                f"工具「{tool_name}」参数校验失败：{e.message}",
                detail={"tool": tool_name, "location": location, "params": params},
            ) from e
        except jsonschema.exceptions.SchemaError as e:  # pragma: no cover
            raise ToolParamError(
                f"工具「{tool_name}」的 Schema 定义错误：{e.message}", detail={"tool": tool_name}
            ) from e
        return params

    # ------------------------------------------------------------------
    # 执行
    # ------------------------------------------------------------------
    def execute(
        self,
        tool_name: str,
        params: Optional[Dict[str, Any]] = None,
        allowed_tools: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """执行一次工具调用，任何异常都转化为标准化错误 observation。"""
        params = params or {}
        start = time.time()

        try:
            # 1) 权限校验：profile 工具白名单
            if allowed_tools is not None and tool_name not in allowed_tools:
                raise ToolPermissionError(
                    f"工具「{tool_name}」不在当前角色的工具白名单内，无权调用"
                    f"（白名单：{list(allowed_tools)}）",
                    detail={"tool": tool_name, "allowed": list(allowed_tools)},
                )

            # 2) 工具存在性校验
            spec = self.registry.get(tool_name)

            # 3) 参数 Schema 校验
            self._validate_params(tool_name, params, spec.parameters)

            # 4) 重试 / 退避 / 降级执行
            def _on_retry(**info):
                trace_manager.record_auto(
                    "tool_retry",
                    {
                        "tool": info.get("tool_name", tool_name),
                        "attempt": info.get("attempt"),
                        "delay_seconds": info.get("delay"),
                        "error": str(info.get("error")),
                    },
                )

            result, attempts, degraded = execute_with_retry(
                spec.func,
                params,
                self.retry_policy,
                fallback=spec.fallback,
                on_retry=_on_retry,
                tool_name=tool_name,
            )
            duration_ms = round((time.time() - start) * 1000, 2)
            observation = {
                "tool": tool_name,
                "params": params,
                "success": True,
                "result": result,
                "error": None,
                "error_type": None,
                "degraded": degraded,
                "attempts": attempts,
                "duration_ms": duration_ms,
                "source": spec.source,
            }
            if degraded:
                observation["degraded_note"] = "重试耗尽，已返回降级结果"
            return observation

        except AgentRuntimeError as e:
            # 已知 Runtime 异常 → 标准化错误观测（不崩溃）
            duration_ms = round((time.time() - start) * 1000, 2)
            return self._error_observation(tool_name, params, e, duration_ms)
        except Exception as e:  # noqa: BLE001 - 未知异常兜底，保证程序不崩溃
            duration_ms = round((time.time() - start) * 1000, 2)
            wrapped = ToolParamError(f"工具「{tool_name}」执行出现未知异常：{e}")
            return self._error_observation(tool_name, params, wrapped, duration_ms)

    # ------------------------------------------------------------------
    @staticmethod
    def _error_observation(
        tool_name: str, params: Any, exc: AgentRuntimeError, duration_ms: float
    ) -> Dict[str, Any]:
        return {
            "tool": tool_name,
            "params": params,
            "success": False,
            "result": None,
            "error": str(exc),
            "error_type": type(exc).__name__,
            "degraded": False,
            "attempts": 0,
            "duration_ms": duration_ms,
            "source": "executor",
        }

    @staticmethod
    def format_observation_message(observation: Dict[str, Any]) -> str:
        """将 observation 序列化为 tool 角色消息内容（写回模型上下文）。"""
        try:
            return json.dumps(observation, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return json.dumps(
                {"tool": observation.get("tool"), "success": observation.get("success"),
                 "error": observation.get("error"), "note": "结果无法序列化"},
                ensure_ascii=False,
            )
