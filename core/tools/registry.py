"""core/tools/registry.py — 工具注册中心。

- 提供注册装饰器 @tool_registry.tool(...)，维护每个工具的 JSON Schema；
- 支持基于 profile 工具白名单（allowed_tools）过滤工具（权限控制）；
- 提供 to_openai_tools()：转换为 OpenAI function calling 格式供 LLM 使用；
- 工具对象 ToolSpec 可由外部适配器（如 mcp_ext.adapter）构造并注册，
  从而实现本地工具与远程工具在同一注册中心统一管理（core 本身不感知 MCP）。
"""

import threading
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from core.exceptions import ToolError, ToolNotFoundError


@dataclass
class ToolSpec:
    """工具规格描述：core 工具系统统一识别的工具对象。"""

    name: str
    description: str
    parameters: dict  # JSON Schema（type: object）
    func: Callable
    fallback: Optional[Callable] = None  # 降级函数：重试耗尽后调用（返回降级结果）
    source: str = "local"                # 工具来源：local / mcp / ...
    metadata: dict = field(default_factory=dict)

    def to_openai_function(self) -> dict:
        """转换为 OpenAI function calling 工具描述。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """全局工具注册中心（线程安全）。"""

    def __init__(self):
        self._lock = threading.RLock()
        self._tools: Dict[str, ToolSpec] = {}

    # ------------------------------------------------------------------
    # 注册
    # ------------------------------------------------------------------
    def register(self, spec: ToolSpec, *, replace: bool = False) -> ToolSpec:
        if not spec or not getattr(spec, "name", None):
            raise ToolError("工具注册失败：缺少工具名")
        with self._lock:
            if spec.name in self._tools and not replace:
                raise ToolError(
                    f"工具 {spec.name} 已注册，禁止重复注册", detail={"existing": spec.name}
                )
            self._tools[spec.name] = spec
        return spec

    def tool(
        self,
        name: str,
        description: str,
        parameters: dict,
        fallback: Optional[Callable] = None,
        source: str = "local",
    ):
        """工具注册装饰器。

        用法：
            @tool_registry.tool(name="calculator", description="...", parameters={...})
            def calculator(expression: str): ...
        """

        def decorator(func: Callable):
            self.register(
                ToolSpec(
                    name=name,
                    description=description,
                    parameters=parameters,
                    func=func,
                    fallback=fallback,
                    source=source,
                )
            )
            return func

        return decorator

    def unregister(self, name: str) -> bool:
        with self._lock:
            return self._tools.pop(name, None) is not None

    def clear(self):
        with self._lock:
            self._tools.clear()

    # ------------------------------------------------------------------
    # 查询与过滤
    # ------------------------------------------------------------------
    def get(self, name: str) -> ToolSpec:
        """获取工具；不存在时抛 ToolNotFoundError（并列出可用工具）。"""
        with self._lock:
            spec = self._tools.get(name)
            if spec is None:
                available = list(self._tools.keys())
                raise ToolNotFoundError(
                    f"工具「{name}」不存在或未注册，可用工具：{available}",
                    detail={"tool": name, "available": available},
                )
            return spec

    def has(self, name: str) -> bool:
        with self._lock:
            return name in self._tools

    def list_names(self) -> List[str]:
        with self._lock:
            return list(self._tools.keys())

    def list_specs(self) -> List[ToolSpec]:
        with self._lock:
            return list(self._tools.values())

    def filter_tools(self, allowed_tools: Optional[List[str]]) -> Dict[str, ToolSpec]:
        """基于 profile 工具白名单过滤工具。

        allowed_tools 为 None 时返回全部（表示不限制）；
        白名单中的未知工具名会被忽略并记录警告信息。
        """
        with self._lock:
            if allowed_tools is None:
                return dict(self._tools)
            allowed = set(allowed_tools)
            return {name: spec for name, spec in self._tools.items() if name in allowed}

    def to_openai_tools(self, allowed_tools: Optional[List[str]] = None) -> List[dict]:
        """生成 OpenAI function calling 工具列表（可先按白名单过滤）。"""
        return [spec.to_openai_function() for spec in self.filter_tools(allowed_tools).values()]


# 全局唯一工具注册中心
tool_registry = ToolRegistry()
