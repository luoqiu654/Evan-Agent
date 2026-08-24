"""mcp_ext/adapter.py — MCP 适配器：将远程工具包装为 core 可识别的工具对象。

适配器模式（不修改 core 任何源码）：
1. 通过 MCPClient.list_tools() 动态发现远程工具及其 JSON Schema；
2. 按 mcp_permissions.yaml 做基础权限过滤（白名单/黑名单/风险等级）；
3. 将每个远程工具包装为 core/tools/registry.ToolSpec（func 闭包内部调用
   client.call_tool），注册进 core 的 tool_registry —— 对 core 而言，
   远程工具与本地工具是完全同构的 ToolSpec 对象；
4. 统一调用接口 call_unified()：本地工具与 MCP 远程工具走同一条
   core ToolExecutor 执行路径（权限校验/schema校验/重试退避降级/trace埋点）。
"""

import os
from typing import Any, Dict, List, Optional

import yaml

from core.exceptions import ToolError
from core.tools.registry import ToolSpec, ToolRegistry, tool_registry
from core.trace import trace_manager
from mcp_ext.mcp_client import MCPClient

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PERMISSIONS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mcp_permissions.yaml")


class MCPToolAdapter:
    """MCP 远程工具 → core ToolSpec 适配器。"""

    def __init__(
        self,
        client: MCPClient,
        registry: Optional[ToolRegistry] = None,
        permissions_file: Optional[str] = None,
        tool_prefix: str = "",
    ):
        self.client = client
        self.registry = registry or tool_registry
        self.permissions_file = permissions_file or DEFAULT_PERMISSIONS_FILE
        self.tool_prefix = tool_prefix
        self.permissions = self._load_permissions()
        self.registered_tools: List[str] = []
        self.skipped_tools: Dict[str, str] = {}

    # ------------------------------------------------------------------
    # 权限配置
    # ------------------------------------------------------------------
    def _load_permissions(self) -> Dict[str, Any]:
        """加载基础权限配置（文件不存在时默认放行全部、无风险标注）。"""
        if not os.path.isfile(self.permissions_file):
            return {"allowed_tools": ["*"], "denied_tools": [], "risk_levels": {}, "deny_high_risk": True}
        try:
            with open(self.permissions_file, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f) or {}
        except (OSError, yaml.YAMLError):
            return {"allowed_tools": ["*"], "denied_tools": [], "risk_levels": {}, "deny_high_risk": True}
        config.setdefault("allowed_tools", ["*"])
        config.setdefault("denied_tools", [])
        config.setdefault("risk_levels", {})
        config.setdefault("deny_high_risk", True)
        return config

    def _check_permission(self, tool_name: str) -> tuple:
        """返回 (是否允许, 风险等级, 拒绝原因)。"""
        denied = set(self.permissions.get("denied_tools") or [])
        allowed = self.permissions.get("allowed_tools") or ["*"]
        risk = str(self.permissions.get("risk_levels", {}).get(tool_name, "low"))
        if tool_name in denied:
            return False, risk, "命中黑名单 denied_tools"
        if "*" not in allowed and tool_name not in allowed:
            return False, risk, "不在白名单 allowed_tools"
        if self.permissions.get("deny_high_risk", True) and risk == "high":
            return False, risk, "high 风险工具被策略拒绝"
        return True, risk, ""

    # ------------------------------------------------------------------
    # 工具发现与注册
    # ------------------------------------------------------------------
    def discover_and_register(self) -> List[str]:
        """发现远程工具并注册进 core registry；返回成功注册的工具名列表。"""
        remote_tools = self.client.list_tools()
        registered: List[str] = []

        for desc in remote_tools:
            name = desc.get("name")
            if not name:
                continue
            ok, risk, reason = self._check_permission(name)
            if not ok:
                self.skipped_tools[name] = reason
                trace_manager.record_auto(
                    "mcp_permission_denied",
                    {"tool": name, "reason": reason, "risk_level": risk},
                )
                continue

            final_name = f"{self.tool_prefix}{name}"
            spec = ToolSpec(
                name=final_name,
                description=f"[MCP远程工具] {desc.get('description', '')}".strip(),
                parameters=desc.get("inputSchema") or {"type": "object", "properties": {}},
                func=self._make_remote_func(name, final_name, risk),
                source="mcp",
                metadata={
                    "remote_name": name,
                    "server": self.client.server_info.get("name", "unknown"),
                    "risk_level": risk,
                },
            )
            try:
                self.registry.register(spec, replace=True)
            except ToolError as e:  # 与本地工具重名且选择不覆盖
                self.skipped_tools[final_name] = f"注册失败: {e}"
                continue
            registered.append(final_name)

        self.registered_tools = registered
        trace_manager.record_auto(
            "mcp_tools_registered",
            {
                "registered": registered,
                "skipped": self.skipped_tools,
                "server": self.client.server_info.get("name", ""),
            },
        )
        return registered

    def _make_remote_func(self, remote_name: str, final_name: str, risk_level: str):
        """构造远程工具的本地包装函数（闭包内调用 MCP Client）。"""

        def remote_func(**kwargs):
            # 真正的远程调用；超时抛 MCPTimeoutError(ToolRetryableError)，
            # 会被 core resilience 自动重试退避 —— 适配器无需自行实现重试
            return self.client.call_tool(remote_name, kwargs)

        remote_func.__name__ = final_name
        remote_func.__qualname__ = f"mcp_remote.{final_name}"
        remote_func.__doc__ = f"MCP remote tool wrapper: {remote_name} (risk={risk_level})"
        return remote_func

    # ------------------------------------------------------------------
    # 统一调用接口
    # ------------------------------------------------------------------
    def call_unified(self, tool_name: str, params: Optional[dict] = None,
                     allowed_tools: Optional[List[str]] = None) -> Dict[str, Any]:
        """本地工具与 MCP 远程工具统一调用：一律走 core ToolExecutor。"""
        from core.tools.executor import ToolExecutor

        executor = ToolExecutor(registry=self.registry)
        return executor.execute(tool_name, params or {}, allowed_tools=allowed_tools)
