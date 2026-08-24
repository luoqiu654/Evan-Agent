"""mcp_ext/mcp_eval/mcp_test.py — MCP 分支功能测试脚本。

覆盖 MCP 必做需求：
- 工具注册与发现（tools/list + adapter 注册进 core registry）
- 工具参数 Schema（inputSchema 描述 + 非法参数错误返回）
- 参数校验与错误返回（isError 结果、未知工具）
- 本地工具和远程工具的统一调用（同一条 core ToolExecutor 路径）
- MCP 服务超时和异常处理（超时→可重试异常→core resilience 自动退避重试；
  连接断开→不可重试异常）
- 工具调用 Trace（mcp_* 埋点事件，记录携带角色名称）
- 基本工具权限配置（mcp_permissions.yaml 白名单/黑名单/风险等级）

运行：python -m mcp_ext.mcp_eval.mcp_test   （退出码 0 = 全部通过）
"""

import os
import sys
import tempfile

# 项目根目录注入 sys.path
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

os.environ.setdefault("AGENT_LLM_MODE", "mock")

import yaml  # noqa: E402

import tools_impl  # noqa: E402,F401  注册本地工具

from core.tools.executor import ToolExecutor  # noqa: E402
from core.tools.registry import tool_registry  # noqa: E402
from core.tools.resilience import RetryPolicy  # noqa: E402
from core.trace import trace_manager  # noqa: E402
from mcp_ext.adapter import MCPToolAdapter  # noqa: E402
from mcp_ext.mcp_client import (  # noqa: E402
    MCPClient,
    MCPConnectionError,
    MCPTimeoutError,
    MCPToolError,
)

TRACE_SESSION = "mcp_test_session"
TRACE_AGENT = "MCPTestAgent"


class Checker:
    def __init__(self):
        self.results = []

    def check(self, name: str, fn):
        try:
            fn()
            self.results.append((name, True, ""))
            print(f"[PASS] {name}")
        except Exception as e:  # noqa: BLE001
            self.results.append((name, False, str(e)))
            print(f"[FAIL] {name}: {e}")

    @property
    def all_passed(self):
        return all(ok for _, ok, _ in self.results)


def expect_error(exc_type, fn):
    """断言 fn 抛出指定类型异常。"""
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"期望抛出 {exc_type.__name__}，但未抛出")


# ---------------------------------------------------------------------------
# 各项测试
# ---------------------------------------------------------------------------
def check_connect(client: MCPClient):
    info = client.connect()
    assert info.get("name") == "evan-mcp-demo", f"serverInfo 异常: {info}"


def check_discovery(client: MCPClient):
    tools = client.list_tools()
    names = {t["name"] for t in tools}
    required = {"word_counter", "unit_converter", "password_generator",
                "char_frequency", "slow_echo", "flaky_remote_tool"}
    assert required.issubset(names), f"工具发现不完整: {names}"
    for t in tools:
        schema = t.get("inputSchema", {})
        assert schema.get("type") == "object", f"{t['name']} 缺少合法 inputSchema"


def check_call_tools(client: MCPClient):
    r = client.call_tool("word_counter", {"text": "hello mcp world"})
    assert r["word_count"] == 3, f"word_counter 结果异常: {r}"

    r = client.call_tool("unit_converter", {"value": 5, "from_unit": "km", "to_unit": "m"})
    assert r["result"] == 5000, f"unit_converter 结果异常: {r}"

    r1 = client.call_tool("password_generator", {"length": 16, "use_digits": True, "use_symbols": False, "seed": "demo"})
    r2 = client.call_tool("password_generator", {"length": 16, "use_digits": True, "use_symbols": False, "seed": "demo"})
    assert len(r1["password"]) == 16 and r1["password"] == r2["password"], "密码生成不可复现"

    r = client.call_tool("char_frequency", {"text": "abcabc", "top_k": 2})
    top = {item["char"]: item["count"] for item in r["frequencies"]}
    assert top.get("a") == 2, f"char_frequency 结果异常: {r}"


def check_schema_validation(client: MCPClient):
    expect_error(MCPToolError, lambda: client.call_tool("word_counter", {}))
    expect_error(MCPToolError, lambda: client.call_tool("unit_converter", {"value": "x", "from_unit": "m", "to_unit": "km"}))


def check_unknown_tool(client: MCPClient):
    expect_error(MCPToolError, lambda: client.call_tool("no_such_tool", {"a": 1}))


def check_cross_dimension(client: MCPClient):
    expect_error(MCPToolError, lambda: client.call_tool(
        "unit_converter", {"value": 1, "from_unit": "m", "to_unit": "kg"}))


def check_timeout(client: MCPClient):
    expect_error(
        MCPTimeoutError,
        lambda: client.call_tool("slow_echo", {"message": "x", "delay_seconds": 2.0}, timeout=0.5),
    )


def check_adapter_register(client: MCPClient):
    adapter = MCPToolAdapter(client)
    registered = adapter.discover_and_register()
    names = set(registered)
    assert {"word_counter", "unit_converter", "password_generator", "char_frequency", "slow_echo"}.issubset(names), \
        f"adapter 注册不完整: {names}"
    spec = tool_registry.get("word_counter")
    assert spec.source == "mcp" and spec.metadata.get("server") == "evan-mcp-demo", "ToolSpec 来源信息缺失"


def check_unified_call(client: MCPClient):
    """本地工具与远程工具统一调用：均走 core ToolExecutor 标准化 observation。"""
    adapter = MCPToolAdapter(client)
    obs_local = adapter.call_unified("calculator", {"expression": "6*7"})
    assert obs_local["success"] and obs_local["result"]["result"] == 42, f"本地工具统一调用失败: {obs_local}"

    obs_remote = adapter.call_unified("word_counter", {"text": "a b c"})
    assert obs_remote["success"] and obs_remote["result"]["word_count"] == 3, f"远程工具统一调用失败: {obs_remote}"
    assert obs_remote["source"] == "mcp", "远程调用未标记 source=mcp"

    # 统一路径上的参数校验错误（远程工具同样经过 core 的 schema 校验）
    obs_bad = adapter.call_unified("word_counter", {"text": 12345})
    assert (not obs_bad["success"]) and obs_bad["error_type"] == "ToolParamError", f"统一校验异常: {obs_bad}"


def check_permission_deny(client: MCPClient):
    """基础权限配置：黑名单工具拒绝接入 core registry。"""
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "allowed_tools": ["*"],
                "denied_tools": ["password_generator"],
                "risk_levels": {"password_generator": "high"},
                "deny_high_risk": True,
            },
            f,
        )
        tmp_path = f.name
    try:
        adapter = MCPToolAdapter(client, permissions_file=tmp_path)
        registered = adapter.discover_and_register()
        assert "password_generator" not in registered, "黑名单工具不应被注册"
        assert "password_generator" in adapter.skipped_tools, "黑名单拒绝原因未记录"
    finally:
        os.unlink(tmp_path)
        tool_registry.unregister("password_generator")
        # 恢复完整注册
        MCPToolAdapter(client).discover_and_register()


def check_resilience_retry(client: MCPClient):
    """远程瞬时故障 × core resilience：自动退避重试后成功；永远失败 → 重试耗尽错误观测。

    说明：MCPClient 将超时/瞬时故障映射为 ToolRetryableError（可重试），
    core/tools/resilience 在同一条执行路径上对远程工具做指数退避重试 ——
    适配器与远程工具无需自行实现任何重试逻辑。
    """
    executor = ToolExecutor(retry_policy=RetryPolicy(max_retries=2, backoff_base=0.01, max_backoff=0.05))
    # 远程工具前2次抛"服务端瞬时故障"（MCPToolError经Server返回isError）→ 重试2次后第3次成功
    obs = executor.execute("flaky_remote_tool", {"fail_times": 2, "run_tag": "mcp_test_retry"})
    assert obs["success"] and obs["attempts"] == 3, f"远程重试预期成功(attempts=3): {obs}"
    assert obs["source"] == "mcp", "重试观测应标记远程来源"

    # 永远失败 → 重试耗尽 → 标准化错误观测（程序不崩溃）
    obs2 = executor.execute("flaky_remote_tool", {"always_fail": True, "run_tag": "mcp_test_exhaust"})
    assert (not obs2["success"]) and "重试" in obs2["error"], f"重试耗尽观测异常: {obs2}"


def check_trace_events():
    records = trace_manager.get_records(TRACE_SESSION)
    events = {r["event_type"] for r in records}
    for expected in ("mcp_connect", "mcp_tool_discovered", "mcp_tool_call", "mcp_tool_result"):
        assert expected in events, f"缺少 trace 埋点事件 {expected}: {events}"
    # 每条记录必须携带角色名称
    assert all(r["agent_name"] == TRACE_AGENT for r in records), "trace 记录缺少角色名称"
    assert any(r["event_type"] == "mcp_tools_registered" for r in records), "缺少注册事件埋点"


def check_connection_closed(client: MCPClient):
    client.close()
    expect_error(MCPConnectionError, lambda: client.call_tool("word_counter", {"text": "x"}))


# ---------------------------------------------------------------------------
def main() -> int:
    print("=" * 72)
    print("MCP 分支功能测试（自研 Server + Client + 适配器，不修改 core 源码）")
    print("=" * 72)

    # 建立活跃 trace 会话：所有 mcp_* 埋点事件归入该会话并携带角色名称
    trace_manager.start_session(TRACE_SESSION, TRACE_AGENT)
    trace_manager.set_active_session(TRACE_SESSION, TRACE_AGENT)

    checker = Checker()
    client = MCPClient()

    checker.check("MCP连接与initialize握手", lambda: check_connect(client))
    checker.check("工具动态发现(tools/list)与Schema描述", lambda: check_discovery(client))
    checker.check("远程工具调用(实际功能验证)", lambda: check_call_tools(client))
    checker.check("参数Schema校验与错误返回", lambda: check_schema_validation(client))
    checker.check("未知工具错误返回", lambda: check_unknown_tool(client))
    checker.check("跨量纲换算业务错误返回", lambda: check_cross_dimension(client))
    checker.check("请求超时异常(MCPTimeoutError)", lambda: check_timeout(client))
    checker.check("适配器注册MCP工具进core registry", lambda: check_adapter_register(client))
    checker.check("本地/远程工具统一调用", lambda: check_unified_call(client))
    checker.check("权限配置(黑名单拒绝接入)", lambda: check_permission_deny(client))
    checker.check("超时×resilience自动重试与耗尽", lambda: check_resilience_retry(client))
    checker.check("Trace埋点(mcp_*事件+角色名称)", lambda: check_trace_events())
    checker.check("连接断开异常(MCPConnectionError)", lambda: check_connection_closed(client))

    trace_manager.clear_active_session()
    trace_manager.end_session(TRACE_SESSION, {"checks_total": len(checker.results),
                                              "checks_passed": sum(1 for _, ok, _ in checker.results if ok)})
    trace_manager.export_session(TRACE_SESSION)

    passed = sum(1 for _, ok, _ in checker.results if ok)
    print("-" * 72)
    print(f"结果：{passed}/{len(checker.results)} 项通过；Trace 已导出 traces_output/{TRACE_SESSION}.json")
    return 0 if checker.all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
