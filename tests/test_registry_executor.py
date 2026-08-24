"""tests/test_registry_executor.py — 工具注册、白名单过滤与执行器标准化观测测试。"""

import pytest

from core.exceptions import ToolError, ToolParamError, ToolPermissionError
from core.tools.executor import ToolExecutor
from core.tools.registry import ToolSpec, ToolRegistry


@pytest.fixture()
def registry():
    reg = ToolRegistry()

    @reg.tool(
        name="echo",
        description="回显输入文本",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        },
    )
    def echo(text: str):
        return {"echo": text}

    return reg


def test_register_and_duplicate(registry):
    assert registry.has("echo")
    spec = registry.get("echo")
    assert isinstance(spec, ToolSpec)
    with pytest.raises(ToolError):
        registry.register(ToolSpec(name="echo", description="dup", parameters={}, func=lambda: None))


def test_unknown_tool(registry):
    from core.exceptions import ToolNotFoundError

    executor = ToolExecutor(registry=registry)
    obs = executor.execute("no_such_tool", {})
    assert obs["success"] is False
    assert obs["error_type"] == "ToolNotFoundError"
    assert "no_such_tool" in obs["error"]


def test_param_validation(registry):
    executor = ToolExecutor(registry=registry)
    # 类型错误
    obs = executor.execute("echo", {"text": 123})
    assert obs["success"] is False and obs["error_type"] == "ToolParamError"
    # 缺少必填参数
    obs = executor.execute("echo", {})
    assert obs["success"] is False and obs["error_type"] == "ToolParamError"


def test_success_observation(registry):
    executor = ToolExecutor(registry=registry)
    obs = executor.execute("echo", {"text": "hi"})
    assert obs["success"] is True
    assert obs["result"] == {"echo": "hi"}
    assert obs["attempts"] == 1 and obs["degraded"] is False


def test_whitelist_filtering(registry):
    specs = registry.filter_tools(["echo", "not_registered"])
    assert set(specs.keys()) == {"echo"}
    assert set(registry.filter_tools(None).keys()) == {"echo"}  # None = 全部


def test_permission_denied(registry):
    executor = ToolExecutor(registry=registry)
    obs = executor.execute("echo", {"text": "x"}, allowed_tools=["other_tool"])
    assert obs["success"] is False and obs["error_type"] == "ToolPermissionError"


def test_tool_exception_no_crash(registry):
    """工具内部抛业务异常 → 标准化错误观测，程序不崩溃。"""

    @registry.tool(
        name="boom",
        description="总是抛异常的工具",
        parameters={"type": "object", "properties": {}},
    )
    def boom():
        raise ValueError("业务爆炸")

    executor = ToolExecutor(registry=registry)
    obs = executor.execute("boom", {})
    assert obs["success"] is False
    assert "业务爆炸" in obs["error"]
