"""tests/test_coding_tools.py — Coding Agent P0/P1 工具基础单元测试。

覆盖：dir_list / file_edit / shell_run / code_run / code_search。
全部经 core ToolExecutor 执行链路验证标准化 observation 结构
（复用 registry + executor + resilience，不重造执行逻辑）。
"""

import sys

import pytest

# 导入即注册全部 coding 工具到全局 tool_registry
import tools_impl  # noqa: F401,E402
from tools_impl import (  # noqa: F401,E402
    code_exec_tool,
    code_grep,
    dir_tool,
    edit_file,
    shell_tool,
)
from core.exceptions import ToolExecutionError  # noqa: E402
from core.tools.executor import ToolExecutor  # noqa: E402
from core.tools.registry import tool_registry  # noqa: E402

EXECUTOR = ToolExecutor()

_OBS_KEYS = {"tool", "params", "success", "result", "error", "error_type",
             "degraded", "attempts", "duration_ms", "source"}


def _ok(obs):
    assert obs["success"] is True, f"工具执行失败: {obs.get('error')}"
    assert _OBS_KEYS.issubset(obs.keys()), "observation 缺少标准字段"
    payload = obs["result"]
    assert isinstance(payload, dict) and payload.get("success") is True
    return payload


def _fail(obs, keyword=""):
    assert obs["success"] is False
    assert _OBS_KEYS.issubset(obs.keys()), "observation 缺少标准字段"
    if keyword:
        assert keyword in (obs.get("error") or ""), f"错误信息应包含 {keyword!r}: {obs.get('error')}"
    return obs


# ======================================================================
# 注册与标准化结构
# ======================================================================
@pytest.mark.parametrize("name", ["dir_list", "file_edit", "shell_run", "code_run", "code_search"])
def test_coding_tools_registered(name):
    assert tool_registry.has(name)
    spec = tool_registry.get(name)
    assert spec.source == "local"
    assert spec.parameters.get("type") == "object"


# ======================================================================
# dir_list
# ======================================================================
def test_dir_list_basic_and_ignore(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("print('x')\n", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "hidden.txt").write_text("venv", encoding="utf-8")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "README.md").write_text("hello", encoding="utf-8")

    payload = _ok(EXECUTOR.execute("dir_list", {"path": str(tmp_path), "max_depth": 2}))
    assert "src" in payload["content"]
    assert "README.md" in payload["content"]
    assert ".venv" not in payload["content"]      # 噪声目录被过滤
    assert "__pycache__" not in payload["content"]
    assert payload["entries"] >= 2


def test_dir_list_missing_dir():
    obs = EXECUTOR.execute("dir_list", {"path": "Z:/no/such/dir__xyz"})
    _fail(obs, "不存在")


def test_dir_list_depth(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "b").mkdir()
    (tmp_path / "a" / "b" / "c.py").write_text("1", encoding="utf-8")
    payload = _ok(EXECUTOR.execute("dir_list", {"path": str(tmp_path), "max_depth": 1}))
    assert "a" in payload["content"]
    assert "c.py" not in payload["content"]  # 深度1不进入 a/b


# ======================================================================
# file_edit
# ======================================================================
def test_file_edit_unique_replace(tmp_path):
    target = tmp_path / "code.py"
    target.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    payload = _ok(EXECUTOR.execute("file_edit", {
        "path": str(target),
        "old_string": "return a - b",
        "new_string": "return a + b",
    }))
    assert payload["replaced"] == 1
    assert "return a + b" in target.read_text(encoding="utf-8")
    diff = payload["content"]
    assert "-    return a - b" in diff and "+    return a + b" in diff  # 输出diff（含缩进）


def test_file_edit_old_not_found(tmp_path):
    target = tmp_path / "f.txt"
    original = "line1\nline2\n"
    target.write_text(original, encoding="utf-8")
    obs = EXECUTOR.execute("file_edit", {
        "path": str(target), "old_string": "NO_SUCH_STRING", "new_string": "x",
    })
    _fail(obs, "找不到 old_string")
    assert target.read_text(encoding="utf-8") == original  # 禁止全量覆盖：文件未被改动


def test_file_edit_multiple_requires_replace_all(tmp_path):
    target = tmp_path / "f.txt"
    target.write_text("todo\n todo\n", encoding="utf-8")
    obs = EXECUTOR.execute("file_edit", {
        "path": str(target), "old_string": "todo", "new_string": "done",
    })
    _fail(obs, "replace_all")
    payload = _ok(EXECUTOR.execute("file_edit", {
        "path": str(target), "old_string": "todo", "new_string": "done", "replace_all": True,
    }))
    assert payload["replaced"] == 2
    assert target.read_text(encoding="utf-8") == "done\n done\n"


def test_file_edit_param_schema_rejects_empty_old(tmp_path):
    # schema 层拦截：old_string 缺失 → ToolParamError（复用executor参数校验）
    obs = EXECUTOR.execute("file_edit", {"path": str(tmp_path / "f.txt"), "new_string": "x"})
    assert obs["success"] is False and obs["error_type"] == "ToolParamError"


# ======================================================================
# shell_run
# ======================================================================
def test_shell_run_echo():
    payload = _ok(EXECUTOR.execute("shell_run", {"command": "echo evan_agent_ok", "timeout_seconds": 10}))
    assert "evan_agent_ok" in payload["content"]
    assert payload["exit_code"] == 0


@pytest.mark.parametrize("danger", ["rm -rf /", "format C:", "shutdown /s /t 0", "rd /s /q C:\\proj"])
def test_shell_run_dangerous_blocked(danger):
    obs = EXECUTOR.execute("shell_run", {"command": danger})
    _fail(obs, "拦截")


def test_shell_run_timeout():
    cmd = "ping -n 5 127.0.0.1" if sys.platform.startswith("win") else "sleep 5"
    obs = EXECUTOR.execute("shell_run", {"command": cmd, "timeout_seconds": 1})
    # 工具内部捕获超时 → 执行成功但业务结果为失败（标准化observation + 业务payload双层结构）
    assert obs["success"] is True
    assert obs["result"]["success"] is False
    assert "超时" in obs["result"]["error"]


def test_shell_run_nonzero_exit():
    obs = EXECUTOR.execute("shell_run", {"command": "exit 3", "timeout_seconds": 10})
    assert obs["success"] is True
    assert obs["result"]["success"] is False
    assert obs["result"]["exit_code"] == 3


# ======================================================================
# code_run
# ======================================================================
def test_code_run_success():
    payload = _ok(EXECUTOR.execute("code_run", {"code": "print(2 ** 17)", "timeout_seconds": 15}))
    assert "131072" in payload["content"]


def test_code_run_exception_captured():
    obs = EXECUTOR.execute("code_run", {"code": "raise ValueError('boom-demo')"})
    assert obs["success"] is True               # 工具执行本身成功（子进程正常退出路径）
    assert obs["result"]["success"] is False    # 业务层：代码抛异常
    assert "boom-demo" in obs["result"]["error"]


def test_code_run_timeout():
    obs = EXECUTOR.execute("code_run", {"code": "import time; time.sleep(5)", "timeout_seconds": 1})
    assert obs["success"] is True
    assert obs["result"]["success"] is False
    assert "超时" in obs["result"]["error"]


def test_code_run_empty_code():
    obs = EXECUTOR.execute("code_run", {"code": "   "})
    _fail(obs, "code 不能为空")


# ======================================================================
# code_search
# ======================================================================
def test_code_search_found(tmp_path):
    (tmp_path / "a.py").write_text("def hello():\n    pass\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("hello = 1\n", encoding="utf-8")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "c.py").write_text("hello\n", encoding="utf-8")
    payload = _ok(EXECUTOR.execute("code_search", {"pattern": "hello", "path": str(tmp_path)}))
    assert payload["match_count"] == 2  # __pycache__ 内文件被过滤
    files = {m["file"] for m in payload["matches"]}
    assert files == {"a.py", "b.py"}
    for m in payload["matches"]:
        assert m["line"] >= 1           # 返回行号
    assert "a.py:1" in payload["content"]


def test_code_search_include_glob_and_case(tmp_path):
    (tmp_path / "x.py").write_text("EVAN_MARKER\n", encoding="utf-8")
    (tmp_path / "y.txt").write_text("evan_marker\n", encoding="utf-8")
    payload = _ok(EXECUTOR.execute("code_search", {
        "pattern": "evan_marker", "path": str(tmp_path), "include": "*.py",
    }))
    assert payload["match_count"] == 1
    assert payload["matches"][0]["file"] == "x.py"


def test_code_search_no_match(tmp_path):
    payload = _ok(EXECUTOR.execute("code_search", {"pattern": "zzz_not_there", "path": str(tmp_path)}))
    assert payload["match_count"] == 0
    assert payload["content"] == "无匹配结果"


def test_code_search_bad_root():
    obs = EXECUTOR.execute("code_search", {"pattern": "x", "path": "Z:/no/such__dir"})
    _fail(obs, "不存在")
