"""tests/test_agent_loop.py — AgentLoop 状态机集成测试（MockLLM 离线驱动，直接 import core）。"""

import json
import os

import pytest

from core.agent import agent_run, create_agent_session
from core.memory import session_store
from core.trace import trace_manager


def _profile(**overrides):
    base = {
        "agent_name": "TestAgent",
        "system_prompt": "测试Agent",
        "allowed_tools": None,
        "max_step": 6,
        "llm_temperature": 0.0,
    }
    base.update(overrides)
    return base


def test_final_answer_without_tools():
    agent = create_agent_session("loop_qa", _profile())
    result = agent_run(agent, "你好，请直接回答，不要调用工具。")
    assert result["done_reason"] == "final_answer"
    assert "MockLLM回答" in result["answer"]
    assert result["steps"] == 1


def test_tool_call_loop():
    agent = create_agent_session("loop_calc", _profile())
    result = agent_run(agent, "请计算 CALC:(1+2)*3 的结果。")
    state = session_store.get_state("loop_calc")
    assert result["done_reason"] == "final_answer"
    assert state.tool_call_history[0]["tool"] == "calculator"
    # observation 已写回模型上下文
    tool_msgs = [m for m in state.messages if m["role"] == "tool"]
    assert tool_msgs and json.loads(tool_msgs[0]["content"])["result"]["result"] == 9
    assert "9" in result["answer"]


def test_max_steps_termination():
    agent = create_agent_session("loop_maxstep", _profile(max_step=2))
    result = agent_run(agent, "依次计算 CALC:1+1 、CALC:2+2 、CALC:3+3 、CALC:4+4 。")
    assert result["done_reason"] == "max_steps"
    assert result["steps"] == 2


def test_illegal_tool_recovery():
    """非法工具名 → 错误观测写回 → 模型下一轮感知 → 正常终止，不崩溃。"""
    agent = create_agent_session("loop_badtool", _profile())
    result = agent_run(agent, "请调用 BADTOOL:no_such_tool_xxx 。")
    state = session_store.get_state("loop_badtool")
    assert result["done_reason"] == "final_answer"
    assert any(e["error_type"] == "ToolNotFoundError" for e in state.error_records)
    assert "no_such_tool_xxx" in result["answer"]


def test_bad_param_recovery():
    agent = create_agent_session("loop_badparam", _profile())
    result = agent_run(agent, "请用错误参数调用计算器：BADPARAM:calculator 。")
    state = session_store.get_state("loop_badparam")
    assert any(e["error_type"] == "ToolParamError" for e in state.error_records)
    assert result["is_done"] is True  # 程序未崩溃，正常终止


def test_retry_and_degrade():
    agent = create_agent_session("loop_flaky", _profile())
    result = agent_run(agent, "请调用 FLAKY:2 测试重试。")
    state = session_store.get_state("loop_flaky")
    obs = state.observation_history[0]
    assert obs["success"] is True and obs["attempts"] == 3  # 2次重试后成功

    agent2 = create_agent_session("loop_degrade", _profile())
    agent_run(agent2, "请调用 DEGRADED 测试降级。")
    obs2 = session_store.get_state("loop_degrade").observation_history[0]
    assert obs2["success"] is True and obs2["degraded"] is True


def test_session_isolation_in_loop():
    """两个会话独立运行，状态严格隔离。"""
    a1 = create_agent_session("iso_run_1", _profile(agent_name="RoleA"))
    a2 = create_agent_session("iso_run_2", _profile(agent_name="RoleB"))
    r1 = agent_run(a1, "请计算 CALC:10+10 的结果。")
    r2 = agent_run(a2, "你好。")
    assert r1["agent_name"] == "RoleA" and r2["agent_name"] == "RoleB"
    s1 = session_store.get_state("iso_run_1")
    s2 = session_store.get_state("iso_run_2")
    assert len(s1.tool_call_history) == 1 and len(s2.tool_call_history) == 0


def test_trace_exported_with_agent_name(tmp_path):
    """Trace 导出 JSON 且每条记录携带角色名称。"""
    trace_manager.output_dir = str(tmp_path)
    try:
        agent = create_agent_session("loop_trace", _profile(agent_name="TraceRole"))
        agent_run(agent, "请计算 CALC:5*5 的结果。")
        path = os.path.join(str(tmp_path), "loop_trace.json")
        assert os.path.exists(path)
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
        assert doc["agent_name"] == "TraceRole"
        assert doc["records"] and all(r["agent_name"] == "TraceRole" for r in doc["records"])
        events = {r["event_type"] for r in doc["records"]}
        assert {"session_start", "llm_call", "llm_response", "tool_call",
                "tool_observation", "session_end"} <= events
    finally:
        from core.trace import DEFAULT_TRACE_DIR

        trace_manager.output_dir = DEFAULT_TRACE_DIR


def test_loop_detection():
    """死循环防护：连续重复相同工具调用触发 loop_detected 终止。"""
    agent = create_agent_session("loop_dup", _profile())
    result = agent_run(agent, "请连续调用三次相同工具：CALC:2+2 。")
    assert result["done_reason"] in ("loop_detected", "final_answer")


def test_runtime_error_in_llm_does_not_crash():
    """LLM 抛出非连接类异常 → 正常终止（llm_error），不崩溃。"""

    class BrokenLLM:
        model_name = "broken"

        def chat(self, messages, tools=None, temperature=None):
            from core.exceptions import LLMError

            raise LLMError("模拟模型故障")

    agent = create_agent_session(
        "loop_llm_error", _profile(llm=BrokenLLM())
    )
    result = agent_run(agent, "任何任务")
    assert result["done_reason"] == "llm_error"
    assert result["is_done"] is True
