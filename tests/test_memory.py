"""tests/test_memory.py — Session 状态管理与隔离测试（直接 import core）。"""

import pytest

from core.exceptions import SessionAlreadyExistsError, SessionNotFoundError
from core.memory import AgentState, session_store


def test_create_and_get_session():
    state = session_store.create_session("s1", {"agent_name": "A", "system_prompt": "sp"})
    assert isinstance(state, AgentState)
    assert state.session_id == "s1"
    assert state.agent_name == "A"
    # 初始化包含 system 消息
    assert state.messages and state.messages[0]["role"] == "system"


def test_session_not_found():
    with pytest.raises(SessionNotFoundError):
        session_store.get_state("no_such_session")


def test_duplicate_session_rejected():
    session_store.create_session("dup", {"agent_name": "A"})
    with pytest.raises(SessionAlreadyExistsError):
        session_store.create_session("dup", {"agent_name": "B"})


def test_session_isolation():
    """严格 Session 隔离：两个会话的消息/状态互不影响。"""
    sa = session_store.create_session("iso_a", {"agent_name": "A"})
    sb = session_store.create_session("iso_b", {"agent_name": "B"})
    sa.messages.append({"role": "user", "content": "hello A"})
    sa.step_count = 5

    sb = session_store.get_state("iso_b")
    assert sb.step_count == 0
    assert all(m.get("content") != "hello A" for m in sb.messages)
    assert session_store.get_state("iso_a").step_count == 5


def test_save_state_updates():
    state = session_store.create_session("save_me", {"agent_name": "A"})
    state.is_done = True
    state.done_reason = "final_answer"
    session_store.save_state(state)
    loaded = session_store.get_state("save_me")
    assert loaded.is_done and loaded.done_reason == "final_answer"


def test_error_record_and_histories():
    state = session_store.create_session("hist", {"agent_name": "A"})
    state.record_error(1, "ToolError", "boom")
    state.append_tool_call(1, "calculator", {"expression": "1+1"})
    state.append_observation({"tool": "calculator", "success": True})
    assert len(state.error_records) == 1
    assert state.tool_call_history[0]["tool"] == "calculator"
    assert state.observation_history[0]["success"] is True
    assert "error_records" in state.to_dict()
