"""core/memory.py — AgentState 数据类 + Session 状态管理（内存存储）。

- 严格 Session 隔离：每个 session_id 对应独立 AgentState，互不可见；
  重复创建抛 SessionAlreadyExistsError，访问不存在会话抛 SessionNotFoundError。
- AgentState 字段：session_id、profile配置、step_count、messages、
  tool_call_history、observation_history、error_records、is_done、done_reason。
- 提供创建会话、读取、保存状态接口；线程安全。
"""

import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from core.exceptions import SessionAlreadyExistsError, SessionNotFoundError

DEFAULT_PROFILE = {
    "agent_name": "default_agent",
    "system_prompt": "你是一个严谨的任务执行智能体，请按需调用工具完成任务。",
    "allowed_tools": None,  # None 表示允许全部已注册工具
    "max_step": 8,
    "llm_temperature": 0.0,
}


@dataclass
class AgentState:
    """单个 Agent 会话的完整状态。"""

    session_id: str
    agent_name: str
    profile: Dict[str, Any]
    step_count: int = 0
    messages: List[Dict[str, Any]] = field(default_factory=list)
    tool_call_history: List[Dict[str, Any]] = field(default_factory=list)
    observation_history: List[Dict[str, Any]] = field(default_factory=list)
    error_records: List[Dict[str, Any]] = field(default_factory=list)
    is_done: bool = False
    done_reason: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    run_started_at: Optional[float] = None

    # ------------------------------------------------------------------
    def record_error(self, step: int, error_type: str, message: str):
        """记录一条错误（异常写入状态，供评测与可视化消费）。"""
        self.error_records.append(
            {
                "step": step,
                "error_type": error_type,
                "message": str(message),
                "timestamp": time.time(),
            }
        )

    def append_tool_call(self, step: int, tool_name: str, arguments: dict):
        self.tool_call_history.append(
            {"step": step, "tool": tool_name, "arguments": arguments, "timestamp": time.time()}
        )

    def append_observation(self, observation: dict):
        self.observation_history.append(observation)

    def to_dict(self) -> dict:
        return asdict(self)


class SessionStore:
    """Session 状态管理器：内存存储 + 严格隔离。"""

    def __init__(self):
        self._lock = threading.RLock()
        self._sessions: Dict[str, AgentState] = {}

    # ------------------------------------------------------------------
    # 创建 / 读取 / 保存
    # ------------------------------------------------------------------
    def create_session(self, session_id: str, profile_config: Optional[dict] = None) -> AgentState:
        """创建独立会话。session_id 重复时抛 SessionAlreadyExistsError。"""
        if not session_id or not isinstance(session_id, str):
            raise SessionNotFoundError("session_id 必须为非空字符串")

        profile = dict(DEFAULT_PROFILE)
        if profile_config:
            # 合并用户提供的 profile 字段（允许携带扩展字段如 llm、max_run_seconds 等）
            profile.update(profile_config)

        agent_name = str(profile.get("agent_name") or "default_agent")
        system_prompt = profile.get("system_prompt") or DEFAULT_PROFILE["system_prompt"]

        state = AgentState(
            session_id=session_id,
            agent_name=agent_name,
            profile=profile,
            messages=[{"role": "system", "content": str(system_prompt)}],
        )

        with self._lock:
            if session_id in self._sessions:
                raise SessionAlreadyExistsError(
                    f"会话 {session_id} 已存在，禁止重复创建（Session 严格隔离）"
                )
            self._sessions[session_id] = state
        return state

    def get_state(self, session_id: str) -> AgentState:
        """读取会话状态；不存在时抛 SessionNotFoundError。"""
        with self._lock:
            state = self._sessions.get(session_id)
        if state is None:
            raise SessionNotFoundError(
                f"会话 {session_id} 不存在", detail={"known_sessions": list(self._sessions.keys())[:20]}
            )
        return state

    def save_state(self, state: AgentState) -> AgentState:
        """保存（更新）会话状态。"""
        if state is None or not getattr(state, "session_id", None):
            raise SessionNotFoundError("save_state 需要有效的 AgentState")
        state.updated_at = time.time()
        with self._lock:
            if state.session_id not in self._sessions:
                raise SessionNotFoundError(f"会话 {state.session_id} 不存在，无法保存")
            self._sessions[state.session_id] = state
        return state

    # ------------------------------------------------------------------
    # 辅助接口
    # ------------------------------------------------------------------
    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def has_session(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._sessions

    def list_sessions(self) -> List[str]:
        with self._lock:
            return list(self._sessions.keys())

    def snapshot(self, session_id: str) -> dict:
        """会话状态深拷贝快照（只读视图）。"""
        return self.get_state(session_id).to_dict()

    def clear(self):
        """清空全部会话（仅测试使用）。"""
        with self._lock:
            self._sessions.clear()


# 全局单例：全局唯一 Session 存储，保证跨模块会话隔离一致
session_store = SessionStore()
