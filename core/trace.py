"""core/trace.py — Trace 管理器：记录 Agent 全链路运行过程并导出 JSON。

每条 TraceRecord 必携带：
- session_id：会话标识
- agent_name：角色名称（取自 profile，供可视化区分多角色）
- step：所处步数
- timestamp：时间戳
- event_type：事件类型
  session_start / llm_call / llm_response / tool_call / tool_observation /
  tool_retry / error / session_end / mcp_*（MCP分支复用）
- payload：事件内容（llm输入输出、工具调用、observation 等）
- error：异常信息（可选）

支持导出 JSON 文件写入 traces_output/ 目录，供 app/visualize 消费。
线程安全；提供「当前活跃会话」线程上下文，供工具层（如 MCP Client）自动埋点。
"""

import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

from core.exceptions import TraceError

# 项目根目录（Evan Agent/）与默认 Trace 输出目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_TRACE_DIR = os.path.join(PROJECT_ROOT, "traces_output")

EVENT_TYPES = (
    "session_start",
    "llm_call",
    "llm_response",
    "tool_call",
    "tool_observation",
    "tool_retry",
    "error",
    "session_end",
)


@dataclass
class TraceRecord:
    """单条 Trace 记录。"""

    session_id: str
    agent_name: str
    step: int
    event_type: str
    timestamp: float
    payload: dict = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


class TraceManager:
    """会话级 Trace 收集与导出（内存存储 + JSON 文件导出）。"""

    def __init__(self, output_dir: Optional[str] = None):
        self.output_dir = output_dir or os.getenv("AGENT_TRACE_DIR") or DEFAULT_TRACE_DIR
        self._lock = threading.RLock()
        self._sessions: Dict[str, dict] = {}
        self._active = threading.local()

    # --------------------------------------------------------------
    # 会话生命周期
    # --------------------------------------------------------------
    def start_session(self, session_id: str, agent_name: str, meta: Optional[dict] = None):
        """开始一个会话的 Trace 收集（重复调用则重置该会话）。"""
        with self._lock:
            self._sessions[session_id] = {
                "session_id": session_id,
                "agent_name": agent_name,
                "started_at": time.time(),
                "meta": meta or {},
                "records": [],
            }

    def end_session(self, session_id: str, summary: Optional[dict] = None):
        """标记会话结束（写入 summary）。"""
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return
            session["ended_at"] = time.time()
            session["summary"] = summary or {}

    # --------------------------------------------------------------
    # 记录
    # --------------------------------------------------------------
    def record(
        self,
        session_id: str,
        agent_name: str,
        step: int,
        event_type: str,
        payload: Optional[dict] = None,
        error: Optional[str] = None,
        timestamp: Optional[float] = None,
    ) -> TraceRecord:
        """追加一条 Trace 记录（每条记录均携带角色名称）。"""
        rec = TraceRecord(
            session_id=str(session_id),
            agent_name=str(agent_name),
            step=int(step),
            event_type=event_type,
            timestamp=timestamp if timestamp is not None else time.time(),
            payload=payload or {},
            error=error,
        )
        with self._lock:
            session = self._sessions.get(rec.session_id)
            if session is None:
                # 未显式 start 的会话自动创建，保证记录不丢失
                session = {
                    "session_id": rec.session_id,
                    "agent_name": rec.agent_name,
                    "started_at": rec.timestamp,
                    "meta": {},
                    "records": [],
                }
                self._sessions[rec.session_id] = session
            if session["agent_name"] != rec.agent_name:
                session["agent_name"] = rec.agent_name
            session["records"].append(rec)
        return rec

    # --------------------------------------------------------------
    # 当前活跃会话上下文（供工具层 / MCP Client 自动埋点）
    # --------------------------------------------------------------
    def set_active_session(self, session_id: str, agent_name: str, step: int = 0):
        self._active.session_id = session_id
        self._active.agent_name = agent_name
        self._active.step = step

    def set_active_step(self, step: int):
        self._active.step = int(step)

    def clear_active_session(self):
        self._active.session_id = None
        self._active.agent_name = None
        self._active.step = 0

    def record_auto(self, event_type: str, payload: Optional[dict] = None, error: Optional[str] = None):
        """向当前线程的活跃会话写入一条记录；无活跃会话时静默跳过。"""
        session_id = getattr(self._active, "session_id", None)
        if not session_id:
            return None
        return self.record(
            session_id=session_id,
            agent_name=getattr(self._active, "agent_name", "unknown"),
            step=getattr(self._active, "step", 0),
            event_type=event_type,
            payload=payload,
            error=error,
        )

    # --------------------------------------------------------------
    # 读取与导出
    # --------------------------------------------------------------
    def get_records(self, session_id: str) -> List[dict]:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return []
            return [r.to_dict() for r in session["records"]]

    def has_session(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._sessions

    def _build_session_doc(self, session_id: str) -> dict:
        session = self._sessions.get(session_id)
        if session is None:
            raise TraceError(f"会话 {session_id} 无 Trace 数据")
        records = [r.to_dict() for r in session["records"]]
        event_counts: Dict[str, int] = {}
        error_count = 0
        for r in records:
            event_counts[r["event_type"]] = event_counts.get(r["event_type"], 0) + 1
            if r["event_type"] == "error" or r.get("error"):
                error_count += 1
        summary = dict(session.get("summary") or {})
        summary.update(
            {
                "total_records": len(records),
                "event_counts": event_counts,
                "error_count": error_count,
                "agent_name": session["agent_name"],
            }
        )
        return {
            "session_id": session["session_id"],
            "agent_name": session["agent_name"],  # 角色名称：可视化按角色区分
            "started_at": session["started_at"],
            "ended_at": session.get("ended_at"),
            "meta": session.get("meta", {}),
            "summary": summary,
            "records": records,
        }

    def export_session(self, session_id: str, output_dir: Optional[str] = None) -> str:
        """导出单个会话 Trace 到 JSON 文件，返回文件路径。"""
        out_dir = output_dir or self.output_dir
        with self._lock:
            doc = self._build_session_doc(session_id)
        os.makedirs(out_dir, exist_ok=True)
        safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(session_id))
        path = os.path.join(out_dir, f"{safe_id}.json")
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(doc, f, ensure_ascii=False, indent=2)
        except OSError as e:
            raise TraceError(f"Trace 导出失败: {e}", detail={"path": path}) from e
        return path

    def export_all(self, output_dir: Optional[str] = None) -> List[str]:
        """导出全部会话 Trace。"""
        with self._lock:
            ids = list(self._sessions.keys())
        return [self.export_session(sid, output_dir) for sid in ids]


# 全局单例：core 内核与各扩展（MCP分支）共用同一 Trace 体系
trace_manager = TraceManager()
