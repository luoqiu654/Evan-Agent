"""app/visualize/trace_render.py — 读取 traces_output/ 下的 Trace JSON，转换为可视化友好数据。

【声明】可视化仅演示增强，不作为公共主线 Runtime 验证手段；
本模块只消费 core 导出的 trace 文件，不修改 core 任何代码。
"""

import json
import os
from typing import Any, Dict, List, Optional

# 默认 Trace 目录：项目根/traces_output
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_TRACE_DIR = os.path.join(_PROJECT_ROOT, "traces_output")


def load_trace_files(trace_dir: str = DEFAULT_TRACE_DIR) -> List[Dict[str, Any]]:
    """加载目录下全部 trace JSON 文件（按会话开始时间排序）。"""
    if not os.path.isdir(trace_dir):
        return []
    docs = []
    for filename in os.listdir(trace_dir):
        if not filename.endswith(".json"):
            continue
        path = os.path.join(trace_dir, filename)
        try:
            with open(path, "r", encoding="utf-8") as f:
                doc = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(doc, dict) and "session_id" in doc:
            doc["_file"] = filename
            docs.append(doc)
    docs.sort(key=lambda d: d.get("started_at") or 0)
    return docs


def list_sessions(trace_dir: str = DEFAULT_TRACE_DIR) -> List[Dict[str, Any]]:
    """会话清单：session_id、角色名称、时间、记录数（供下拉选择）。"""
    sessions = []
    for doc in load_trace_files(trace_dir):
        sessions.append(
            {
                "file": doc.get("_file", ""),
                "session_id": doc.get("session_id", ""),
                "agent_name": doc.get("agent_name", "unknown"),
                "started_at": doc.get("started_at"),
                "records": len(doc.get("records", [])),
                "summary": doc.get("summary", {}),
                "done_reason": (doc.get("summary", {}) or {}).get("done_reason", ""),
            }
        )
    return sessions


def group_by_role(trace_dir: str = DEFAULT_TRACE_DIR) -> Dict[str, List[Dict[str, Any]]]:
    """按角色名称分组（区分不同角色记录，支撑多角色协同回放）。"""
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for doc in load_trace_files(trace_dir):
        grouped.setdefault(doc.get("agent_name", "unknown"), []).append(doc)
    return grouped


def _fmt_ts(ts: Optional[float]) -> str:
    if not ts:
        return "-"
    import time as _time

    return _time.strftime("%H:%M:%S", _time.localtime(ts))


_EVENT_TITLES = {
    "session_start": "会话启动",
    "llm_call": "模型调用",
    "llm_response": "模型输出",
    "tool_call": "工具调用",
    "tool_observation": "执行观测（Observation）",
    "tool_retry": "工具重试（退避）",
    "error": "异常",
    "session_end": "会话结束",
}


def render_steps(doc: Dict[str, Any]) -> List[Dict[str, Any]]:
    """把单个会话的 records 转换为可视化友好的步骤时间线。"""
    steps: List[Dict[str, Any]] = []
    records = doc.get("records", [])
    base_ts = doc.get("started_at") or (records[0]["timestamp"] if records else 0)

    for rec in records:
        event_type = rec.get("event_type", "unknown")
        payload = rec.get("payload", {}) or {}
        step_no = rec.get("step", 0)
        offset = round((rec.get("timestamp", 0) - (base_ts or 0)), 3)

        entry: Dict[str, Any] = {
            "step": step_no,
            "event_type": event_type,
            "title": _EVENT_TITLES.get(event_type, event_type),
            "time": _fmt_ts(rec.get("timestamp")),
            "offset_seconds": offset,
            "agent_name": rec.get("agent_name", ""),
            "error": rec.get("error"),
        }

        if event_type == "llm_response":
            entry["content"] = payload.get("content")
            entry["tool_calls"] = payload.get("tool_calls", [])
            entry["finish_reason"] = payload.get("finish_reason")
        elif event_type == "tool_call":
            entry["tool"] = payload.get("tool")
            entry["arguments"] = payload.get("arguments")
        elif event_type == "tool_observation":
            entry["tool"] = payload.get("tool")
            entry["success"] = payload.get("success")
            entry["degraded"] = payload.get("degraded")
            entry["attempts"] = payload.get("attempts")
            entry["result"] = payload.get("result")
            entry["obs_error"] = payload.get("error")
            entry["duration_ms"] = payload.get("duration_ms")
        elif event_type == "tool_retry":
            entry["tool"] = payload.get("tool")
            entry["attempt"] = payload.get("attempt")
            entry["delay_seconds"] = payload.get("delay_seconds")
            entry["retry_error"] = payload.get("error")
        elif event_type == "session_start":
            entry["allowed_tools"] = payload.get("allowed_tools")
            entry["max_step"] = payload.get("max_step")
        elif event_type == "session_end":
            entry["done_reason"] = payload.get("done_reason")
            entry["steps"] = payload.get("steps")
            entry["answer_preview"] = payload.get("answer_preview")
        elif event_type == "error":
            entry["phase"] = payload.get("phase")
        elif event_type.startswith("mcp_"):  # MCP 分支埋点事件
            entry["title"] = f"MCP事件：{event_type}"
            entry["mcp_payload"] = payload

        steps.append(entry)
    return steps


def render_session(doc: Dict[str, Any]) -> Dict[str, Any]:
    """单个会话的完整可视化数据。"""
    return {
        "session_id": doc.get("session_id", ""),
        "agent_name": doc.get("agent_name", "unknown"),
        "started_at": doc.get("started_at"),
        "started_at_text": _fmt_ts(doc.get("started_at")),
        "summary": doc.get("summary", {}),
        "meta": doc.get("meta", {}),
        "steps": render_steps(doc),
    }
