"""app/web/chat_single.py — 单 Agent 对话页（Web 版）。

- 对话历史：从 agent.state.messages 解析（首条 system 不显示；user/assistant 渲染气泡；
  tool 消息与前置 assistant.tool_calls 按 tool_call_id 配对渲染为工具卡片）
- 历史解析结果缓存在 st.session_state["chat_history"]（按消息条数失效，避免每次重跑重解析）
- 发送流程：st.form（Ctrl+Enter 提交）→ agent_run → record_message → trace 轮转 →
  本次运行的统计与工具卡片（读取轮转后的 trace 文件，取最后一条 session_end 之后的记录）
- 复用 app/session_manager.SessionManager 与 core.agent.agent_run，不修改 core。
"""

import json
import os
import sys

# 项目根目录注入 sys.path
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st  # noqa: E402

from app.session_manager import SessionManager  # noqa: E402
from app.web import components  # noqa: E402
from core.agent import agent_run  # noqa: E402


# ---------------------------------------------------------------------------
# 对话历史解析（带缓存）
# ---------------------------------------------------------------------------
def _try_json(text: str) -> dict:
    """尝试解析 JSON 字符串，失败返回空 dict。"""
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except (TypeError, ValueError):
        return {}


def _parse_history(messages: list) -> list:
    """把 agent.state.messages 解析为渲染条目列表。

    - 首条 system_prompt 跳过；
    - user / assistant → 气泡（assistant 若携带 tool_calls，先渲染文本再登记待配对调用）；
    - tool 消息 → 与 assistant.tool_calls 按 tool_call_id 配对 → 工具卡片
      （消息内容即 observation 的 JSON 序列化，可完整还原执行详情）。
    """
    items: list = []
    pending_calls: dict = {}  # tool_call_id -> {"tool", "arguments"}
    for index, msg in enumerate(messages):
        role = msg.get("role")
        if role == "system":
            continue
        if role == "user":
            items.append({"type": "user", "index": index,
                          "content": str(msg.get("content") or "")})
        elif role == "assistant":
            content = str(msg.get("content") or "")
            if content.strip():
                items.append({"type": "assistant", "index": index, "content": content})
            for tc in msg.get("tool_calls") or []:
                call_id = tc.get("id")
                fn = tc.get("function") or {}
                pending_calls[call_id] = {
                    "tool": fn.get("name") or "unknown",
                    "arguments": _try_json(fn.get("arguments") or "{}"),
                }
        elif role == "tool":
            call = pending_calls.pop(msg.get("tool_call_id"), None) or {}
            observation = _try_json(str(msg.get("content") or ""))
            if not observation.get("tool"):
                observation["tool"] = msg.get("name") or call.get("tool") or "unknown"
            items.append({
                "type": "tool",
                "index": index,
                "tool": call.get("tool") or msg.get("name") or "unknown",
                "arguments": call.get("arguments") or observation.get("params") or {},
                "observation": observation,
            })
    return items


def _get_history(session_id: str, messages: list) -> list:
    """带缓存的对话历史解析（消息条数变化时失效重解析）。"""
    cache = st.session_state.setdefault("chat_history", {})
    entry = cache.get(session_id)
    if entry and entry.get("count") == len(messages):
        return entry["items"]
    items = _parse_history(messages)
    cache[session_id] = {"count": len(messages), "items": items}
    return items


# ---------------------------------------------------------------------------
# 本次运行工具卡片：读取 trace 文件
# ---------------------------------------------------------------------------
def _extract_tool_cards(trace_path: str) -> list:
    """从 trace 文件提取最后一次 run 的工具调用卡片数据。

    trace 文件内记录按 run 累积（同一会话反复 agent_run 追加导出），
    每次 run 以 session_end 收尾。因此最后一次 run 的边界是「倒数第二条
    session_end」（即上一次 run 的结束）；只有一次 run 时取全部记录。
    tool_call 与其紧随的 tool_observation 按出现顺序配对。
    """
    if not trace_path or not os.path.isfile(trace_path):
        return []
    try:
        with open(trace_path, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return []

    records = doc.get("records") or []
    end_indices = [i for i, r in enumerate(records) if r.get("event_type") == "session_end"]
    if len(end_indices) >= 2:
        run_records = records[end_indices[-2] + 1:]
    else:
        run_records = records  # 首次 run：文件内只有本次记录

    cards: list = []
    pending: list = []
    for rec in run_records:
        et = rec.get("event_type")
        payload = rec.get("payload") or {}
        if et == "tool_call":
            pending.append(payload)
        elif et == "tool_observation":
            call = pending.pop(0) if pending else {}
            cards.append({
                "tool": call.get("tool") or payload.get("tool") or "unknown",
                "arguments": call.get("arguments") or payload.get("params") or {},
                "observation": payload,
                "step_info": f"Step {rec.get('step', '?')}",
            })
    return cards


# ---------------------------------------------------------------------------
# 页面渲染
# ---------------------------------------------------------------------------
def _render_run_summary(last_run: dict) -> None:
    """本次运行：状态标签 + 运行统计 + 工具调用卡片（来自 trace 文件）。"""
    result = last_run.get("result") or {}
    st.markdown("**📊 本次运行**")
    done_reason = result.get("done_reason") or "-"
    badge = "success" if done_reason == "final_answer" else "warning"
    components.render_status_badge(badge, f"done: {done_reason}")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("步数", result.get("steps", "-"))
    col2.metric("工具调用", result.get("tool_calls", "-"))
    col3.metric("错误数", result.get("error_count", "-"))
    col4.metric("耗时(秒)", result.get("duration_seconds", "-"))

    for card in last_run.get("tool_cards") or []:
        components.render_tool_call_card(
            card["tool"], card["arguments"], card["observation"], card.get("step_info")
        )


def _handle_send(sm: SessionManager, session_id: str, user_input: str) -> None:
    """发送消息：agent_run → 记账 → trace 轮转 → 记录本次运行 → 刷新。"""
    agent = sm.get_agent(session_id)
    msg_count_before = len(agent.state.messages)
    with st.spinner("Agent 思考中... 调用工具、分析结果中"):
        result = agent_run(agent, user_input)
        sm.record_message(session_id)
        rotated = sm.rotate_trace_file(session_id, result.get("steps", 0))

    tool_cards = _extract_tool_cards(rotated)
    st.session_state["web_last_run"] = {
        "session_id": session_id,
        "result": result,
        "tool_cards": tool_cards,
        "msg_count_before": msg_count_before,
    }
    # 输入框清空：不能在控件已实例化后直接改 widget key，用标记在下次渲染前清空
    st.session_state["web_pending_clear_input"] = True
    st.session_state.pop(f"trace_file_{session_id}", None)  # Trace 面板默认选最新文件
    st.rerun()


def render_chat(session_id: str) -> None:
    """渲染单 Agent 对话页。"""
    sm: SessionManager = st.session_state["session_manager"]
    rec = sm.get(session_id)
    if rec is None:
        st.warning("会话不存在，请刷新页面")
        return

    profile = rec.get("profile") or {}
    st.subheader(f"💬 {rec['display_name']}")
    st.caption(
        f"角色 `{rec.get('role_profile')}` · 模型 "
        f"`{profile.get('llm_provider')}/{profile.get('llm_model') or '默认'}` · "
        f"workspace `{rec['workspace_dir']}`"
    )

    try:
        agent = sm.get_agent(session_id)
    except Exception as e:  # noqa: BLE001 - LLM 配置错误等
        st.error(f"Agent 初始化失败：{type(e).__name__}: {e}")
        st.caption("提示：请在 .env 配置对应厂商 API Key（参考 .env.example），"
                   "或在左侧新建 provider=mock 的会话离线体验。")
        return

    # 发送后清空输入框（必须在 text_area 实例化之前执行）
    if st.session_state.pop("web_pending_clear_input", False):
        st.session_state["chat_input"] = ""

    # ---------------- 对话历史 ----------------
    messages = agent.state.messages
    history = _get_history(session_id, messages)
    last_run = st.session_state.get("web_last_run")
    run_matches = bool(last_run and last_run.get("session_id") == session_id)
    skip_from = last_run.get("msg_count_before") if run_matches else None

    if not any(item["type"] in ("user", "assistant") for item in history):
        st.info("👋 开始对话吧！输入消息，Agent 会按需调用工具（计算、文件读写、代码执行等）。")

    for item in history:
        if item["type"] == "user":
            components.render_message("user", item["content"])
        elif item["type"] == "assistant":
            components.render_message("assistant", item["content"])
        elif item["type"] == "tool":
            # 本次运行的工具卡片改由下方"本次运行"区域渲染（读 trace 文件），避免重复
            if skip_from is not None and item["index"] >= skip_from:
                continue
            components.render_tool_call_card(
                item["tool"], item["arguments"], item["observation"],
                f"历史消息 #{item['index']}",
            )

    # ---------------- 本次运行摘要 ----------------
    if run_matches:
        _render_run_summary(last_run)

    # ---------------- 输入区 ----------------
    st.divider()
    with st.form(key="chat_form", border=False):
        st.text_area(
            "输入消息",
            height=120,
            key="chat_input",
            placeholder="输入消息，Shift+Enter 换行，点击发送或 Ctrl+Enter 提交…",
        )
        submitted = st.form_submit_button("🚀 发送", key="btn_send",
                                          type="primary", use_container_width=True)

    if submitted:
        text = str(st.session_state.get("chat_input") or "").strip()
        if not text:
            st.warning("请输入消息内容")
        else:
            try:
                _handle_send(sm, session_id, text)
            except Exception as e:  # noqa: BLE001 - 运行异常不退出页面
                st.error(f"Agent 运行异常：{type(e).__name__}: {e}")
                try:
                    sm.record_message(session_id)
                except Exception:  # noqa: BLE001
                    pass

    # ---------------- 清空对话 ----------------
    if st.session_state.get("web_confirm_clear"):
        st.warning("确认清空当前会话的全部对话历史？（保留会话与工作区）")
        col_yes, col_no = st.columns(2)
        if col_yes.button("确认清空", key="btn_clear_yes", type="primary", use_container_width=True):
            sm.clear_history(session_id)  # 重建 Agent，保留 session_id 与 workspace
            st.session_state["web_confirm_clear"] = False
            st.session_state.get("chat_history", {}).pop(session_id, None)
            st.session_state["web_last_run"] = None
            st.session_state.pop(f"trace_file_{session_id}", None)
            st.rerun()
        if col_no.button("取消", key="btn_clear_no", use_container_width=True):
            st.session_state["web_confirm_clear"] = False
            st.rerun()
    else:
        if st.button("🗑 清空对话", key="btn_clear_chat", use_container_width=True):
            st.session_state["web_confirm_clear"] = True
            st.rerun()
