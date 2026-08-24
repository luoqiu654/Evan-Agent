"""app/web/components.py — Web 前端通用 UI 组件。

提供：
- render_message(role, content)          对话气泡（user 右侧浅蓝 / assistant 左侧白色 /
                                          system 灰色居中；长内容折叠）
- render_tool_call_card(...)              工具调用卡片（成功绿/失败红/降级橙）
- render_status_badge(status, text)       彩色状态标签
- format_timestamp(ts)                    时间戳格式化 YYYY-MM-DD HH:MM:SS
"""

import html
import json
from datetime import datetime
from typing import Any, Dict, Optional

import streamlit as st

# ---------------------------------------------------------------------------
# 状态标签样式（success 绿 / fail 红 / warning 橙 / info 蓝）
# ---------------------------------------------------------------------------
_BADGE_STYLES = {
    "success": ("background-color:#e8f5e9;color:#2e7d32;border:1px solid #a5d6a7;", "✅"),
    "fail": ("background-color:#ffebee;color:#c62828;border:1px solid #ef9a9a;", "❌"),
    "warning": ("background-color:#fff3e0;color:#ef6c00;border:1px solid #ffcc80;", "⚠️"),
    "info": ("background-color:#e3f2fd;color:#1565c0;border:1px solid #90caf9;", "ℹ️"),
}


def format_timestamp(ts: Optional[float]) -> str:
    """时间戳（float/int 秒）转 'YYYY-MM-DD HH:MM:SS'；无效值返回 '-'。"""
    if ts is None:
        return "-"
    try:
        return datetime.fromtimestamp(float(ts)).strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError, OSError, OverflowError):
        return "-"


def render_status_badge(status: str, text: str) -> None:
    """渲染彩色状态标签：success / fail / warning / info。"""
    style, icon = _BADGE_STYLES.get(status, _BADGE_STYLES["info"])
    st.markdown(
        f'<span style="{style}display:inline-block;padding:2px 10px;border-radius:12px;'
        f'font-size:0.85em;font-weight:600;margin:2px 0;">'
        f"{icon} {html.escape(str(text))}</span>",
        unsafe_allow_html=True,
    )


def render_message(role: str, content: str) -> None:
    """渲染一条对话消息。

    - role="user"      ：右侧气泡（列偏移实现右对齐）
    - role="assistant" ：左侧气泡
    - role="system"    ：灰色小字，居中
    - 内容超过 500 字：默认只展开前 300 字，其余折叠进 expander
    - 内部用 st.markdown 渲染，支持 Markdown 与代码块
    """
    content = str(content or "")

    if role == "system":
        preview = html.escape(content[:500]) + ("…" if len(content) > 500 else "")
        st.markdown(
            f'<div style="text-align:center;color:#9e9e9e;font-size:0.85em;'
            f'background:#f5f5f5;border-radius:8px;padding:4px 10px;margin:2px 0;">'
            f"{preview}</div>",
            unsafe_allow_html=True,
        )
        return

    long_text = len(content) > 500
    body = (content[:300] + "\n\n*……（内容较长，已折叠）*") if long_text else content

    if role == "user":
        _, col = st.columns([1, 2.4])  # 右侧
    else:
        col, _ = st.columns([2.4, 1])  # 左侧
    with col:
        with st.chat_message("user" if role == "user" else "assistant"):
            st.markdown(body)
            if long_text:
                with st.expander(f"展开全文（共 {len(content)} 字）"):
                    st.markdown(content)


def _fmt_result(result: Any) -> str:
    """工具结果转可展示文本（str 直接返回，其他 JSON 序列化）。"""
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    try:
        return json.dumps(result, ensure_ascii=False, default=str, indent=2)
    except (TypeError, ValueError):
        return str(result)


def render_tool_call_card(
    tool_name: str,
    arguments: Optional[dict],
    observation: Optional[dict],
    step_info: Optional[str] = None,
) -> None:
    """渲染工具调用卡片。

    observation 标准化字段：success / result / error / error_type /
    attempts / duration_ms / degraded / source。
    卡片标题：[ok]/[fail] 工具名（执行时间 Xms，重试 Y 次）；
    成功绿标 / 失败红标 / 降级橙标；展开显示参数 JSON 与结果（前 1000 字，超出折叠）。
    """
    observation = observation or {}
    success = bool(observation.get("success"))
    degraded = bool(observation.get("degraded"))

    # 尝试次数：成功时 attempts>=1（重试次数 = attempts-1）；失败时 executor 置 0
    try:
        attempts = int(observation.get("attempts") or 0)
    except (TypeError, ValueError):
        attempts = 0
    retries = max(attempts - 1, 0) if success else 0

    duration_ms = observation.get("duration_ms")
    if success and degraded:
        badge_status, label, badge_text = "warning", "降级", "降级执行"
    elif success:
        badge_status, label, badge_text = "success", "ok", "执行成功"
    else:
        badge_status, label, badge_text = "fail", "fail", "执行失败"

    title = f"[{label}] {tool_name}"
    time_bits = []
    if duration_ms is not None:
        time_bits.append(f"执行时间 {duration_ms}ms")
    if retries > 0:
        time_bits.append(f"重试 {retries} 次")
    if time_bits:
        title += f"（{', '.join(time_bits)}）"

    with st.expander(title, expanded=False):
        col1, col2 = st.columns([2, 1])
        with col1:
            render_status_badge(badge_status, badge_text)
        with col2:
            if step_info:
                st.caption(str(step_info))

        st.markdown("**参数**")
        try:
            args_text = json.dumps(arguments or {}, ensure_ascii=False, default=str, indent=2)
        except (TypeError, ValueError):
            args_text = str(arguments)
        st.code(args_text, language="json")

        st.markdown("**结果**")
        if not success:
            st.code(str(observation.get("error") or "(无错误信息)")[:1000], language="text")
            if observation.get("error_type"):
                st.caption(f"错误类型: {observation.get('error_type')}")
        else:
            result_text = _fmt_result(observation.get("result"))
            if not result_text:
                st.caption("（无返回内容）")
            elif len(result_text) > 1000:
                st.code(result_text[:1000] + "\n…（截断）", language="text")
                with st.expander(f"结果超长（共 {len(result_text)} 字），展开查看全部"):
                    st.code(result_text, language="text")
            else:
                st.code(result_text, language="text")

        if degraded and observation.get("degraded_note"):
            render_status_badge("warning", str(observation["degraded_note"]))
        if observation.get("source"):
            st.caption(f"source: {observation.get('source')}")
