"""app/web/trace_panel.py — 右侧 Trace 详情面板。

- Trace 文件选择：traces_output/{session_id}/ 下全部 .json，按修改时间降序，默认最新；
- 会话元信息：st.metric 展示（不用 st.dataframe，避免 pyarrow 混合类型 bug）；
- ReAct 步骤时间线：复用 app/visualize/trace_render.py 的解析函数，
  每步一个 expander（llm_response / tool_observation / error 默认展开）；
- 事件过滤：全部 / 仅工具调用 / 仅错误 / 仅模型输出。

只消费 core 导出的 trace JSON，不修改 core 任何代码。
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
from app.visualize import trace_render  # noqa: E402

FILTER_OPTIONS = ["全部", "仅工具调用", "仅错误", "仅模型输出"]
TOOL_EVENTS = ("tool_call", "tool_observation", "tool_retry")


def _list_trace_files(trace_dir: str) -> list:
    """列出目录下全部 trace json 文件，按修改时间降序 [(文件名, mtime), ...]。"""
    if not trace_dir or not os.path.isdir(trace_dir):
        return []
    files = []
    for fn in os.listdir(trace_dir):
        if not fn.endswith(".json"):
            continue
        path = os.path.join(trace_dir, fn)
        try:
            files.append((fn, os.path.getmtime(path)))
        except OSError:
            continue
    files.sort(key=lambda x: x[1], reverse=True)
    return files


def _apply_filter(steps: list, selected: list) -> list:
    """按多选过滤条件筛选步骤条目。"""
    if not selected or "全部" in selected:
        return steps
    out = []
    for entry in steps:
        et = entry.get("event_type")
        if "仅工具调用" in selected and et in TOOL_EVENTS:
            out.append(entry)
        elif "仅错误" in selected and (et == "error" or entry.get("error")):
            out.append(entry)
        elif "仅模型输出" in selected and et == "llm_response":
            out.append(entry)
    return out


def _render_step(entry: dict) -> None:
    """渲染单个步骤 expander（内容按 event_type 分支）。"""
    et = entry.get("event_type")
    expanded = et in ("llm_response", "tool_observation", "error")
    title = f"Step {entry.get('step', 0)} · {entry.get('title', et)} · {entry.get('time', '')}"

    with st.expander(title, expanded=expanded):
        if et == "llm_response":
            if entry.get("content"):
                st.markdown("**模型文本输出**")
                st.markdown(str(entry["content"]))
            for tc in entry.get("tool_calls") or []:
                st.markdown(f"**请求调用工具** `{tc.get('name')}`")
                st.code(json.dumps(tc.get("arguments") or {}, ensure_ascii=False,
                                   default=str), language="json")
            if entry.get("finish_reason"):
                st.caption(f"finish_reason: `{entry.get('finish_reason')}`")

        elif et == "tool_call":
            st.markdown(f"**调用工具** `{entry.get('tool')}`")
            st.code(json.dumps(entry.get("arguments") or {}, ensure_ascii=False,
                               default=str, indent=2), language="json")

        elif et == "tool_observation":
            ok = bool(entry.get("success"))
            components.render_status_badge("success" if ok else "fail",
                                           "执行成功" if ok else "执行失败")
            if entry.get("degraded"):
                components.render_status_badge("warning", "降级执行")
            st.caption(f"尝试 {entry.get('attempts')} 次 · 耗时 {entry.get('duration_ms')}ms")
            if ok:
                result = entry.get("result")
                text = result if isinstance(result, str) else json.dumps(
                    result, ensure_ascii=False, default=str, indent=2)
                st.code(str(text)[:1500], language="text")
            else:
                st.error(str(entry.get("obs_error") or "未知错误"))

        elif et == "tool_retry":
            st.warning(f"重试 `{entry.get('tool')}` 第 {entry.get('attempt')} 次"
                       f"（退避 {entry.get('delay_seconds')}s）")
            st.code(str(entry.get("retry_error") or ""), language="text")

        elif et == "error":
            st.error(f"阶段：`{entry.get('phase')}`\n\n{entry.get('error')}")

        elif et == "session_start":
            st.caption(f"工具白名单: `{entry.get('allowed_tools')}`")
            st.caption(f"max_step: `{entry.get('max_step')}`")

        elif et == "session_end":
            st.markdown(f"**终止原因** `{entry.get('done_reason')}` · 步数 {entry.get('steps')}")
            st.caption(f"最终回答预览：{entry.get('answer_preview')}")

        elif entry.get("mcp_payload") is not None:  # MCP 分支埋点事件
            st.code(json.dumps(entry["mcp_payload"], ensure_ascii=False,
                               default=str, indent=2)[:1500], language="json")


def render_trace_panel(session_id: str) -> None:
    """渲染右侧 Trace 详情面板。"""
    sm: SessionManager = st.session_state["session_manager"]
    rec = sm.get(session_id)

    st.markdown("### 🔍 Trace 详情")
    if rec is None:
        st.info("暂无 Trace 数据")
        return
    trace_dir = rec.get("trace_dir") or ""

    files = _list_trace_files(trace_dir)
    if not files:
        st.info("暂无 Trace 数据（发送一条消息后自动生成）")
        return

    names = [fn for fn, _ in files]
    choice = st.selectbox(
        "Trace 文件（按时间降序）",
        range(len(names)),
        format_func=lambda i: names[i],
        index=0,  # 默认最新
        key=f"trace_file_{session_id}",
    )
    selected_file = names[choice]
    st.caption(f"共 {len(names)} 个 trace 文件 · 选中：`{selected_file}`")

    # 加载并解析（复用 trace_render，不重写）
    try:
        with open(os.path.join(trace_dir, selected_file), "r", encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError) as e:
        st.error(f"读取 trace 文件失败: {e}")
        return

    rendered = trace_render.render_session(doc)
    summary = rendered.get("summary") or {}

    # ---------------- 会话元信息（st.metric，不用 dataframe） ----------------
    m1, m2 = st.columns(2)
    m1.metric("角色", rendered.get("agent_name", "-"))
    m2.metric("步数", summary.get("steps", "-"))
    m3, m4 = st.columns(2)
    m3.metric("工具调用", summary.get("tool_calls", "-"))
    m4.metric("错误数", summary.get("error_count", 0))
    m5, m6 = st.columns(2)
    m5.metric("终止原因", summary.get("done_reason", "-") or "-")
    m6.metric("记录数", summary.get("total_records", len(doc.get("records") or [])))
    st.caption(
        f"session_id：`{rendered.get('session_id', '-')}` · "
        f"开始时间：{components.format_timestamp(rendered.get('started_at'))}"
    )

    # ---------------- 事件过滤 + ReAct 步骤时间线 ----------------
    selected_filters = st.multiselect(
        "事件过滤",
        FILTER_OPTIONS,
        default=["全部"],
        key=f"trace_filter_{session_id}",
    )
    steps = trace_render.render_steps(doc)
    filtered = _apply_filter(steps, selected_filters)

    st.markdown(f"**ReAct 步骤时间线**（{len(filtered)}/{len(steps)} 条）")
    if not filtered:
        st.caption("当前过滤条件下没有匹配的记录")
        return
    for entry in filtered:
        _render_step(entry)
