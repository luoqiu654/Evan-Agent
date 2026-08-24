"""app/visualize/streamlit_app.py — Trace 可视化回放界面（Streamlit）。

【声明】可视化仅演示增强，不作为公共主线 Runtime 验证手段；
本界面只消费 core 导出的 traces_output/ Trace JSON 文件，不修改 core 任何代码。

启动方式（在项目根目录 Evan Agent/ 下）：
    streamlit run app/visualize/streamlit_app.py
"""

import json
import os
import sys

# 项目根目录注入 sys.path
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st  # noqa: E402

from app.visualize import trace_render  # noqa: E402

st.set_page_config(page_title="Evan Agent Trace 回放", page_icon=":robot:", layout="wide")
st.title("Evan Agent — 多角色 Agent Runtime Trace 回放")
st.caption("可视化仅演示增强，不作为公共主线 Runtime 验证手段；数据来源：traces_output/ 下 core 导出的 Trace JSON。")

# ---------------------------------------------------------------------------
# 加载数据
# ---------------------------------------------------------------------------
TRACE_DIR = os.environ.get("AGENT_TRACE_DIR") or os.path.join(_PROJECT_ROOT, "traces_output")
sessions = trace_render.list_sessions(TRACE_DIR)

if not sessions:
    st.warning(
        "traces_output/ 目录下暂无 Trace 文件。请先运行评测（python eval/run_eval.py）"
        "或多角色演示（python app/cli_demo.py \"任务\"）生成 Trace。"
    )
    st.stop()

# ---------------------------------------------------------------------------
# 侧边栏：文件选择 + 角色过滤
# ---------------------------------------------------------------------------
st.sidebar.header("会话选择")

role_names = sorted({s["agent_name"] for s in sessions})
selected_roles = st.sidebar.multiselect("按角色过滤（多角色协同回放）", role_names, default=role_names)

filtered = [s for s in sessions if s["agent_name"] in selected_roles]
if not filtered:
    st.warning("所选角色没有 Trace 记录。")
    st.stop()

labels = [
    f"{s['agent_name']} | {s['session_id']} | {s.get('records', 0)}条记录"
    for s in filtered
]
choice = st.sidebar.selectbox("选择 Trace 文件", range(len(labels)), format_func=lambda i: labels[i])
selected = filtered[choice]

# ---------------------------------------------------------------------------
# 主区域：角色信息
# ---------------------------------------------------------------------------
doc = None
with open(os.path.join(TRACE_DIR, selected["file"]), "r", encoding="utf-8") as f:
    doc = json.load(f)
rendered = trace_render.render_session(doc)

col1, col2, col3, col4 = st.columns(4)
col1.metric("角色名称", rendered["agent_name"])
col2.metric("Session", rendered["session_id"][:24] + "…" if len(rendered["session_id"]) > 24 else rendered["session_id"])
summary = rendered["summary"] or {}
col3.metric("步数", summary.get("steps", "-"))
col4.metric("终止原因", summary.get("done_reason", "-"))

st.markdown(
    f"**开始时间：** {rendered['started_at_text']}　|　"
    f"**Trace 记录数：** {len(rendered['steps'])}　|　"
    f"**错误数：** {summary.get('error_count', 0)}"
)

meta = rendered.get("meta", {})
if meta:
    with st.expander("会话配置（profile / 工具白名单）"):
        st.json({
            "system_prompt": str(meta.get("system_prompt", ""))[:300],
            "allowed_tools": meta.get("allowed_tools"),
            "max_step": meta.get("max_step"),
            "llm_model": meta.get("llm_model"),
        }, expanded=True)

# ---------------------------------------------------------------------------
# ReAct 步骤回放
# ---------------------------------------------------------------------------
st.subheader("ReAct 执行步骤回放")
for entry in rendered["steps"]:
    title = f"Step {entry['step']} · {entry['title']} · {entry['time']}"
    body = []

    if entry["event_type"] == "llm_response":
        if entry.get("content"):
            body.append(("模型文本输出", entry["content"]))
        for tc in entry.get("tool_calls") or []:
            body.append((
                f"请求调用工具 `{tc.get('name')}`",
                f"参数：`{json.dumps(tc.get('arguments', {}), ensure_ascii=False)}`",
            ))
    elif entry["event_type"] == "tool_call":
        body.append((
            f"调用工具 `{entry.get('tool')}`",
            f"参数：`{json.dumps(entry.get('arguments', {}), ensure_ascii=False, default=str)}`",
        ))
    elif entry["event_type"] == "tool_observation":
        status = "成功" if entry.get("success") else "失败"
        if entry.get("degraded"):
            status += "（降级）"
        obs_text = json.dumps(entry.get("result"), ensure_ascii=False, default=str) if entry.get("success") else entry.get("obs_error")
        body.append((
            f"`{entry.get('tool')}` 执行{status}（尝试 {entry.get('attempts')} 次 / {entry.get('duration_ms')}ms）",
            str(obs_text)[:2000],
        ))
    elif entry["event_type"] == "tool_retry":
        body.append((
            f"重试 `{entry.get('tool')}` 第 {entry.get('attempt')} 次（退避 {entry.get('delay_seconds')}s）",
            f"上次错误：{entry.get('retry_error')}",
        ))
    elif entry["event_type"] == "session_start":
        body.append(("可用工具白名单", f"`{entry.get('allowed_tools')}`（max_step={entry.get('max_step')}）"))
    elif entry["event_type"] == "session_end":
        body.append((
            f"终止：`{entry.get('done_reason')}`",
            f"最终回答预览：{entry.get('answer_preview')}",
        ))
    elif entry["event_type"] == "error":
        body.append((f"异常（阶段：{entry.get('phase')}）", str(entry.get("error"))))
    elif entry.get("mcp_payload") is not None:
        body.append(("MCP 事件", json.dumps(entry["mcp_payload"], ensure_ascii=False, default=str)[:1500]))

    is_error = entry["event_type"] == "error" or entry.get("error")
    with st.expander(title, expanded=(entry["event_type"] in ("llm_response", "tool_observation", "error"))):
        for label, content in body:
            if is_error:
                st.error(f"**{label}**\n\n{content}")
            else:
                st.markdown(f"**{label}**")
                st.code(str(content), language="text" if len(str(content)) > 120 else "json")

# ---------------------------------------------------------------------------
# 全部角色协同总览（多角色回放）
# ---------------------------------------------------------------------------
st.subheader("多角色协同总览（按时间排序）")
overview = []
for s in trace_render.list_sessions(TRACE_DIR):
    sm = s.get("summary", {}) or {}
    overview.append(
        {
            "角色": s["agent_name"],
            "session_id": s["session_id"],
            "记录数": s.get("records", 0),
            "步数": sm.get("steps", "-"),
            "工具调用": sm.get("tool_calls", "-"),
            "错误数": sm.get("error_count", "-"),
            "终止原因": sm.get("done_reason", "-"),
        }
    )
st.dataframe(overview, use_container_width=True)
