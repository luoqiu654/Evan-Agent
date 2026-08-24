"""app/web/app.py — Streamlit Web 工作台主入口。

布局：三栏（会话管理 | 单 Agent 对话 | Trace 详情）。
复用 app/session_manager.py 与 app/visualize/trace_render.py，不修改 core 源码。

启动方式（在项目根目录 Evan Agent/ 下）：
    streamlit run app/web/app.py
离线体验：设置环境变量 AGENT_LLM_MODE=mock，或新建会话时选择 provider=mock。
"""

import os
import sys

# 项目根目录注入 sys.path。注意：必须强制置于首位 —— 脚本目录 app/web/ 下的
# 入口文件 app.py 与 app/ 包同名，若项目根不是最先被搜索，app.py 会遮蔽 app 包。
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT in sys.path:
    sys.path.remove(_PROJECT_ROOT)
sys.path.insert(0, _PROJECT_ROOT)

# 入口文件名 app.py 与 app/ 包同名：某些运行方式（AppTest 等）会把本脚本以
# 模块名 "app" 缓存进 sys.modules，遮蔽真正的 app 包。导入前清除该同名非包缓存。
_shadow = sys.modules.get("app")
if _shadow is not None and not hasattr(_shadow, "__path__"):
    del sys.modules["app"]

import streamlit as st  # noqa: E402

from app.session_manager import SessionManager  # noqa: E402
from app.web import chat_single, components, session_sidebar, trace_panel  # noqa: E402

st.set_page_config(page_title="Evan Agent", page_icon="🤖", layout="wide")

# ---------------------------------------------------------------------------
# 全局状态初始化（每次重跑都确保已初始化；实例只创建一次）
# ---------------------------------------------------------------------------
if "session_manager" not in st.session_state:
    st.session_state["session_manager"] = SessionManager()

if "current_session_id" not in st.session_state:
    st.session_state["current_session_id"] = None
    # 首次进入：自动激活最近活跃的会话（与 CLI 行为一致）
    sessions = st.session_state["session_manager"].list_sessions()
    if sessions:
        latest_id = sessions[0]["session_id"]
        try:
            st.session_state["session_manager"].switch_session(latest_id)
        except Exception:  # noqa: BLE001 - 激活失败（如缺 API Key）时保持空态
            pass
        st.session_state["current_session_id"] = latest_id

# 对话历史渲染缓存：{session_id: {"count": int, "items": list}}
st.session_state.setdefault("chat_history", {})
# 交互流程态
st.session_state.setdefault("web_last_run", None)
st.session_state.setdefault("web_confirm_delete", None)
st.session_state.setdefault("web_renaming", None)
st.session_state.setdefault("web_confirm_clear", False)
st.session_state.setdefault("web_pending_clear_input", False)

# ---------------------------------------------------------------------------
# 轻量全局样式（气泡圆角、紧凑布局）
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        [data-testid="stChatMessage"] { border-radius: 12px; }
        [data-testid="stMetric"] { background:#fafafa; border-radius:8px; padding:6px 8px; }
        .block-container { padding-top: 1.4rem; padding-bottom: 0.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 顶部标题栏
# ---------------------------------------------------------------------------
st.title("🤖 Evan Agent — 智能体工作台")
st.caption("单 Agent 连续对话 | 手写 Runtime 内核 | Session 持久化 | Trace 可追溯")
st.divider()

# ---------------------------------------------------------------------------
# 三栏布局：会话管理 | 对话 | Trace
# ---------------------------------------------------------------------------
col_left, col_mid, col_right = st.columns([1, 2, 1])

with col_left:
    current_session_id = session_sidebar.render_sidebar()

with col_mid:
    if current_session_id:
        chat_single.render_chat(current_session_id)
    else:
        st.info("请在左侧创建或选择一个会话开始对话")

with col_right:
    if current_session_id:
        trace_panel.render_trace_panel(current_session_id)
    else:
        st.info("暂无 Trace 数据")

# ---------------------------------------------------------------------------
# 底部信息栏
# ---------------------------------------------------------------------------
st.divider()
sm: SessionManager = st.session_state["session_manager"]
try:
    from core.tools.registry import tool_registry  # noqa: E402

    tool_count = len(tool_registry.list_names())
except Exception:  # noqa: BLE001
    tool_count = "-"
st.caption(
    f"workspace：`{sm.get_current_workspace()}` · "
    f"Python {sys.version.split()[0]} · "
    f"core：手写 AgentLoop（core/agent.py，零框架依赖）· 已注册工具 {tool_count} 个"
)
