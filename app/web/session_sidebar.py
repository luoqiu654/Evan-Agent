"""app/web/session_sidebar.py — 左侧 Session 管理面板。

功能：新建会话（名称/角色/provider/模型）、会话列表（当前高亮、点击切换、
删除二次确认、重命名）、底部显示 workspace 与 trace 路径。

复用 app/session_manager.SessionManager，不修改 core 任何源码。
注意：switch_session 会 os.chdir 到对应 workspace（进程级全局 cwd），
本 Web 工作台按单用户单会话激活设计。
"""

import os
import sys
import time

# 项目根目录注入 sys.path
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st  # noqa: E402

from app.session_manager import SessionManager  # noqa: E402

LLM_PROVIDERS = ["dashscope", "zhipu", "local", "mock"]
DEFAULT_PROVIDER = "dashscope"
DEFAULT_MODEL = "qwen-max"


def _list_roles(sm: SessionManager) -> list:
    """profiles/ 目录下全部角色 yaml 文件名（去扩展名，排序）。"""
    roles = []
    if os.path.isdir(sm.profiles_dir):
        roles = sorted(
            os.path.splitext(fn)[0]
            for fn in os.listdir(sm.profiles_dir)
            if fn.endswith((".yaml", ".yml"))
        )
    return roles or ["dev_commander"]


def _relative_time(ts: float) -> str:
    """相对时间：刚刚 / N分钟前 / N小时前 / N天前。"""
    try:
        delta = max(0.0, time.time() - float(ts))
    except (TypeError, ValueError):
        return "-"
    if delta < 60:
        return "刚刚"
    if delta < 3600:
        return f"{int(delta // 60)}分钟前"
    if delta < 86400:
        return f"{int(delta // 3600)}小时前"
    return f"{int(delta // 86400)}天前"


def _reset_chat_display(session_id: str) -> None:
    """切换/清空后：失效对话缓存、上次运行信息、Trace 文件选择。"""
    st.session_state.get("chat_history", {}).pop(session_id, None)
    st.session_state["web_last_run"] = None
    st.session_state.pop(f"trace_file_{session_id}", None)
    st.session_state["chat_input"] = ""


def _activate_session(sm: SessionManager, session_id: str) -> None:
    """激活会话（恢复 Agent + workspace/trace 隔离）并刷新界面。"""
    try:
        sm.switch_session(session_id)
    except Exception as e:  # noqa: BLE001 - LLM 配置错误时仍进入会话，由对话页提示
        st.session_state["_switch_error"] = f"{type(e).__name__}: {e}"
    st.session_state["current_session_id"] = session_id
    _reset_chat_display(session_id)
    st.rerun()


def _render_create_area(sm: SessionManager) -> None:
    """新建会话表单。"""
    sessions = sm.list_sessions()
    with st.expander("➕ 新建会话", expanded=not sessions):
        name = st.text_input("会话名称", key="new_session_name", placeholder="例如：我的编程助手")

        roles = _list_roles(sm)
        default_role = "dev_commander" if "dev_commander" in roles else roles[0]
        role = st.selectbox("角色配置", roles, index=roles.index(default_role), key="new_session_role")

        provider = st.selectbox("LLM Provider", LLM_PROVIDERS,
                                index=LLM_PROVIDERS.index(DEFAULT_PROVIDER),
                                key="new_session_provider")
        model = st.text_input("模型名称", value=DEFAULT_MODEL, key="new_session_model")

        if st.button("创建", key="btn_create_session", type="primary", use_container_width=True):
            display_name = (name or "").strip()
            if not display_name:
                st.warning("请输入会话名称")
            else:
                try:
                    session_id = sm.create_session(
                        display_name,
                        role_profile=role,
                        llm_provider=provider,
                        llm_model=(model or "").strip() or None,
                    )
                except Exception as e:  # noqa: BLE001 - 创建失败回到面板
                    st.error(f"创建失败: {type(e).__name__}: {e}")
                    st.caption("提示：无 API Key 时可选择 provider=mock 离线体验，"
                               "或在 .env 配置密钥（参考 .env.example）。")
                else:
                    _activate_session(sm, session_id)


def _render_delete_confirm(sm: SessionManager, sid: str, display_name: str, current: str) -> None:
    """删除二次确认流程。"""
    st.warning(f"确认删除会话「{display_name}」？将同时删除 workspace 与 trace 文件，不可恢复。")
    col_yes, col_no = st.columns(2)
    if col_yes.button("确认删除", key=f"del_yes_{sid}", type="primary", use_container_width=True):
        sm.delete_session(sid)
        st.session_state["web_confirm_delete"] = None
        if current == sid:  # 删除的是当前会话：自动切到剩余最近活跃会话
            remaining = sm.list_sessions()
            st.session_state["current_session_id"] = None
            if remaining:
                try:
                    sm.switch_session(remaining[0]["session_id"])
                    st.session_state["current_session_id"] = remaining[0]["session_id"]
                except Exception:  # noqa: BLE001
                    pass
        st.rerun()
    if col_no.button("取消", key=f"del_no_{sid}", use_container_width=True):
        st.session_state["web_confirm_delete"] = None
        st.rerun()


def _render_rename_area(sm: SessionManager, sid: str, display_name: str) -> None:
    """重命名输入流程。"""
    new_name = st.text_input("新名称", value=display_name, key=f"rename_input_{sid}")
    col_save, col_cancel = st.columns(2)
    if col_save.button("保存", key=f"rn_save_{sid}", type="primary", use_container_width=True):
        if new_name.strip():
            sm.rename_session(sid, new_name.strip())
        st.session_state["web_renaming"] = None
        st.rerun()
    if col_cancel.button("取消", key=f"rn_cancel_{sid}", use_container_width=True):
        st.session_state["web_renaming"] = None
        st.rerun()


def _render_session_list(sm: SessionManager, current: str) -> None:
    """会话列表：名称按钮切换（当前高亮 primary）+ 重命名/删除操作。"""
    sessions = sm.list_sessions()
    if not sessions:
        st.info("暂无会话，请创建第一个")
        return

    for s in sessions:
        sid = s["session_id"]
        display_name = s["display_name"]
        active = sid == current

        # 操作流程态优先渲染（删除确认 / 重命名输入）
        if st.session_state.get("web_confirm_delete") == sid:
            _render_delete_confirm(sm, sid, display_name, current)
            continue
        if st.session_state.get("web_renaming") == sid:
            _render_rename_area(sm, sid, display_name)
            continue

        label = ("🔵 " if active else "") + display_name
        if st.button(label, key=f"sess_btn_{sid}", use_container_width=True,
                     type="primary" if active else "secondary"):
            if not active:
                _activate_session(sm, sid)

        st.caption(
            f"💬 {s['message_count']} 条消息 · 活跃于 {_relative_time(s['last_active_at'])}"
        )
        col_rename, col_delete = st.columns(2)
        if col_rename.button("✏️ 重命名", key=f"sess_rename_{sid}", use_container_width=True):
            st.session_state["web_renaming"] = sid
            st.rerun()
        if col_delete.button("🗑 删除", key=f"sess_delete_{sid}", use_container_width=True):
            st.session_state["web_confirm_delete"] = sid
            st.rerun()


def render_sidebar() -> str:
    """渲染左侧会话管理面板，返回当前活跃 session_id（可为 None）。"""
    sm: SessionManager = st.session_state["session_manager"]
    current = st.session_state.get("current_session_id")

    st.markdown("### 📁 会话管理")

    switch_error = st.session_state.pop("_switch_error", None)
    if switch_error:
        st.warning(f"上次切换会话时 Agent 初始化失败：{switch_error}"
                   "（对话页将显示详情；可新建 provider=mock 会话离线体验）")

    _render_create_area(sm)
    st.divider()
    _render_session_list(sm, current)

    # 底部：当前 workspace 与 trace 路径
    st.divider()
    st.caption("**当前路径**")
    rec = sm.get(current) if current else None
    if rec:
        st.caption(f"workspace：`{rec['workspace_dir']}`")
        st.caption(f"trace：`{rec['trace_dir']}`")
    else:
        st.caption(f"工作目录：`{sm.get_current_workspace()}`")
    return current
