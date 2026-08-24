"""app/session_manager.py — 用户级 Session 管理器（上层演示层，不修改 core）。

对标 Claude Code 的会话体验，职责：
- 创建 / 列出 / 切换 / 删除 / 重命名 / 清空用户会话；
- 会话元数据与对话历史持久化：sessions/{session_id}/state.json + messages.json；
- 每个会话独立 workspace（switch 时 os.chdir 实现相对路径隔离）与
  独立 trace 输出目录（AGENT_TRACE_DIR + trace_manager.output_dir 运行时属性）；
- 反复调用 core.create_agent_session / core.agent_run 驱动同一 Agent 实例，
  state.messages 累积追加，天然支持连续对话。

设计约束：
- 不修改 core 任何源码，仅调用 core 公开接口；
- agent 实例（含 LLM 客户端）不持久化，恢复时重建实例并回放 messages
  （第一条是 system_prompt，后续为完整对话历史）；
- 所有路径均为绝对路径（因为 switch 会 os.chdir 到各自 workspace）。

离线模式：设置环境变量 AGENT_LLM_MODE=mock 时强制使用 MockLLM（无 API Key 可体验）。
"""

import json
import os
import shutil
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

# 项目根目录注入 sys.path（支持 python app/chat_loop.py 直接运行）
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import yaml  # noqa: E402

import tools_impl  # noqa: E402,F401  import 即注册主线本地工具
# 注册 Coding Agent P0/P1 工具（dir_list/file_edit/shell_run/code_run/code_search）
from tools_impl import (  # noqa: E402,F401
    code_exec_tool,
    code_grep,
    dir_tool,
    edit_file,
    shell_tool,
)

from core.agent import Agent, create_agent_session  # noqa: E402
from core.llm.factory import create_llm as create_llm_from_factory  # noqa: E402
from core.memory import session_store  # noqa: E402
from core.trace import trace_manager  # noqa: E402

DEFAULT_ROLE_PROFILE = "dev_commander"


def _sanitize_for_fs(name: str) -> str:
    """清洗字符串使其可安全用作目录名（保留中文/字母数字与 - _，其余替换为 _）。"""
    cleaned = "".join(c if (c.isalnum() or c in "-_") else "_" for c in str(name).strip())
    cleaned = cleaned.strip("_.")
    return (cleaned[:64] or "user")


def _trace_safe_id(session_id: str) -> str:
    """与 core.trace.export_session 的文件名清洗规则保持一致。"""
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(session_id))


class SessionManager:
    """用户级会话管理器：core.session_store 之上的高层封装。

    每个会话的记录结构（内存 dict）：
    - session_id     : "{display_name 清洗}_{%Y%m%d_%H%M%S}"
    - display_name   : 用户可读名称（可重命名，不影响 session_id）
    - agent          : core.agent.Agent 实例（延迟创建，恢复时重建）
    - profile        : 该会话的角色配置（含注入的 profile["llm"] 实例）
    - role_profile   : 角色 yaml 文件名（如 dev_commander）
    - workspace_dir  : 绝对路径 workspace/{session_id}/
    - trace_dir      : 绝对路径 traces_output/{session_id}/
    - created_at / last_active_at : float 时间戳
    - message_count  : 累计用户消息数
    """

    def __init__(self, project_root: Optional[str] = None):
        self.project_root = os.path.abspath(project_root or _PROJECT_ROOT)
        self.sessions_root = os.path.abspath(os.path.join(self.project_root, "sessions"))
        self.profiles_dir = os.path.abspath(os.path.join(self.project_root, "profiles"))
        self._sessions: Dict[str, Dict[str, Any]] = {}
        self._load_all()

    # ------------------------------------------------------------------
    # 持久化：加载 / 落盘
    # ------------------------------------------------------------------
    def _load_all(self) -> None:
        """扫描 sessions/ 目录恢复已有会话（agent 延迟到 get_agent 时重建）。"""
        if not os.path.isdir(self.sessions_root):
            return
        for name in sorted(os.listdir(self.sessions_root)):
            session_dir = os.path.join(self.sessions_root, name)
            if not os.path.isdir(session_dir):
                continue
            state_path = os.path.join(session_dir, "state.json")
            if not os.path.isfile(state_path):
                continue
            try:
                with open(state_path, "r", encoding="utf-8") as f:
                    state = json.load(f)
                session_id = str(state.get("session_id") or name)
                self._sessions[session_id] = {
                    "session_id": session_id,
                    "display_name": str(state.get("display_name") or session_id),
                    "agent": None,  # 延迟创建：get_agent / switch_session 时重建
                    "profile": dict(state.get("profile") or {}),
                    "role_profile": str(state.get("role_profile") or DEFAULT_ROLE_PROFILE),
                    "workspace_dir": os.path.abspath(
                        state.get("workspace_dir")
                        or os.path.join(self.project_root, "workspace", session_id)
                    ),
                    "trace_dir": os.path.abspath(
                        state.get("trace_dir")
                        or os.path.join(self.project_root, "traces_output", session_id)
                    ),
                    "created_at": float(state.get("created_at") or time.time()),
                    "last_active_at": float(state.get("last_active_at") or time.time()),
                    "message_count": int(state.get("message_count") or 0),
                }
            except (OSError, ValueError, TypeError) as e:
                print(f"[SessionManager] 跳过损坏的会话目录 {name}: {e}")

    def _persist(self, session_id: str) -> None:
        """把会话元数据与对话历史写入 sessions/{session_id}/。"""
        rec = self._sessions.get(session_id)
        if rec is None:
            return
        rec["last_active_at"] = time.time()
        session_dir = os.path.join(self.sessions_root, session_id)
        os.makedirs(session_dir, exist_ok=True)

        # profile 内含 LLM 实例（不可序列化），落盘时剔除
        persist_profile = {k: v for k, v in (rec.get("profile") or {}).items() if k != "llm"}
        state = {
            "session_id": session_id,
            "display_name": rec.get("display_name", ""),
            "role_profile": rec.get("role_profile", DEFAULT_ROLE_PROFILE),
            "profile": persist_profile,
            "created_at": rec.get("created_at", 0.0),
            "last_active_at": rec["last_active_at"],
            "message_count": rec.get("message_count", 0),
            "workspace_dir": rec.get("workspace_dir", ""),
            "trace_dir": rec.get("trace_dir", ""),
        }
        with open(os.path.join(session_dir, "state.json"), "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2, default=str)

        agent = rec.get("agent")
        if agent is not None:  # agent 不在内存时保留磁盘上已有的 messages.json
            with open(os.path.join(session_dir, "messages.json"), "w", encoding="utf-8") as f:
                json.dump([dict(m) for m in agent.state.messages], f,
                          ensure_ascii=False, indent=2, default=str)

    def persist_all(self) -> None:
        """保存全部会话状态（/exit 时调用）。"""
        for sid in list(self._sessions.keys()):
            try:
                self._persist(sid)
            except OSError as e:
                print(f"[SessionManager] 保存会话 {sid} 失败: {e}")

    def _read_messages(self, session_id: str) -> List[dict]:
        """读取磁盘上的对话历史（损坏时返回空列表）。"""
        path = os.path.join(self.sessions_root, session_id, "messages.json")
        if not os.path.isfile(path):
            return []
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except (OSError, ValueError) as e:
            print(f"[SessionManager] 读取会话历史失败 {session_id}: {e}")
            return []

    # ------------------------------------------------------------------
    # 创建 / 恢复 Agent
    # ------------------------------------------------------------------
    def _load_role_profile(self, role_profile: str) -> dict:
        """从 profiles/{role_profile}.yaml 加载角色配置。"""
        for ext in (".yaml", ".yml"):
            path = os.path.join(self.profiles_dir, role_profile + ext)
            if os.path.isfile(path):
                with open(path, "r", encoding="utf-8") as f:
                    return dict(yaml.safe_load(f) or {})
        available = sorted(
            os.path.splitext(fn)[0] for fn in os.listdir(self.profiles_dir)
            if fn.endswith((".yaml", ".yml"))
        ) if os.path.isdir(self.profiles_dir) else []
        raise ValueError(
            f"角色配置不存在: {role_profile}（可用角色: {', '.join(available) or '无'}）"
        )

    def _build_agent(self, session_id: str, rec: dict) -> Agent:
        """按 profile 重建 Agent 实例（profile["llm"] 工厂实例注入，core 零改动）。"""
        profile = dict(rec.get("profile") or {})
        provider = profile.get("llm_provider", "dashscope")
        model = profile.get("llm_model")
        if os.getenv("AGENT_LLM_MODE", "").strip().lower() == "mock":
            provider, model = "mock", "mock-llm"  # 离线模式覆盖
        profile["llm"] = create_llm_from_factory({
            "provider": provider,
            "model": model,
            "temperature": profile.get("llm_temperature", 0.0),
        })
        rec["profile"] = profile
        # 同进程内重建同 id 会话（/clear、恢复场景）：先释放旧状态
        if session_store.has_session(session_id):
            session_store.delete_session(session_id)
        return create_agent_session(session_id, profile)

    def _restore_agent(self, session_id: str) -> Agent:
        """重建 Agent 实例并回放磁盘上的对话历史。"""
        rec = self._sessions[session_id]
        agent = self._build_agent(session_id, rec)
        messages = self._read_messages(session_id)
        if messages:  # 第一条是 system_prompt，后续为完整对话历史，整体替换
            agent.state.messages = [dict(m) for m in messages]
        rec["agent"] = agent
        return agent

    def get_agent(self, session_id: str) -> Agent:
        """获取会话 Agent 实例（延迟恢复）。"""
        rec = self._sessions.get(session_id)
        if rec is None:
            raise KeyError(f"会话不存在: {session_id}")
        if rec.get("agent") is None:
            return self._restore_agent(session_id)
        return rec["agent"]

    # ------------------------------------------------------------------
    # 会话生命周期
    # ------------------------------------------------------------------
    def create_session(
        self,
        display_name: str,
        role_profile: str = DEFAULT_ROLE_PROFILE,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
    ) -> str:
        """创建新会话，返回 session_id。"""
        display_name = (display_name or "").strip() or "chat"
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_id = _sanitize_for_fs(display_name)
        session_id = f"{base_id}_{ts}"
        suffix = 2
        while session_id in self._sessions:  # 同秒重名兜底
            session_id = f"{base_id}_{ts}_{suffix}"
            suffix += 1

        workspace_dir = os.path.abspath(os.path.join(self.project_root, "workspace", session_id))
        trace_dir = os.path.abspath(os.path.join(self.project_root, "traces_output", session_id))
        os.makedirs(workspace_dir, exist_ok=True)
        os.makedirs(trace_dir, exist_ok=True)

        profile = self._load_role_profile(role_profile)
        if llm_provider:
            profile["llm_provider"] = llm_provider
        if llm_model:
            profile["llm_model"] = llm_model

        now = time.time()
        rec = {
            "session_id": session_id,
            "display_name": display_name,
            "agent": None,
            "profile": profile,
            "role_profile": role_profile,
            "workspace_dir": workspace_dir,
            "trace_dir": trace_dir,
            "created_at": now,
            "last_active_at": now,
            "message_count": 0,
        }
        self._sessions[session_id] = rec
        rec["agent"] = self._build_agent(session_id, rec)
        self._persist(session_id)
        return session_id

    def get(self, session_id: str) -> Optional[dict]:
        """读取会话记录（供 chat_loop 只读访问）。"""
        return self._sessions.get(session_id)

    def list_sessions(self) -> List[dict]:
        """全部会话摘要，按 last_active_at 降序。"""
        items = []
        for sid, rec in self._sessions.items():
            items.append({
                "session_id": sid,
                "display_name": rec.get("display_name", ""),
                "role_profile": rec.get("role_profile", ""),
                "created_at": rec.get("created_at", 0.0),
                "last_active_at": rec.get("last_active_at", 0.0),
                "message_count": rec.get("message_count", 0),
                "workspace_dir": rec.get("workspace_dir", ""),
            })
        items.sort(key=lambda x: x["last_active_at"], reverse=True)
        return items

    def switch_session(self, session_id: str) -> bool:
        """激活会话：恢复 Agent + trace 目录隔离 + chdir 到 workspace。"""
        rec = self._sessions.get(session_id)
        if rec is None:
            return False
        if rec.get("agent") is None:
            self._restore_agent(session_id)
        os.makedirs(rec["workspace_dir"], exist_ok=True)  # 目录被手动删除时兜底
        os.makedirs(rec["trace_dir"], exist_ok=True)
        # trace 目录隔离：设置环境变量（约定，供子进程读取）；
        # 同时同步单例运行时属性 —— trace_manager.output_dir 在 import 时已固化，
        # 仅改环境变量不生效。这是运行时属性赋值，不修改 core 源码。
        os.environ["AGENT_TRACE_DIR"] = rec["trace_dir"]
        trace_manager.output_dir = rec["trace_dir"]
        # workspace 隔离：file_write/shell_run/code_run 等相对路径工具随之生效
        os.chdir(rec["workspace_dir"])
        return True

    def delete_session(self, session_id: str, delete_files: bool = True) -> bool:
        """删除会话；delete_files 时连同 sessions/workspace/trace 目录一起删除。"""
        rec = self._sessions.pop(session_id, None)
        if rec is None:
            return False
        if rec.get("agent") is not None:
            session_store.delete_session(session_id)  # 释放 core 内存状态
        if delete_files:
            root = os.path.normcase(self.project_root)
            targets = [
                os.path.join(self.sessions_root, session_id),
                rec.get("workspace_dir", ""),
                rec.get("trace_dir", ""),
            ]
            # Windows 无法删除当前工作目录：若 cwd 等于或位于任一目标目录内，先移回项目根
            def _inside(child: str, parent: str) -> bool:
                pc, cc = os.path.normcase(parent), os.path.normcase(child)
                return cc == pc or cc.startswith(pc + os.sep)

            cwd = os.getcwd()
            if any(path and os.path.isabs(path) and _inside(cwd, path) for path in targets):
                os.chdir(self.project_root)
            for path in targets:
                # 安全约束：只删除项目根目录内的绝对路径
                if path and os.path.isabs(path) and os.path.normcase(path).startswith(root):
                    shutil.rmtree(path, ignore_errors=True)
        return True

    def rename_session(self, session_id: str, new_name: str) -> bool:
        """重命名 display_name（session_id 与目录不变）。"""
        rec = self._sessions.get(session_id)
        new_name = (new_name or "").strip()
        if rec is None or not new_name:
            return False
        rec["display_name"] = new_name
        self._persist(session_id)
        return True

    def clear_history(self, session_id: str) -> bool:
        """清空对话历史（重建 Agent，保留 session_id 与 workspace）。"""
        rec = self._sessions.get(session_id)
        if rec is None:
            return False
        agent = self._build_agent(session_id, rec)  # messages 重置为 [system_prompt]
        rec["agent"] = agent
        rec["message_count"] = 0
        rec["last_active_at"] = time.time()
        # 覆盖磁盘历史，避免下次恢复时回放旧对话
        session_dir = os.path.join(self.sessions_root, session_id)
        os.makedirs(session_dir, exist_ok=True)
        with open(os.path.join(session_dir, "messages.json"), "w", encoding="utf-8") as f:
            json.dump([dict(m) for m in agent.state.messages], f,
                      ensure_ascii=False, indent=2, default=str)
        self._persist(session_id)
        return True

    def record_message(self, session_id: str) -> None:
        """记一条用户消息：计数 + 活跃时间 + 落盘。"""
        rec = self._sessions.get(session_id)
        if rec is None:
            return
        rec["message_count"] = rec.get("message_count", 0) + 1
        rec["last_active_at"] = time.time()
        self._persist(session_id)

    def get_current_workspace(self) -> str:
        """当前工作目录（switch 时已 chdir 到对应 workspace）。"""
        return os.getcwd()

    # ------------------------------------------------------------------
    # Trace 文件轮转
    # ------------------------------------------------------------------
    def rotate_trace_file(self, session_id: str, steps: int = 0) -> Optional[str]:
        """把本次 run 导出的 trace 文件重命名为 run_{ts}_{steps}steps.json。

        agent_run 每次都会把 trace 导出到 {trace_dir}/{session_id}.json（同名覆盖），
        轮转后每次 run 的 trace 得以独立保留。返回新文件路径，失败返回 None。
        """
        rec = self._sessions.get(session_id)
        if rec is None:
            return None
        trace_dir = rec.get("trace_dir", "")
        if not trace_dir or not os.path.isdir(trace_dir):
            return None
        src = os.path.join(trace_dir, f"{_trace_safe_id(session_id)}.json")
        if not os.path.isfile(src):
            # 兜底：取最新的未轮转 trace 文件
            candidates = [
                fn for fn in os.listdir(trace_dir)
                if fn.endswith(".json") and not fn.startswith("run_")
            ]
            if not candidates:
                return None
            candidates.sort(
                key=lambda fn: os.path.getmtime(os.path.join(trace_dir, fn)), reverse=True
            )
            src = os.path.join(trace_dir, candidates[0])
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        dst = os.path.join(trace_dir, f"run_{ts}_{int(steps)}steps.json")
        n = 2
        while os.path.exists(dst):
            dst = os.path.join(trace_dir, f"run_{ts}_{int(steps)}steps_{n}.json")
            n += 1
        try:
            os.replace(src, dst)
        except OSError:
            return None
        return dst
