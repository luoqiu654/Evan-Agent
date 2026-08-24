"""app/chat_loop.py — 单 Agent 连续对话主循环（对标 Claude Code CLI 体验）。

特性：
- 会话管理命令：/new /list /switch /delete /rename /clear /role /workspace
  /trace /show /model /help /exit；
- 多行输入：/m（或 /multi、/paste）进入多行模式，单独一行 /// 结束，/cancel 取消；
  以 ``` 开头的输入自动进入代码块多行模式，下一行 ``` 结束；
- 消息处理：agent_run 驱动 core.AgentLoop → 打印回答 + 工具调用摘要 + 运行统计
  → 记账持久化 → trace 文件轮转（run_{ts}_{steps}steps.json）；
- 异常兜底：agent 异常 / Ctrl+C / EOF 均不退出主循环（EOF 视为 /exit）。

上层演示层：不修改 core 任何源码，仅调用 core.agent_run / SessionManager。
用法（项目根目录 Evan Agent/ 下）：
    python app/chat_loop.py
离线体验：设置环境变量 AGENT_LLM_MODE=mock（无需 API Key）。
"""

import json
import os
import sys
from datetime import datetime
from typing import Optional

# 项目根目录注入 sys.path（支持 python app/chat_loop.py 直接运行）
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from core.exceptions import LLMConfigError  # noqa: E402

from app.session_manager import SessionManager  # noqa: E402

BANNER = """
==============================================================
 Evan Agent - Chat Console  单 Agent 连续对话
 内核 core.AgentLoop 零改动 | 会话持久化 sessions/
 提示: /help 查看命令 | /m 多行输入 | /exit 退出
==============================================================
"""

HELP_TEXT = """可用命令：
  会话管理
    /new [名称]          创建新会话并切换（省略名称会提示输入）
    /list                列出全部会话（* 标记当前会话）
    /switch <编号|名称>  切换会话（支持编号或名称模糊匹配）
    /delete <编号|名称>  删除会话（y/n 确认，连同 workspace/trace 文件）
    /rename <新名称>     重命名当前会话
    /clear               清空当前会话对话历史（保留会话与工作区）
  信息查看
    /role                当前会话的角色配置
    /model               当前会话的 LLM 配置
    /workspace           显示并打开当前工作区目录
    /trace               列出当前会话的 trace 文件
    /show <文件名>       查看指定 trace 文件摘要
  多行输入
    /m | /multi | /paste 进入多行输入（单独一行 /// 结束，/cancel 取消）
    以 ``` 开头输入      自动进入代码块多行模式（下一行 ``` 结束）
  退出
    /exit | /quit        保存全部会话并退出
说明：普通文本直接回车发送给 Agent；Ctrl+C 中断当前任务但不退出。"""

_MULTI_HINT = "--- 多行输入模式，输入单独一行 /// 结束（/cancel 取消） ---"
_FENCE_HINT = "--- 代码块多行模式，输入单独一行 ``` 结束（/cancel 取消） ---"


class ChatLoop:
    """单 Agent 连续对话主循环。"""

    def __init__(self, session_manager: Optional[SessionManager] = None):
        self.sm = session_manager or SessionManager()
        self.current_session_id: Optional[str] = None
        self._last_input_multiline = False

    # ==================================================================
    # 启动 / 主循环 / 退出
    # ==================================================================
    def run(self) -> None:
        try:
            self._startup()
            self._main_loop()
        except EOFError:
            pass  # EOF 等同于 /exit
        finally:
            self._shutdown()

    def _startup(self) -> None:
        print(BANNER)
        sessions = self.sm.list_sessions()
        if not sessions:
            print("当前没有任何会话，先创建第一个：")
            name = input("会话名称（回车默认 chat）: ").lstrip("\ufeff").strip() or "chat"
            self._create_and_switch(name)
        else:
            latest = sessions[0]  # list_sessions 已按最近活跃降序
            if self.sm.switch_session(latest["session_id"]):
                self.current_session_id = latest["session_id"]
                print(f"已恢复最近会话 [{latest['display_name']}]"
                      f"（消息 {latest['message_count']} 条，共 {len(sessions)} 个会话）")
                self._print_status()

    def _main_loop(self) -> None:
        while True:
            try:
                text = self._read_input()
            except KeyboardInterrupt:
                print("\n（提示：输入 /exit 退出）")
                continue
            if text is None or not text.strip():
                continue
            if text.lstrip().startswith("/") and not self._last_input_multiline:
                if not self._dispatch_command(text.strip()):
                    break  # /exit
                continue
            self._handle_message(text)

    def _shutdown(self) -> None:
        try:
            self.sm.persist_all()
            print("\n[已保存全部会话，再见]")
        except Exception as e:  # noqa: BLE001 - 保存失败也不掩盖退出意图
            print(f"\n[保存会话时出错] {type(e).__name__}: {e}")

    # ==================================================================
    # 输入采集（单行 / 多行 / 代码块）
    # ==================================================================
    def _read_input(self) -> Optional[str]:
        self._last_input_multiline = False
        line = input(f"[{self._display_name()}] > ").lstrip("\ufeff")  # 防管道输入 BOM
        stripped = line.strip()
        if stripped in ("/m", "/multi", "/paste"):
            return self._read_multiline()
        if stripped.startswith("```"):
            return self._read_multiline(first_line=line)
        return line

    def _read_multiline(self, first_line: Optional[str] = None) -> Optional[str]:
        self._last_input_multiline = True
        fence_mode = first_line is not None
        print(_FENCE_HINT if fence_mode else _MULTI_HINT)
        lines = [first_line.rstrip("\n")] if fence_mode else []
        while True:
            l = input("... ")
            s = l.strip()
            if s == "/cancel":
                print("[已取消本次输入]")
                return None
            if not fence_mode and s == "///":
                break
            lines.append(l)
            if fence_mode and s.startswith("```"):
                break  # 代码块闭合行已收集，结束
        text = "\n".join(lines)
        if not text.strip():
            print("[空输入，已忽略]")
            return None
        return text

    # ==================================================================
    # 命令分发
    # ==================================================================
    def _dispatch_command(self, text: str) -> bool:
        """执行命令；返回 False 表示退出主循环。"""
        parts = text.split()
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd in ("/exit", "/quit"):
            return False
        if cmd == "/new":
            self._cmd_new(args)
        elif cmd == "/list":
            self._cmd_list()
        elif cmd == "/switch":
            self._cmd_switch(args)
        elif cmd == "/delete":
            self._cmd_delete(args)
        elif cmd == "/rename":
            self._cmd_rename(args)
        elif cmd == "/role":
            self._cmd_role()
        elif cmd == "/workspace":
            self._cmd_workspace()
        elif cmd == "/trace":
            self._cmd_trace()
        elif cmd == "/show":
            self._cmd_show(args)
        elif cmd == "/clear":
            self._cmd_clear()
        elif cmd == "/model":
            self._cmd_model()
        elif cmd == "/help":
            print(HELP_TEXT)
        elif cmd in ("/m", "/multi", "/paste"):
            message = self._read_multiline()
            if message:
                self._handle_message(message)
        else:
            print(f"未知命令 {cmd}，输入 /help 查看全部命令")
        return True

    # ------------------------------------------------------------------
    def _require_current(self) -> Optional[dict]:
        rec = self.sm.get(self.current_session_id) if self.current_session_id else None
        if rec is None:
            print("[无激活会话] 请先 /new 创建或 /switch 切换")
        return rec

    def _display_name(self) -> str:
        rec = self.sm.get(self.current_session_id) if self.current_session_id else None
        return rec["display_name"] if rec else "无会话"

    def _print_status(self) -> None:
        rec = self.sm.get(self.current_session_id) if self.current_session_id else None
        if rec is None:
            return
        profile = rec.get("profile") or {}
        print(f"会话: {rec['display_name']} | 角色: {rec.get('role_profile')} | "
              f"模型: {profile.get('llm_provider')}/{profile.get('llm_model') or '默认'}")
        print(f"工作区: {rec['workspace_dir']}")

    def _resolve_session(self, token: str) -> Optional[str]:
        """按编号或 display_name（精确优先、模糊次之）解析 session_id。"""
        token = token.strip()
        if not token:
            return None
        sessions = self.sm.list_sessions()
        if token.isdigit():
            idx = int(token) - 1
            if 0 <= idx < len(sessions):
                return sessions[idx]["session_id"]
            print(f"编号超出范围（1-{len(sessions)}），请用 /list 查看")
            return None
        exact = [s for s in sessions if s["display_name"].lower() == token.lower()]
        if len(exact) == 1:
            return exact[0]["session_id"]
        fuzzy = [s for s in sessions if token.lower() in s["display_name"].lower()]
        if len(fuzzy) == 1:
            return fuzzy[0]["session_id"]
        if len(fuzzy) > 1:
            print("匹配到多个会话，请用编号指定：")
            for i, s in enumerate(fuzzy, 1):
                print(f"  {i}: {s['display_name']} ({s['session_id']})")
            return None
        print(f"未找到会话: {token}，请用 /list 查看")
        return None

    # ==================================================================
    # 各命令实现
    # ==================================================================
    def _create_and_switch(self, name: str) -> None:
        try:
            sid = self.sm.create_session(name)
        except ValueError as e:  # 角色配置不存在
            print(f"[创建失败] {e}")
            return
        except LLMConfigError as e:
            print(f"[创建失败] LLM 配置错误: {e}")
            print("提示：请在 .env 配置对应厂商 API Key（参考 .env.example），"
                  "或设置环境变量 AGENT_LLM_MODE=mock 离线体验。")
            return
        except Exception as e:  # noqa: BLE001 - 创建失败回到主循环
            print(f"[创建失败] {type(e).__name__}: {e}")
            return
        if self.sm.switch_session(sid):
            self.current_session_id = sid
            print(f"[已创建并切换] {name} -> {sid}")
            self._print_status()

    def _cmd_new(self, args) -> None:
        name = " ".join(args).strip()
        if not name:
            name = input("新会话名称: ").strip()
        if not name:
            print("[取消创建]")
            return
        self._create_and_switch(name)

    def _cmd_list(self) -> None:
        sessions = self.sm.list_sessions()
        if not sessions:
            print("暂无会话，使用 /new <名称> 创建")
            return
        print(f"共 {len(sessions)} 个会话（按最近活跃排序，* 为当前会话）：")
        for i, s in enumerate(sessions, 1):
            mark = "*" if s["session_id"] == self.current_session_id else " "
            created = datetime.fromtimestamp(s["created_at"]).strftime("%m-%d %H:%M")
            active = datetime.fromtimestamp(s["last_active_at"]).strftime("%m-%d %H:%M")
            print(f"{mark}{i:>2}. {s['display_name']}  "
                  f"消息 {s['message_count']} 条  创建 {created}  活跃 {active}")
            print(f"      {s['workspace_dir']}")

    def _cmd_switch(self, args) -> None:
        token = " ".join(args).strip()
        if not token:
            print("用法: /switch <编号或名称>")
            return
        sid = self._resolve_session(token)
        if not sid:
            return
        if self.sm.switch_session(sid):
            self.current_session_id = sid
            print("[已切换]")
            self._print_status()

    def _cmd_delete(self, args) -> None:
        token = " ".join(args).strip()
        if not token:
            print("用法: /delete <编号或名称>")
            return
        sid = self._resolve_session(token)
        if not sid:
            return
        rec = self.sm.get(sid)
        print(f"将删除会话 [{rec['display_name']}]（{sid}）")
        print("将同时删除: 会话数据、workspace 目录、trace 文件（不可恢复）")
        ans = input("确认删除？[y/N]: ").strip().lower()
        if ans not in ("y", "yes"):
            print("[已取消]")
            return
        self.sm.delete_session(sid)
        print(f"[已删除] {sid}")
        if self.current_session_id == sid:
            self.current_session_id = None
            remaining = self.sm.list_sessions()
            if remaining:
                nid = remaining[0]["session_id"]
                if self.sm.switch_session(nid):
                    self.current_session_id = nid
                    print(f"[已自动切换] -> {remaining[0]['display_name']}")
            else:
                print("（已无任何会话，使用 /new 创建）")

    def _cmd_rename(self, args) -> None:
        rec = self._require_current()
        if rec is None:
            return
        new_name = " ".join(args).strip()
        if not new_name:
            new_name = input("新名称: ").strip()
        if not new_name:
            print("[取消重命名]")
            return
        if self.sm.rename_session(self.current_session_id, new_name):
            print(f"[已重命名] {rec['display_name']} -> {new_name}")

    def _cmd_role(self) -> None:
        rec = self._require_current()
        if rec is None:
            return
        profile = rec.get("profile") or {}
        system_prompt = str(profile.get("system_prompt") or "")
        if len(system_prompt) > 300:
            system_prompt = system_prompt[:300] + " ..."
        print(f"角色文件   : {rec.get('role_profile')}.yaml")
        print(f"agent_name : {profile.get('agent_name')}")
        print(f"system_prompt:\n  {system_prompt}")
        print(f"allowed_tools: {profile.get('allowed_tools')}")
        print(f"max_step   : {profile.get('max_step')}")
        print(f"llm        : {profile.get('llm_provider')}/{profile.get('llm_model') or '默认'}"
              f" (temperature={profile.get('llm_temperature', 0.0)})")

    def _cmd_workspace(self) -> None:
        rec = self._require_current()
        if rec is None:
            return
        path = rec["workspace_dir"]
        print(f"工作区: {path}")
        if os.name == "nt" and os.path.isdir(path):
            try:
                os.startfile(path)  # noqa: S607 - 资源管理器打开
                print("[已调用资源管理器打开]")
            except OSError as e:
                print(f"[打开失败] {e}")
        else:
            print("（非 Windows 或目录不存在，请手动打开上述路径）")

    def _cmd_trace(self) -> None:
        rec = self._require_current()
        if rec is None:
            return
        trace_dir = rec["trace_dir"]
        print(f"trace 目录: {trace_dir}")
        if not os.path.isdir(trace_dir):
            print("（目录不存在，暂无 trace 文件）")
            return
        files = sorted(
            (fn for fn in os.listdir(trace_dir) if fn.endswith(".json")),
            key=lambda fn: os.path.getmtime(os.path.join(trace_dir, fn)),
            reverse=True,
        )
        if not files:
            print("（暂无 trace 文件，先发送一条消息产生运行记录）")
            return
        for fn in files:
            path = os.path.join(trace_dir, fn)
            mtime = datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y-%m-%d %H:%M:%S")
            size_kb = os.path.getsize(path) / 1024
            print(f"  {mtime}  {size_kb:>8.1f} KB  {fn}")

    def _cmd_show(self, args) -> None:
        rec = self._require_current()
        if rec is None:
            return
        if not args:
            print("用法: /show <trace文件名>（可用 /trace 查看文件列表）")
            return
        name = args[0]
        if not name.endswith(".json"):
            name += ".json"
        path = os.path.join(rec["trace_dir"], name)
        if not os.path.isfile(path):
            print(f"文件不存在: {name}，可用 /trace 查看文件列表")
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                doc = json.load(f)
        except (OSError, ValueError) as e:
            print(f"[读取失败] {e}")
            return
        summary = doc.get("summary") or {}
        print(f"文件        : {name}")
        print(f"session_id  : {doc.get('session_id')}")
        print(f"agent_name  : {doc.get('agent_name')}")
        print(f"steps       : {summary.get('steps')}")
        print(f"done_reason : {summary.get('done_reason')}")
        print(f"tool_calls  : {summary.get('tool_calls')}")
        print(f"error_count : {summary.get('error_count')}")
        print(f"duration    : {summary.get('duration_seconds')}s")
        print(f"records     : {summary.get('total_records')} 条 {summary.get('event_counts')}")

    def _cmd_clear(self) -> None:
        if self._require_current() is None:
            return
        ans = input("确认清空当前会话的全部对话历史？[y/N]: ").strip().lower()
        if ans not in ("y", "yes"):
            print("[已取消]")
            return
        if self.sm.clear_history(self.current_session_id):
            print("[已清空] 对话历史已重置（保留会话与工作区）")

    def _cmd_model(self) -> None:
        rec = self._require_current()
        if rec is None:
            return
        profile = rec.get("profile") or {}
        print(f"provider    : {profile.get('llm_provider')}")
        print(f"model       : {profile.get('llm_model') or '（客户端默认）'}")
        print(f"temperature : {profile.get('llm_temperature', 0.0)}")
        if str(profile.get("llm_provider")).lower() == "mock":
            print("（离线 Mock 模式，不调用真实 API）")

    # ==================================================================
    # 消息处理：agent_run + 输出 + 记账 + trace 轮转
    # ==================================================================
    def _handle_message(self, message: str) -> None:
        if not self.current_session_id:
            print("[无激活会话] 请先 /new 创建或 /switch 切换")
            return
        sid = self.current_session_id
        try:
            agent = self.sm.get_agent(sid)
        except Exception as e:  # noqa: BLE001 - Agent 恢复失败不退出主循环
            print(f"[恢复会话失败] {type(e).__name__}: {e}")
            return

        state = agent.state
        calls_before = len(state.tool_call_history)
        obs_before = len(state.observation_history)

        print("-" * 64)
        print("思考中...")
        try:
            from core.agent import agent_run  # 局部导入，避免顶层循环依赖隐患
            result = agent_run(agent, message)
        except KeyboardInterrupt:
            print("\n[已中断当前任务]（LLM 网络调用无法强制中断，已回到主循环）")
            self.sm.record_message(sid)
            return
        except Exception as e:  # noqa: BLE001 - 运行异常不退出主循环，会话保留
            print(f"[agent 运行异常] {type(e).__name__}: {e}")
            self.sm.record_message(sid)
            return

        # 回答
        print("-" * 64)
        print(result.get("answer") or "（本次运行无最终文本回答）")

        # 工具调用摘要（本次 run 新增的部分）
        new_calls = state.tool_call_history[calls_before:]
        new_obs = state.observation_history[obs_before:]
        if new_calls:
            print("工具调用摘要:")
            for i, call in enumerate(new_calls):
                obs = new_obs[i] if i < len(new_obs) else {}
                mark = "[ok]" if obs.get("success") else "[fail]"
                args_preview = json.dumps(call.get("arguments", {}),
                                          ensure_ascii=False)[:80]
                err = "" if obs.get("success") else f"  错误: {str(obs.get('error'))[:60]}"
                print(f"  {mark} {call.get('tool')}({args_preview}){err}")

        print(f"[run] steps={result.get('steps')} tool_calls={result.get('tool_calls')} "
              f"errors={result.get('error_count')} 用时 {result.get('duration_seconds')}s "
              f"done={result.get('done_reason')}")

        # 记账 + 持久化 + trace 轮转
        self.sm.record_message(sid)
        rotated = self.sm.rotate_trace_file(sid, result.get("steps", 0))
        if rotated:
            print(f"[trace] {os.path.basename(rotated)}")
        print("-" * 64)


def main() -> None:
    ChatLoop().run()


if __name__ == "__main__":
    main()
