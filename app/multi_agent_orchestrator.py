"""app/multi_agent_orchestrator.py — 上层演示：多智能体协同调度器。

【重要声明】app 为上层演示层：公共主线正确性由 eval 脚本直接调用 core 完成，
不依赖 app。本文件【不重新实现 AgentLoop】，仅反复调用 core 的
create_agent_session / agent_run 两个接口驱动各角色；core 内核完全不改动。

职责：
- 加载 profiles/ 下 10 个角色配置；
- 每个角色调用 core.create_agent_session 生成独立 session_id 实例（Session隔离）；
- 任务分发：将原始任务 + 上游角色产出组装为各角色的输入；
- 角色消息转发：上游角色的最终回答作为上下文传给下游角色；
- 产出验证：每个角色 agent_run 完成后校验是否真正调用工具/产出文件（防空转）；
- 重派发：验证失败时向同一 session 追加提醒并再次 agent_run（最多 MAX_REDISPATCH 次，
  利用「同一 session 可反复调用 agent_run、messages 累积」的连续对话机制）；
- workspace 隔离：每次 run_project 在 workspace/{run_id}/ 下进行，结束后恢复原目录。
"""

import os
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

# 项目根目录注入 sys.path（支持 python app/multi_agent_orchestrator.py 直接运行）
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import yaml  # noqa: E402

import tools_impl  # noqa: E402,F401  import 即注册主线本地工具
import tools_impl.file_system as _file_system  # noqa: E402  file_read/file_write 的工作目录基准
# 注册 Coding Agent P0/P1 工具（dir_list/file_edit/shell_run/code_run/code_search）
from tools_impl import (  # noqa: E402,F401
    code_exec_tool,
    code_grep,
    dir_tool,
    edit_file,
    shell_tool,
)

from core.agent import agent_run, create_agent_session  # noqa: E402
from core.trace import trace_manager  # noqa: E402

PROFILES_DIR = os.path.join(_PROJECT_ROOT, "profiles")

# 角色流水线：规划 → 总指挥拆解 → 开发组 → 测试组 → 部署 → 主智能体汇总
ROLE_PIPELINE = [
    "project_planning_analyst",
    "dev_commander",
    "dev_agent_1",
    "dev_agent_2",
    "dev_agent_3",
    "test_agent_1",
    "test_agent_2",
    "test_agent_3",
    "deploy_pack_expert",
    "project_dev_main_agent",
]

_ROLE_LABELS = {
    "project_planning_analyst": "项目规划分析师",
    "project_dev_main_agent": "项目开发主智能体",
    "dev_commander": "开发总指挥",
    "dev_agent_1": "一号开发",
    "dev_agent_2": "二号开发",
    "dev_agent_3": "三号开发",
    "test_agent_1": "一号测试",
    "test_agent_2": "二号测试",
    "test_agent_3": "三号测试",
    "deploy_pack_expert": "部署打包专家",
}

# 产出验证的角色分类
DEV_ROLES = {"dev_agent_1", "dev_agent_2", "dev_agent_3"}      # 必须：调用工具 + 产出新文件
TEST_ROLES = {"test_agent_1", "test_agent_2", "test_agent_3"}  # 必须：调用工具 或 实质性测试方案

# 认可的产出文件扩展名（新文件对比时过滤临时/无关文件）
OUTPUT_FILE_EXTS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".html", ".css", ".vue",
    ".json", ".yaml", ".yml", ".md", ".txt", ".sql", ".sh", ".bat",
    ".java", ".go", ".rs", ".c", ".cpp", ".h",
}

# 文件快照遍历时忽略的目录
_SNAPSHOT_IGNORED_DIRS = {"__pycache__", ".git", ".venv", "node_modules", ".pytest_cache"}

# 每个角色验证失败后的最大重派发次数
MAX_REDISPATCH = 2


class MultiAgentOrchestrator:
    """多智能体协同调度器（上层演示，唯一内核仍是 core.AgentLoop）。"""

    def __init__(self, profiles_dir: str = PROFILES_DIR, roles: Optional[List[str]] = None):
        self.profiles_dir = profiles_dir
        self.roles = list(roles or ROLE_PIPELINE)
        self.profiles = self._load_profiles()
        # workspace 文件快照（滚动基线）：用于对比开发角色是否产出新文件
        self._workspace_snapshot: Set[str] = set()

    # ------------------------------------------------------------------
    def _load_profiles(self) -> Dict[str, dict]:
        """加载 profiles/ 目录下全部角色 YAML 配置。"""
        profiles: Dict[str, dict] = {}
        if not os.path.isdir(self.profiles_dir):
            raise FileNotFoundError(f"profiles 目录不存在: {self.profiles_dir}")
        for filename in sorted(os.listdir(self.profiles_dir)):
            if not filename.endswith((".yaml", ".yml")):
                continue
            path = os.path.join(self.profiles_dir, filename)
            with open(path, "r", encoding="utf-8") as f:
                profile = yaml.safe_load(f) or {}
            name = profile.get("agent_name") or os.path.splitext(filename)[0]
            profiles[name] = profile
        return profiles

    # ------------------------------------------------------------------
    def _build_task_text(self, project_task: str, role: str, context_parts: List[Dict[str, Any]]) -> str:
        """任务分发与消息转发：原始任务 + 上游角色产出 → 当前角色输入。"""
        label = _ROLE_LABELS.get(role, role)
        lines = [
            f"【项目总任务】\n{project_task}",
        ]
        if context_parts:
            lines.append("【上游角色产出（作为你的输入上下文）】")
            for part in context_parts[-5:]:  # 控制上下文长度：最近5个上游产出
                lines.append(f"- {part['label']}（{part['role']}）:\n  {str(part['answer'])[:600]}")
        lines.append(
            f"\n【你的角色】{label}。请基于以上信息完成你职责范围内的工作，"
            "输出本角色的结论与交付物；不要替其他角色完成工作。"
        )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    def _snapshot_workspace(self, workspace_dir: str) -> Set[str]:
        """递归记录 workspace_dir 下全部文件的相对路径集合（作为产出对比基线）。"""
        files: Set[str] = set()
        if not os.path.isdir(workspace_dir):
            return files
        for dirpath, dirnames, filenames in os.walk(workspace_dir):
            dirnames[:] = [d for d in dirnames if d not in _SNAPSHOT_IGNORED_DIRS]
            for filename in filenames:
                full = os.path.join(dirpath, filename)
                files.add(os.path.relpath(full, workspace_dir).replace("\\", "/"))
        return files

    # ------------------------------------------------------------------
    def _new_output_files(self, workspace_dir: str) -> List[str]:
        """对比当前文件集合与最近快照，返回新增的产出文件（认可扩展名，排序）。"""
        current = self._snapshot_workspace(workspace_dir)
        new_files = current - self._workspace_snapshot
        return sorted(
            f for f in new_files if os.path.splitext(f)[1].lower() in OUTPUT_FILE_EXTS
        )

    # ------------------------------------------------------------------
    def _validate_role_output(
        self, role: str, result: Dict[str, Any], workspace_dir: str
    ) -> Tuple[bool, str]:
        """验证角色是否真正完成任务（防空转），返回 (是否通过, 失败原因)。

        - 开发角色：必须调用过工具，且相对最近快照在 workspace 下产出至少一个新文件；
        - 测试角色：调用过工具，或输出了实质性测试方案（answer 长度 > 100）；
        - 其他角色（规划/总指挥/部署/主智能体）：answer 非空且长度 > 50。
        """
        tool_calls = int(result.get("tool_calls", 0) or 0)
        answer = str(result.get("answer", "") or "")

        if role in DEV_ROLES:
            if tool_calls == 0:
                return False, "未调用任何工具，仅输出文字说明，未产出实际文件"
            if not self._new_output_files(workspace_dir):
                return False, "调用了工具但未在工作区产出新文件"
            return True, ""

        if role in TEST_ROLES:
            if tool_calls == 0 and len(answer) <= 100:
                return False, "未调用任何工具且测试方案内容过少（answer ≤ 100 字），未输出实质性测试方案"
            return True, ""

        if len(answer.strip()) <= 50:
            return False, "回答为空或内容过少（answer ≤ 50 字），未输出实质性结论"
        return True, ""

    # ------------------------------------------------------------------
    def run_project(self, project_task: str, verbose: bool = True) -> Dict[str, Any]:
        """按流水线依次驱动全部角色：运行 → 产出验证 →（失败则）重派发 → 收集输出。

        - 每次运行使用独立 workspace/{run_id}/ 目录隔离产出文件（结束后恢复原工作目录）；
        - 开发/测试角色验证失败时，向同一 session 追加提醒并重派发（最多 MAX_REDISPATCH 次），
          仍失败则打印最终警告并继续下一角色（不阻塞流水线）。
        """
        run_id = time.strftime("%Y%m%d_%H%M%S")

        # ---------- workspace 隔离：本次运行统一在 workspace/{run_id}/ 下进行 ----------
        workspace_dir = os.path.join(_PROJECT_ROOT, "workspace", run_id)
        os.makedirs(workspace_dir, exist_ok=True)

        prev_cwd = os.getcwd()
        prev_file_ws_dir = _file_system._WORKSPACE_DIR
        # trace 输出目录若为相对路径，先锚定为绝对路径，避免 chdir 后漂移
        if trace_manager.output_dir and not os.path.isabs(trace_manager.output_dir):
            trace_manager.output_dir = os.path.abspath(trace_manager.output_dir)

        outputs: Dict[str, Dict[str, Any]] = {}
        context_parts: List[Dict[str, Any]] = []

        try:
            os.chdir(workspace_dir)
            # file_read/file_write 以 _WORKSPACE_DIR 为基准（与 cwd 无关），一并定向到本次运行目录
            _file_system._WORKSPACE_DIR = workspace_dir

            # 初始文件快照（目录刚创建，通常为空）
            self._workspace_snapshot = self._snapshot_workspace(workspace_dir)

            for role in self.roles:
                profile = self.profiles.get(role)
                if profile is None:
                    outputs[role] = {
                        "error": f"未找到角色配置: {role}",
                        "answer": "",
                        "done_reason": "no_profile",
                    }
                    continue

                label = _ROLE_LABELS.get(role, role)
                session_id = f"{role}_{run_id}"

                # 唯一内核接口：创建会话（profile白名单过滤工具）→ 运行（同步等待完成）
                agent = create_agent_session(session_id, profile)

                retry_count = 0
                result: Dict[str, Any] = {}
                new_files: List[str] = []
                validation_passed = False
                fail_reason = ""
                task_text = self._build_task_text(project_task, role, context_parts)

                while True:
                    if verbose:
                        dispatch_tag = "（重派发）" if retry_count > 0 else ""
                        print(f"\n>>> 调度角色 [{label}] session={session_id}{dispatch_tag}")

                    # 本轮运行前的文件基线（重派发后刷新：上一轮可能已产出部分文件）
                    self._workspace_snapshot = self._snapshot_workspace(workspace_dir)
                    result = agent_run(agent, task_text)
                    new_files = self._new_output_files(workspace_dir)
                    validation_passed, fail_reason = self._validate_role_output(
                        role, result, workspace_dir
                    )

                    if validation_passed or retry_count >= MAX_REDISPATCH:
                        break

                    retry_count += 1
                    if verbose:
                        print(
                            f"    ⚠️ [{label}] 产出验证失败：{fail_reason}，"
                            f"将重新派发（第 {retry_count}/{MAX_REDISPATCH} 次）"
                        )
                    # 重派发：同一 session 再次 agent_run（messages 累积，天然连续对话）；
                    # 任务文本末尾追加失败原因与「必须产出实际文件」的强制要求
                    task_text = (
                        self._build_task_text(project_task, role, context_parts)
                        + f"\n\n【重要提醒】上一轮执行未通过验证：{fail_reason}。"
                        "你必须调用工具（file_write/shell_run/code_run 等）产出实际文件，"
                        "不能只输出文字说明。"
                    )

                outputs[role] = {
                    "session_id": session_id,
                    "agent_name": profile.get("agent_name", role),
                    "label": label,
                    "answer": result.get("answer", ""),
                    "done_reason": result.get("done_reason", ""),
                    "steps": result.get("steps", 0),
                    "tool_calls": result.get("tool_calls", 0),
                    "error_count": result.get("error_count", 0),
                    "validation_passed": validation_passed,
                    "retry_count": retry_count,
                }
                context_parts.append(
                    {"role": role, "label": label, "answer": result.get("answer", "")}
                )

                if verbose:
                    status = "✅通过" if validation_passed else "❌最终失败"
                    reason_text = f"（{fail_reason}）" if not validation_passed else ""
                    print(
                        f"    验证: {status}{reason_text} | tool_calls={result.get('tool_calls')} | "
                        f"steps={result.get('steps')} done_reason={result.get('done_reason')} "
                        f"errors={result.get('error_count')} | 重派发={retry_count}次"
                    )
                    if new_files:
                        print(f"    产出新文件: {', '.join(new_files)}")

            final_role = self.roles[-1]
            return {
                "run_id": run_id,
                "task": project_task,
                "roles": self.roles,
                "outputs": outputs,
                "final_answer": outputs.get(final_role, {}).get("answer", ""),
                "trace_dir": "traces_output/",
            }
        finally:
            # 恢复 file 工具工作目录基准与进程工作目录
            _file_system._WORKSPACE_DIR = prev_file_ws_dir
            os.chdir(prev_cwd)


if __name__ == "__main__":  # pragma: no cover
    demo = MultiAgentOrchestrator()
    report = demo.run_project("开发一个待办事项管理的Web应用（演示任务）")
    print("\n===== 最终汇总 =====")
    print(report["final_answer"][:800])
