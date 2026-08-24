"""app/cli_demo.py — 命令行演示入口：输入项目总任务，调度全部角色协同完成。

【上层演示层】公共主线正确性由 eval 脚本直接调用 core 完成，不依赖本文件。

LLM 模式开关（Phase3 改造）：
- USE_MOCK_LLM = True ：Mock 离线模式，不调用真实 API（默认，保证离线可演示）；
- USE_MOCK_LLM = False：真实模型调用 —— 读取每个角色 profile 内
  llm_provider（dashscope/zhipu/local）/ llm_model / llm_temperature，
  经 core/llm/factory.create_llm 组装 llm_config 创建实例，
  通过 profile["llm"] 实例注入会话（core.llm.create_llm 第一优先级注入机制，
  core/agent.py 一行不改，orchestrator 调度逻辑零改动）。

用法（在项目根目录 Evan Agent/ 下）：
    python app/cli_demo.py "开发一个待办事项管理的Web应用"
    python app/cli_demo.py            # 交互式菜单
    python app/cli_demo.py --task "..." --roles dev_commander,dev_agent_1
"""

import argparse
import os
import sys

# 项目根目录注入 sys.path
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import tools_impl  # noqa: E402,F401  import 即注册主线本地工具
# 注册 Coding Agent P0/P1 工具（dir_list/file_edit/shell_run/code_run/code_search）
from tools_impl import (  # noqa: E402,F401
    code_exec_tool,
    code_grep,
    dir_tool,
    edit_file,
    shell_tool,
)
from core.exceptions import LLMConfigError  # noqa: E402
from core.llm.factory import create_llm as create_llm_from_factory  # noqa: E402

from app.multi_agent_orchestrator import MultiAgentOrchestrator  # noqa: E402

# ============================================================================
# LLM 模式顶层开关：True=Mock离线（默认）；False=按各角色 llm_provider 调用真实大模型
# ============================================================================
USE_MOCK_LLM: bool = False

DEFAULT_TASK = "开发一个待办事项管理的Web应用（默认演示任务）"
DEV_ROLES = [
    "dev_commander",
    "dev_agent_1",
    "dev_agent_2",
    "dev_agent_3",
]


def build_llm_for_profile(profile: dict):
    """按角色 profile 的 llm_provider/llm_model/llm_temperature 组装 llm_config 创建实例。

    USE_MOCK_LLM=True 时强制 provider=mock（离线确定性）。
    """
    if USE_MOCK_LLM:
        llm_config = {"provider": "mock", "temperature": profile.get("llm_temperature", 0.0)}
    else:
        llm_config = {
            "provider": profile.get("llm_provider", "dashscope"),
            "model": profile.get("llm_model"),
            "temperature": profile.get("llm_temperature", 0.0),
        }
    return create_llm_from_factory(llm_config)


def inject_llm_instances(orchestrator: MultiAgentOrchestrator) -> None:
    """为每个角色 profile 注入 LLM 实例（profile["llm"]，core 工厂第一优先级注入）。

    仅做配置数据增强，不触碰 orchestrator 调度逻辑与 core 内核。
    """
    for role, profile in orchestrator.profiles.items():
        profile["llm"] = build_llm_for_profile(profile)


def print_mode_banner() -> None:
    print("-" * 72)
    if USE_MOCK_LLM:
        print("当前Mock离线模式，不调用真实API；设置USE_MOCK_LLM=False启用真实大模型")
    else:
        print("真实大模型模式：各角色按 profile 的 llm_provider/llm_model 调用（密钥见 .env）")
    print("-" * 72)


def run_orchestrator(task: str, roles=None) -> int:
    """创建调度器 → 注入各角色 LLM 实例 → 运行 → 打印输出汇总。"""
    print_mode_banner()
    print("=" * 72)
    print("Evan Agent 多智能体协同演示（上层演示层；内核为 core 唯一 AgentLoop）")
    print(f"任务：{task}")
    if roles:
        print(f"角色：{roles}")
    print("=" * 72)

    orchestrator = MultiAgentOrchestrator(roles=roles)
    try:
        inject_llm_instances(orchestrator)
    except LLMConfigError as e:
        print(f"\n[LLM配置错误] {e}")
        print("提示：请在 .env 配置对应厂商 API Key（参考 .env.example），"
              "或保持 USE_MOCK_LLM=True 使用离线模式。")
        return 2

    report = orchestrator.run_project(task)

    # 控制台打印各角色输出
    print("\n" + "=" * 72)
    print("各角色输出汇总")
    print("=" * 72)
    for role, out in report["outputs"].items():
        label = out.get("label", role)
        print(f"\n──── [{label}] ({role}) ────")
        print(f"session={out.get('session_id')} steps={out.get('steps')} "
              f"done={out.get('done_reason')} tool_calls={out.get('tool_calls')} "
              f"errors={out.get('error_count')}")
        answer = (out.get("answer") or out.get("error") or "（无输出）")
        print(answer[:1200])
        if len(answer) > 1200:
            print("……（输出已截断，完整内容见 traces_output/ 下该角色的 Trace 文件）")

    print("\n" + "=" * 72)
    print("最终汇总（项目开发主智能体）")
    print("=" * 72)
    print(report["final_answer"][:2000] or "（无输出）")
    print(f"\n全部角色 Trace 已导出至 traces_output/（每条记录携带角色名称），"
          f"可用 streamlit run app/visualize/streamlit_app.py 回放。")
    return 0


def interactive_menu() -> int:
    """交互式菜单（无命令行参数时进入）。"""
    print("=" * 72)
    print("Evan Agent CLI 演示（多智能体协同，内核为手写 core AgentLoop）")
    print("=" * 72)
    print("请选择演示模式：")
    print("  1) 默认多角色协同（全部10个角色 + 默认示例任务）")
    print("  2) 仅开发角色流水线（总指挥 + 三个开发）")
    print("  3) 自定义任务（手动输入任务描述，全部角色协同）")
    print("  0) 退出")
    try:
        choice = input("> ").strip()
    except (EOFError, KeyboardInterrupt):
        return 0

    if choice == "1":
        return run_orchestrator(DEFAULT_TASK)
    if choice == "2":
        try:
            task = input("请输入项目总任务（回车使用默认）:\n> ").strip() or DEFAULT_TASK
        except (EOFError, KeyboardInterrupt):
            task = DEFAULT_TASK
        return run_orchestrator(task, roles=DEV_ROLES)
    if choice == "3":
        try:
            task = input("请输入项目总任务描述：\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            task = ""
        if not task:
            print("任务为空，已取消。")
            return 1
        return run_orchestrator(task)
    if choice == "0":
        return 0
    print("无效选项。")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="多智能体协同演示 CLI（上层演示层）")
    parser.add_argument("task", nargs="?", default=None, help="项目总任务描述")
    parser.add_argument("--task-stdin", action="store_true", help="从标准输入读取任务")
    parser.add_argument("--roles", default=None, help="逗号分隔的角色列表（默认全部10个角色）")
    args = parser.parse_args()

    task = args.task
    if args.task_stdin:
        task = sys.stdin.read().strip()
    if not task:
        return interactive_menu()

    roles = [r.strip() for r in args.roles.split(",")] if args.roles else None
    return run_orchestrator(task, roles=roles)


if __name__ == "__main__":
    sys.exit(main())
