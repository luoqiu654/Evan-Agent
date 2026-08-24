"""demo_coding.py — 单 Agent 真实 LLM 端到端验证脚本（Phase4，项目根目录）。

目的：验证【真实LLM → tool_call → coding工具链路】完整闭环。
- 关闭 Mock 模式：经 core/llm/factory.create_llm 创建真实厂商客户端
  （provider 由环境变量 LLM_PROVIDER 指定，默认 dashscope，密钥读取 .env）；
- 任务：计算2的17次方，把结果写入result.txt，读取文件打印内容；
- 全程仅调用 core 的 create_agent_session / agent_run，通过 profile["llm"]
  实例注入（core.llm.create_llm 第一优先级机制），不修改任何内核源码。

运行（项目根目录 Evan Agent/ 下）：
    python demo_coding.py
"""

import os
import sys
import time

# 项目根目录注入 sys.path
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import tools_impl  # noqa: E402,F401  import 即注册主线本地工具
# 注册 Coding 工具（dir_list/file_edit/shell_run/code_run/code_search）
from tools_impl import (  # noqa: E402,F401
    code_exec_tool,
    code_grep,
    dir_tool,
    edit_file,
    shell_tool,
)
from core.agent import agent_run, create_agent_session  # noqa: E402
from core.exceptions import LLMConfigError  # noqa: E402
from core.llm.config import load_env  # noqa: E402
from core.llm.factory import create_llm  # noqa: E402

TASK = "计算2的17次方，把结果写入result.txt，读取文件打印内容"

PROFILE = {
    "agent_name": "CodingAgent",
    "system_prompt": (
        "你是一个严谨的 Coding Agent。请根据任务需要逐步调用工具完成工作："
        "数值计算用 calculator，运行代码片段用 code_run，写文件用 file_write，"
        "读文件用 file_read；每一步依据工具返回的 observation 决定下一步，"
        "完成全部步骤后输出包含关键结果的最终回答。"
    ),
    "allowed_tools": [
        "calculator",
        "code_run",
        "file_write",
        "file_read",
        "dir_list",
        "file_edit",
        "shell_run",
        "code_search",
    ],
    "max_step": 10,
    "max_run_seconds": 300,
    "llm_temperature": 0.0,
}


def main() -> int:
    load_env()
    provider = os.getenv("LLM_PROVIDER", "dashscope").strip().lower()
    model = os.getenv("LLM_MODEL") or None

    print("=" * 72)
    print("demo_coding：单 Agent 真实 LLM 端到端验证（Mock 已关闭）")
    print(f"provider={provider}  model={model or '(厂商默认)'}")
    print(f"任务：{TASK}")
    print("=" * 72)

    # 真实 LLM 实例注入（core.llm.create_llm 第一优先级：profile["llm"]）
    try:
        llm = create_llm({"provider": provider, "model": model, "temperature": 0.0})
    except LLMConfigError as e:
        print(f"[LLM配置错误] {e}")
        print("提示：在 .env 配置 LLM_API_KEY（参考 .env.example）。")
        return 2

    profile = dict(PROFILE)
    profile["llm"] = llm

    session_id = f"demo_coding_{time.strftime('%Y%m%d_%H%M%S')}"
    agent = create_agent_session(session_id, profile)
    result = agent_run(agent, TASK)

    print("\n" + "=" * 72)
    print("Agent 运行结果")
    print("=" * 72)
    print(f"session_id  : {result['session_id']}")
    print(f"done_reason : {result['done_reason']}")
    print(f"steps       : {result['steps']}   tool_calls: {result['tool_calls']}"
          f"   errors: {result['error_count']}   duration: {result['duration_seconds']}s")
    print("\n最终回答：")
    print("-" * 72)
    print(result["answer"] or "（无回答）")

    # 闭环验证：result.txt 是否生成并包含正确结果
    print("-" * 72)
    result_path = os.path.join(_PROJECT_ROOT, "workspace", "result.txt")
    if os.path.exists(result_path):
        content = open(result_path, "r", encoding="utf-8").read()
        print(f"[闭环验证] workspace/result.txt 已生成，内容: {content.strip()!r}")
        ok = "131072" in content
        print(f"[闭环验证] {'PASS：结果包含 2**17 = 131072' if ok else 'WARN：文件内容未包含 131072'}")
    else:
        print("[闭环验证] workspace/result.txt 未生成（请检查上方工具调用过程与 trace）")
        ok = False

    print(f"\nTrace 已导出 traces_output/{session_id}.json（每条记录携带角色名称 CodingAgent）")
    return 0 if result["done_reason"] == "final_answer" else 1


if __name__ == "__main__":
    sys.exit(main())
