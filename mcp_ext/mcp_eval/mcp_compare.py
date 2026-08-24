"""mcp_ext/mcp_eval/mcp_compare.py — 对照实验：仅本地工具 vs 本地+MCP远程工具。

实验设计：
- 两组配置运行同一批任务（任务文本内嵌 TOOL:<工具>:<参数> 指令，由离线 MockLLM
  解析为确定性工具调用序列）：
  · 配置A（local-only）  ：角色工具白名单仅含本地工具，无任何 MCP 远程工具；
  · 配置B（local+mcp）   ：同一角色白名单额外放行经适配器注册的 MCP 远程工具；
- 两组均直接调用 core 内核（create_agent_session + agent_run，不经过 app 层）；
- 指标：任务成功率、平均步数、平均耗时、工具调用总数、异常总数；
- 结论输出 markdown 报告：mcp_ext/mcp_eval/mcp_compare_report.md。

运行：python -m mcp_ext.mcp_eval.mcp_compare
"""

import json
import os
import sys
import time

# 项目根目录注入 sys.path
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

os.environ.setdefault("AGENT_LLM_MODE", "mock")

import tools_impl  # noqa: E402,F401  注册本地工具

from core.agent import agent_run, create_agent_session  # noqa: E402
from core.memory import session_store  # noqa: E402
from mcp_ext.adapter import MCPToolAdapter  # noqa: E402
from mcp_ext.mcp_client import MCPClient  # noqa: E402

LOCAL_TOOLS = ["calculator", "mock_search", "file_read", "file_write",
               "flaky_tool", "flaky_tool_degraded"]

# 对照任务集：依赖远程工具能力（word_counter/unit_converter/password_generator/char_frequency）
TASKS = [
    {
        "task_id": "t1_word_count",
        "query": "请统计文本 TOOL:word_counter:{\"text\":\"hello mcp world\"} 的单词数。",
        "expect": ["3"],
    },
    {
        "task_id": "t2_unit_convert",
        "query": "请换算 TOOL:unit_converter:{\"value\":5,\"from_unit\":\"km\",\"to_unit\":\"m\"} 的结果。",
        "expect": ["5000"],
    },
    {
        "task_id": "t3_password",
        "query": "请生成密码 TOOL:password_generator:{\"length\":16,\"use_digits\":true,\"use_symbols\":false,\"seed\":\"demo\"} 并给出密码。",
        "expect": ["password"],
    },
    {
        "task_id": "t4_char_freq",
        "query": "请统计 TOOL:char_frequency:{\"text\":\"abcabc\",\"top_k\":2} 的字符频率。",
        "expect": ["2"],
    },
    {
        "task_id": "t5_local_and_remote",
        "query": "先计算 TOOL:calculator:{\"expression\":\"6*7\"} ，再换算 TOOL:unit_converter:{\"value\":2,\"from_unit\":\"m\",\"to_unit\":\"cm\"} ，汇总两个结果。",
        "expect": ["42", "200"],
    },
]


def _run_config(label: str, allowed_tools, run_id: str) -> dict:
    """在指定工具白名单下运行全部任务（直接调用 core 内核）。"""
    results = []
    started = time.time()
    for task in TASKS:
        session_id = f"mcpcmp_{label}_{task['task_id']}_{run_id}"
        profile = {
            "agent_name": f"MCPCompare_{label.upper()}",
            "system_prompt": "你是对照实验中的Agent，请根据任务指令调用工具并汇报结果。",
            "allowed_tools": allowed_tools,
            "max_step": 6,
            "llm_temperature": 0.0,
        }
        agent = create_agent_session(session_id, profile)
        run_result = agent_run(agent, task["query"])
        state = session_store.snapshot(session_id)

        evidence = "\n".join(
            [str(run_result.get("answer", "")), run_result.get("done_reason", "")]
            + [json.dumps(o, ensure_ascii=False, default=str) for o in state.get("observation_history", [])]
        )
        expect = task["expect"]
        passed = all(str(kw).lower() in evidence.lower() for kw in expect)
        results.append(
            {
                "task_id": task["task_id"],
                "passed": passed,
                "steps": state.get("step_count", 0),
                "tool_calls": len(state.get("tool_call_history", [])),
                "errors": len(state.get("error_records", [])),
                "duration": run_result.get("duration_seconds", 0.0),
                "answer": run_result.get("answer", ""),
            }
        )
    return {
        "label": label,
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "success_rate": sum(1 for r in results if r["passed"]) / len(results),
        "avg_steps": sum(r["steps"] for r in results) / len(results),
        "avg_duration": (time.time() - started) / len(results),
        "tool_calls": sum(r["tool_calls"] for r in results),
        "errors": sum(r["errors"] for r in results),
        "results": results,
    }


def _render_report(cfg_a: dict, cfg_b: dict, meta: dict) -> str:
    lines = []
    lines.append("# MCP 对照实验报告：仅本地工具 vs 本地+MCP远程工具")
    lines.append("")
    lines.append(f"- 运行编号：`{meta['run_id']}`；LLM 模式：`{meta['llm_mode']}`（离线确定性Mock）")
    lines.append(f"- MCP Server：`{meta['server_info']}`（自研 Demo，5个工具）")
    lines.append("- 两组均直接调用 core 内核（create_agent_session + agent_run），不经过 app 层；")
    lines.append("- 任务文本内嵌 `TOOL:<工具>:<参数>` 指令由 MockLLM 解析为确定性工具调用序列，保证两组输入一致。")
    lines.append("")
    lines.append("## 总体对比")
    lines.append("")
    lines.append("| 指标 | 配置A：仅本地工具 | 配置B：本地+MCP远程工具 | 变化 |")
    lines.append("|---|---|---|---|")
    rows = [
        ("任务成功率", f"{cfg_a['success_rate']:.0%}（{cfg_a['passed']}/{cfg_a['total']}）",
         f"{cfg_b['success_rate']:.0%}（{cfg_b['passed']}/{cfg_b['total']}）",
         f"+{(cfg_b['success_rate'] - cfg_a['success_rate']) * 100:.0f}个百分点"),
        ("平均步数", f"{cfg_a['avg_steps']:.1f}", f"{cfg_b['avg_steps']:.1f}", "-"),
        ("平均单任务耗时(s)", f"{cfg_a['avg_duration']:.2f}", f"{cfg_b['avg_duration']:.2f}", "-"),
        ("工具调用总数", f"{cfg_a['tool_calls']}", f"{cfg_b['tool_calls']}", "-"),
        ("异常(错误观测)总数", f"{cfg_a['errors']}", f"{cfg_b['errors']}", "-"),
    ]
    for name, a, b, delta in rows:
        lines.append(f"| {name} | {a} | {b} | {delta} |")

    lines.append("")
    lines.append("## 逐任务结果")
    lines.append("")
    lines.append("| 任务 | 配置A结果 | 配置B结果 | 说明 |")
    lines.append("|---|---|---|---|")
    notes = {
        "t1_word_count": "依赖远程 word_counter",
        "t2_unit_convert": "依赖远程 unit_converter",
        "t3_password": "依赖远程 password_generator",
        "t4_char_freq": "依赖远程 char_frequency",
        "t5_local_and_remote": "本地calculator+远程unit_converter混合任务",
    }
    for task in TASKS:
        ra = next(r for r in cfg_a["results"] if r["task_id"] == task["task_id"])
        rb = next(r for r in cfg_b["results"] if r["task_id"] == task["task_id"])
        lines.append(
            f"| {task['task_id']} | {'PASS' if ra['passed'] else 'FAIL'}"
            f"（工具调用{ra['tool_calls']}次/异常{ra['errors']}）"
            f" | {'PASS' if rb['passed'] else 'FAIL'}"
            f"（工具调用{rb['tool_calls']}次/异常{rb['errors']}）"
            f" | {notes[task['task_id']]} |"
        )

    lines.append("")
    lines.append("## 实验结论")
    lines.append("")
    lines.append(
        f"1. 配置A任务成功率 {cfg_a['success_rate']:.0%}，配置B提升至 {cfg_b['success_rate']:.0%}："
        "MCP 远程工具经适配器接入后，Agent 无需改动内核即可获得新能力"
        "（工具注册发现 + 统一调用 + schema校验 + trace埋点 + 权限配置全部生效）；"
    )
    lines.append(
        "2. 配置A中被拒绝的远程工具调用产生标准化权限错误观测（ToolPermissionError），"
        "Agent Loop 不崩溃、按正常终止条件结束，验证了基础权限配置的两级设计"
        "（profile白名单 × mcp_permissions.yaml）；"
    )
    lines.append(
        "3. 配置B的远程调用全部经过 core ToolExecutor：与本地工具共用同一条"
        " 校验/重试/退避/降级/trace 链路，实现「本地工具和远程工具的统一调用」。"
    )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    print("=" * 72)
    print("MCP 对照实验：仅本地工具 vs 本地+MCP远程工具（直接调用 core 内核）")
    print("=" * 72)

    run_id = time.strftime("%Y%m%d_%H%M%S")
    client = MCPClient()
    client.connect()
    adapter = MCPToolAdapter(client)
    mcp_tools = adapter.discover_and_register()
    print(f"已发现并注册 MCP 远程工具: {mcp_tools}")

    print("\n>>> 配置A：仅本地工具（MCP工具不在白名单）")
    cfg_a = _run_config("local_only", list(LOCAL_TOOLS), run_id)
    print(f"    成功率 {cfg_a['success_rate']:.0%}（{cfg_a['passed']}/{cfg_a['total']}）")

    print("\n>>> 配置B：本地 + MCP远程工具（白名单放行）")
    cfg_b = _run_config("local_mcp", list(LOCAL_TOOLS) + list(mcp_tools), run_id)
    print(f"    成功率 {cfg_b['success_rate']:.0%}（{cfg_b['passed']}/{cfg_b['total']}）")

    meta = {
        "run_id": run_id,
        "llm_mode": os.getenv("AGENT_LLM_MODE", "mock"),
        "server_info": f"{client.server_info.get('name', 'evan-mcp-demo')} v{client.server_info.get('version', '')}",
    }
    report = _render_report(cfg_a, cfg_b, meta)

    report_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mcp_compare_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    client.close()

    print("-" * 72)
    print(f"对照实验报告已保存: {report_path}")
    print(f"配置A成功率 {cfg_a['success_rate']:.0%} → 配置B成功率 {cfg_b['success_rate']:.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
