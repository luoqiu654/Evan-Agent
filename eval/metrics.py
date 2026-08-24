"""eval/metrics.py — 评测指标计算与 Markdown 报告生成。

指标：
- 任务成功率 = 通过 case 数 / 总 case 数
- 平均步数   = 全部 case 的 step_count 均值
- 异常发生率 = 至少产生一条错误记录的 case 数 / 总 case 数
（另附：平均耗时、平均工具调用次数、按 category 分组统计）

报告输出为 markdown，保存到 eval 目录（eval/eval_report.md）。
"""

import os
from typing import Any, Dict, List

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REPORT_PATH = os.path.join(EVAL_DIR, "eval_report.md")


def compute_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """基于 runner 输出的逐 case 结果计算指标。"""
    total = len(results)
    if total == 0:
        return {
            "total": 0, "passed": 0, "failed": 0, "success_rate": 0.0,
            "avg_steps": 0.0, "error_case_rate": 0.0, "avg_duration_seconds": 0.0,
            "avg_tool_calls": 0.0, "by_category": {},
        }

    passed = sum(1 for r in results if r.get("passed"))
    error_cases = sum(1 for r in results if r.get("error_count", 0) > 0)
    avg_steps = sum(r.get("steps", 0) for r in results) / total
    avg_duration = sum(r.get("duration_seconds", 0.0) for r in results) / total
    avg_tool_calls = sum(r.get("tool_call_count", 0) for r in results) / total

    by_category: Dict[str, Dict[str, Any]] = {}
    for r in results:
        cat = r.get("category", "uncategorized")
        slot = by_category.setdefault(cat, {"total": 0, "passed": 0, "steps": 0, "errors": 0})
        slot["total"] += 1
        slot["passed"] += 1 if r.get("passed") else 0
        slot["steps"] += r.get("steps", 0)
        slot["errors"] += 1 if r.get("error_count", 0) > 0 else 0
    for cat, slot in by_category.items():
        slot["success_rate"] = round(slot["passed"] / slot["total"], 4) if slot["total"] else 0.0
        slot["avg_steps"] = round(slot["steps"] / slot["total"], 2) if slot["total"] else 0.0

    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "success_rate": round(passed / total, 4),
        "avg_steps": round(avg_steps, 2),
        "error_case_rate": round(error_cases / total, 4),
        "error_cases": error_cases,
        "avg_duration_seconds": round(avg_duration, 3),
        "avg_tool_calls": round(avg_tool_calls, 2),
        "by_category": by_category,
    }


def render_report(summary: Dict[str, Any]) -> str:
    """渲染 markdown 评测报告。"""
    metrics = compute_metrics(summary.get("results", []))
    mode = summary.get("llm_mode", "auto")
    run_id = summary.get("run_id", "-")

    lines: List[str] = []
    lines.append("# 公共主线 Agent Runtime 自动评测报告")
    lines.append("")
    lines.append(f"- 运行编号：`{run_id}`")
    lines.append(f"- LLM 模式：`{mode}`（mock=离线确定性模拟；qwen=真实模型）")
    lines.append(f"- 总耗时：{summary.get('duration_seconds', 0)}s")
    lines.append("")
    lines.append("## 总体指标")
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("|---|---|")
    lines.append(f"| 测试用例总数 | {metrics['total']} |")
    lines.append(f"| 通过数 / 失败数 | {metrics['passed']} / {metrics['failed']} |")
    lines.append(f"| **任务成功率** | **{metrics['success_rate']:.2%}** |")
    lines.append(f"| 平均步数 | {metrics['avg_steps']} |")
    lines.append(f"| **异常发生率** | **{metrics['error_case_rate']:.2%}**（含预期异常case） |")
    lines.append(f"| 平均单case耗时 | {metrics['avg_duration_seconds']}s |")
    lines.append(f"| 平均工具调用次数 | {metrics['avg_tool_calls']} |")
    lines.append("")
    lines.append("## 分类统计")
    lines.append("")
    lines.append("| 类别 | 用例数 | 通过数 | 成功率 | 平均步数 | 含异常case数 |")
    lines.append("|---|---|---|---|---|---|")
    for cat, slot in sorted(metrics.get("by_category", {}).items()):
        lines.append(
            f"| {cat} | {slot['total']} | {slot['passed']} | "
            f"{slot['success_rate']:.2%} | {slot['avg_steps']} | {slot['errors']} |"
        )
    lines.append("")
    lines.append("## 逐用例结果")
    lines.append("")
    lines.append("| case_id | 类别 | 结果 | 步数 | done_reason | 异常数 | 缺失关键词 |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in summary.get("results", []):
        status = "PASS" if r.get("passed") else "FAIL"
        missing = "、".join(r.get("missing_keywords", [])) or "-"
        lines.append(
            f"| {r['case_id']} | {r.get('category', '-')} | {status} | {r.get('steps', 0)} "
            f"| {r.get('done_reason', '-')} | {r.get('error_count', 0)} | {missing} |"
        )
    lines.append("")
    lines.append("## 说明")
    lines.append("")
    lines.append("- 本评测由 `eval/run_eval.py` 一键执行，**直接 import core 内核**"
                 "（`core.agent.create_agent_session` / `core.agent_run`），不经过 app 层与可视化层；")
    lines.append("- 断言方式：关键词数组全部出现在（最终回答 + observation + 错误记录 + done_reason）中即通过；")
    lines.append("- 异常类case（非法工具名 / 参数错误 / 重试耗尽 / 降级 / 步数上限 / 白名单权限）"
                 "用于验证内核的异常捕获与恢复能力，异常发生且被正确观测即视为符合预期；")
    lines.append("- 每个 case 独立 session_id，验证 Session 状态隔离；"
                 "完整 Trace 已导出至 `traces_output/`（每条记录携带角色名称）。")
    lines.append("")
    return "\n".join(lines)


def save_report(content: str, path: str = DEFAULT_REPORT_PATH) -> str:
    """保存 markdown 报告到 eval 目录。"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path
