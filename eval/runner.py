"""eval/runner.py — 公共主线评测执行器。

硬性约束：本脚本只直接 import core 内核（core.agent / core.memory / core.trace），
不经过 app 层、不经过可视化层。每个 case 生成独立 session_id，
调用 core.create_agent_session + core.agent_run 驱动完整 Agent Loop，
随后读取 state 与 trace 做关键词断言。
"""

import copy
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

# 项目根目录注入 sys.path（支持 python eval/run_eval.py 直接运行）
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from core.agent import agent_run, create_agent_session  # noqa: E402
from core.exceptions import AgentRuntimeError  # noqa: E402
from core.memory import session_store  # noqa: E402

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET = os.path.join(EVAL_DIR, "dataset", "cases.json")
RESULTS_DIR = os.path.join(EVAL_DIR, "results")

# 评测用基准 profile（与 app 层角色无关，仅供内核评测）
DEFAULT_PROFILE = {
    "agent_name": "EvalAgent",
    "system_prompt": (
        "你是被自动评测系统驱动的 Agent Runtime 内核。"
        "请根据任务需要调用工具；工具失败时根据错误观测调整行为，"
        "完成所有必要步骤后输出最终回答。"
    ),
    "allowed_tools": None,  # None = 允许全部已注册本地工具
    "max_step": 6,
    "llm_temperature": 0.0,
}


def load_cases(path: Optional[str] = None) -> List[dict]:
    """加载评测数据集 cases.json。"""
    dataset_path = path or os.getenv("EVAL_DATASET") or DEFAULT_DATASET
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    cases = data.get("cases", data if isinstance(data, list) else [])
    if not cases:
        raise ValueError(f"评测数据集为空: {dataset_path}")
    return cases


def _build_evidence(state_dict: dict, run_result: dict) -> str:
    """汇总全部可断言文本：最终回答 + done_reason + observation + 错误记录 + trace事件。"""
    parts: List[str] = [str(run_result.get("answer", ""))]
    parts.append(str(run_result.get("done_reason", "")))
    for obs in state_dict.get("observation_history", []):
        parts.append(json.dumps(obs, ensure_ascii=False, default=str))
    for err in state_dict.get("error_records", []):
        parts.append(json.dumps(err, ensure_ascii=False, default=str))
    return "\n".join(parts)


def run_case(case: dict, run_id: str) -> Dict[str, Any]:
    """执行单个评测 case（独立 session，直接调用 core 内核）。"""
    case_id = case.get("case_id", "unknown")
    session_id = f"eval_{case_id}_{run_id}"

    profile = copy.deepcopy(DEFAULT_PROFILE)
    profile["max_step"] = case.get("max_step", 6)
    if case.get("allowed_tools") is not None:
        profile["allowed_tools"] = case["allowed_tools"]

    started = time.time()
    try:
        agent = create_agent_session(session_id, profile)
        run_result = agent_run(agent, case["query"])
        state_dict = session_store.snapshot(session_id)
        evidence = _build_evidence(state_dict, run_result)
        evidence_lower = evidence.lower()

        expect = case.get("expect", [])
        matched = [kw for kw in expect if str(kw).lower() in evidence_lower]
        passed = len(matched) == len(expect) and bool(expect)

        return {
            "case_id": case_id,
            "category": case.get("category", "uncategorized"),
            "session_id": session_id,
            "query": case["query"],
            "expect": expect,
            "matched_keywords": matched,
            "missing_keywords": [kw for kw in expect if kw not in matched],
            "passed": passed,
            "steps": state_dict.get("step_count", 0),
            "done_reason": run_result.get("done_reason", ""),
            "is_done": run_result.get("is_done", False),
            "tool_call_count": len(state_dict.get("tool_call_history", [])),
            "error_count": len(state_dict.get("error_records", [])),
            "error_records": state_dict.get("error_records", []),
            "answer": run_result.get("answer", ""),
            "duration_seconds": round(time.time() - started, 3),
            "trace_file": os.path.join("traces_output", f"{session_id}.json"),
        }
    except AgentRuntimeError as e:
        return {
            "case_id": case_id,
            "category": case.get("category", "uncategorized"),
            "session_id": session_id,
            "query": case.get("query", ""),
            "expect": case.get("expect", []),
            "matched_keywords": [],
            "missing_keywords": case.get("expect", []),
            "passed": False,
            "steps": 0,
            "done_reason": "eval_runner_error",
            "is_done": False,
            "tool_call_count": 0,
            "error_count": 1,
            "error_records": [{"error_type": type(e).__name__, "message": str(e)}],
            "answer": "",
            "duration_seconds": round(time.time() - started, 3),
            "trace_file": "",
        }


def run_all(
    cases: Optional[List[dict]] = None,
    dataset_path: Optional[str] = None,
    case_filter: Optional[str] = None,
) -> Dict[str, Any]:
    """执行全部评测 case；返回汇总结果（含运行元信息）。"""
    if cases is None:
        cases = load_cases(dataset_path)
    if case_filter:
        cases = [c for c in cases if case_filter.lower() in str(c.get("case_id", "")).lower()
                 or case_filter.lower() in str(c.get("category", "")).lower()]

    run_id = time.strftime("%Y%m%d_%H%M%S")
    llm_mode = os.getenv("AGENT_LLM_MODE", "auto")

    results = []
    started = time.time()
    for case in cases:
        result = run_case(case, run_id)
        results.append(result)
        status = "PASS" if result["passed"] else "FAIL"
        print(
            f"[{status}] {result['case_id']:<32} steps={result['steps']:<3} "
            f"done={result['done_reason']:<14} errors={result['error_count']}"
        )

    summary = {
        "run_id": run_id,
        "llm_mode": llm_mode,
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "failed": sum(1 for r in results if not r["passed"]),
        "duration_seconds": round(time.time() - started, 3),
        "results": results,
    }

    _save_results(summary)
    return summary


def _save_results(summary: dict):
    """持久化逐 case 明细 JSON（供排查与报告引用）。"""
    try:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        path = os.path.join(RESULTS_DIR, f"results_{summary['run_id']}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    except OSError:
        pass  # 明细落盘失败不影响评测主流程
