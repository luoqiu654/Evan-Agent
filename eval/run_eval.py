"""eval/run_eval.py — 公共主线自动评测顶层入口（一键执行全部评测）。

用法（在项目根目录 Evan Agent/ 下）：
    python eval/run_eval.py                    # 默认 mock 模式（离线确定性）
    python eval/run_eval.py --mode qwen        # 真实 Qwen 模式（需 QWEN_API_KEY）
    python eval/run_eval.py --filter exception # 只跑 case_id/category 含关键字的case

评测链路：直接 import core 内核 → 逐 case 独立 session 运行 agent_run →
读取 state 与 trace → 关键词断言 → 计算指标 → 输出 markdown 报告到 eval/ 目录。
"""

import argparse
import os
import sys

# 项目根目录注入 sys.path（支持 python eval/run_eval.py 直接运行）
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def main() -> int:
    parser = argparse.ArgumentParser(description="公共主线 Agent Runtime 自动评测")
    parser.add_argument("--mode", choices=["mock", "qwen", "auto"], default="mock",
                        help="LLM模式：mock=离线确定性模拟（默认），qwen=真实模型，auto=有Key用qwen")
    parser.add_argument("--filter", default=None, help="只运行 case_id 或 category 包含该关键字的用例")
    parser.add_argument("--dataset", default=None, help="自定义数据集路径（默认 eval/dataset/cases.json）")
    args = parser.parse_args()

    # 必须在 import core 之前设置模式（create_llm 在会话创建时读取）
    os.environ["AGENT_LLM_MODE"] = args.mode

    from eval import metrics as metrics_mod
    from eval import runner

    print("=" * 72)
    print("公共主线 Agent Runtime 自动评测（直接 import core 内核，不经过 app 层）")
    print(f"LLM 模式：{args.mode}")
    print("=" * 72)

    summary = runner.run_all(dataset_path=args.dataset, case_filter=args.filter)
    metrics = metrics_mod.compute_metrics(summary["results"])
    report = metrics_mod.render_report(summary)
    report_path = metrics_mod.save_report(report)

    print("-" * 72)
    print(f"用例总数: {metrics['total']}  通过: {metrics['passed']}  失败: {metrics['failed']}")
    print(f"任务成功率: {metrics['success_rate']:.2%}")
    print(f"平均步数: {metrics['avg_steps']}  异常发生率: {metrics['error_case_rate']:.2%}")
    print(f"评测报告已保存: {report_path}")
    print(f"逐case明细: eval/results/results_{summary['run_id']}.json")
    print(f"Trace文件目录: traces_output/（每条记录携带角色名称）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
