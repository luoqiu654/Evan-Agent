"""core/limits.py — 运行限制器：最大步数 / 最大运行时间判断接口。

AgentLoop 每轮迭代前调用 check_* 判断是否触发限制；
触发后以 done_reason="max_steps" / "max_time" 正常终止（而非抛异常崩溃）。
"""

import time
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class RunLimits:
    """单次 agent_run 的运行限制。"""

    max_steps: int = 8
    max_run_seconds: float = 120.0

    def check_step(self, step_count: int) -> Tuple[bool, str]:
        """判断已执行步数是否达到最大步数限制。返回 (是否超限, 说明)。"""
        if step_count >= self.max_steps:
            return True, f"已达最大步数限制 max_steps={self.max_steps}"
        return False, ""

    def check_time(self, started_at: Optional[float]) -> Tuple[bool, str]:
        """判断运行时长是否达到最大运行时间限制。返回 (是否超限, 说明)。"""
        if started_at is None:
            return False, ""
        elapsed = time.time() - started_at
        if elapsed >= self.max_run_seconds:
            return True, f"已达最大运行时间限制 max_run_seconds={self.max_run_seconds}s（已运行 {elapsed:.1f}s）"
        return False, ""

    def remaining_steps(self, step_count: int) -> int:
        return max(0, self.max_steps - step_count)

    @staticmethod
    def from_profile(profile_config: Optional[dict]) -> "RunLimits":
        """从 profile 配置构建限制器。

        支持 profile 字段：max_step（步数）、max_run_seconds（运行秒数，可选）。
        """
        profile_config = profile_config or {}
        max_step = profile_config.get("max_step", 8)
        max_run_seconds = profile_config.get("max_run_seconds", 120.0)
        try:
            max_step = int(max_step)
        except (TypeError, ValueError):
            max_step = 8
        try:
            max_run_seconds = float(max_run_seconds)
        except (TypeError, ValueError):
            max_run_seconds = 120.0
        if max_step < 1:
            max_step = 1
        if max_run_seconds <= 0:
            max_run_seconds = 120.0
        return RunLimits(max_steps=max_step, max_run_seconds=max_run_seconds)
