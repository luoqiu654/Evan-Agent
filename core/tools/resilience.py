"""core/tools/resilience.py — 【主线实质性改进】工具调用重试、指数退避与降级。

机制：
1. 可重试异常判定：ToolRetryableError / LLMConnectionError / TimeoutError 视为瞬时异常，
   其余（参数错误、非法工具、业务错误等）为不可重试异常，立即抛出；
2. 指数退避：第 n 次重试前等待 backoff_base * backoff_factor^(n-1)，
   封顶 max_backoff，附加随机 jitter 抖动；
3. 降级：重试耗尽后，若工具注册了 fallback 降级函数，则调用 fallback 返回降级结果
   （标记 degraded=True），否则抛出 ToolRetryExhaustedError；
4. on_retry 回调：每次重试触发，供 executor 写入 Trace（tool_retry 埋点）。
"""

import random
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

from core.exceptions import ToolRetryExhaustedError, is_retryable


@dataclass
class RetryPolicy:
    """重试与退避策略。"""

    max_retries: int = 2          # 额外重试次数（总尝试次数 = 1 + max_retries）
    backoff_base: float = 0.1     # 首次退避秒数
    backoff_factor: float = 2.0   # 指数因子
    max_backoff: float = 1.6      # 单次退避封顶
    jitter: float = 0.05          # 随机抖动上限

    def backoff_seconds(self, retry_round: int) -> float:
        """计算第 retry_round 轮重试前的等待时间（含抖动）。"""
        raw = self.backoff_base * (self.backoff_factor ** max(0, retry_round - 1))
        delay = min(raw, self.max_backoff)
        if self.jitter > 0:
            delay += random.uniform(0, self.jitter)
        return delay


def execute_with_retry(
    func: Callable,
    params: Dict[str, Any],
    policy: Optional[RetryPolicy] = None,
    *,
    fallback: Optional[Callable] = None,
    on_retry: Optional[Callable] = None,
    tool_name: str = "",
) -> Tuple[Any, int, bool]:
    """带重试/退避/降级的工具执行。

    Returns:
        (result, attempts, degraded)：结果、总尝试次数、是否降级结果

    Raises:
        ToolRetryExhaustedError: 重试耗尽且无降级函数
        其他不可重试异常: 原样抛出
    """
    policy = policy or RetryPolicy()
    total_attempts = 1 + max(0, policy.max_retries)
    attempts = 0
    last_exc: Optional[BaseException] = None

    for round_index in range(total_attempts):
        attempts += 1
        try:
            result = func(**params) if isinstance(params, dict) else func(params)
            return result, attempts, False
        except Exception as e:  # noqa: BLE001 - 需要区分可重试/不可重试
            last_exc = e
            if not is_retryable(e):
                # 不可重试异常：参数错误、非法工具、业务错误等，立即抛出
                raise
            if round_index < total_attempts - 1:
                # 仅在确将发生重试时触发回调与退避等待
                delay = policy.backoff_seconds(attempts)
                if on_retry is not None:
                    try:
                        on_retry(attempt=attempts, delay=round(delay, 3), error=e, tool_name=tool_name)
                    except Exception:  # 回调异常不影响重试主流程
                        pass
                if delay > 0:
                    time.sleep(delay)

    # 重试耗尽 → 尝试降级
    if fallback is not None:
        try:
            degraded_result = fallback(**params) if isinstance(params, dict) else fallback(params)
            return degraded_result, attempts, True
        except Exception as e:  # 降级函数也失败 → 抛出重试耗尽
            last_exc = last_exc or e

    raise ToolRetryExhaustedError(
        f"工具「{tool_name or func.__name__}」调用重试 {attempts} 次后仍失败：{last_exc}",
        detail={"tool": tool_name, "attempts": attempts, "last_error": str(last_exc)},
    ) from last_exc
