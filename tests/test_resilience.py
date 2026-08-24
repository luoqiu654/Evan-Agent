"""tests/test_resilience.py — 主线实质性改进：重试、指数退避、降级测试。"""

import pytest

from core.exceptions import ToolExecutionError, ToolRetryExhaustedError, ToolRetryableError
from core.tools.resilience import RetryPolicy, execute_with_retry


def test_retry_then_success():
    """前2次可重试异常，第3次成功。"""
    calls = {"n": 0}

    def flaky(**kwargs):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise ToolRetryableError("瞬时故障")
        return "ok"

    result, attempts, degraded = execute_with_retry(flaky, {}, RetryPolicy(max_retries=2, backoff_base=0.01))
    assert result == "ok" and attempts == 3 and degraded is False


def test_non_retryable_raises_immediately():
    calls = {"n": 0}

    def bad_params(**kwargs):
        calls["n"] += 1
        raise ToolExecutionError("参数错误（不可重试）")

    with pytest.raises(ToolExecutionError):
        execute_with_retry(bad_params, {}, RetryPolicy(max_retries=3, backoff_base=0.01))
    assert calls["n"] == 1  # 未发生重试


def test_retry_exhausted_without_fallback():
    def always_fail(**kwargs):
        raise ToolRetryableError("永远失败")

    with pytest.raises(ToolRetryExhaustedError) as exc_info:
        execute_with_retry(always_fail, {}, RetryPolicy(max_retries=1, backoff_base=0.01), tool_name="t")
    assert "重试" in str(exc_info.value)


def test_degrade_fallback():
    """重试耗尽后自动降级。"""

    def always_fail(**kwargs):
        raise ToolRetryableError("永远失败")

    def fallback(**kwargs):
        return {"status": "degraded"}

    result, attempts, degraded = execute_with_retry(
        always_fail, {}, RetryPolicy(max_retries=1, backoff_base=0.01), fallback=fallback
    )
    assert degraded is True and attempts == 2
    assert result == {"status": "degraded"}


def test_on_retry_callback_and_backoff_growth():
    events = []
    policy = RetryPolicy(max_retries=3, backoff_base=0.01, backoff_factor=2.0, max_backoff=1.0, jitter=0)

    def always_fail(**kwargs):
        raise ToolRetryableError("fail")

    with pytest.raises(ToolRetryExhaustedError):
        execute_with_retry(
            always_fail, {}, policy,
            on_retry=lambda **info: events.append(info), tool_name="t",
        )
    assert len(events) == 3  # 每次重试触发一次回调
    delays = [e["delay"] for e in events]
    assert delays[0] <= delays[1] <= delays[2]  # 指数退避单调递增


def test_backoff_capped():
    policy = RetryPolicy(backoff_base=0.5, backoff_factor=10.0, max_backoff=1.0, jitter=0)
    assert policy.backoff_seconds(5) == 1.0  # 封顶生效
