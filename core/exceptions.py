"""core/exceptions.py — Agent Runtime 自定义异常集合。

异常体系分为五组：
- LLMError 组：模型调用 / 解析 / 配置异常
- ToolError 组：工具查找 / 权限 / 参数 / 执行异常（含可重试异常）
- SessionError 组：会话状态管理异常
- LimitExceededError：运行限制（最大步数 / 最大运行时间）
- TraceError：Trace 记录与导出异常

所有异常均继承 AgentRuntimeError，携带 message 与 detail（结构化上下文），
供 AgentLoop 捕获后写入 state.error_records 与 Trace，保证程序不崩溃。
"""


class AgentRuntimeError(Exception):
    """Runtime 内所有自定义异常的基类。"""

    default_message = "Agent Runtime 内部错误"

    def __init__(self, message=None, *, detail=None):
        self.message = str(message) if message else self.default_message
        self.detail = detail if isinstance(detail, dict) else {}
        super().__init__(self.message)

    def __str__(self):
        if self.detail:
            return f"{self.message} | detail={self.detail}"
        return self.message


# ---------------------------------------------------------------------------
# LLM 异常
# ---------------------------------------------------------------------------
class LLMError(AgentRuntimeError):
    """LLM 调用相关异常基类。"""

    default_message = "LLM 调用失败"


class LLMConfigError(LLMError):
    """LLM 配置错误（如缺少 API Key、非法参数）。"""

    default_message = "LLM 配置错误"


class LLMConnectionError(LLMError):
    """LLM 网络/超时/服务不可达异常（可重试）。"""

    default_message = "LLM 网络连接失败或超时"


class LLMParseError(LLMError):
    """模型输出解析异常（输出为空、tool_calls 参数非法 JSON 等）。"""

    default_message = "模型输出解析失败"


# ---------------------------------------------------------------------------
# 工具异常
# ---------------------------------------------------------------------------
class ToolError(AgentRuntimeError):
    """工具系统异常基类。"""

    default_message = "工具调用失败"


class ToolNotFoundError(ToolError):
    """非法工具名：工具不存在或未注册。"""

    default_message = "工具不存在或未注册"


class ToolPermissionError(ToolError):
    """工具不在当前角色（profile）的工具白名单内。"""

    default_message = "工具不在白名单内，无权调用"


class ToolParamError(ToolError):
    """工具参数未通过 JSON Schema 校验。"""

    default_message = "工具参数校验失败"


class ToolExecutionError(ToolError):
    """工具执行过程异常（业务错误，默认不可重试）。"""

    default_message = "工具执行异常"


class ToolRetryableError(ToolExecutionError):
    """可重试的工具瞬时异常（网络抖动、外部服务暂时不可用等）。"""

    default_message = "工具瞬时异常（可重试）"


class ToolRetryExhaustedError(ToolExecutionError):
    """重试次数耗尽后仍失败。"""

    default_message = "工具调用重试次数耗尽"


# ---------------------------------------------------------------------------
# 会话异常
# ---------------------------------------------------------------------------
class SessionError(AgentRuntimeError):
    """会话管理异常基类。"""

    default_message = "会话状态异常"


class SessionNotFoundError(SessionError):
    """session_id 不存在。"""

    default_message = "会话不存在"


class SessionAlreadyExistsError(SessionError):
    """session_id 重复创建（保证 Session 严格隔离）。"""

    default_message = "会话已存在，禁止重复创建"


# ---------------------------------------------------------------------------
# 限制与 Trace
# ---------------------------------------------------------------------------
class LimitExceededError(AgentRuntimeError):
    """运行限制触发（最大步数 / 最大运行时间）。"""

    default_message = "运行限制已触发"


class TraceError(AgentRuntimeError):
    """Trace 记录 / 导出异常。"""

    default_message = "Trace 处理异常"


# ---------------------------------------------------------------------------
# 可重试性判定（供 resilience 组件使用）
# ---------------------------------------------------------------------------
RETRYABLE_EXCEPTIONS = (ToolRetryableError, LLMConnectionError, TimeoutError)


def is_retryable(exc: BaseException) -> bool:
    """判断异常是否为可重试的瞬时异常。"""
    return isinstance(exc, RETRYABLE_EXCEPTIONS)
