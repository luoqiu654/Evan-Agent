"""core/llm/base.py — LLM 抽象基类与统一响应结构。

约定：
- chat() 输入 OpenAI 风格 messages（system / user / assistant / tool），
  可选传入 tools（OpenAI function calling 格式）；
- 输出统一为 LLMResponse：要么是最终文本回答（content），要么是工具调用列表（tool_calls）；
- 实现方必须抛出 core.exceptions 中的自定义异常：
  LLMConnectionError（网络/超时）、LLMParseError（输出解析失败）、LLMConfigError（配置错误）。
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ToolCall:
    """一次工具调用请求（模型输出）。"""

    id: str
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    """LLM 单轮统一响应：区分文本回答 / tool_calls。"""

    content: Optional[str] = None
    tool_calls: List[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    raw: Any = None

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)

    def summary(self) -> str:
        if self.tool_calls:
            calls = ", ".join(
                f"{tc.name}({tc.arguments})" for tc in self.tool_calls
            )
            return f"tool_calls: {calls}"
        return f"content: {str(self.content)[:120]}"


class BaseLLM(ABC):
    """LLM 抽象基类：统一模型适配接口。"""

    def __init__(
        self,
        model_name: str = "unknown",
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
        **kwargs,
    ):
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra = kwargs

    @abstractmethod
    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: Optional[float] = None,
    ) -> LLMResponse:
        """执行一次模型调用。

        Raises:
            LLMConnectionError: 网络 / 超时异常
            LLMParseError: 模型输出解析异常
            LLMConfigError: 配置错误（如缺少 API Key）
        """

    def __repr__(self):
        return f"<{type(self).__name__} model={self.model_name}>"
