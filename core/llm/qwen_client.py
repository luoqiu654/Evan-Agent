"""core/llm/qwen_client.py — OpenAI 兼容的 Qwen 客户端（DashScope compatible-mode）。

- 使用 openai SDK 直连 OpenAI 兼容端点；
- 处理网络超时 / 连接失败 → LLMConnectionError；
- 处理模型输出解析异常（tool_calls 参数非法 JSON、输出为空）→ LLMParseError；
- 配置错误（缺少 API Key）→ LLMConfigError。

环境变量：QWEN_API_KEY / DASHSCOPE_API_KEY、QWEN_BASE_URL、QWEN_MODEL。
"""

import json
import os
from typing import Any, Dict, List, Optional

from core.exceptions import (
    LLMConfigError,
    LLMConnectionError,
    LLMError,
    LLMParseError,
)
from core.llm.base import BaseLLM, LLMResponse, ToolCall

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen-plus"


class QwenClient(BaseLLM):
    """OpenAI 兼容协议的 Qwen 大模型客户端。"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.0,
        timeout: float = 60.0,
        max_retries: int = 1,
        max_tokens: Optional[int] = None,
    ):
        api_key = api_key or os.getenv("QWEN_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
        base_url = base_url or os.getenv("QWEN_BASE_URL", DEFAULT_BASE_URL)
        model = model or os.getenv("QWEN_MODEL", DEFAULT_MODEL)

        if not api_key:
            raise LLMConfigError(
                "未配置 QWEN_API_KEY / DASHSCOPE_API_KEY，无法创建 Qwen 客户端",
                detail={"hint": "可 export QWEN_API_KEY=sk-xxx 或改用 AGENT_LLM_MODE=mock"},
            )

        super().__init__(model_name=model, temperature=temperature, max_tokens=max_tokens)
        self.api_key = api_key
        self.base_url = base_url
        self.timeout = timeout

        try:
            from openai import OpenAI
        except ImportError as e:  # pragma: no cover
            raise LLMConfigError("缺少依赖 openai，请 pip install openai") from e

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
        )

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: Optional[float] = None,
    ) -> LLMResponse:
        kwargs: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
        }
        if self.max_tokens:
            kwargs["max_tokens"] = self.max_tokens
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        try:
            response = self.client.chat.completions.create(**kwargs)
        except Exception as e:  # openai SDK 异常统一映射
            name = type(e).__name__
            if "Timeout" in name or "Connection" in name or "APIConnection" in name:
                raise LLMConnectionError(
                    f"Qwen 网络请求失败/超时: {e}", detail={"model": self.model_name}
                ) from e
            if "Auth" in name or getattr(e, "status_code", None) in (401, 403):
                raise LLMConfigError(f"Qwen 鉴权失败: {e}") from e
            raise LLMError(f"Qwen 调用失败: {e}", detail={"error_type": name}) from e

        return self._parse_response(response)

    def _parse_response(self, response) -> LLMResponse:
        """解析 OpenAI 兼容响应；解析失败抛 LLMParseError。"""
        try:
            choice = response.choices[0]
            message = choice.message
            content = getattr(message, "content", None)
            raw_tool_calls = getattr(message, "tool_calls", None) or []
            finish_reason = getattr(choice, "finish_reason", None) or "stop"

            tool_calls: List[ToolCall] = []
            for idx, tc in enumerate(raw_tool_calls):
                func = getattr(tc, "function", None)
                if func is None or not getattr(func, "name", None):
                    raise LLMParseError("模型输出的 tool_calls 缺少 function.name")
                raw_args = getattr(func, "arguments", None) or "{}"
                try:
                    arguments = json.loads(raw_args)
                    if not isinstance(arguments, dict):
                        raise ValueError("arguments 必须是 JSON 对象")
                except (json.JSONDecodeError, ValueError) as e:
                    raise LLMParseError(
                        f"工具 {func.name} 的参数不是合法 JSON: {raw_args!r}",
                        detail={"tool": func.name},
                    ) from e
                tool_calls.append(
                    ToolCall(id=getattr(tc, "id", None) or f"call_{idx}", name=func.name, arguments=arguments)
                )

            if not content and not tool_calls:
                raise LLMParseError("模型输出为空（无 content 也无 tool_calls）")

            return LLMResponse(
                content=content,
                tool_calls=tool_calls,
                finish_reason=finish_reason,
                raw=response,
            )
        except (LLMParseError, LLMError):
            raise
        except Exception as e:  # 响应结构异常兜底
            raise LLMParseError(f"模型响应结构解析失败: {e}") from e
