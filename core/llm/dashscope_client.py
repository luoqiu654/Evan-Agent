"""core/llm/dashscope_client.py — 阿里云百炼 DashScope OpenAI 兼容客户端。

- base_url 自动填充 https://dashscope.aliyuncs.com/compatible-mode/v1；
- 密钥从 .env / 环境变量读取：LLM_API_KEY（首选，兼容 DASHSCOPE_API_KEY / QWEN_API_KEY）；
- 支持 qwen-max、qwen-math-turbo 等百炼模型（模型名直接透传）；
- 复用 QwenClient 的 OpenAI 兼容调用与异常映射（chat 入参 / LLMResponse 返回结构完全对齐）。
"""

import os
from typing import Optional

from core.exceptions import LLMConfigError
from core.llm.config import get_env
from core.llm.qwen_client import QwenClient

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen-max"


class DashScopeClient(QwenClient):
    """阿里云百炼（DashScope compatible-mode）客户端。"""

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
        api_key = api_key or get_env("LLM_API_KEY", "DASHSCOPE_API_KEY", "QWEN_API_KEY")
        base_url = (
            base_url
            or os.getenv("LLM_BASE_URL")
            or os.getenv("DASHSCOPE_BASE_URL")
            or DEFAULT_BASE_URL
        )
        model = model or os.getenv("LLM_MODEL") or DEFAULT_MODEL

        if not api_key:
            raise LLMConfigError(
                "未配置 LLM_API_KEY（兼容 DASHSCOPE_API_KEY / QWEN_API_KEY），无法创建 DashScope 客户端",
                detail={"hint": "在 .env 中配置 LLM_API_KEY=sk-xxx，或改用 provider=mock"},
            )

        # 显式传入已解析的参数，复用父类 OpenAI 兼容初始化与 chat/解析/异常映射逻辑
        super().__init__(
            api_key=api_key,
            base_url=base_url,
            model=model,
            temperature=temperature,
            timeout=timeout,
            max_retries=max_retries,
            max_tokens=max_tokens,
        )
