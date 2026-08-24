"""core/llm/local_llama_client.py — 本地 Ollama / LM Studio 客户端（OpenAI 兼容）。

- 默认 base_url http://localhost:8080/v1（LM Studio 默认端口；Ollama 常用 11434，
  可通过 LOCAL_LLM_BASE_URL 环境变量覆盖）；
- 本地服务无需 api_key（SDK 要求非空时自动填充占位符）；
- 复用 QwenClient 的 OpenAI 兼容调用与异常映射（chat 入参 / LLMResponse 返回结构完全对齐）。
"""

import os
from typing import Optional

from core.llm.config import get_env
from core.llm.qwen_client import QwenClient

DEFAULT_BASE_URL = "http://localhost:8080/v1"
DEFAULT_MODEL = "local-model"


class LocalLlamaClient(QwenClient):
    """本地 Ollama / LM Studio 模型客户端（OpenAI 兼容端点，无需鉴权）。"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.0,
        timeout: float = 120.0,
        max_retries: int = 1,
        max_tokens: Optional[int] = None,
    ):
        # 本地服务无需真实密钥；SDK 需要非空值时填充占位符
        api_key = api_key or get_env("LOCAL_LLM_API_KEY") or "not-needed"
        base_url = base_url or os.getenv("LOCAL_LLM_BASE_URL") or DEFAULT_BASE_URL
        model = model or os.getenv("LOCAL_LLM_MODEL") or DEFAULT_MODEL

        super().__init__(
            api_key=api_key,
            base_url=base_url,
            model=model,
            temperature=temperature,
            timeout=timeout,
            max_retries=max_retries,
            max_tokens=max_tokens,
        )
