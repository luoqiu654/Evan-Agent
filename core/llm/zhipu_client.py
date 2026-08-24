"""core/llm/zhipu_client.py — 智谱 AI（GLM）OpenAI 兼容客户端。

- 默认 base_url https://open.bigmodel.cn/api/paas/v4；
- 密钥从 .env / 环境变量读取：ZHIPU_API_KEY；
- 支持 glm-4-plus 等智谱模型（模型名直接透传）；
- 复用 QwenClient 的 OpenAI 兼容调用与异常映射（chat 入参 / LLMResponse 返回结构完全对齐）。
"""

from typing import Optional

from core.exceptions import LLMConfigError
from core.llm.config import get_env
from core.llm.qwen_client import QwenClient

DEFAULT_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"
DEFAULT_MODEL = "glm-4-plus"


class ZhipuClient(QwenClient):
    """智谱 AI GLM 系列模型客户端（OpenAI 兼容协议）。"""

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
        api_key = api_key or get_env("ZHIPU_API_KEY")
        base_url = base_url or DEFAULT_BASE_URL
        model = model or DEFAULT_MODEL

        if not api_key:
            raise LLMConfigError(
                "未配置 ZHIPU_API_KEY，无法创建智谱客户端",
                detail={"hint": "在 .env 中配置 ZHIPU_API_KEY=xxx，或改用 provider=mock"},
            )

        super().__init__(
            api_key=api_key,
            base_url=base_url,
            model=model,
            temperature=temperature,
            timeout=timeout,
            max_retries=max_retries,
            max_tokens=max_tokens,
        )
