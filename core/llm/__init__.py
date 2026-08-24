"""core.llm — LLM 抽象基类、Qwen 客户端与离线 Mock 客户端，以及统一创建工厂。"""

import os

from core.llm.base import BaseLLM, LLMResponse, ToolCall

__all__ = ["BaseLLM", "LLMResponse", "ToolCall", "create_llm"]


def create_llm(profile_config=None):
    """LLM 统一创建工厂。

    优先级：profile_config["llm"] 实例 > AGENT_LLM_MODE / profile_config["llm_mode"] 显式指定 > 自动判断
    （配置了 QWEN_API_KEY / DASHSCOPE_API_KEY 则使用 QwenClient，否则使用离线 MockLLM）。
    """
    profile_config = profile_config or {}

    injected = profile_config.get("llm")
    if injected is not None:
        return injected

    mode = (os.getenv("AGENT_LLM_MODE") or profile_config.get("llm_mode") or "auto").lower()
    api_key = os.getenv("QWEN_API_KEY") or os.getenv("DASHSCOPE_API_KEY")

    if mode == "mock":
        from core.llm.mock_client import MockLLM

        return MockLLM()
    if mode == "qwen":
        from core.llm.qwen_client import QwenClient

        return QwenClient(
            api_key=profile_config.get("llm_api_key"),
            base_url=profile_config.get("llm_base_url"),
            model=profile_config.get("llm_model"),
        )
    # auto：有 Key 用真实 Qwen，否则离线 Mock（保证评测可离线复现）
    if api_key:
        from core.llm.qwen_client import QwenClient

        return QwenClient()
    from core.llm.mock_client import MockLLM

    return MockLLM()
