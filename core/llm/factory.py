"""core/llm/factory.py — 多厂商 LLM 客户端统一工厂。

create_llm(llm_config: dict) -> BaseLLM

llm_config 字段：
- provider    必填：dashscope / zhipu / local / mock
- model       可选：模型名（缺省用各客户端默认模型）
- temperature 可选：采样温度（默认 0.0）
- base_url / api_key / timeout / max_tokens 可选：透传给对应客户端

provider=mock 返回原有 MockLLM（离线确定性，用于单元测试与评测）。
全部客户端严格继承 core/llm/base.py 抽象接口，chat 入参与 LLMResponse
返回结构和原有完全对齐；本文件为新增文件，不改动任何现有内核源码。

典型注入方式（core 零改动）：
    llm = create_llm({"provider": "dashscope", "model": "qwen-max"})
    profile = {..., "llm": llm}          # core.llm.create_llm 第一优先级：实例注入
    agent = create_agent_session(sid, profile)
"""

from typing import Optional

from core.exceptions import LLMConfigError
from core.llm.base import BaseLLM
from core.llm.config import load_env

SUPPORTED_PROVIDERS = ("dashscope", "zhipu", "local", "mock")


def create_llm(llm_config: Optional[dict] = None) -> BaseLLM:
    """按 llm_config.provider 创建对应厂商 LLM 客户端实例。"""
    load_env()
    cfg = dict(llm_config or {})
    provider = str(cfg.get("provider") or "mock").strip().lower()
    model = cfg.get("model") or None
    try:
        temperature = float(cfg.get("temperature", 0.0))
    except (TypeError, ValueError):
        temperature = 0.0

    if provider == "mock":
        from core.llm.mock_client import MockLLM

        return MockLLM(model_name=model or "mock-llm", temperature=temperature)

    if provider == "dashscope":
        from core.llm.dashscope_client import DashScopeClient

        return DashScopeClient(
            api_key=cfg.get("api_key"),
            base_url=cfg.get("base_url"),
            model=model,
            temperature=temperature,
            timeout=float(cfg.get("timeout", 60.0)),
            max_tokens=cfg.get("max_tokens"),
        )

    if provider == "zhipu":
        from core.llm.zhipu_client import ZhipuClient

        return ZhipuClient(
            api_key=cfg.get("api_key"),
            base_url=cfg.get("base_url"),
            model=model,
            temperature=temperature,
            timeout=float(cfg.get("timeout", 60.0)),
            max_tokens=cfg.get("max_tokens"),
        )

    if provider == "local":
        from core.llm.local_llama_client import LocalLlamaClient

        return LocalLlamaClient(
            api_key=cfg.get("api_key"),
            base_url=cfg.get("base_url"),
            model=model,
            temperature=temperature,
            timeout=float(cfg.get("timeout", 120.0)),
            max_tokens=cfg.get("max_tokens"),
        )

    raise LLMConfigError(
        f"未知 LLM provider: {provider!r}（支持: {', '.join(SUPPORTED_PROVIDERS)}）",
        detail={"provider": provider},
    )
