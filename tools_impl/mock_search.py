"""tools_impl/mock_search.py — 模拟搜索工具：返回确定性的模拟检索结果。

不访问真实网络；基于 query 的 md5 作为随机种子生成稳定结果，保证评测可复现。
"""

import hashlib
import random
from typing import Any, Dict

from core.tools.registry import tool_registry

_TITLES = [
    "「{q}」的最新进展与实践总结",
    "一文读懂{q}：核心概念与典型场景",
    "{q}技术深度解析（模拟检索）",
    "{q}入门到进阶学习路线指南",
    "关于{q}的十个关键问题与解答",
]

_SNIPPETS = [
    "本文系统梳理了{q}的基础概念、发展脉络与落地案例，适合初学者建立整体认知。",
    "针对{q}的常见误区与工程实践要点进行了讨论，并给出可操作的检查清单。",
    "通过三个真实场景演示{q}的应用方式，附完整示例与结果分析。",
]


@tool_registry.tool(
    name="mock_search",
    description="模拟搜索引擎：根据关键词返回确定性的模拟检索结果（标题、链接、摘要），不访问真实网络。",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "搜索关键词"},
            "top_k": {"type": "integer", "description": "返回结果条数（1-5，默认3）", "minimum": 1, "maximum": 5},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
)
def mock_search(query: str, top_k: int = 3) -> Dict[str, Any]:
    """返回与 query 相关的模拟检索结果。"""
    if not isinstance(query, str) or not query.strip():
        from core.exceptions import ToolExecutionError

        raise ToolExecutionError("搜索关键词不能为空")
    query = query.strip()
    top_k = max(1, min(5, int(top_k)))
    seed = hashlib.md5(query.encode("utf-8")).hexdigest()
    rng = random.Random(seed)

    titles = _TITLES[:]
    snippets = _SNIPPETS[:]
    rng.shuffle(titles)
    rng.shuffle(snippets)

    results = []
    for i in range(top_k):
        title = titles[i % len(titles)].format(q=query)
        snippet = snippets[i % len(snippets)].format(q=query)
        results.append(
            {
                "rank": i + 1,
                "title": title,
                "url": f"https://mock-search.local/results/{seed[:8]}/{i + 1}",
                "snippet": snippet,
            }
        )
    return {
        "query": query,
        "results": results,
        "note": "模拟检索结果，非真实网络数据",
    }
