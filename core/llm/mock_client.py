"""core/llm/mock_client.py — 离线确定性 Mock LLM。

用途：在无 API Key / 离线环境下驱动 AgentLoop，保证自动评测可复现。

工作方式：解析用户任务文本中的工具指令（directive），按顺序逐轮发出 tool_calls，
全部指令执行完毕后输出包含每个 observation 摘要的最终回答。

支持的指令（大小写敏感，按出现顺序执行）：
- ``TOOL:<name>:<json参数>``  通用指令：调用任意已注册/未注册工具
- ``CALC:<表达式>``           调用 calculator
- ``SEARCH:<关键词>``         调用 mock_search
- ``WRITE:<路径>|<内容>``     调用 file_write
- ``READ:<路径>``             调用 file_read
- ``BADTOOL:<名字>``          故意调用不存在的工具（非法工具名场景）
- ``BADPARAM:<变体>``         故意传错误参数（参数校验失败场景）
- ``FLAKY:<次数>``            调用 flaky_tool，前 N 次抛可重试异常
- ``ALWAYSFAIL``              调用 flaky_tool 且永远失败（重试耗尽场景）
- ``DEGRADED``                调用 flaky_tool_degraded（重试耗尽后降级场景）
"""

import hashlib
import json
import re
from typing import Any, Dict, List, Optional

from core.llm.base import BaseLLM, LLMResponse, ToolCall


class MockLLM(BaseLLM):
    """确定性模拟 LLM：不访问网络，行为完全由任务文本驱动。"""

    def __init__(self, model_name: str = "mock-llm", temperature: float = 0.0):
        super().__init__(model_name=model_name, temperature=temperature)
        self._call_seq = 0

    # ------------------------------------------------------------------
    # 指令解析
    # ------------------------------------------------------------------
    _PATTERNS = [
        ("TOOL", re.compile(r"TOOL:([A-Za-z0-9_]+):(\{[^\}]*\})")),
        ("CALC", re.compile(r"CALC:([^\s，。；]+)")),
        ("SEARCH", re.compile(r"SEARCH:([^\s，。；]+)")),
        ("WRITE", re.compile(r"WRITE:([^\s|，。；]+)\|([^\s，。；]+)")),
        ("READ", re.compile(r"READ:([^\s，。；]+)")),
        ("BADTOOL", re.compile(r"BADTOOL:([^\s，。；]+)")),
        ("BADPARAM", re.compile(r"BADPARAM:([^\s，。；]+)")),
        ("FLAKY", re.compile(r"FLAKY:(\d+)")),
        ("ALWAYSFAIL", re.compile(r"ALWAYSFAIL")),
        ("DEGRADED", re.compile(r"DEGRADED")),
    ]

    _BAD_PARAM_MAP = {
        "calculator": ("calculator", {"expression": 12345}),  # 类型错误
        "missing": ("calculator", {"unused": 1}),              # 缺少必填参数
        "mock_search": ("mock_search", {"query": 999}),        # 类型错误
    }

    def _parse_directives(self, text: str, run_tag: str) -> List[Dict[str, Any]]:
        found = []
        for kind, pattern in self._PATTERNS:
            for m in pattern.finditer(text):
                found.append((m.start(), kind, m))
        found.sort(key=lambda x: x[0])

        directives = []
        for _, kind, m in found:
            if kind == "TOOL":
                name, raw_args = m.group(1), m.group(2)
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    args = {}
                if not isinstance(args, dict):
                    args = {}
                directives.append({"name": name, "arguments": args})
            elif kind == "CALC":
                directives.append({"name": "calculator", "arguments": {"expression": m.group(1)}})
            elif kind == "SEARCH":
                directives.append({"name": "mock_search", "arguments": {"query": m.group(1)}})
            elif kind == "WRITE":
                directives.append(
                    {"name": "file_write", "arguments": {"path": m.group(1), "content": m.group(2)}}
                )
            elif kind == "READ":
                directives.append({"name": "file_read", "arguments": {"path": m.group(1)}})
            elif kind == "BADTOOL":
                directives.append({"name": m.group(1), "arguments": {"query": "mock"}})
            elif kind == "BADPARAM":
                tool, bad_args = self._BAD_PARAM_MAP.get(
                    m.group(1), ("calculator", {"expression": 12345})
                )
                directives.append({"name": tool, "arguments": bad_args})
            elif kind == "FLAKY":
                directives.append(
                    {"name": "flaky_tool", "arguments": {"fail_times": int(m.group(1)), "run_tag": run_tag}}
                )
            elif kind == "ALWAYSFAIL":
                directives.append(
                    {
                        "name": "flaky_tool",
                        "arguments": {"always_fail": True, "fail_times": 999, "run_tag": run_tag},
                    }
                )
            elif kind == "DEGRADED":
                directives.append(
                    {
                        "name": "flaky_tool_degraded",
                        "arguments": {"always_fail": True, "fail_times": 999, "run_tag": run_tag},
                    }
                )
        return directives

    # ------------------------------------------------------------------
    # chat
    # ------------------------------------------------------------------
    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: Optional[float] = None,
    ) -> LLMResponse:
        user_task = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                user_task = str(msg.get("content", ""))
                break

        run_tag = hashlib.md5(user_task.encode("utf-8")).hexdigest()[:10]
        directives = self._parse_directives(user_task, run_tag)
        tool_msgs = [m for m in messages if m.get("role") == "tool"]

        # 还有未执行的指令 → 逐条发出 tool_call
        if directives and len(tool_msgs) < len(directives):
            d = directives[len(tool_msgs)]
            self._call_seq += 1
            return LLMResponse(
                tool_calls=[
                    ToolCall(id=f"mockcall_{self._call_seq}", name=d["name"], arguments=d["arguments"])
                ],
                finish_reason="tool_calls",
            )

        # 无指令，或全部指令已执行 → 输出最终回答
        if tool_msgs:
            lines = []
            for msg in tool_msgs:
                name = msg.get("name", "unknown")
                try:
                    obs = json.loads(msg.get("content", "{}"))
                except (json.JSONDecodeError, TypeError):
                    obs = {"raw": msg.get("content", "")}
                if obs.get("success"):
                    payload = f"成功: {json.dumps(obs.get('result'), ensure_ascii=False)}"
                    if obs.get("degraded"):
                        payload += "（降级结果）"
                else:
                    payload = f"失败: {obs.get('error', '未知错误')}"
                lines.append(f"- {name} => {payload}")
            content = (
                "【MockLLM回答】任务已完成。工具执行摘要：\n"
                + "\n".join(lines)
                + "\n以上结论来自本地离线模拟模型。"
            )
        else:
            preview = user_task[:120]
            content = (
                f"【MockLLM回答】已理解您的问题：「{preview}」。"
                "这是 MockLLM 生成的确定性回答（离线评测模式，不访问真实模型）。"
            )
        return LLMResponse(content=content, finish_reason="stop")
