"""core — 公共主线手写 Agent Runtime 内核（考核核心）。

仅包含唯一一套 AgentLoop 内核与基础组件（LLM适配、工具系统、状态、Trace、限制器）。
约束：本包内禁止出现 MCP 代码与多 Agent 调度逻辑；core 完全独立，可脱离 app 层直接 import。
"""
