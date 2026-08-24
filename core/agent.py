"""core/agent.py — 唯一手写 Agent Loop 状态机（考核核心）。

对外接口：
- create_agent_session(session_id, profile_config) -> Agent
    基于 memory 创建独立会话，依据 profile 的 allowed_tools 白名单过滤可用工具；
- agent_run(agent, user_task) -> dict
    驱动完整 Agent Loop：读取 state → LLM 调用 → 解析输出 → 工具调用交给
    executor（内部经 resilience 重试/退避/降级）→ observation 写回 state →
    每一轮写入 trace → 判断终止条件。

终止条件（done_reason）：
- final_answer ：模型输出最终回答
- max_steps    ：达到最大步数
- max_time     ：达到最大运行时间
- loop_detected：连续重复相同工具调用（死循环防护，实质性改进之一）
- llm_error / llm_parse_error：模型连续异常

全链路异常捕获：模型解析失败、非法工具、参数错误、工具异常均写入
state.error_records 与 trace，并以 observation / 系统消息反馈给模型下一轮感知，
程序不会崩溃。工具瞬时异常由 resilience 组件自动重试退避降级。

Trace 每条记录携带角色名称（取自 profile.agent_name）。

本文件只做单 Agent 运行；禁止写入任何多 Agent 调度逻辑（调度属于 app 上层演示层）。
core 完全独立，可脱离 app 直接 import 运行。
"""

import json
import time
from typing import Any, Dict, List, Optional

from core.exceptions import (
    AgentRuntimeError,
    LLMConnectionError,
    LLMError,
    LLMParseError,
    LimitExceededError,
    ToolError,
)
from core.limits import RunLimits
from core.llm import create_llm
from core.llm.base import BaseLLM, LLMResponse
from core.memory import AgentState, session_store
from core.tools.executor import ToolExecutor
from core.tools.registry import ToolRegistry, tool_registry
from core.trace import trace_manager

try:  # 自动注册主线本地工具（core 不强依赖 tools_impl，缺失时仍可独立运行）
    import tools_impl  # noqa: F401  import 即注册 calculator/file_read/file_write/mock_search/flaky_*
except ImportError:  # pragma: no cover
    tools_impl = None

# Loop 内部保护阈值
MAX_LLM_CONSECUTIVE_ERRORS = 3   # 模型连续异常次数上限
MAX_PARSE_ERRORS = 3             # 输出解析失败累计次数上限
DUPLICATE_CALL_LIMIT = 3         # 连续相同工具调用次数上限（死循环防护）


class Agent:
    """单 Agent 会话运行器：只包装内核组件，不含调度逻辑。"""

    def __init__(
        self,
        session_id: str,
        llm: BaseLLM,
        executor: ToolExecutor,
        registry: ToolRegistry,
        limits: RunLimits,
        allowed_tools: Optional[List[str]],
    ):
        self.session_id = session_id
        self.llm = llm
        self.executor = executor
        self.registry = registry
        self.limits = limits
        self.allowed_tools = allowed_tools  # None 表示全部已注册工具

    @property
    def state(self) -> AgentState:
        return session_store.get_state(self.session_id)

    def openai_tools(self) -> List[dict]:
        """当前会话可用工具（已按 profile 白名单过滤）的 OpenAI 描述。"""
        return self.registry.to_openai_tools(self.allowed_tools)

    def __repr__(self):
        return f"<Agent session={self.session_id} agent={self.state.agent_name}>"


def create_agent_session(session_id: str, profile_config: dict) -> Agent:
    """创建独立 Agent 会话。

    profile_config 字段：
    - agent_name        角色名称（写入每条 trace）
    - system_prompt     系统提示词
    - allowed_tools     工具白名单（None/缺省 = 全部已注册工具）
    - max_step          最大步数
    - llm_temperature   采样温度
    - llm               （可选）直接注入 LLM 实例，便于测试
    - max_run_seconds   （可选）最大运行秒数
    """
    state = session_store.create_session(session_id, profile_config)

    llm = create_llm(state.profile)
    executor = ToolExecutor(registry=tool_registry)
    limits = RunLimits.from_profile(state.profile)

    allowed_raw = state.profile.get("allowed_tools")
    if allowed_raw is None:
        allowed_tools: Optional[List[str]] = None
    else:
        available = set(tool_registry.list_names())
        allowed_tools = [name for name in allowed_raw if name in available]

    trace_manager.start_session(
        session_id,
        state.agent_name,
        meta={
            "system_prompt": state.profile.get("system_prompt", ""),
            "allowed_tools": allowed_tools if allowed_tools is not None else "ALL",
            "max_step": limits.max_steps,
            "max_run_seconds": limits.max_run_seconds,
            "llm_model": getattr(llm, "model_name", "unknown"),
        },
    )
    trace_manager.record(
        session_id=session_id,
        agent_name=state.agent_name,
        step=0,
        event_type="session_start",
        payload={
            "agent_name": state.agent_name,
            "allowed_tools": allowed_tools if allowed_tools is not None else tool_registry.list_names(),
            "max_step": limits.max_steps,
        },
    )
    return Agent(
        session_id=session_id,
        llm=llm,
        executor=executor,
        registry=tool_registry,
        limits=limits,
        allowed_tools=allowed_tools,
    )


def agent_run(agent: Agent, user_task: str) -> Dict[str, Any]:
    """驱动一次完整的 Agent Loop 执行（同步阻塞直至终止）。"""
    state = agent.state
    started_at = time.time()
    state.run_started_at = started_at
    # 新任务允许在同一会话上继续（此前已完成则重新打开）
    state.is_done = False
    state.done_reason = ""
    state.step_count = 0

    state.messages.append({"role": "user", "content": str(user_task)})

    # 设置当前活跃会话上下文：工具层（executor / MCP Client）据此自动写 trace
    trace_manager.set_active_session(state.session_id, state.agent_name, step=0)

    answer = ""
    parse_error_count = 0
    llm_consecutive_errors = 0
    last_tool_signature = None
    duplicate_count = 0

    def _finish(reason: str, detail: str = ""):
        """统一收尾：置位终止状态、写错误记录、写 session_end trace。"""
        nonlocal answer
        state.is_done = True
        state.done_reason = reason
        if reason != "final_answer":
            state.record_error(state.step_count, "termination", detail or reason)
        trace_manager.record(
            session_id=state.session_id,
            agent_name=state.agent_name,
            step=state.step_count,
            event_type="session_end",
            payload={
                "done_reason": reason,
                "steps": state.step_count,
                "answer_preview": answer[:200] if answer else "",
                "error_count": len(state.error_records),
            },
            error=None if reason == "final_answer" else detail or reason,
        )

    try:
        while not state.is_done:
            # ---------------- 1. 运行限制检查 ----------------
            exceeded, reason = agent.limits.check_step(state.step_count)
            if exceeded:
                _finish("max_steps", reason)
                break
            exceeded, reason = agent.limits.check_time(state.run_started_at)
            if exceeded:
                _finish("max_time", reason)
                break

            # ---------------- 2. 推进步数 + LLM 调用 ----------------
            state.step_count += 1
            step = state.step_count
            trace_manager.set_active_step(step)

            trace_manager.record(
                session_id=state.session_id,
                agent_name=state.agent_name,
                step=step,
                event_type="llm_call",
                payload={
                    "message_count": len(state.messages),
                    "recent_roles": [m.get("role") for m in state.messages[-4:]],
                    "available_tools": len(agent.openai_tools()),
                },
            )

            try:
                response: LLMResponse = agent.llm.chat(
                    messages=state.messages,
                    tools=agent.openai_tools(),
                    temperature=state.profile.get("llm_temperature", 0.0),
                )
                llm_consecutive_errors = 0
            except LLMConnectionError as e:
                # 网络类异常：记录后重试（占步数，防止无限重试）
                llm_consecutive_errors += 1
                state.record_error(step, "LLMConnectionError", str(e))
                trace_manager.record(
                    session_id=state.session_id, agent_name=state.agent_name, step=step,
                    event_type="error", payload={"phase": "llm_call"}, error=str(e),
                )
                if llm_consecutive_errors >= MAX_LLM_CONSECUTIVE_ERRORS:
                    _finish("llm_error", f"模型连接连续失败 {llm_consecutive_errors} 次: {e}")
                    break
                state.messages.append(
                    {"role": "system", "content": f"[runtime] 模型网络异常（第{llm_consecutive_errors}次），即将重试。"}
                )
                continue
            except LLMParseError as e:
                # 输出解析失败：反馈给模型下一轮感知，累计超限后终止
                parse_error_count += 1
                state.record_error(step, "LLMParseError", str(e))
                trace_manager.record(
                    session_id=state.session_id, agent_name=state.agent_name, step=step,
                    event_type="error", payload={"phase": "llm_parse"}, error=str(e),
                )
                state.messages.append(
                    {"role": "system",
                     "content": f"[runtime] 上一次输出无法解析（{e}）。请输出最终文本回答，或严格的 tool_calls JSON。"}
                )
                if parse_error_count >= MAX_PARSE_ERRORS:
                    _finish("llm_parse_error", f"模型输出解析失败累计 {parse_error_count} 次")
                    break
                continue
            except LLMError as e:
                state.record_error(step, type(e).__name__, str(e))
                trace_manager.record(
                    session_id=state.session_id, agent_name=state.agent_name, step=step,
                    event_type="error", payload={"phase": "llm_call"}, error=str(e),
                )
                _finish("llm_error", str(e))
                break

            trace_manager.record(
                session_id=state.session_id,
                agent_name=state.agent_name,
                step=step,
                event_type="llm_response",
                payload={
                    "content": response.content,
                    "tool_calls": [
                        {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                        for tc in response.tool_calls
                    ],
                    "finish_reason": response.finish_reason,
                },
            )

            # ---------------- 3. 输出分发 ----------------
            if response.has_tool_calls:
                # 3a. 工具调用：写入 assistant 消息（OpenAI 格式）
                state.messages.append(
                    {
                        "role": "assistant",
                        "content": response.content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                                },
                            }
                            for tc in response.tool_calls
                        ],
                    }
                )
                for tc in response.tool_calls:
                    trace_manager.record(
                        session_id=state.session_id,
                        agent_name=state.agent_name,
                        step=step,
                        event_type="tool_call",
                        payload={"tool": tc.name, "arguments": tc.arguments, "call_id": tc.id},
                    )
                    # 执行器内部完成：权限校验 / 存在性校验 / schema校验 /
                    # resilience 重试退避降级 / 异常捕获 → 标准化 observation
                    observation = agent.executor.execute(
                        tc.name, tc.arguments, allowed_tools=agent.allowed_tools
                    )
                    state.append_tool_call(step, tc.name, tc.arguments)
                    state.append_observation(observation)
                    if not observation.get("success"):
                        state.record_error(
                            step,
                            observation.get("error_type", "ToolError"),
                            observation.get("error", "unknown tool error"),
                        )

                    # observation 写回模型上下文（错误观测模型下一轮可感知）
                    state.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": ToolExecutor.format_observation_message(observation),
                        }
                    )
                    trace_manager.record(
                        session_id=state.session_id,
                        agent_name=state.agent_name,
                        step=step,
                        event_type="tool_observation",
                        payload=observation,
                    )

                    # 死循环防护：连续重复相同工具调用
                    signature = (tc.name, json.dumps(tc.arguments, ensure_ascii=False, sort_keys=True))
                    if signature == last_tool_signature:
                        duplicate_count += 1
                    else:
                        last_tool_signature = signature
                        duplicate_count = 1
                    if duplicate_count >= DUPLICATE_CALL_LIMIT:
                        _finish(
                            "loop_detected",
                            f"连续 {duplicate_count} 次重复调用相同工具 {tc.name}（参数完全一致），判定死循环并终止",
                        )
                        break
                if state.is_done:
                    break

            elif response.content:
                # 3b. 最终文本回答
                answer = response.content
                state.messages.append({"role": "assistant", "content": response.content})
                _finish("final_answer")

            else:
                # 空输出（理论上 client 已拦截，兜底）
                parse_error_count += 1
                state.record_error(step, "EmptyResponse", "模型输出为空")
                trace_manager.record(
                    session_id=state.session_id, agent_name=state.agent_name, step=step,
                    event_type="error", payload={"phase": "llm_parse"}, error="模型输出为空",
                )
                if parse_error_count >= MAX_PARSE_ERRORS:
                    _finish("llm_parse_error", "模型输出为空累计超过上限")
                    break
                state.messages.append(
                    {"role": "system", "content": "[runtime] 输出为空，请给出最终回答或工具调用。"}
                )

    except AgentRuntimeError as e:
        # Loop 顶层兜底：任何 Runtime 异常都不让程序崩溃
        state.record_error(state.step_count, type(e).__name__, str(e))
        trace_manager.record(
            session_id=state.session_id, agent_name=state.agent_name, step=state.step_count,
            event_type="error", payload={"phase": "loop_toplevel"}, error=str(e),
        )
        state.is_done = True
        state.done_reason = "runtime_error"
    except Exception as e:  # noqa: BLE001 - 未知异常兜底
        state.record_error(state.step_count, "UnknownError", str(e))
        trace_manager.record(
            session_id=state.session_id, agent_name=state.agent_name, step=state.step_count,
            event_type="error", payload={"phase": "loop_toplevel"}, error=str(e),
        )
        state.is_done = True
        state.done_reason = "runtime_error"
    finally:
        duration = time.time() - started_at
        trace_manager.clear_active_session()
        session_store.save_state(state)
        trace_manager.end_session(
            state.session_id,
            summary={
                "steps": state.step_count,
                "done_reason": state.done_reason,
                "error_count": len(state.error_records),
                "tool_calls": len(state.tool_call_history),
                "duration_seconds": round(duration, 3),
            },
        )
        try:
            trace_manager.export_session(state.session_id)
        except AgentRuntimeError:
            pass  # Trace 导出失败不影响主流程

    return {
        "session_id": state.session_id,
        "agent_name": state.agent_name,
        "answer": answer,
        "is_done": state.is_done,
        "done_reason": state.done_reason,
        "steps": state.step_count,
        "tool_calls": len(state.tool_call_history),
        "error_count": len(state.error_records),
        "duration_seconds": round(duration, 3),
    }
