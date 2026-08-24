"""mcp_ext/mcp_client.py — MCP Client：stdio 连接 MCP Server，动态工具发现与远程调用。

协议：JSON-RPC 2.0，换行分隔（ndjson）帧，兼容 MCP stdio 传输（initialize /
notifications/initialized / tools/list / tools/call / ping）。

异常处理（复用 core 异常体系，mcp_ext 不修改 core 源码）：
- MCPTimeoutError    —— 请求超时（继承 ToolRetryableError，可重试：
                        core executor 的 resilience 组件会自动退避重试）；
- MCPConnectionError —— 连接断开 / Server 进程退出（不可重试）；
- MCPProtocolError   —— Server 返回 JSON-RPC error 响应（不可重试）；
- MCPToolError       —— 工具执行返回 isError=true（不可重试）。

Trace 埋点：连接、工具发现、工具调用、结果、异常事件全部写入 core 的
trace_manager（record_auto 使用当前活跃会话上下文，记录携带角色名称）。
"""

import json
import os
import queue
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional

from core.exceptions import ToolExecutionError, ToolRetryableError
from core.trace import trace_manager

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 自研 MCP Server Demo 的默认启动命令（独立进程）
DEFAULT_SERVER_COMMAND = [sys.executable, "-m", "mcp_ext.mcp_server_demo"]
DEFAULT_SERVER_CWD = PROJECT_ROOT

PROTOCOL_VERSION = "2024-11-05"


# ---------------------------------------------------------------------------
# MCP 异常（继承 core 异常，从而被 core executor / resilience 正确分类处理）
# ---------------------------------------------------------------------------
class MCPTimeoutError(ToolRetryableError):
    """MCP 请求超时（瞬时异常：可重试）。"""

    default_message = "MCP 请求超时"


class MCPConnectionError(ToolExecutionError):
    """MCP 连接断开 / Server 进程退出（不可重试）。"""

    default_message = "MCP 连接断开"


class MCPProtocolError(ToolExecutionError):
    """MCP Server 返回协议错误响应（不可重试）。"""

    default_message = "MCP 协议错误"


class MCPToolError(ToolExecutionError):
    """MCP 远程工具执行失败（isError=true，不可重试）。"""

    default_message = "MCP 工具执行失败"


class MCPTransientToolError(ToolRetryableError):
    """MCP 远程工具瞬时故障（Server 以 TRANSIENT 前缀标记；可重试）。

    可重试异常 → core/tools/resilience 会自动进行指数退避重试。
    """

    default_message = "MCP 工具瞬时故障（可重试）"


class MCPClient:
    """基于 stdio 的 MCP Client。"""

    def __init__(
        self,
        server_command: Optional[List[str]] = None,
        server_cwd: Optional[str] = None,
        request_timeout: float = 10.0,
        client_name: str = "evan-mcp-client",
    ):
        self.server_command = server_command or list(DEFAULT_SERVER_COMMAND)
        self.server_cwd = server_cwd or DEFAULT_SERVER_CWD
        self.request_timeout = request_timeout
        self.client_name = client_name

        self._process: Optional[subprocess.Popen] = None
        self._stdin = None
        self._queue: "queue.Queue[Optional[dict]]" = queue.Queue()
        self._reader_thread: Optional[threading.Thread] = None
        self._stderr_lines: List[str] = []
        self._next_id = 1
        self.server_info: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 连接管理
    # ------------------------------------------------------------------
    def connect(self) -> Dict[str, Any]:
        """启动 Server 子进程并完成 initialize 握手，返回 serverInfo。"""
        if self._process is not None and self._process.poll() is None:
            return self.server_info

        try:
            self._process = subprocess.Popen(
                self.server_command,
                cwd=self.server_cwd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
        except OSError as e:
            raise MCPConnectionError(f"MCP Server 启动失败: {e}", detail={"command": self.server_command}) from e

        self._stdin = self._process.stdin
        self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._reader_thread.start()
        threading.Thread(target=self._drain_stderr, daemon=True).start()

        result = self._request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": self.client_name, "version": "1.0.0"},
            },
        )
        self.server_info = result.get("serverInfo", {}) or {}
        self._notify("notifications/initialized", {})

        trace_manager.record_auto(
            "mcp_connect",
            {
                "server_command": " ".join(self.server_command),
                "server_info": self.server_info,
                "protocol_version": result.get("protocolVersion"),
            },
        )
        return self.server_info

    def close(self):
        """关闭连接并结束 Server 子进程。"""
        proc = self._process
        self._process = None
        self._stdin = None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
        trace_manager.record_auto("mcp_disconnect", {"server_info": self.server_info})

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    @property
    def alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    # ------------------------------------------------------------------
    # 底层读写
    # ------------------------------------------------------------------
    def _reader_loop(self):
        """后台线程：逐行读取 Server 输出并解析为 JSON 消息队列。"""
        proc = self._process
        while proc is not None:
            try:
                line = proc.stdout.readline()
            except (OSError, ValueError):
                break
            if not line:  # EOF：Server 进程退出
                break
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(msg, dict):
                self._queue.put(msg)
        self._queue.put(None)  # EOF 哨兵

    def _drain_stderr(self):
        """后台线程：回收 Server stderr，保留末尾若干行用于错误诊断。"""
        proc = self._process
        while proc is not None:
            try:
                line = proc.stderr.readline()
            except (OSError, ValueError):
                break
            if not line:
                break
            self._stderr_lines.append(line.rstrip())
            del self._stderr_lines[:-20]

    def _send(self, payload: dict):
        if not self.alive or self._stdin is None:
            raise MCPConnectionError(
                "MCP 连接未建立或已断开",
                detail={"stderr_tail": self._stderr_lines[-5:]},
            )
        try:
            self._stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._stdin.flush()
        except (OSError, ValueError) as e:
            raise MCPConnectionError(
                f"MCP 写入失败（连接断开）: {e}",
                detail={"stderr_tail": self._stderr_lines[-5:]},
            ) from e

    def _notify(self, method: str, params: dict):
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def _request(self, method: str, params: Optional[dict] = None, timeout: Optional[float] = None) -> dict:
        """发送 JSON-RPC 请求并等待对应 id 的响应（带超时与断连检测）。"""
        timeout = timeout if timeout is not None else self.request_timeout
        req_id = self._next_id
        self._next_id += 1

        self._send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}})

        deadline = time.time() + timeout
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise MCPTimeoutError(
                    f"MCP 请求超时（{timeout}s）: method={method}",
                    detail={"method": method, "timeout": timeout},
                )
            try:
                msg = self._queue.get(timeout=remaining)
            except queue.Empty:
                continue
            if msg is None:
                raise MCPConnectionError(
                    f"MCP Server 已关闭连接: method={method}",
                    detail={"method": method, "stderr_tail": self._stderr_lines[-5:]},
                )
            if msg.get("id") != req_id:
                continue  # 通知或其他请求的迟到响应，忽略
            if "error" in msg:
                err = msg["error"] or {}
                raise MCPProtocolError(
                    f"MCP Server 返回错误: {err.get('message')} (code={err.get('code')})",
                    detail={"method": method, "code": err.get("code")},
                )
            return msg.get("result") or {}

    # ------------------------------------------------------------------
    # MCP 协议方法
    # ------------------------------------------------------------------
    def ping(self, timeout: Optional[float] = None) -> bool:
        """健康检查。"""
        self._request("ping", {}, timeout=timeout)
        return True

    def list_tools(self, timeout: Optional[float] = None) -> List[Dict[str, Any]]:
        """动态工具发现：返回 [{name, description, inputSchema}]。"""
        result = self._request("tools/list", {}, timeout=timeout)
        tools = result.get("tools", []) or []
        trace_manager.record_auto(
            "mcp_tool_discovered",
            {"tools": [t.get("name") for t in tools if isinstance(t, dict)]},
        )
        return [t for t in tools if isinstance(t, dict)]

    def call_tool(
        self,
        name: str,
        arguments: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> Any:
        """调用远程工具；返回内容自动尝试 JSON 反序列化（失败则返回原文）。"""
        trace_manager.record_auto(
            "mcp_tool_call",
            {"tool": name, "arguments": arguments or {}, "server": self.server_info.get("name", "")},
        )
        try:
            result = self._request(
                "tools/call", {"name": name, "arguments": arguments or {}}, timeout=timeout
            )
        except (MCPTimeoutError, MCPConnectionError, MCPProtocolError) as e:
            trace_manager.record_auto(
                "mcp_error", {"tool": name, "error_type": type(e).__name__, "error": str(e)}, error=str(e)
            )
            raise

        content = result.get("content", []) or []
        text = "\n".join(
            c.get("text", "") for c in content if isinstance(c, dict) and c.get("type", "text") == "text"
        )
        if result.get("isError"):
            trace_manager.record_auto(
                "mcp_error", {"tool": name, "error_type": "MCPToolError", "error": text}, error=text
            )
            if text.startswith("TRANSIENT:"):
                # 服务端标记的瞬时故障 → 可重试异常（core resilience 自动退避重试）
                raise MCPTransientToolError(
                    f"MCP 工具「{name}」瞬时故障: {text}", detail={"tool": name}
                )
            raise MCPToolError(f"MCP 工具「{name}」返回错误: {text}", detail={"tool": name})

        parsed: Any = text
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            pass

        preview = parsed if isinstance(parsed, str) else json.dumps(parsed, ensure_ascii=False, default=str)
        trace_manager.record_auto(
            "mcp_tool_result",
            {"tool": name, "result_preview": preview[:500], "is_remote": True},
        )
        return parsed
