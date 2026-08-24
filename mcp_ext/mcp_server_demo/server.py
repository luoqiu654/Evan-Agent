"""mcp_ext/mcp_server_demo/server.py — 自研 MCP Server Demo（独立进程，stdio JSON-RPC 2.0）。

提供 5 个具备实际功能的工具：
- word_counter      文本统计（字符数/单词数/行数）
- unit_converter    单位换算（长度：m/km/cm/mm；重量：kg/g）
- password_generator 密码生成（可指定长度/数字/符号，seed 可复现）
- char_frequency    字符频率统计（Top-K）
- slow_echo         延迟回显（用于超时与重试实验）

协议支持：initialize / notifications/initialized / ping / tools/list / tools/call。
参数校验：jsonschema 校验失败或业务非法输入 → 返回 isError=true 的结果
（参数校验与错误返回），程序不崩溃。

启动：python -m mcp_ext.mcp_server_demo  （或直接运行本文件）
"""

import json
import random
import string
import sys
import time

try:
    import jsonschema
    _HAS_JSONSCHEMA = True
except ImportError:  # pragma: no cover
    jsonschema = None
    _HAS_JSONSCHEMA = False

SERVER_NAME = "evan-mcp-demo"
SERVER_VERSION = "1.0.0"
PROTOCOL_VERSION = "2024-11-05"

# ---------------------------------------------------------------------------
# 工具实现
# ---------------------------------------------------------------------------
_LENGTH_UNITS = {"m": 1.0, "km": 1000.0, "cm": 0.01, "mm": 0.001}
_WEIGHT_UNITS = {"kg": 1.0, "g": 0.001}


def tool_word_counter(text: str) -> dict:
    """文本统计。"""
    return {
        "chars_total": len(text),
        "chars_without_spaces": len("".join(text.split())),
        "word_count": len(text.split()),
        "line_count": len(text.splitlines()) or (1 if text else 0),
    }


def tool_unit_converter(value: float, from_unit: str, to_unit: str) -> dict:
    """单位换算（长度 m/km/cm/mm，重量 kg/g；不允许跨量纲）。"""
    from_unit, to_unit = from_unit.strip(), to_unit.strip()
    length = _LENGTH_UNITS.get(from_unit) is not None and _LENGTH_UNITS.get(to_unit) is not None
    weight = _WEIGHT_UNITS.get(from_unit) is not None and _WEIGHT_UNITS.get(to_unit) is not None
    if not length and not weight:
        raise ValueError(f"不支持的单位或跨量纲换算: {from_unit} -> {to_unit}（长度: m/km/cm/mm；重量: kg/g）")
    table = _LENGTH_UNITS if length else _WEIGHT_UNITS
    base = value * table[from_unit]
    result = base / table[to_unit]
    return {
        "value": value,
        "from_unit": from_unit,
        "to_unit": to_unit,
        "result": round(result, 10),
        "dimension": "length" if length else "weight",
    }


def tool_password_generator(length: int = 12, use_digits: bool = True,
                            use_symbols: bool = False, seed: str = "") -> dict:
    """密码生成（给定 seed 时结果可复现，便于自动测试）。"""
    alphabet = string.ascii_letters
    rules = ["letters"]
    if use_digits:
        alphabet += string.digits
        rules.append("digits")
    if use_symbols:
        alphabet += "!@#$%^&*-_=+?"
        rules.append("symbols")
    rng = random.Random(seed) if seed else random.SystemRandom()
    password = "".join(rng.choice(alphabet) for _ in range(length))
    return {"password": password, "length": length, "rules": rules, "reproducible": bool(seed)}


def tool_char_frequency(text: str, top_k: int = 5) -> dict:
    """字符频率统计（不含空白字符，按次数降序取 Top-K）。"""
    counter: dict = {}
    for ch in text:
        if ch.isspace():
            continue
        counter[ch] = counter.get(ch, 0) + 1
    top = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
    return {"frequencies": [{"char": c, "count": n} for c, n in top], "distinct_chars": len(counter)}


def tool_slow_echo(message: str, delay_seconds: float = 1.0) -> dict:
    """延迟回显：sleep 指定秒后返回（专用于超时实验）。"""
    delay = max(0.0, min(float(delay_seconds), 30.0))
    time.sleep(delay)
    return {"echo": message, "delayed_seconds": delay}


# flaky_remote_tool 的进程内失败计数（按 run_tag 隔离，保证行为确定可复现）
_FLAKY_COUNTS: dict = {}


def tool_flaky_remote(fail_times: int = 0, always_fail: bool = False, run_tag: str = "default") -> dict:
    """不稳定的远程工具：前 fail_times 次调用抛错（模拟服务端瞬时故障），之后成功。

    用于验证 Agent 侧对远程工具瞬时异常的重试/退避机制。
    """
    fail_times = max(0, int(fail_times))
    _FLAKY_COUNTS[run_tag] = _FLAKY_COUNTS.get(run_tag, 0) + 1
    called = _FLAKY_COUNTS[run_tag]
    if always_fail or called <= fail_times:
        # TRANSIENT 前缀约定：标记为服务端瞬时故障，Client 会映射为可重试异常
        raise RuntimeError(f"TRANSIENT: 远程服务模拟瞬时故障（第 {called} 次调用失败，run_tag={run_tag}）")
    return {
        "status": "success",
        "failed_attempts": fail_times,
        "total_calls": called,
        "message": f"远程工具在第 {called} 次尝试时成功",
    }


# ---------------------------------------------------------------------------
# 工具描述（name / description / inputSchema）
# ---------------------------------------------------------------------------
TOOLS = {
    "word_counter": {
        "description": "统计文本的字符数（含/不含空格）、单词数与行数。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "待统计的文本"},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
        "handler": tool_word_counter,
    },
    "unit_converter": {
        "description": "单位换算。长度支持 m/km/cm/mm，重量支持 kg/g；不支持跨量纲换算。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "value": {"type": "number", "description": "原始数值"},
                "from_unit": {"type": "string", "enum": ["m", "km", "cm", "mm", "kg", "g"],
                              "description": "原始单位"},
                "to_unit": {"type": "string", "enum": ["m", "km", "cm", "mm", "kg", "g"],
                            "description": "目标单位"},
            },
            "required": ["value", "from_unit", "to_unit"],
            "additionalProperties": False,
        },
        "handler": tool_unit_converter,
    },
    "password_generator": {
        "description": "生成随机密码。可指定长度、是否包含数字/符号；提供 seed 时结果可复现。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "length": {"type": "integer", "minimum": 4, "maximum": 64,
                           "description": "密码长度（4-64，默认12）", "default": 12},
                "use_digits": {"type": "boolean", "description": "是否包含数字（默认true）"},
                "use_symbols": {"type": "boolean", "description": "是否包含符号（默认false）"},
                "seed": {"type": "string", "description": "随机种子（可选，用于结果复现）"},
            },
            "additionalProperties": False,
        },
        "handler": tool_password_generator,
    },
    "char_frequency": {
        "description": "统计文本中每个字符的出现频率（忽略空白），返回 Top-K。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "待统计的文本"},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 50,
                          "description": "返回频率最高的前 K 个字符（默认5）", "default": 5},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
        "handler": tool_char_frequency,
    },
    "slow_echo": {
        "description": "延迟回显工具：等待 delay_seconds 后返回消息（用于超时实验）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "message": {"type": "string", "description": "要回显的消息"},
                "delay_seconds": {"type": "number", "minimum": 0, "maximum": 30,
                                  "description": "延迟秒数（0-30，默认1）", "default": 1},
            },
            "required": ["message"],
            "additionalProperties": False,
        },
        "handler": tool_slow_echo,
    },
    "flaky_remote_tool": {
        "description": "不稳定的远程工具：前 fail_times 次调用模拟服务端瞬时故障抛错，之后成功；"
                       "always_fail=true 时永远失败。用于验证Agent侧对远程工具的重试/退避机制。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "fail_times": {"type": "integer", "minimum": 0,
                               "description": "前 N 次调用失败（默认0）", "default": 0},
                "always_fail": {"type": "boolean", "description": "是否永远失败（默认false）"},
                "run_tag": {"type": "string", "description": "调用批次标识，隔离不同任务的失败计数"},
            },
            "additionalProperties": False,
        },
        "handler": tool_flaky_remote,
    },
}


# ---------------------------------------------------------------------------
# JSON-RPC 处理
# ---------------------------------------------------------------------------
def _validate_params(schema: dict, params: dict) -> str:
    """jsonschema 参数校验；返回错误消息（空串表示通过）。"""
    if not _HAS_JSONSCHEMA:
        return ""
    try:
        jsonschema.validate(instance=params, schema=schema)
        return ""
    except jsonschema.exceptions.ValidationError as e:
        return f"参数校验失败: {e.message}"


def handle_request(msg: dict) -> dict:
    """处理一条 JSON-RPC 请求，返回 result；协议错误抛 ValueError。"""
    method = msg.get("method", "")
    params = msg.get("params") or {}

    if method == "initialize":
        return {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
        }
    if method == "ping":
        return {}
    if method == "tools/list":
        return {
            "tools": [
                {
                    "name": name,
                    "description": spec["description"],
                    "inputSchema": spec["inputSchema"],
                }
                for name, spec in TOOLS.items()
            ]
        }
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if name not in TOOLS:
            # 未知工具：返回 isError 结果（错误返回），而非协议错误
            return {
                "content": [{"type": "text", "text": f"工具不存在: {name}"}],
                "isError": True,
            }
        spec = TOOLS[name]
        error = _validate_params(spec["inputSchema"], arguments)
        if error:
            return {"content": [{"type": "text", "text": f"工具 {name} {error}"}], "isError": True}
        try:
            result = spec["handler"](**arguments)
        except TypeError as e:
            return {"content": [{"type": "text", "text": f"工具 {name} 参数错误: {e}"}], "isError": True}
        except Exception as e:  # noqa: BLE001 - 工具业务错误 → isError 结果
            err_text = str(e)
            if err_text.startswith("TRANSIENT:"):
                # 瞬时故障标记保持在消息最前，供 Client 识别为可重试异常
                return {
                    "content": [{"type": "text",
                                 "text": f"TRANSIENT: 工具 {name} 执行失败: {err_text[len('TRANSIENT:'):].strip()}"}],
                    "isError": True,
                }
            return {"content": [{"type": "text", "text": f"工具 {name} 执行失败: {e}"}], "isError": True}
        return {
            "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
            "isError": False,
        }
    raise ValueError(f"Method not found: {method}")


def _send_response(sock_out, req_id, result=None, error=None):
    resp = {"jsonrpc": "2.0", "id": req_id}
    if error is not None:
        resp["error"] = error
    else:
        resp["result"] = result
    sock_out.write(json.dumps(resp, ensure_ascii=False) + "\n")
    sock_out.flush()


def main():
    """stdio 主循环：逐行读取 JSON-RPC 请求并写回响应。"""
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue  # 非法输入直接忽略，Server 不崩溃
        if not isinstance(msg, dict) or "id" not in msg:
            continue  # 通知（如 notifications/initialized）：无需响应
        try:
            result = handle_request(msg)
            _send_response(out, msg["id"], result=result)
        except ValueError as e:  # 协议级错误（未知 method 等）
            _send_response(out, msg["id"], error={"code": -32601, "message": str(e)})
        except Exception as e:  # noqa: BLE001 - 兜底，保证 Server 永不崩溃
            _send_response(out, msg["id"], error={"code": -32603, "message": f"Internal error: {e}"})


if __name__ == "__main__":
    main()
