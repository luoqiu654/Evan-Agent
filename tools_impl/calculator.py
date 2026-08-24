"""tools_impl/calculator.py — 表达式计算器工具。

基于 Python ast 白名单节点的安全表达式求值（仅算术运算，不执行任意代码）。
"""

import ast
import operator
from typing import Any, Dict

from core.exceptions import ToolExecutionError
from core.tools.registry import tool_registry

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ToolExecutionError(f"不支持的字面量类型: {type(node.value).__name__}")
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _BIN_OPS:
            raise ToolExecutionError(f"不支持的运算符: {op_type.__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if op_type is ast.Pow and abs(right) > 1000:  # 防御超大指数
            raise ToolExecutionError("指数绝对值过大，拒绝计算")
        return _BIN_OPS[op_type](left, right)
    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _UNARY_OPS:
            raise ToolExecutionError(f"不支持的一元运算符: {op_type.__name__}")
        return _UNARY_OPS[op_type](_eval_node(node.operand))
    raise ToolExecutionError(
        f"表达式包含不支持的语法元素: {type(node).__name__}（仅支持数字与 + - * / // % ** 和括号）"
    )


@tool_registry.tool(
    name="calculator",
    description="数学表达式计算器。支持加减乘除、整除、取模、乘方与括号，例如 (1+2)*3、2**10。",
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "待计算的数学表达式，如 '(123+456)*2'",
            }
        },
        "required": ["expression"],
        "additionalProperties": False,
    },
)
def calculator(expression: str) -> Dict[str, Any]:
    """计算数学表达式并返回结果。"""
    if not isinstance(expression, str) or not expression.strip():
        raise ToolExecutionError("expression 不能为空")
    expression = expression.strip()
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as e:
        raise ToolExecutionError(f"表达式无效，无法解析: {expression!r} ({e.msg})") from e
    try:
        value = _eval_node(tree)
    except ToolExecutionError:
        raise
    except ZeroDivisionError:
        raise ToolExecutionError(f"计算失败: 除数为零 (表达式: {expression})")
    except (OverflowError, RecursionError) as e:
        raise ToolExecutionError(f"计算失败: {type(e).__name__}") from e
    except Exception as e:  # 其他求值异常
        raise ToolExecutionError(f"计算失败: {e} (表达式: {expression})") from e

    return {"expression": expression, "result": value}
