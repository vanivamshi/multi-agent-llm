"""A safe calculator tool an agent can call, plus the tool-call protocol.

Agents request arithmetic by emitting  <calc>EXPR</calc>  in their output; the
orchestrator evaluates EXPR with a restricted AST (no names, calls, or attribute
access — only numbers and + - * / // % ** and parentheses) and feeds the result
back. This demonstrates grounded tool use without an arbitrary-eval security hole.
"""
from __future__ import annotations

import ast
import operator
import re

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}
CALC_RE = re.compile(r"<calc>(.*?)</calc>", re.DOTALL)


def _eval(node):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("non-numeric constant")
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError(f"disallowed expression: {ast.dump(node)}")


def calculate(expr: str) -> str:
    """Evaluate a pure-arithmetic expression; return the result or an error string."""
    try:
        tree = ast.parse(expr.strip(), mode="eval")
        val = _eval(tree.body)
        if isinstance(val, float) and val.is_integer():
            val = int(val)
        return str(val)
    except Exception as e:  # noqa: BLE001 - tool reports errors to the agent
        return f"ERROR: {e}"


def run_tool_calls(text: str) -> tuple[str, int]:
    """Replace each <calc>..</calc> with '<calc>..=RESULT</calc>'. Returns
    (new_text, n_calls)."""
    n = 0

    def repl(m):
        nonlocal n
        n += 1
        expr = m.group(1)
        return f"<calc>{expr}={calculate(expr)}</calc>"

    return CALC_RE.sub(repl, text), n
