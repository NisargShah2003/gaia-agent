"""AST-based calculator, ported from the ChartQA project and generalised.

Kept: the "walk the AST and only allow whitelisted node types" design (no eval()).
Changed for GAIA:
  * no `values` dict -- takes a plain expression, optional named variables
  * adds %, //, ** (with a size guard), math functions and constants
  * no forced 2-decimal rounding and no bool -> Yes/No mapping (exact match needs the
    real value); floats are printed with up to 12 significant digits instead
"""
from __future__ import annotations

import ast
import math
import operator as op
import statistics

from .base import register

_BIN = {
    ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
    ast.FloorDiv: op.floordiv, ast.Mod: op.mod, ast.Pow: op.pow,
}
_UNARY = {ast.USub: op.neg, ast.UAdd: op.pos}
_CMP = {
    ast.Gt: op.gt, ast.Lt: op.lt, ast.GtE: op.ge, ast.LtE: op.le,
    ast.Eq: op.eq, ast.NotEq: op.ne,
}


def _mean(*a):
    return statistics.mean(a[0] if len(a) == 1 and isinstance(a[0], (list, tuple)) else a)


def _median(*a):
    return statistics.median(a[0] if len(a) == 1 and isinstance(a[0], (list, tuple)) else a)


_FUNCS = {
    "abs": abs, "round": round, "min": min, "max": max, "sum": sum, "len": len,
    "sqrt": math.sqrt, "log": math.log, "log10": math.log10, "log2": math.log2,
    "exp": math.exp, "floor": math.floor, "ceil": math.ceil, "factorial": math.factorial,
    "gcd": math.gcd, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "mean": _mean, "median": _median,
}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval(node, env):
    if isinstance(node, ast.Expression):
        return _eval(node.body, env)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, bool)):
            return node.value
        raise ValueError(f"constant type not allowed: {type(node.value).__name__}")
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if node.id in _CONSTS:
            return _CONSTS[node.id]
        raise ValueError(f"unknown name: {node.id}")
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval(e, env) for e in node.elts]
    if isinstance(node, ast.BinOp):
        left, right = _eval(node.left, env), _eval(node.right, env)
        if isinstance(node.op, ast.Pow) and (abs(right) > 1000 or abs(left) > 1e12):
            raise ValueError("exponent too large")
        return _BIN[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp):
        return _UNARY[type(node.op)](_eval(node.operand, env))
    if isinstance(node, ast.Compare):
        left = _eval(node.left, env)
        for cmp_op, comp in zip(node.ops, node.comparators):
            right = _eval(comp, env)
            if not _CMP[type(cmp_op)](left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS:
            raise ValueError("function not allowed")
        return _FUNCS[node.func.id](*[_eval(a, env) for a in node.args])
    raise ValueError(f"unsupported syntax: {type(node).__name__}")


def _fmt(x) -> str:
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, float):
        if x == int(x) and abs(x) < 1e15:
            return str(int(x))
        return f"{x:.12g}"
    if isinstance(x, list):
        return "[" + ", ".join(_fmt(i) for i in x) + "]"
    return str(x)


def safe_calculate(expression: str, variables: dict | None = None) -> str:
    tree = ast.parse(expression.strip(), mode="eval")
    return _fmt(_eval(tree, variables or {}))


@register(
    "calculator",
    'Evaluate a math expression exactly. args: {"expression": "(17.5*3)/4"}. '
    "Supports + - * / // % **, comparisons, sqrt, log, round, min, max, sum, mean, median.",
)
def calculator_tool(ctx: dict, expression: str) -> str:
    return safe_calculate(expression)
