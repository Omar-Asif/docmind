"""Safe arithmetic: walks a whitelisted AST instead of calling eval()."""

import ast
import math
import operator
from collections.abc import Callable
from typing import Any

Number = int | float

_BANGLA_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "floor": math.floor,
    "ceil": math.ceil,
}
_CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e}
MAX_LENGTH = 200
MAX_EXPONENT = 1000


class CalculatorError(ValueError):
    pass


def _eval(node: ast.AST) -> Number:
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, int | float) and not isinstance(value, bool):
            return value
        raise CalculatorError(f"unsupported constant: {value!r}")
    if isinstance(node, ast.Name) and node.id in _CONSTANTS:
        return _CONSTANTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval(node.operand))  # type: ignore[no-any-return]
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise CalculatorError(f"exponent larger than {MAX_EXPONENT}")
        return _BIN_OPS[type(node.op)](left, right)  # type: ignore[no-any-return]
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCTIONS
        and not node.keywords
    ):
        return _FUNCTIONS[node.func.id](*[_eval(a) for a in node.args])  # type: ignore[no-any-return]
    raise CalculatorError(f"unsupported expression element: {type(node).__name__}")


def normalize(expression: str) -> str:
    """Bangla digits -> ASCII; ×, ÷ and ^ -> Python operators."""
    return (
        expression.translate(_BANGLA_DIGITS)
        .replace("×", "*")
        .replace("÷", "/")
        .replace("^", "**")
        .strip()
    )


def evaluate(expression: str) -> Number:
    expr = normalize(expression)
    if not expr or len(expr) > MAX_LENGTH:
        raise CalculatorError(f"expression must be 1-{MAX_LENGTH} characters")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise CalculatorError(f"invalid expression: {e.msg}") from e
    try:
        result = _eval(tree.body)
    except ZeroDivisionError as e:
        raise CalculatorError("division by zero") from e
    except (OverflowError, ValueError, TypeError) as e:
        raise CalculatorError(str(e)) from e
    if isinstance(result, float) and not math.isfinite(result):
        raise CalculatorError("result is not a finite number")
    return result


def format_number(value: Number) -> str:
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.10g}" if isinstance(value, float) else str(value)
