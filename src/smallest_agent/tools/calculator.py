"""Safe AST-based arithmetic expression evaluator tool (no eval)."""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable
from typing import Any

from pydantic import Field

from smallest_agent.tools.base import (
    AgentTool,
    ToolArgs,
    ToolExecutionError,
    ToolExecutionOutput,
    ToolPromptSpec,
)
from smallest_agent.types import ToolContext

_MAX_EXPRESSION_LENGTH = 500
_MAX_EXPONENT_ABS = 1000
_MAX_AST_NODES = 128

_BINARY_OPS: dict[type[ast.operator], Callable[[int | float, int | float], int | float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[int | float], int | float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_CALCULATOR_HINT = (
    "Use only numeric literals, operators + - * / // % ** (), and functions "
    "sqrt, abs, round, min, max. Example: '(12 + 8) * sqrt(16)'."
)


def _safe_round(*args: int | float) -> int | float:
    if len(args) == 1:
        return round(args[0])
    if len(args) == 2:
        ndigits = args[1]
        if isinstance(ndigits, bool) or not isinstance(ndigits, int):
            raise ToolExecutionError(
                "INVALID_ARGUMENTS",
                "round() second argument (ndigits) must be an integer.",
                hint="Example: round(3.14159, 2).",
            )
        return round(args[0], ndigits)
    raise ToolExecutionError(
        "INVALID_ARGUMENTS",
        f"round() expects 1 or 2 arguments, got {len(args)}.",
        hint="Example: round(3.14159, 2).",
    )


def _safe_sqrt(value: int | float) -> float:
    if value < 0:
        raise ToolExecutionError(
            "INVALID_ARGUMENTS",
            f"sqrt() domain error for {value}: argument must be >= 0.",
            hint="Pass a non-negative number to sqrt(x).",
        )
    return math.sqrt(value)


_ALLOWED_FUNCTIONS: dict[str, tuple[int, int | None, Callable[..., int | float]]] = {
    "sqrt": (1, 1, _safe_sqrt),
    "abs": (1, 1, abs),
    "round": (1, 2, _safe_round),
    "min": (1, None, min),
    "max": (1, None, max),
}


def _eval_ast(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)

    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ToolExecutionError(
                "INVALID_ARGUMENTS",
                f"Unsupported literal {value!r}; only int and float numbers are allowed.",
                hint=_CALCULATOR_HINT,
            )
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            raise ToolExecutionError(
                "INVALID_ARGUMENTS",
                "Non-finite numeric literal (NaN/Inf) is not allowed.",
                hint=_CALCULATOR_HINT,
            )
        return value

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ToolExecutionError(
                "INVALID_ARGUMENTS",
                f"Unsupported unary operator {type(node.op).__name__}.",
                hint=_CALCULATOR_HINT,
            )
        return op_fn(_eval_ast(node.operand))

    if isinstance(node, ast.BinOp):
        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ToolExecutionError(
                "INVALID_ARGUMENTS",
                f"Unsupported binary operator {type(node.op).__name__}.",
                hint=_CALCULATOR_HINT,
            )
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > _MAX_EXPONENT_ABS:
                raise ToolExecutionError(
                    "INVALID_ARGUMENTS",
                    f"Exponent {right} exceeds safe limit ({_MAX_EXPONENT_ABS}).",
                    hint="Use a smaller exponent.",
                )
        try:
            result = op_fn(left, right)
        except ZeroDivisionError as exc:
            raise ToolExecutionError(
                "EXECUTION_ERROR",
                "Division or modulo by zero.",
                hint="Ensure the divisor is non-zero.",
            ) from exc
        except OverflowError as exc:
            raise ToolExecutionError(
                "EXECUTION_ERROR",
                "Numeric overflow during calculation.",
                hint="Reduce operand magnitude or exponent.",
            ) from exc
        if isinstance(result, complex):
            raise ToolExecutionError(
                "INVALID_ARGUMENTS",
                "Complex number results are not supported.",
                hint="Ensure fractional powers have a non-negative base.",
            )
        return result

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ToolExecutionError(
                "INVALID_ARGUMENTS",
                "Attribute or dynamic function calls are not permitted.",
                hint=_CALCULATOR_HINT,
            )
        if node.keywords:
            raise ToolExecutionError(
                "INVALID_ARGUMENTS",
                "Keyword arguments are not permitted in calculator function calls.",
                hint=_CALCULATOR_HINT,
            )
        func_name = node.func.id
        spec = _ALLOWED_FUNCTIONS.get(func_name)
        if spec is None:
            raise ToolExecutionError(
                "INVALID_ARGUMENTS",
                f"Unsupported function '{func_name}'.",
                hint=_CALCULATOR_HINT,
            )
        min_args, max_args, fn = spec
        if len(node.args) < min_args or (max_args is not None and len(node.args) > max_args):
            expected = f"{min_args}" if max_args == min_args else f"{min_args}..{max_args or 'N'}"
            raise ToolExecutionError(
                "INVALID_ARGUMENTS",
                f"Function '{func_name}' expects {expected} argument(s), got {len(node.args)}.",
                hint=_CALCULATOR_HINT,
            )
        if any(isinstance(arg, ast.Starred) for arg in node.args):
            raise ToolExecutionError(
                "INVALID_ARGUMENTS",
                "Starred (*args) arguments are not permitted.",
                hint=_CALCULATOR_HINT,
            )
        eval_args = [_eval_ast(arg) for arg in node.args]
        return fn(*eval_args)

    raise ToolExecutionError(
        "INVALID_ARGUMENTS",
        f"Unsupported expression syntax ({type(node).__name__}).",
        hint=_CALCULATOR_HINT,
    )


def evaluate_expression(expression: str) -> int | float:
    """Safely evaluate an arithmetic expression via Python AST."""
    cleaned = expression.strip()
    if not cleaned:
        raise ToolExecutionError(
            "INVALID_ARGUMENTS",
            "Expression must not be empty.",
            hint=_CALCULATOR_HINT,
        )
    if len(cleaned) > _MAX_EXPRESSION_LENGTH:
        raise ToolExecutionError(
            "INVALID_ARGUMENTS",
            f"Expression exceeds maximum length of {_MAX_EXPRESSION_LENGTH} characters.",
            hint="Split the calculation into smaller expressions.",
        )

    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ToolExecutionError(
            "INVALID_ARGUMENTS",
            f"Syntax error in expression: {exc.msg}.",
            hint=_CALCULATOR_HINT,
        ) from exc

    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > _MAX_AST_NODES:
        raise ToolExecutionError(
            "INVALID_ARGUMENTS",
            f"Expression is too complex ({node_count} AST nodes; max {_MAX_AST_NODES}).",
            hint="Break the expression into smaller steps.",
        )

    result = _eval_ast(tree)
    if isinstance(result, float) and (math.isnan(result) or math.isinf(result)):
        raise ToolExecutionError(
            "EXECUTION_ERROR",
            "Calculation produced a non-finite result.",
            hint="Check operands for overflow.",
        )
    return result


class CalculatorArgs(ToolArgs):
    expression: str = Field(
        ...,
        min_length=1,
        description=(
            "Arithmetic expression using + - * / // % ** () and functions "
            "sqrt, abs, round, min, max."
        ),
    )


class CalculatorTool(AgentTool[CalculatorArgs]):
    """Safe AST calculator tool."""

    name = "calculator"
    read_only = True
    args_model = CalculatorArgs
    prompt_spec = ToolPromptSpec(
        summary="Evaluate arithmetic expressions accurately using a safe AST evaluator.",
        when_to_use=[
            "Exact numeric arithmetic (+, -, *, /, //, %, **) or parenthesized formulas.",
            "Numeric functions: sqrt, abs, round, min, max.",
        ],
        when_not_to_use=[
            "Pure verbal reasoning, unit conversions requiring external lookup, or symbolic calculus.",
        ],
        boundaries=[
            "Supports only numeric literals, + - * / // % ** (), and sqrt/abs/round/min/max.",
            "Rejects variable names, imports, attribute access, and non-numeric syntax.",
        ],
        examples=[
            ("Compound interest calculation", {"expression": "round(1000 * (1 + 0.05) ** 3, 2)"}),
            ("Hypotenuse length", {"expression": "sqrt(3 ** 2 + 4 ** 2)"}),
        ],
    )

    async def execute(self, args: CalculatorArgs, ctx: ToolContext) -> ToolExecutionOutput:
        value = evaluate_expression(args.expression)
        return ToolExecutionOutput(
            output=str(value),
            metadata={"expression": args.expression.strip(), "value": value},
        )
