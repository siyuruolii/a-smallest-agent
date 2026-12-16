"""Offline unit tests for the safe AST CalculatorTool."""

from __future__ import annotations

from pathlib import Path

import pytest

from smallest_agent.tools.base import ToolExecutionError
from smallest_agent.tools.calculator import CalculatorArgs, CalculatorTool, evaluate_expression
from smallest_agent.types import ToolContext


def test_calculator_valid_expressions() -> None:
    assert evaluate_expression("2 + 3 * 4") == 14
    assert evaluate_expression("(12 + 8) * sqrt(16)") == 80.0
    assert evaluate_expression("17 // 5") == 3
    assert evaluate_expression("17 % 5") == 2
    assert evaluate_expression("2 ** 10") == 1024
    assert evaluate_expression("-abs(-7) + min(10, 3, 8) + max(1, 5)") == 1
    assert evaluate_expression("round(3.14159, 2)") == 3.14


@pytest.mark.parametrize(
    "unsafe_expr",
    [
        "__import__('os').system('echo pwned')",
        "eval('1 + 1')",
        "open('pyproject.toml').read()",
        "(1).__class__.__mro__",
        "x + 1",
        "[x for x in [1, 2]]",
        "round(3.14, ndigits=1)",
        "True + 1",
        "",
        "2 ** 5000",
        "sqrt(-4)",
    ],
)
def test_calculator_rejects_unsafe_or_invalid_expressions(unsafe_expr: str) -> None:
    with pytest.raises(ToolExecutionError) as exc_info:
        evaluate_expression(unsafe_expr)
    assert exc_info.value.code == "INVALID_ARGUMENTS"
    assert exc_info.value.hint


def test_calculator_division_by_zero() -> None:
    with pytest.raises(ToolExecutionError) as exc_info:
        evaluate_expression("10 / (5 - 5)")
    assert exc_info.value.code == "EXECUTION_ERROR"
    assert exc_info.value.hint


async def test_calculator_tool_execute_returns_output_and_metadata(tmp_path: Path) -> None:
    tool = CalculatorTool()
    ctx = ToolContext(session_id="s1", cwd=tmp_path)
    out = await tool.execute(CalculatorArgs(expression="(10 + 5) * 2"), ctx)
    assert out.output == "30"
    assert out.metadata == {"expression": "(10 + 5) * 2", "value": 30}
