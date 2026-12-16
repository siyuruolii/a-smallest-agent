"""Tool contracts, registry, and built-in atomic tools."""

from smallest_agent.tools.base import (
    AgentTool,
    ToolArgs,
    ToolExecutionError,
    ToolExecutionOutput,
    ToolPromptSpec,
    sanitize_json_schema,
)
from smallest_agent.tools.calculator import CalculatorTool
from smallest_agent.tools.registry import SchemaGuardError, ToolRegistry

__all__ = [
    "AgentTool",
    "CalculatorTool",
    "SchemaGuardError",
    "ToolArgs",
    "ToolExecutionError",
    "ToolExecutionOutput",
    "ToolPromptSpec",
    "ToolRegistry",
    "sanitize_json_schema",
]
