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
from smallest_agent.tools.read_docs import ListDocsTool, ReadDocsTool
from smallest_agent.tools.registry import SchemaGuardError, ToolRegistry
from smallest_agent.tools.search import SearchTool
from smallest_agent.tools.todo import (
    TodoAddTool,
    TodoCompleteTool,
    TodoDeleteTool,
    TodoListTool,
)
from smallest_agent.tools.weather import WeatherTool


def build_default_registry() -> ToolRegistry:
    """Create and populate a ToolRegistry with all 9 built-in flat atomic tools."""
    registry = ToolRegistry()
    for tool in (
        CalculatorTool(),
        WeatherTool(),
        SearchTool(),
        ListDocsTool(),
        ReadDocsTool(),
        TodoAddTool(),
        TodoListTool(),
        TodoCompleteTool(),
        TodoDeleteTool(),
    ):
        registry.register(tool)
    return registry


__all__ = [
    "AgentTool",
    "CalculatorTool",
    "ListDocsTool",
    "ReadDocsTool",
    "SchemaGuardError",
    "SearchTool",
    "TodoAddTool",
    "TodoCompleteTool",
    "TodoDeleteTool",
    "TodoListTool",
    "ToolArgs",
    "ToolExecutionError",
    "ToolExecutionOutput",
    "ToolPromptSpec",
    "ToolRegistry",
    "WeatherTool",
    "build_default_registry",
    "sanitize_json_schema",
]
