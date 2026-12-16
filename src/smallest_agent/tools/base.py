"""Base tool abstractions, 5-part PromptSpec, and JSON Schema sanitizer."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from copy import deepcopy
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from smallest_agent.types import ToolContext, ToolDefinition, ToolErrorCode


class ToolArgs(BaseModel):
    """Base class for strongly typed, flat tool argument models."""

    model_config = ConfigDict(extra="forbid", strict=False)


ArgsT = TypeVar("ArgsT", bound=ToolArgs)


class ToolPromptSpec(BaseModel, frozen=True):
    """Mandatory 5-part prompt engineering template for every tool."""

    summary: str
    when_to_use: list[str]
    when_not_to_use: list[str]
    boundaries: list[str]
    examples: list[tuple[str, dict[str, Any]]]

    def render(self) -> str:
        """Compile the 5-part spec into a high-signal ToolDefinition description."""
        lines: list[str] = [self.summary.strip(), ""]

        lines.append("When to use:")
        for item in self.when_to_use:
            lines.append(f"- {item.strip()}")
        lines.append("")

        lines.append("When NOT to use:")
        for item in self.when_not_to_use:
            lines.append(f"- {item.strip()}")
        lines.append("")

        lines.append("Boundaries & constraints:")
        for item in self.boundaries:
            lines.append(f"- {item.strip()}")
        lines.append("")

        lines.append("Examples:")
        for scenario, args in self.examples:
            args_json = json.dumps(args, ensure_ascii=False)
            lines.append(f"- {scenario.strip()} -> {args_json}")

        return "\n".join(lines)


class ToolExecutionOutput(BaseModel, frozen=True):
    """Pure business output returned by AgentTool.execute()."""

    output: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolExecutionError(Exception):
    """Domain error raised by a tool implementation to produce a self-healing ToolResult."""

    def __init__(
        self,
        code: ToolErrorCode,
        message: str,
        hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint


def _simplify_nullable_anyof(node: dict[str, Any]) -> dict[str, Any]:
    """Simplify `T | None` anyOf schemas into gateway-friendly scalar/array schemas."""
    any_of = node.get("anyOf")
    if not isinstance(any_of, list) or len(any_of) != 2:
        return node

    non_null = [branch for branch in any_of if branch != {"type": "null"}]
    null_branches = [branch for branch in any_of if branch == {"type": "null"}]
    if len(non_null) != 1 or len(null_branches) != 1:
        return node

    merged = deepcopy(node)
    merged.pop("anyOf", None)
    inner = deepcopy(non_null[0])
    inner.pop("title", None)

    description = merged.get("description")
    for key, value in inner.items():
        if key not in merged:
            merged[key] = value
    if isinstance(description, str) and description.strip():
        if "optional" not in description.lower():
            merged["description"] = f"{description.rstrip()} (optional)"
    return merged


def _clean_schema_node(node: Any) -> Any:
    if isinstance(node, list):
        return [_clean_schema_node(item) for item in node]
    if not isinstance(node, dict):
        return node

    cleaned = deepcopy(node)
    cleaned.pop("title", None)
    cleaned = _simplify_nullable_anyof(cleaned)

    if "properties" in cleaned and isinstance(cleaned["properties"], dict):
        cleaned["properties"] = {
            prop_name: _clean_schema_node(prop_schema)
            for prop_name, prop_schema in cleaned["properties"].items()
        }
    if "items" in cleaned:
        cleaned["items"] = _clean_schema_node(cleaned["items"])
    if "anyOf" in cleaned and isinstance(cleaned["anyOf"], list):
        cleaned["anyOf"] = [_clean_schema_node(branch) for branch in cleaned["anyOf"]]

    return cleaned


def sanitize_json_schema(raw_schema: dict[str, Any]) -> dict[str, Any]:
    """Strip redundant titles, simplify `T | None`, and enforce additionalProperties=false."""
    sanitized = _clean_schema_node(raw_schema)
    if not isinstance(sanitized, dict):
        raise ValueError("JSON schema root must be an object.")
    sanitized["type"] = "object"
    sanitized["additionalProperties"] = False
    if "properties" not in sanitized:
        sanitized["properties"] = {}
    return sanitized


class AgentTool(ABC, Generic[ArgsT]):
    """Executable tool unit decoupled from call IDs, timing, permissions, and cancellation."""

    name: str
    prompt_spec: ToolPromptSpec
    args_model: type[ArgsT]
    read_only: bool = True
    timeout_s: float | None = None

    def definition(self) -> ToolDefinition:
        """Compile pure declarative ToolDefinition for LLMRequest.tools."""
        raw_schema = self.args_model.model_json_schema()
        return ToolDefinition(
            name=self.name,
            description=self.prompt_spec.render(),
            input_schema=sanitize_json_schema(raw_schema),
            read_only=self.read_only,
            timeout_s=self.timeout_s,
        )

    @abstractmethod
    async def execute(self, args: ArgsT, ctx: ToolContext) -> ToolExecutionOutput:
        """Execute tool business logic against validated args and ToolContext."""
        ...
