"""ToolRegistry with registration-time static flat-schema guard and validation helpers."""

from __future__ import annotations

import re
from typing import Any, get_args, get_origin

from pydantic import BaseModel, ValidationError

from smallest_agent.tools.base import AgentTool, ToolArgs, ToolPromptSpec, sanitize_json_schema
from smallest_agent.types import ToolCall, ToolDefinition, ToolResult

TOOL_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
_ALLOWED_SCALAR_TYPES = frozenset({"string", "integer", "number", "boolean"})


class SchemaGuardError(ValueError):
    """Raised when a tool violates registration-time naming, spec, or flat-schema rules."""


def _contains_key_recursive(node: Any, target_key: str) -> bool:
    if isinstance(node, dict):
        if target_key in node:
            return True
        return any(_contains_key_recursive(val, target_key) for val in node.values())
    if isinstance(node, list):
        return any(_contains_key_recursive(item, target_key) for item in node)
    return False


def _validate_prompt_spec(tool_name: str, spec: ToolPromptSpec) -> None:
    if not isinstance(spec, ToolPromptSpec):
        raise SchemaGuardError(f"Tool {tool_name!r} must define a ToolPromptSpec instance.")
    if not spec.summary.strip():
        raise SchemaGuardError(f"Tool {tool_name!r} ToolPromptSpec.summary must not be empty.")
    for field_name in ("when_to_use", "when_not_to_use", "boundaries"):
        items = getattr(spec, field_name)
        if not items or any(not isinstance(item, str) or not item.strip() for item in items):
            raise SchemaGuardError(
                f"Tool {tool_name!r} ToolPromptSpec.{field_name} must be a non-empty list of strings."
            )
    if not spec.examples:
        raise SchemaGuardError(f"Tool {tool_name!r} ToolPromptSpec.examples must not be empty.")
    for scenario, example_args in spec.examples:
        if not isinstance(scenario, str) or not scenario.strip() or not isinstance(example_args, dict):
            raise SchemaGuardError(
                f"Tool {tool_name!r} ToolPromptSpec.examples entries must be (non-empty scenario, dict)."
            )


def _validate_flat_property_schema(tool_name: str, prop_name: str, prop_schema: dict[str, Any]) -> None:
    if _contains_key_recursive(prop_schema, "$defs") or _contains_key_recursive(prop_schema, "$ref"):
        raise SchemaGuardError(
            f"Tool {tool_name!r} property {prop_name!r} uses nested $defs/$ref, which is forbidden."
        )

    if "anyOf" in prop_schema:
        branches = prop_schema["anyOf"]
        if not isinstance(branches, list) or len(branches) != 2 or {"type": "null"} not in branches:
            raise SchemaGuardError(
                f"Tool {tool_name!r} property {prop_name!r} uses unsupported union/anyOf schema: {branches!r}."
            )
        non_null = [b for b in branches if b != {"type": "null"}]
        if len(non_null) != 1 or not isinstance(non_null[0], dict):
            raise SchemaGuardError(
                f"Tool {tool_name!r} property {prop_name!r} has invalid nullable union."
            )
        _validate_flat_property_schema(tool_name, prop_name, non_null[0])
        return

    for forbidden_combinator in ("oneOf", "allOf"):
        if forbidden_combinator in prop_schema:
            raise SchemaGuardError(
                f"Tool {tool_name!r} property {prop_name!r} uses forbidden combinator {forbidden_combinator!r}."
            )

    prop_type = prop_schema.get("type")
    if prop_type == "object" or "properties" in prop_schema or "additionalProperties" in prop_schema:
        raise SchemaGuardError(
            f"Tool {tool_name!r} property {prop_name!r} must be flat; nested objects and dicts are forbidden."
        )

    if prop_type == "array":
        items = prop_schema.get("items")
        if not isinstance(items, dict):
            raise SchemaGuardError(
                f"Tool {tool_name!r} array property {prop_name!r} must specify scalar items."
            )
        item_type = items.get("type")
        if item_type not in _ALLOWED_SCALAR_TYPES and "enum" not in items and "const" not in items:
            raise SchemaGuardError(
                f"Tool {tool_name!r} array property {prop_name!r} items must be scalar, got {items!r}."
            )
        return

    if prop_type in _ALLOWED_SCALAR_TYPES or "enum" in prop_schema or "const" in prop_schema:
        return

    raise SchemaGuardError(
        f"Tool {tool_name!r} property {prop_name!r} has unsupported schema type {prop_schema!r}."
    )


def _validate_args_schema(tool: AgentTool[Any]) -> None:
    args_model = getattr(tool, "args_model", None)
    if not isinstance(args_model, type) or not issubclass(args_model, BaseModel):
        raise SchemaGuardError(f"Tool {tool.name!r} args_model must be a Pydantic BaseModel subclass.")
    if args_model.model_config.get("extra") != "forbid":
        raise SchemaGuardError(
            f"Tool {tool.name!r} args_model must set extra='forbid' (inherit from ToolArgs)."
        )

    raw_schema = args_model.model_json_schema()
    if "$defs" in raw_schema or "definitions" in raw_schema or _contains_key_recursive(raw_schema, "$ref"):
        raise SchemaGuardError(
            f"Tool {tool.name!r} schema contains $defs/$ref (nested models are forbidden)."
        )
    if raw_schema.get("type") != "object":
        raise SchemaGuardError(f"Tool {tool.name!r} root schema must be type='object'.")

    properties = raw_schema.get("properties", {})
    for field_name, field_info in args_model.model_fields.items():
        if not field_info.description or not field_info.description.strip():
            raise SchemaGuardError(
                f"Tool {tool.name!r} field {field_name!r} must define a non-empty Field(description=...)."
            )
        prop_schema = properties.get(field_name)
        if not isinstance(prop_schema, dict):
            raise SchemaGuardError(
                f"Tool {tool.name!r} field {field_name!r} missing from generated JSON schema."
            )
        if not str(prop_schema.get("description", "")).strip():
            raise SchemaGuardError(
                f"Tool {tool.name!r} property {field_name!r} missing description in JSON schema."
            )
        _validate_flat_property_schema(tool.name, field_name, prop_schema)

    sanitized = sanitize_json_schema(raw_schema)
    if "$defs" in sanitized or _contains_key_recursive(sanitized, "$ref"):
        raise SchemaGuardError(f"Tool {tool.name!r} sanitized schema still contains $defs/$ref.")
    if sanitized.get("additionalProperties") is not False:
        raise SchemaGuardError(f"Tool {tool.name!r} sanitized schema must set additionalProperties=false.")


def _describe_field_type(annotation: Any) -> str:
    if annotation is None:
        return "any"
    origin = get_origin(annotation)
    if origin is not None:
        args = get_args(annotation)
        if str(origin).endswith("Literal") or getattr(origin, "__name__", "") == "Literal":
            return f"one of {', '.join(repr(a) for a in args)}"
        if origin is list and args:
            return f"list[{_describe_field_type(args[0])}]"
        return str(annotation)
    return getattr(annotation, "__name__", str(annotation))


def _format_validation_error(tool: AgentTool[Any], exc: ValidationError) -> tuple[str, str]:
    allowed_fields = list(tool.args_model.model_fields.keys())
    error_parts: list[str] = []
    hint_parts: list[str] = []

    for err in exc.errors(include_url=False):
        err_type = err.get("type", "")
        loc = ".".join(str(part) for part in err.get("loc", ())) or "<root>"
        ctx = err.get("ctx") or {}
        msg = err.get("msg", "Invalid value")

        if err_type == "missing":
            field_info = tool.args_model.model_fields.get(loc)
            expected = _describe_field_type(field_info.annotation) if field_info else "required value"
            error_parts.append(f"Missing required parameter '{loc}'.")
            hint_parts.append(f"Provide '{loc}' ({expected}).")
        elif err_type == "extra_forbidden":
            error_parts.append(f"Unknown parameter '{loc}'.")
            hint_parts.append(
                f"Remove '{loc}'. Allowed parameters: {', '.join(allowed_fields) or '(none)'}."
            )
        elif err_type == "literal_error":
            expected_vals = ctx.get("expected", "")
            error_parts.append(f"Invalid value for '{loc}': expected {expected_vals}.")
            hint_parts.append(f"Set '{loc}' to one of: {expected_vals}.")
        elif err_type in {
            "greater_than",
            "greater_than_equal",
            "less_than",
            "less_than_equal",
            "string_too_short",
            "string_too_long",
            "too_short",
            "too_long",
        }:
            error_parts.append(f"Parameter '{loc}' out of range: {msg}.")
            bounds = ", ".join(f"{k}={v}" for k, v in ctx.items())
            if bounds:
                hint_parts.append(f"Adjust '{loc}' to satisfy ({bounds}).")
            else:
                hint_parts.append(f"Adjust '{loc}': {msg}.")
        else:
            field_info = tool.args_model.model_fields.get(loc)
            expected = _describe_field_type(field_info.annotation) if field_info else ""
            error_parts.append(f"Invalid parameter '{loc}': {msg}.")
            if expected:
                hint_parts.append(f"Pass '{loc}' as {expected}.")

    error_text = " ".join(error_parts) if error_parts else "Invalid tool arguments."
    hint_text = " ".join(dict.fromkeys(hint_parts)) if hint_parts else (
        f"Check parameters for '{tool.name}': {', '.join(allowed_fields)}."
    )
    return error_text, hint_text


class ToolRegistry:
    """In-memory tool catalog enforcing static flat-schema guards and typed argument validation."""

    def __init__(self) -> None:
        self._tools: dict[str, AgentTool[Any]] = {}
        self._definitions: dict[str, ToolDefinition] = {}

    def register(self, tool: AgentTool[Any]) -> None:
        """Validate name, PromptSpec, and flat schema, then register the tool."""
        name = getattr(tool, "name", "")
        if not isinstance(name, str) or not TOOL_NAME_PATTERN.match(name):
            raise SchemaGuardError(
                f"Invalid tool name {name!r}: must match ^[a-z][a-z0-9_]{{1,63}}$."
            )
        if name in self._tools:
            raise SchemaGuardError(f"Duplicate tool registration for {name!r}.")

        _validate_prompt_spec(name, tool.prompt_spec)
        _validate_args_schema(tool)
        definition = tool.definition()

        self._tools[name] = tool
        self._definitions[name] = definition

    def definitions(self) -> list[ToolDefinition]:
        """Return read-only ToolDefinition list in registration order."""
        return list(self._definitions.values())

    def get(self, name: str) -> AgentTool[Any] | None:
        """Look up an AgentTool by exact name."""
        return self._tools.get(name)

    def list_names(self) -> list[str]:
        """Return registered tool names in registration order."""
        return list(self._tools.keys())

    def validate_call(
        self,
        tool: AgentTool[Any],
        call: ToolCall,
    ) -> tuple[ToolArgs | None, ToolResult | None]:
        """Validate a ToolCall against `tool.args_model`, returning self-healing ToolResult on error."""
        allowed = ", ".join(tool.args_model.model_fields.keys()) or "(none)"
        if call.parse_error:
            return None, ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                output="",
                error_code="INVALID_JSON",
                error=f"Malformed JSON arguments for '{tool.name}': {call.parse_error}",
                hint=f"Provide a valid JSON object with parameters: {allowed}.",
            )

        raw_args = {} if call.arguments is None else call.arguments
        if not isinstance(raw_args, dict):
            return None, ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                output="",
                error_code="INVALID_ARGUMENTS",
                error=f"Tool arguments for '{tool.name}' must be a JSON object.",
                hint=f"Pass a JSON object containing parameters: {allowed}.",
            )

        try:
            validated = tool.args_model.model_validate(raw_args)
        except ValidationError as exc:
            error_text, hint_text = _format_validation_error(tool, exc)
            return None, ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                output="",
                error_code="INVALID_ARGUMENTS",
                error=error_text,
                hint=hint_text,
            )

        return validated, None
