"""Offline tests for config, Pydantic contracts, protocol validation, and Schema Guard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import pytest
from pydantic import BaseModel, Field, TypeAdapter

from smallest_agent.config import AgentConfig
from smallest_agent.tools import (
    AgentTool,
    CalculatorTool,
    SchemaGuardError,
    ToolArgs,
    ToolExecutionOutput,
    ToolPromptSpec,
    ToolRegistry,
)
from smallest_agent.types import (
    AgentEvent,
    AssistantMessage,
    CompactionEntry,
    ContextCompactedEvent,
    ContextSnapshot,
    DeterministicFacts,
    MemoryItem,
    MessageEntry,
    ProtocolValidationError,
    SessionEntry,
    SessionHeaderEntry,
    ToolCall,
    ToolContext,
    ToolMessage,
    ToolResult,
    UserMessage,
    validate_protocol_sequence,
)


def _sample_spec() -> ToolPromptSpec:
    return ToolPromptSpec(
        summary="Test tool summary.",
        when_to_use=["When testing schema validation."],
        when_not_to_use=["In production."],
        boundaries=["Read-only test double."],
        examples=[("Basic call", {"query": "hello"})],
    )


def test_config_loads_defaults_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_MODEL", "gpt-test-model")
    monkeypatch.setenv("MAX_STEPS", "12")
    monkeypatch.setenv("MAX_TOOL_OUTPUT_CHARS", "4096")

    cfg = AgentConfig(_env_file=None)
    assert cfg.openai_model == "gpt-test-model"
    assert cfg.max_steps == 12
    assert cfg.max_tool_output_chars == 4096
    assert cfg.request_timeout_s == 60.0
    assert cfg.tool_timeout_s == 30.0
    assert cfg.max_retries == 2
    assert cfg.context_window_tokens == 128000
    assert cfg.compaction_trigger_ratio == 0.75
    assert cfg.compaction_low_watermark_ratio == 0.50
    assert cfg.compaction_protected_turns == 2
    assert cfg.compaction_timeout_s == 45.0

    with pytest.raises(ValueError, match="compaction_low_watermark_ratio"):
        AgentConfig(
            _env_file=None,
            compaction_low_watermark_ratio=0.75,
            compaction_trigger_ratio=0.75,
        )
    with pytest.raises(ValueError, match="compaction_low_watermark_ratio"):
        AgentConfig(
            _env_file=None,
            compaction_low_watermark_ratio=0.80,
            compaction_trigger_ratio=0.75,
        )


def test_assistant_message_excludes_thought_field() -> None:
    assert "thought" not in AssistantMessage.model_fields
    msg = AssistantMessage(content="final answer")
    assert not hasattr(msg, "thought")
    assert "thought" not in msg.model_dump()


def test_tool_result_to_llm_content_and_failure_output_invariant() -> None:
    ok_res = ToolResult(tool_call_id="c1", tool_name="calculator", ok=True, output="42")
    assert ok_res.to_llm_content() == "42"

    long_res = ToolResult(tool_call_id="c1", tool_name="calculator", ok=True, output="x" * 20)
    truncated = long_res.to_llm_content(max_chars=10)
    assert truncated.startswith("x" * 10)
    assert "[TRUNCATED: omitted 10 chars;" in truncated

    cursor_res = ToolResult(
        tool_call_id="c1b",
        tool_name="read_docs",
        ok=True,
        output="y" * 20,
        metadata={"next_cursor": "12:0"},
    )
    truncated_cursor = cursor_res.to_llm_content(max_chars=10)
    assert truncated_cursor.startswith("y" * 10)
    assert "[TRUNCATED: omitted 10 chars;" in truncated_cursor
    assert "12:0" in truncated_cursor

    # Failed result forces output="" even if constructed with non-empty output
    err_res = ToolResult(
        tool_call_id="c2",
        tool_name="calculator",
        ok=False,
        output="should be stripped",
        error_code="INVALID_ARGUMENTS",
        error="Bad syntax",
        hint="Use valid math.",
    )
    assert err_res.output == ""
    parsed_err = json.loads(err_res.to_llm_content())
    assert parsed_err == {
        "ok": False,
        "error_code": "INVALID_ARGUMENTS",
        "error": "Bad syntax",
        "hint": "Use valid math.",
    }

    int_res = ToolResult(
        tool_call_id="c3",
        tool_name="calculator",
        ok=False,
        output="ignored",
        error_code="INTERRUPTED",
        error="用户中断",
        interrupted=True,
    )
    assert int_res.output == ""
    assert json.loads(int_res.to_llm_content()) == {
        "ok": False,
        "output": "",
        "error": "用户中断",
    }


def test_validate_protocol_sequence_valid_and_invalid_cases() -> None:
    tc1 = ToolCall(id="call_1", name="calculator", arguments={"expression": "1+1"})
    tc2 = ToolCall(id="call_2", name="calculator", arguments={"expression": "2+2"})

    valid = [
        UserMessage(content="hi"),
        AssistantMessage(content="", tool_calls=[tc1, tc2]),
        ToolMessage(tool_call_id="call_1", tool_name="calculator", output="2", ok=True),
        ToolMessage(tool_call_id="call_2", tool_name="calculator", output="4", ok=True),
        AssistantMessage(content="Answers are 2 and 4."),
    ]
    validate_protocol_sequence(valid)
    validate_protocol_sequence([])

    # Orphan ToolMessage at start
    with pytest.raises(ProtocolValidationError, match="Orphan ToolMessage"):
        validate_protocol_sequence(
            [ToolMessage(tool_call_id="call_1", tool_name="calculator", output="2")]
        )

    # Dangling tool_calls without ToolMessage
    with pytest.raises(ProtocolValidationError, match="tool_calls"):
        validate_protocol_sequence(
            [
                UserMessage(content="hi"),
                AssistantMessage(content="", tool_calls=[tc1]),
            ]
        )

    # Mismatched tool_call_id order
    with pytest.raises(ProtocolValidationError, match="Mismatched tool_call_id"):
        validate_protocol_sequence(
            [
                AssistantMessage(content="", tool_calls=[tc1, tc2]),
                ToolMessage(tool_call_id="call_2", tool_name="calculator", output="4"),
                ToolMessage(tool_call_id="call_1", tool_name="calculator", output="2"),
            ]
        )

    # UserMessage interrupting tool_calls pairing
    with pytest.raises(ProtocolValidationError, match="Expected ToolMessage"):
        validate_protocol_sequence(
            [
                AssistantMessage(content="", tool_calls=[tc1]),
                UserMessage(content="interrupt"),
            ]
        )


def test_session_entry_union_roundtrip() -> None:
    adapter = TypeAdapter(SessionEntry)
    entries = [
        SessionHeaderEntry(
            session_id="s1",
            title="Demo",
            system_prompt="Frozen sys prompt",
            context_window_tokens=64000,
        ),
        MessageEntry(message=UserMessage(content="hello", reminders=["[Memory] [user_input | t] fact"])),
        CompactionEntry(summary="sum", first_kept_entry_id="e2", compacted_count=3),
    ]
    for entry in entries:
        raw = entry.model_dump_json()
        restored = adapter.validate_json(raw)
        assert restored == entry

    mem_item = MemoryItem(content="User prefers metric units", source="user")
    restored_mem = MemoryItem.model_validate_json(mem_item.model_dump_json())
    assert restored_mem == mem_item
    assert restored_mem.timestamp is None

    # Legacy session_header JSON without system_prompt/context_window_tokens deserializes cleanly.
    legacy_header = adapter.validate_json(
        '{"type":"session_header","session_id":"legacy_s","title":"Old","created_at":"2026-12-01T00:00:00Z"}'
    )
    assert isinstance(legacy_header, SessionHeaderEntry)
    assert legacy_header.system_prompt == ""
    assert legacy_header.context_window_tokens is None

    # Legacy compaction JSON without v2 fields deserializes cleanly with defaults.
    legacy_comp = adapter.validate_json(
        '{"type":"compaction","summary":"Legacy summary","first_kept_entry_id":"e9","compacted_count":4}'
    )
    assert isinstance(legacy_comp, CompactionEntry)
    assert legacy_comp.mode == "structured"
    assert legacy_comp.trigger == "threshold"
    assert legacy_comp.revision == 1
    assert legacy_comp.deterministic_facts == DeterministicFacts()
    assert legacy_comp.fallback_reason is None

    # DeterministicFacts and CompactionEntry.render_block()
    empty_facts = DeterministicFacts()
    assert empty_facts.render() == ""
    facts = DeterministicFacts(
        files_read=["README.md (lines 1-20 of 50)"],
        dirs_listed=["docs/"],
        todo_refs=["todo_1 [open -> done]: Verify schema"],
        tool_facts=["calculator: 2 + 2 = 4"],
        referenced_paths=["README.md", "https://example.com/spec"],
    )
    rendered_facts = facts.render()
    assert rendered_facts.startswith("<deterministic_facts>")
    assert rendered_facts.endswith("</deterministic_facts>")
    assert "todo_1 [open -> done]: Verify schema" in rendered_facts

    comp_v2 = CompactionEntry(
        mode="structured",
        trigger="threshold",
        summary="## Goal & Constraints\nKeep it tight.",
        deterministic_facts=facts,
        first_kept_entry_id="e10",
        compacted_count=6,
        compacted_turns=2,
        revision=2,
        tokens_before=1200,
        tokens_after=400,
    )
    block = comp_v2.render_block()
    assert "<compaction_summary>\n## Goal & Constraints\nKeep it tight.\n</compaction_summary>" in block
    assert "<deterministic_facts>" in block

    # ContextCompactedEvent & ContextSnapshot defaults
    ev_adapter = TypeAdapter(AgentEvent)
    comp_ev = ContextCompactedEvent(
        turn_id="t1",
        step=2,
        mode="sliding_window",
        trigger="threshold",
        revision=1,
        tokens_before=1000,
        tokens_after=450,
        compacted_turns=3,
        fallback_reason="timeout",
    )
    restored_ev = ev_adapter.validate_json(comp_ev.model_dump_json())
    assert restored_ev == comp_ev

    snap = ContextSnapshot(
        system_prompt="sys",
        estimated_tokens=750,
        context_window_tokens=1000,
        usage_ratio=0.75,
        active_compaction=comp_v2,
        compaction_event=comp_ev,
    )
    assert snap.usage_ratio == 0.75
    assert snap.active_compaction == comp_v2
    assert snap.compaction_event == comp_ev


def test_user_message_to_llm_content_preserves_pure_content() -> None:
    plain = UserMessage(content="Hello world")
    assert plain.reminders == []
    assert plain.to_llm_content() == "Hello world"

    with_reminders = UserMessage(
        content="Check status",
        reminders=["[Todos] 1 open (0 done): todo_1: Verify", "[Previous Turn] status=interrupted"],
    )
    assert with_reminders.content == "Check status"
    rendered = with_reminders.to_llm_content()
    assert rendered == (
        "Check status\n\n"
        "<system-reminder>\n"
        "- [Todos] 1 open (0 done): todo_1: Verify\n"
        "- [Previous Turn] status=interrupted\n"
        "</system-reminder>"
    )

    with_compaction = with_reminders.to_llm_content(
        compaction_block="<compaction_summary>\nPrior work\n</compaction_summary>"
    )
    assert with_compaction.startswith("<compaction_summary>\nPrior work\n</compaction_summary>\n\nCheck status")
    assert "<system-reminder>" in with_compaction
    assert with_reminders.content == "Check status"


def test_tool_registry_accepts_flat_nullable_and_sanitizes_schema() -> None:
    class FlatArgs(ToolArgs):
        query: str = Field(..., description="Search query string.")
        mode: Literal["fast", "accurate"] = Field(default="fast", description="Search mode.")
        tags: list[str] = Field(default_factory=list, description="Optional tag filters.")
        limit: int | None = Field(default=None, ge=1, le=10, description="Max results.")

    class FlatTool(AgentTool[FlatArgs]):
        name = "flat_search"
        args_model = FlatArgs
        prompt_spec = _sample_spec()

        async def execute(self, args: FlatArgs, ctx: ToolContext) -> ToolExecutionOutput:
            return ToolExecutionOutput(output=args.query)

    registry = ToolRegistry()
    registry.register(FlatTool())
    defs = registry.definitions()
    assert len(defs) == 1
    schema = defs[0].input_schema

    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    assert "$defs" not in schema
    assert "title" not in schema
    for prop in schema["properties"].values():
        assert "title" not in prop
        assert "anyOf" not in prop
    assert schema["properties"]["limit"]["type"] == "integer"
    assert "optional" in schema["properties"]["limit"]["description"].lower()
    assert "When to use:" in defs[0].description
    assert "When NOT to use:" in defs[0].description
    assert "Boundaries & constraints:" in defs[0].description
    assert "Examples:" in defs[0].description


def test_static_flat_schema_guard_rejects_violations() -> None:
    class NestedObj(BaseModel):
        a: int = Field(..., description="inner")

    class NestedArgs(ToolArgs):
        nested: NestedObj = Field(..., description="Nested model.")

    class DictArgs(ToolArgs):
        payload: dict[str, Any] = Field(..., description="Free dict.")

    class MissingDescArgs(ToolArgs):
        query: str = Field(...)

    class NonScalarArrayArgs(ToolArgs):
        items: list[dict[str, str]] = Field(..., description="Nested array.")

    class GoodArgs(ToolArgs):
        query: str = Field(..., description="Valid query.")

    def _make_tool(tname: str, model: type[Any], spec: ToolPromptSpec | None = None) -> AgentTool[Any]:
        class _DynTool(AgentTool[Any]):
            name = tname
            args_model = model
            prompt_spec = spec or _sample_spec()

            async def execute(self, args: Any, ctx: ToolContext) -> ToolExecutionOutput:
                return ToolExecutionOutput(output="ok")

        return _DynTool()

    registry = ToolRegistry()

    with pytest.raises(SchemaGuardError, match="Invalid tool name"):
        registry.register(_make_tool("BadName", GoodArgs))

    with pytest.raises(SchemaGuardError, match=r"\$defs|\$ref"):
        registry.register(_make_tool("nested_tool", NestedArgs))

    with pytest.raises(SchemaGuardError, match="flat"):
        registry.register(_make_tool("dict_tool", DictArgs))

    with pytest.raises(SchemaGuardError, match="description"):
        registry.register(_make_tool("missing_desc", MissingDescArgs))

    with pytest.raises(SchemaGuardError, match="scalar"):
        registry.register(_make_tool("nested_array", NonScalarArrayArgs))

    empty_spec = ToolPromptSpec(
        summary="",
        when_to_use=["x"],
        when_not_to_use=["y"],
        boundaries=["z"],
        examples=[("ex", {"query": "a"})],
    )
    with pytest.raises(SchemaGuardError, match="summary"):
        registry.register(_make_tool("empty_spec", GoodArgs, spec=empty_spec))

    # Duplicate registration fails
    registry.register(CalculatorTool())
    with pytest.raises(SchemaGuardError, match="Duplicate"):
        registry.register(CalculatorTool())


def test_validate_call_cleans_pydantic_errors_into_self_healing_hints() -> None:
    class ParamToolArgs(ToolArgs):
        city: str = Field(..., min_length=2, description="City name.")
        day: Literal["today", "tomorrow"] = Field(..., description="Day selector.")
        top_k: int = Field(default=3, ge=1, le=5, description="Result count.")

    class ParamTool(AgentTool[ParamToolArgs]):
        name = "param_tool"
        args_model = ParamToolArgs
        prompt_spec = _sample_spec()

        async def execute(self, args: ParamToolArgs, ctx: ToolContext) -> ToolExecutionOutput:
            return ToolExecutionOutput(output="ok")

    registry = ToolRegistry()
    tool = ParamTool()
    registry.register(tool)

    # 1. Malformed JSON
    _, err_json = registry.validate_call(
        tool,
        ToolCall(id="c1", name="param_tool", arguments=None, raw_arguments="{bad", parse_error="Expecting key"),
    )
    assert err_json is not None
    assert err_json.error_code == "INVALID_JSON"
    assert "city" in (err_json.hint or "")

    # 2. Extra unknown field + missing required field
    _, err_extra = registry.validate_call(
        tool,
        ToolCall(id="c2", name="param_tool", arguments={"city": "Tokyo", "unknown": 1}),
    )
    assert err_extra is not None
    assert err_extra.error_code == "INVALID_ARGUMENTS"
    assert "pydantic.dev" not in (err_extra.error or "")
    assert "pydantic.dev" not in (err_extra.hint or "")
    assert "day" in (err_extra.error or "")
    assert "unknown" in (err_extra.error or "")
    assert "city, day, top_k" in (err_extra.hint or "")

    # 3. Literal + numeric range violation
    _, err_bounds = registry.validate_call(
        tool,
        ToolCall(id="c3", name="param_tool", arguments={"city": "NY", "day": "next_week", "top_k": 99}),
    )
    assert err_bounds is not None
    assert "today" in (err_bounds.hint or "")
    assert "tomorrow" in (err_bounds.hint or "")
    assert "le=5" in (err_bounds.hint or "")
