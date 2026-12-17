"""Comprehensive offline tests for Slice 11: between-turn 75% structured compaction & 50% fallback."""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path

import pytest

from smallest_agent.config import load_config
from smallest_agent.driver import chat
from smallest_agent.harness import AgentHarness
from smallest_agent.llm.base import ProviderError
from smallest_agent.llm.fake_adapter import FakeAdapter
from smallest_agent.llm.openai_adapter import OpenAIAdapter
from smallest_agent.session import (
    REQUIRED_COMPACTION_HEADINGS,
    ContextConfig,
    SessionStore,
    WindowContextBuilder,
    estimate_calibrated_tokens,
    estimate_context_tokens,
    estimate_text_tokens,
    extract_deterministic_facts,
)
from smallest_agent.tools import build_default_registry
from smallest_agent.types import (
    AssistantDone,
    AssistantMessage,
    CompactionEntry,
    ContextCompactedEvent,
    DeterministicFacts,
    LLMRequest,
    MessageEntry,
    TokenUsage,
    ToolCall,
    ToolMessage,
    TurnEndEvent,
    UserMessage,
    validate_protocol_sequence,
)


def _valid_summary(note: str = "Initial checkpoint.") -> str:
    return (
        "## Goal & Constraints\n"
        f"- {note}\n\n"
        "## Decisions & State Evolution\n"
        "- Plan A -> Plan B (reason: cleaner interface).\n\n"
        "## Completed Work\n"
        "- Verified earlier steps.\n\n"
        "## Active Context & Open Items\n"
        "- Continue pending tasks."
    )


class _ScriptedRunner:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.requests: list[LLMRequest] = []

    async def compact(self, req: LLMRequest) -> str:
        self.requests.append(req)
        result = self._handler(req)
        if asyncio.iscoroutine(result):
            return await result
        return result


def test_cjk_vs_ascii_estimation_and_usage_calibration() -> None:
    ascii_100 = "a" * 100
    cjk_100 = "中" * 100
    assert estimate_text_tokens(cjk_100) > estimate_text_tokens(ascii_100)
    assert estimate_text_tokens("") == 0

    tools = build_default_registry().definitions()
    msgs = [UserMessage(content="Hello"), AssistantMessage(content="World")]
    cold_tokens = estimate_context_tokens("System", tools, msgs)
    assert cold_tokens > estimate_context_tokens("System", [], msgs)

    calibrated = estimate_calibrated_tokens(
        "System",
        tools,
        msgs,
        latest_usage=TokenUsage(prompt_tokens=900, completion_tokens=100, total_tokens=1000),
        subsequent_messages=[UserMessage(content="Follow-up")],
    )
    assert calibrated > 1000
    assert calibrated < 1100

    # Falls back to deterministic estimation when usage is None or zero.
    assert (
        estimate_calibrated_tokens("System", tools, msgs, latest_usage=None) == cold_tokens
    )
    assert (
        estimate_calibrated_tokens("System", tools, msgs, latest_usage=TokenUsage())
        == cold_tokens
    )


async def test_between_turn_75_percent_trigger_and_no_pre_turn_compaction(tmp_path: Path) -> None:
    cfg = load_config(
        openai_api_key="sk-test",
        context_window_tokens=8000,
        compaction_trigger_ratio=0.75,
        compaction_low_watermark_ratio=0.50,
        compaction_protected_turns=2,
    )
    adapter = FakeAdapter(
        steps=[
            # Turn 1: 5999 tokens (< 6000) -> no compaction
            AssistantDone(
                text="Reply 1",
                finish_reason="stop",
                usage=TokenUsage(prompt_tokens=5900, completion_tokens=99, total_tokens=5999),
            ),
            # Turn 2: 6000 tokens (== 75% threshold) -> triggers compaction right after turn 2
            AssistantDone(
                text="Reply 2",
                finish_reason="stop",
                usage=TokenUsage(prompt_tokens=5900, completion_tokens=100, total_tokens=6000),
            ),
            # Compaction call
            AssistantDone(text=_valid_summary("Triggered at 6000"), finish_reason="stop"),
            # Turn 3
            AssistantDone(
                text="Reply 3",
                finish_reason="stop",
                usage=TokenUsage(prompt_tokens=3000, completion_tokens=20, total_tokens=3020),
            ),
        ]
    )
    harness = AgentHarness(tmp_path, adapter, config=cfg, system_prompt="Sys")

    res1, ev1 = await harness.run_turn("s_75", "U1")
    assert res1.status == "completed"
    assert not any(isinstance(e, ContextCompactedEvent) for e in ev1)
    assert not any(isinstance(e, CompactionEntry) for e in harness.get_entries("s_75"))

    # Even if window builder's build() is called directly when est >= 75%, build() never compacts.
    builder = WindowContextBuilder(
        ContextConfig(
            context_window_tokens=8000,
            compaction_trigger_ratio=0.75,
            compaction_low_watermark_ratio=0.50,
        )
    )
    snap_before = builder.build(
        "s_75",
        "Check",
        base_system_prompt="Sys",
        store=harness.store,
        latest_usage=TokenUsage(prompt_tokens=5950, completion_tokens=60, total_tokens=6010),
    )
    assert snap_before.pending_entries == []
    assert snap_before.estimated_tokens >= 6000
    assert snap_before.usage_ratio >= 0.75

    # Turn 2 hits 6000 -> compaction runs between turns before TurnEndEvent.
    res2, ev2 = await harness.run_turn("s_75", "U2")
    assert res2.status == "completed"
    ev_types = [e.type for e in ev2]
    assert "context_compacted" in ev_types
    assert ev_types.index("context_compacted") < ev_types.index("turn_end")
    assert isinstance(ev2[-1], TurnEndEvent)

    compactions = [e for e in harness.get_entries("s_75") if isinstance(e, CompactionEntry)]
    assert len(compactions) == 1
    assert compactions[0].mode == "structured"
    assert compactions[0].tokens_before == 6000
    assert compactions[0].revision == 1

    # Turn 3 runs cleanly with compacted window.
    res3, ev3 = await harness.run_turn("s_75", "U3")
    assert res3.status == "completed"
    assert not any(isinstance(e, ContextCompactedEvent) for e in ev3)


async def test_exact_prefix_cache_match_for_revision_1_and_revision_2(tmp_path: Path) -> None:
    cfg = load_config(
        openai_api_key="sk-test",
        context_window_tokens=8000,
        compaction_trigger_ratio=0.75,
        compaction_low_watermark_ratio=0.50,
        compaction_protected_turns=2,
    )
    oa = OpenAIAdapter(settings=cfg)

    tc1 = ToolCall(
        id="tc_calc_1",
        name="calculator",
        arguments={"expression": "2 + 3"},
        raw_arguments='{"expression":"2 + 3"}',
    )
    tc2 = ToolCall(
        id="tc_calc_2",
        name="calculator",
        arguments={"expression": "4 * 5"},
        raw_arguments='{"expression":"4 * 5"}',
    )

    normal_turn_requests: list[LLMRequest] = []
    compaction_requests: list[LLMRequest] = []

    def _dispatch(req: LLMRequest) -> AssistantDone:
        last = req.messages[-1]
        if isinstance(last, UserMessage) and "## Goal & Constraints" in last.content:
            compaction_requests.append(req)
            if len(compaction_requests) == 1:
                return AssistantDone(text=_valid_summary("Rev 1 baseline"), finish_reason="stop")
            return AssistantDone(
                text=_valid_summary("Rev 2 incremental: Plan B -> Plan C"),
                finish_reason="stop",
            )
        normal_turn_requests.append(req)
        n = len(normal_turn_requests)
        if n == 1:
            return AssistantDone(text="", tool_calls=[tc1], finish_reason="tool_calls")
        if n == 2:
            return AssistantDone(
                text="T1=5",
                finish_reason="stop",
                usage=TokenUsage(prompt_tokens=2000, completion_tokens=20, total_tokens=2020),
            )
        if n == 3:
            return AssistantDone(
                text="T2 ok",
                finish_reason="stop",
                usage=TokenUsage(prompt_tokens=3000, completion_tokens=20, total_tokens=3020),
            )
        if n == 4:
            # Triggers revision=1 at end of T3 (k=3 > 2, compacts T1, keeps T2 & T3)
            return AssistantDone(
                text="T3 ok",
                finish_reason="stop",
                usage=TokenUsage(prompt_tokens=5980, completion_tokens=50, total_tokens=6030),
            )
        if n == 5:
            return AssistantDone(text="", tool_calls=[tc2], finish_reason="tool_calls")
        if n == 6:
            # Triggers revision=2 at end of T4 (active turns: T2(with C1), T3, T4 -> k=3, compacts T2(with C1), keeps T3 & T4)
            return AssistantDone(
                text="T4=20",
                finish_reason="stop",
                usage=TokenUsage(prompt_tokens=6010, completion_tokens=40, total_tokens=6050),
            )
        return AssistantDone(text="Done", finish_reason="stop")

    adapter = FakeAdapter(steps=[_dispatch for _ in range(12)])
    harness = AgentHarness(tmp_path, adapter, config=cfg, system_prompt="Frozen Sys")

    await harness.run_turn("s_prefix", "Compute 2+3")
    await harness.run_turn("s_prefix", "Turn 2")
    await harness.run_turn("s_prefix", "Turn 3")
    await harness.run_turn("s_prefix", "Compute 4*5")

    assert len(compaction_requests) == 2

    # Revision 1: prefix of compaction request MUST equal prefix of Turn 3's final LLMRequest byte-for-byte.
    turn3_last_req = normal_turn_requests[3]
    rev1_req = compaction_requests[0]
    assert rev1_req.system_prompt == turn3_last_req.system_prompt
    assert rev1_req.tools == turn3_last_req.tools
    prefix_len_1 = len(rev1_req.messages) - 1
    assert rev1_req.messages[:prefix_len_1] == turn3_last_req.messages[:prefix_len_1]
    assert oa.build_tools(rev1_req.tools) == oa.build_tools(turn3_last_req.tools)
    wire_rev1 = oa.build_messages(rev1_req)
    wire_t3 = oa.build_messages(turn3_last_req)
    assert wire_rev1[:-1] == wire_t3[: len(wire_rev1) - 1]
    assert "Conflict evolution" in rev1_req.messages[-1].content

    # Revision 2: prefix starts with C1 merged onto T2's UserMessage, matching Turn 4's last request!
    turn4_last_req = normal_turn_requests[5]
    rev2_req = compaction_requests[1]
    assert rev2_req.system_prompt == turn4_last_req.system_prompt
    assert rev2_req.tools == turn4_last_req.tools
    prefix_len_2 = len(rev2_req.messages) - 1
    assert rev2_req.messages[:prefix_len_2] == turn4_last_req.messages[:prefix_len_2]
    wire_rev2 = oa.build_messages(rev2_req)
    wire_t4 = oa.build_messages(turn4_last_req)
    assert wire_rev2[:-1] == wire_t4[: len(wire_rev2) - 1]
    assert "<compaction_summary>" in wire_rev2[1]["content"]  # index 0 is system
    assert "ADD:" in rev2_req.messages[-1].content
    assert "MODIFY" in rev2_req.messages[-1].content
    assert "DELETE:" in rev2_req.messages[-1].content


async def test_protected_turns_splits_k_gt_2_k_eq_2_k_eq_1_k_eq_0_and_restart(
    tmp_path: Path,
) -> None:
    def _runner_fn(_req: LLMRequest) -> str:
        return _valid_summary("Compact checkpoint")

    runner = _ScriptedRunner(_runner_fn)

    # Case k = 0: skipped cleanly
    store = SessionStore(tmp_path)
    store.create_session("s_k0", system_prompt="Sys")
    builder = WindowContextBuilder(
        ContextConfig(context_window_tokens=1000, compaction_protected_turns=2)
    )
    out_k0 = await builder.compact_window(
        "s_k0", base_system_prompt="Sys", store=store, runner=runner
    )
    assert out_k0.compacted is False

    # Case k = 4 (k > 2): compacts T1 & T2, keeps T3 & T4
    store.create_session("s_k4", system_prompt="Sys")
    t_entries: list[MessageEntry] = []
    for i in range(1, 5):
        t_entries.extend(
            [
                MessageEntry(message=UserMessage(content=f"U{i}")),
                MessageEntry(message=AssistantMessage(content=f"A{i}")),
            ]
        )
    store.append_entries("s_k4", t_entries)
    out_k4 = await builder.compact_window(
        "s_k4",
        base_system_prompt="Sys",
        store=store,
        runner=runner,
        latest_usage=TokenUsage(prompt_tokens=800, completion_tokens=20, total_tokens=820),
    )
    assert out_k4.compacted is True and out_k4.entry is not None
    assert out_k4.entry.compacted_turns == 2
    assert out_k4.entry.compacted_count == 4
    assert out_k4.entry.first_kept_entry_id == t_entries[4].entry_id  # U3
    store.append_entry("s_k4", out_k4.entry)
    snap_k4 = builder.build("s_k4", "U5", base_system_prompt="Sys", store=store)
    assert [m.content for m in snap_k4.history if isinstance(m, UserMessage)][0].endswith("U3")
    assert "<compaction_summary>" in snap_k4.history[0].content  # type: ignore[union-attr]

    # Case k == 2: compacts T1, keeps T2
    store.create_session("s_k2", system_prompt="Sys")
    k2_entries = [
        MessageEntry(message=UserMessage(content="U1")),
        MessageEntry(message=AssistantMessage(content="A1")),
        MessageEntry(message=UserMessage(content="U2")),
        MessageEntry(message=AssistantMessage(content="A2")),
    ]
    store.append_entries("s_k2", k2_entries)
    out_k2 = await builder.compact_window(
        "s_k2",
        base_system_prompt="Sys",
        store=store,
        runner=runner,
        latest_usage=TokenUsage(prompt_tokens=800, completion_tokens=20, total_tokens=820),
    )
    assert out_k2.compacted is True and out_k2.entry is not None
    assert out_k2.entry.compacted_turns == 1
    assert out_k2.entry.first_kept_entry_id == k2_entries[2].entry_id  # U2

    # Case k == 1: compacts T1, first_kept_entry_id == "", merges onto incoming UserMessage on restart
    cfg = load_config(
        openai_api_key="sk-test",
        context_window_tokens=8000,
        compaction_trigger_ratio=0.75,
        compaction_low_watermark_ratio=0.50,
        compaction_protected_turns=2,
    )
    oa = OpenAIAdapter(settings=cfg)
    adapter1 = FakeAdapter(
        steps=[
            AssistantDone(
                text="Huge single turn answer",
                finish_reason="stop",
                usage=TokenUsage(prompt_tokens=5960, completion_tokens=40, total_tokens=6000),
            ),
            AssistantDone(text=_valid_summary("Single-turn checkpoint"), finish_reason="stop"),
        ]
    )
    harness1 = AgentHarness(tmp_path, adapter1, config=cfg, system_prompt="Sys")
    res1, ev1 = await harness1.run_turn("s_k1", "Long turn 1")
    assert res1.status == "completed"
    assert any(isinstance(e, ContextCompactedEvent) for e in ev1)
    comp_k1 = next(e for e in harness1.get_entries("s_k1") if isinstance(e, CompactionEntry))
    assert comp_k1.mode == "structured"
    assert comp_k1.first_kept_entry_id == ""
    assert comp_k1.compacted_turns == 1

    # Restart fresh harness and run Turn 2 & Turn 3; disk U2 stays pure while wire replay matches!
    adapter2 = FakeAdapter(
        steps=[
            AssistantDone(text="Reply 2", finish_reason="stop"),
            AssistantDone(text="Reply 3", finish_reason="stop"),
        ]
    )
    harness2 = AgentHarness(tmp_path, adapter2, config=cfg, system_prompt="Ignored")
    await harness2.run_turn("s_k1", "Turn 2 prompt")
    await harness2.run_turn("s_k1", "Turn 3 prompt")

    wire_t2 = oa.build_messages(adapter2.requests[0])
    wire_t3 = oa.build_messages(adapter2.requests[1])
    assert "<compaction_summary>" in wire_t2[1]["content"]
    assert "Turn 2 prompt" in wire_t2[1]["content"]
    assert wire_t3[: len(wire_t2)] == wire_t2

    user_disk = [
        e.message.content
        for e in harness2.get_chat_history("s_k1", include_compaction=False)
        if isinstance(e, MessageEntry) and isinstance(e.message, UserMessage)
    ]
    assert user_disk == ["Long turn 1", "Turn 2 prompt", "Turn 3 prompt"]


def test_extract_deterministic_facts_lossless_across_tools_and_revisions() -> None:
    entries_rev1 = [
        MessageEntry(
            message=UserMessage(
                content="Check docs/design/context-and-session.md and https://example.com/guide"
            )
        ),
        MessageEntry(
            message=AssistantMessage(
                content="",
                tool_calls=[
                    ToolCall(id="c_list", name="list_docs", arguments={"subdir": "docs"}),
                    ToolCall(
                        id="c_read",
                        name="read_docs",
                        arguments={"path": "docs/design/context-and-session.md"},
                    ),
                    ToolCall(
                        id="c_todo_add",
                        name="todo_add",
                        arguments={"title": "Verify schema"},
                    ),
                    ToolCall(
                        id="c_calc",
                        name="calculator",
                        arguments={"expression": "6 * 7"},
                    ),
                    ToolCall(
                        id="c_weather",
                        name="weather",
                        arguments={"city": "Beijing", "day": "today"},
                    ),
                    ToolCall(
                        id="c_search",
                        name="search",
                        arguments={"query": "pydantic schema"},
                    ),
                ],
            )
        ),
        MessageEntry(
            message=ToolMessage(
                tool_call_id="c_list",
                tool_name="list_docs",
                output="docs/design/context-and-session.md",
                ok=True,
                metadata={"subdir": "docs", "count": 1, "total": 1, "next_cursor": None},
            )
        ),
        MessageEntry(
            message=ToolMessage(
                tool_call_id="c_read",
                tool_name="read_docs",
                output="1: # Title",
                ok=True,
                metadata={
                    "doc_path": "docs/design/context-and-session.md",
                    "start_line": 1,
                    "end_line": 60,
                    "total_lines": 430,
                    "next_cursor": "61:0",
                },
            )
        ),
        MessageEntry(
            message=ToolMessage(
                tool_call_id="c_todo_add",
                tool_name="todo_add",
                output="Added todo todo_1: Verify schema",
                ok=True,
                metadata={"todo_id": "todo_1", "title": "Verify schema", "status": "open"},
            )
        ),
        MessageEntry(
            message=ToolMessage(
                tool_call_id="c_calc",
                tool_name="calculator",
                output="42",
                ok=True,
                metadata={"expression": "6 * 7", "value": 42},
            )
        ),
        MessageEntry(
            message=ToolMessage(
                tool_call_id="c_weather",
                tool_name="weather",
                output="Beijing (today): Sunny, 6°C–18°C",
                ok=True,
                metadata={
                    "city": "Beijing",
                    "day": "today",
                    "condition": "Sunny",
                    "temp_low_c": 6,
                    "temp_high_c": 18,
                },
            )
        ),
        MessageEntry(
            message=ToolMessage(
                tool_call_id="c_search",
                tool_name="search",
                output="[1] Pydantic v2",
                ok=True,
                metadata={"query": "pydantic schema", "doc_ids": ["pydantic-v2", "jsonl-session"]},
            )
        ),
        MessageEntry(
            message=AssistantMessage(content="Checked README.md and updated notes.")
        ),
    ]

    facts1 = extract_deterministic_facts(
        None,
        entries_rev1,
        current_todos=[{"id": "todo_1", "title": "Verify schema", "status": "open"}],
    )
    assert "docs/design/context-and-session.md (lines 1-60 of 430, next_cursor=61:0)" in facts1.files_read
    assert "docs/" in facts1.dirs_listed
    assert "todo_1 [open]: Verify schema" in facts1.todo_refs
    assert "calculator: 6 * 7 = 42" in facts1.tool_facts
    assert any("weather: Beijing (today): Sunny" in x for x in facts1.tool_facts)
    assert "search: pydantic schema -> [pydantic-v2, jsonl-session]" in facts1.tool_facts
    assert "docs/design/context-and-session.md" in facts1.referenced_paths
    assert "https://example.com/guide" in facts1.referenced_paths
    assert "README.md" in facts1.referenced_paths

    # Revision 2 completes todo_1 and reads lines 61-120; prior facts remain lossless and state evolves open -> done!
    entries_rev2 = [
        MessageEntry(
            message=AssistantMessage(
                content="",
                tool_calls=[
                    ToolCall(id="c_todo_done", name="todo_complete", arguments={"todo_id": "todo_1"}),
                    ToolCall(
                        id="c_read_2",
                        name="read_docs",
                        arguments={"path": "docs/design/context-and-session.md", "cursor": "61:0"},
                    ),
                ],
            )
        ),
        MessageEntry(
            message=ToolMessage(
                tool_call_id="c_todo_done",
                tool_name="todo_complete",
                output="Completed todo todo_1: Verify schema",
                ok=True,
                metadata={"todo_id": "todo_1", "status": "done"},
            )
        ),
        MessageEntry(
            message=ToolMessage(
                tool_call_id="c_read_2",
                tool_name="read_docs",
                output="61: ## Next",
                ok=True,
                metadata={
                    "doc_path": "docs/design/context-and-session.md",
                    "start_line": 61,
                    "end_line": 120,
                    "total_lines": 430,
                    "next_cursor": None,
                },
            )
        ),
    ]
    facts2 = extract_deterministic_facts(
        facts1,
        entries_rev2,
        current_todos=[{"id": "todo_1", "title": "Verify schema", "status": "done"}],
    )
    assert len(facts2.files_read) == 2
    assert "todo_1 [open -> done]: Verify schema" in facts2.todo_refs
    assert "calculator: 6 * 7 = 42" in facts2.tool_facts
    assert "https://example.com/guide" in facts2.referenced_paths


@pytest.mark.parametrize(
    ("failure_kind", "expected_reason_substr"),
    [
        ("error", "Upstream boom"),
        ("timeout", "timed out"),
        ("empty", "empty"),
        ("missing_headings", "missing required headings"),
        ("insufficient_reduction", "insufficient token reduction"),
    ],
)
async def test_compaction_failure_falls_back_to_sliding_window_low_watermark(
    tmp_path: Path,
    failure_kind: str,
    expected_reason_substr: str,
) -> None:
    store = SessionStore(tmp_path)
    sid = f"s_sw_{failure_kind}"
    store.create_session(session_id=sid, system_prompt="Sys")

    # Populate 4 turns with tool pairs (~500 tokens total in a 400-token window -> trigger=300, low=200).
    for i in range(1, 5):
        tc = ToolCall(
            id=f"tc_{i}",
            name="calculator",
            arguments={"expression": f"{i} + {i}"},
            raw_arguments=f'{{"expression":"{i} + {i}"}}',
        )
        store.append_entries(
            sid,
            [
                MessageEntry(message=UserMessage(content=f"Turn {i} prompt " + ("X" * 160))),
                MessageEntry(message=AssistantMessage(content="", tool_calls=[tc])),
                MessageEntry(
                    message=ToolMessage(
                        tool_call_id=f"tc_{i}",
                        tool_name="calculator",
                        output=str(i + i),
                        ok=True,
                        metadata={"expression": f"{i} + {i}", "value": i + i},
                    )
                ),
                MessageEntry(message=AssistantMessage(content=f"Turn {i} reply " + ("Y" * 160))),
            ],
        )

    builder = WindowContextBuilder(
        ContextConfig(
            context_window_tokens=400,
            compaction_trigger_ratio=0.75,
            compaction_low_watermark_ratio=0.50,
            compaction_protected_turns=2,
            compaction_timeout_s=0.05,
        )
    )

    async def _fail_handler(_req: LLMRequest) -> str:
        if failure_kind == "error":
            raise ProviderError("UPSTREAM_FAIL", "Upstream boom", retryable=False)
        if failure_kind == "timeout":
            await asyncio.sleep(0.2)
            return _valid_summary()
        if failure_kind == "empty":
            return "   \n  "
        if failure_kind == "missing_headings":
            return "## Goal & Constraints\nOnly one heading."
        if failure_kind == "insufficient_reduction":
            return _valid_summary("Bloated " + ("Z" * 2000))
        raise AssertionError(failure_kind)

    runner = _ScriptedRunner(_fail_handler)
    outcome = await builder.maybe_compact_after_turn(
        sid,
        base_system_prompt="Sys",
        store=store,
        runner=runner,
    )
    assert outcome.compacted is True
    assert outcome.entry is not None
    assert outcome.event is not None
    assert outcome.entry.mode == "sliding_window"
    assert outcome.entry.trigger == "threshold"
    assert outcome.entry.fallback_reason is not None
    assert expected_reason_substr in outcome.entry.fallback_reason
    assert outcome.entry.tokens_after <= int(400 * 0.50)
    assert outcome.event.mode == "sliding_window"
    assert outcome.event.tokens_after == outcome.entry.tokens_after
    assert len(outcome.entry.deterministic_facts.tool_facts) >= 1

    store.append_entry(sid, outcome.entry)

    # Next turn gets [Context Sliding Window] <system-reminder> and valid protocol sequence.
    snap_next = builder.build(sid, "Continue", base_system_prompt="Sys", store=store)
    validate_protocol_sequence(snap_next.history)
    assert any("[Context Sliding Window]" in r for r in snap_next.user_reminders)

    # Once a subsequent turn message is persisted after CompactionEntry, reminder does not spam again.
    store.append_entry(sid, MessageEntry(message=UserMessage(content="Continue", reminders=snap_next.user_reminders)))
    store.append_entry(sid, MessageEntry(message=AssistantMessage(content="Acknowledged")))
    snap_after = builder.build(sid, "Next", base_system_prompt="Sys", store=store)
    assert not any("[Context Sliding Window]" in r for r in snap_after.user_reminders)


async def test_compact_window_can_disable_sliding_window_fallback_for_overflow_caller(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path)
    store.create_session("s_no_sw", system_prompt="Sys")
    store.append_entries(
        "s_no_sw",
        [
            MessageEntry(message=UserMessage(content="U1 " + ("A" * 400))),
            MessageEntry(message=AssistantMessage(content="A1 " + ("B" * 400))),
        ],
    )
    builder = WindowContextBuilder(
        ContextConfig(
            context_window_tokens=400,
            compaction_trigger_ratio=0.75,
            compaction_low_watermark_ratio=0.50,
            compaction_protected_turns=2,
        )
    )

    def _bad_summary(_req: LLMRequest) -> str:
        return "not structured"

    outcome = await builder.compact_window(
        "s_no_sw",
        base_system_prompt="Sys",
        store=store,
        runner=_ScriptedRunner(_bad_summary),
        trigger="context_overflow",
        allow_sliding_window_fallback=False,
    )
    assert outcome.compacted is False
    assert outcome.entry is None
    assert outcome.error_reason is not None


def test_session_layer_has_zero_upward_imports() -> None:
    session_dir = Path(__file__).resolve().parents[1] / "src" / "smallest_agent" / "session"
    forbidden = (
        "smallest_agent.llm",
        "smallest_agent.tools",
        "smallest_agent.runtime",
        "smallest_agent.harness",
        "smallest_agent.ui",
    )
    for py_file in sorted(session_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden), (
                        f"{py_file.name} must not import {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden), (
                    f"{py_file.name} must not import {node.module}"
                )


async def test_interrupted_turn_skips_between_turn_compaction(tmp_path: Path) -> None:
    cfg = load_config(
        openai_api_key="sk-test",
        context_window_tokens=1000,
        compaction_trigger_ratio=0.75,
        compaction_low_watermark_ratio=0.50,
        compaction_protected_turns=2,
    )
    compaction_calls = 0

    class _CountingRunner:
        async def compact(self, _req: LLMRequest) -> str:
            nonlocal compaction_calls
            compaction_calls += 1
            return _valid_summary("Should not run")

    from smallest_agent.types import TextDelta

    async def _slow_stream(_req: LLMRequest):  # type: ignore[no-untyped-def]
        yield TextDelta(delta="Partial answer before cancel...")
        await asyncio.sleep(0.5)
        yield AssistantDone(
            text="Never reached",
            finish_reason="stop",
            usage=TokenUsage(prompt_tokens=900, completion_tokens=20, total_tokens=920),
        )

    class _SlowAdapter:
        def stream(self, req: LLMRequest):  # type: ignore[no-untyped-def]
            return _slow_stream(req)

    store = SessionStore(tmp_path)
    store.create_session("s_int", system_prompt="Sys")
    store.append_entries(
        "s_int",
        [
            MessageEntry(message=UserMessage(content="U1 " + ("A" * 1600))),
            MessageEntry(message=AssistantMessage(content="A1 " + ("B" * 1600))),
        ],
    )
    harness = AgentHarness(
        tmp_path,
        _SlowAdapter(),  # type: ignore[arg-type]
        config=cfg,
        store=store,
        compaction_runner=_CountingRunner(),
    )
    stream = chat(harness, "s_int", "Trigger interrupt at >= 75%")
    events = []
    async for ev in stream:
        events.append(ev)
        if ev.type == "text_delta":
            stream.cancel("用户中断")

    assert stream.result is not None
    assert stream.result.status == "interrupted"
    assert compaction_calls == 0
    assert not any(isinstance(e, ContextCompactedEvent) for e in events)
    assert not any(isinstance(e, CompactionEntry) for e in harness.get_entries("s_int"))


def test_extract_deterministic_facts_preserves_chronological_todo_order_across_revisions() -> None:
    # Rev 1 compacts T1 before T2/T3 (where todo_1 was added and completed) are compacted.
    rev1_entries = [
        MessageEntry(message=UserMessage(content="General question in T1")),
        MessageEntry(message=AssistantMessage(content="General answer in T1")),
    ]
    current_todos = [{"id": "todo_1", "title": "Fix bug", "status": "done"}]
    facts1 = extract_deterministic_facts(None, rev1_entries, current_todos=current_todos)
    assert facts1.todo_refs == []

    # Rev 2 compacts T2 (todo_add -> open) and reconciles against current_todos (done).
    rev2_entries = [
        MessageEntry(
            message=ToolMessage(
                tool_call_id="c_add",
                tool_name="todo_add",
                output="Added todo todo_1: Fix bug",
                ok=True,
                metadata={"todo_id": "todo_1", "title": "Fix bug", "status": "open"},
            )
        )
    ]
    facts2 = extract_deterministic_facts(facts1, rev2_entries, current_todos=current_todos)
    assert facts2.todo_refs == ["todo_1 [open -> done]: Fix bug"]


async def test_k1_compaction_next_turn_keeps_turn_result_user_message_pure(tmp_path: Path) -> None:
    cfg = load_config(
        openai_api_key="sk-test",
        context_window_tokens=8000,
        compaction_trigger_ratio=0.75,
        compaction_low_watermark_ratio=0.50,
        compaction_protected_turns=2,
    )
    adapter = FakeAdapter(
        steps=[
            AssistantDone(
                text="Huge turn 1",
                finish_reason="stop",
                usage=TokenUsage(prompt_tokens=5960, completion_tokens=40, total_tokens=6000),
            ),
            AssistantDone(text=_valid_summary("Single-turn checkpoint"), finish_reason="stop"),
            AssistantDone(text="Clean reply 2", finish_reason="stop"),
        ]
    )
    harness = AgentHarness(tmp_path, adapter, config=cfg, system_prompt="Sys")
    res1, _ = await harness.run_turn("s_k1_pure", "Turn 1")
    assert res1.status == "completed"

    res2, _ = await harness.run_turn("s_k1_pure", "Turn 2 pure input")
    assert res2.status == "completed"
    assert isinstance(res2.new_messages[0], UserMessage)
    assert res2.new_messages[0].content == "Turn 2 pure input"
    assert "<compaction_summary>" not in res2.new_messages[0].content
    # Wire request still carried the merged compaction summary!
    assert "<compaction_summary>" in adapter.requests[-1].messages[0].content  # type: ignore[union-attr]
