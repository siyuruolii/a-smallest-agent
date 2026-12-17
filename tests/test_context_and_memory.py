"""Offline tests for Slice 6: WindowContextBuilder, pruning, compaction, and memory."""

from __future__ import annotations

import ast
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from pathlib import Path

from smallest_agent.config import load_config
from smallest_agent.harness import AgentHarness, ContextSnapshot
from smallest_agent.llm.fake_adapter import FakeAdapter
from smallest_agent.llm.openai_adapter import OpenAIAdapter
from smallest_agent.session import (
    ContextConfig,
    LightweightMemoryManager,
    SessionStore,
    WindowContextBuilder,
)
from smallest_agent.types import (
    AssistantDone,
    AssistantEvent,
    AssistantMessage,
    CompactionEntry,
    ContextCompactedEvent,
    LLMRequest,
    MemoryItem,
    MessageEntry,
    SessionHeaderEntry,
    TokenUsage,
    ToolCall,
    ToolMessage,
    ToolResult,
    TurnResult,
    UserMessage,
    validate_protocol_sequence,
)


def test_tool_message_metadata_copy_and_backwards_compat() -> None:
    plain = ToolMessage(tool_call_id="c0", tool_name="calculator", output="4")
    assert plain.metadata == {}
    assert plain.pruned is False

    result = ToolResult(
        tool_call_id="c1",
        tool_name="todo_add",
        ok=True,
        output="Added todo todo_1: Inspect docs",
        metadata={"todo_id": "todo_1", "title": "Inspect docs", "status": "open"},
    )
    msg = ToolMessage.from_result(result)
    assert msg.metadata == {"todo_id": "todo_1", "title": "Inspect docs", "status": "open"}
    assert msg.to_llm_content() == "Added todo todo_1: Inspect docs"


async def test_multiturn_compaction_folding_and_fixed_slot_ordering(tmp_path: Path) -> None:
    def _scripted_step(req: LLMRequest) -> AssistantDone:
        last = req.messages[-1]
        if isinstance(last, UserMessage) and "## Goal & Constraints" in last.content:
            return AssistantDone(
                text=(
                    "## Goal & Constraints\nKeep answers concise.\n\n"
                    "## Decisions & State Evolution\n- Initial preference captured.\n\n"
                    "## Completed Work\n- Answered earlier turns.\n\n"
                    "## Active Context & Open Items\n- Continue confirming progress."
                ),
                finish_reason="stop",
                usage=TokenUsage(prompt_tokens=100, completion_tokens=40, total_tokens=140),
            )
        turn_no = sum(1 for m in req.messages if isinstance(m, UserMessage))
        prompt_tokens = 6100 if turn_no >= 4 else 2000
        return AssistantDone(
            text=f"第 {turn_no} 轮回复：已记录核心要点。",
            finish_reason="stop",
            usage=TokenUsage(prompt_tokens=prompt_tokens, completion_tokens=30, total_tokens=prompt_tokens + 30),
        )

    adapter = FakeAdapter(steps=[_scripted_step for _ in range(25)])
    builder = WindowContextBuilder(
        ContextConfig(
            context_window_tokens=8000,
            compaction_trigger_ratio=0.75,
            compaction_low_watermark_ratio=0.50,
            compaction_protected_turns=2,
        )
    )
    harness = AgentHarness(
        tmp_path,
        adapter,
        system_prompt="Base System Prompt",
        context_builder=builder,
    )

    res1, _ = await harness.run_turn("s_compact", "记住：以后回答我都要简明扼要，不要废话。")
    assert res1.status == "completed"

    compaction_events_seen: list[ContextCompactedEvent] = []
    for turn_idx in range(2, 10):
        prompt = (
            "第 9 个问题：请用简明扼要的方式确认进度 9"
            if turn_idx == 9
            else f"第 {turn_idx} 个问题：请确认进度 {turn_idx}"
        )
        res, events = await harness.run_turn("s_compact", prompt)
        assert res.status == "completed"
        compaction_events_seen.extend(
            ev for ev in events if isinstance(ev, ContextCompactedEvent)
        )

    entries = harness.get_entries("s_compact")
    compactions = [e for e in entries if isinstance(e, CompactionEntry)]
    memories = harness.get_memories("s_compact")
    message_entries = [e for e in entries if isinstance(e, MessageEntry)]

    # Between-turn compaction occurred multiple times (revision=1 then incremental revision>=2).
    assert len(compactions) >= 2
    assert compactions[0].revision == 1
    assert compactions[1].revision == 2
    assert len(compaction_events_seen) == len(compactions)
    assert len(memories) >= 1
    assert memories[0].source == "user_input"
    assert memories[0].timestamp.tzinfo is not None

    # Old entries remain completely intact in session.jsonl (append-only: 9 user + 9 assistant = 18).
    assert len(message_entries) == 18
    validate_protocol_sequence([e.message for e in message_entries])

    # Inspect the final normal turn LLMRequest for frozen system_prompt & append-only compaction/reminder layout.
    final_turn_req = adapter.requests[-1]
    validate_protocol_sequence(final_turn_req.messages)
    assert final_turn_req.system_prompt == "Base System Prompt"
    assert "## Memory" not in final_turn_req.system_prompt
    assert "## Conversation Summary" not in final_turn_req.system_prompt

    user_msgs_in_window = [m for m in final_turn_req.messages if isinstance(m, UserMessage)]
    assert user_msgs_in_window[-1].content.startswith("第 9 个问题")

    # Compaction summary is merged onto the first kept UserMessage in memory only.
    first_kept_content = user_msgs_in_window[0].to_llm_content()
    assert "<compaction_summary>" in first_kept_content
    assert "## Goal & Constraints" in first_kept_content

    # Recalled memory is injected via <system-reminder> on the incoming UserMessage.
    active_user_wire = user_msgs_in_window[-1].to_llm_content()
    assert "<system-reminder>" in active_user_wire
    assert f"[Memory] [{memories[0].source} | " in active_user_wire
    assert "记住：以后回答我都要简明扼要" in active_user_wire

    # Disk MessageEntries remain completely untouched (no <compaction_summary> written to history).
    for entry in message_entries:
        if isinstance(entry.message, UserMessage):
            assert "<compaction_summary>" not in entry.message.content


async def test_compaction_triggers_on_token_threshold_and_keeps_atomic_pairs(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.create_session(session_id="s_tokens", title="Token Budget")

    # 4 turns with tool calls: exceeds 75% of a 600-token window (trigger=450).
    for idx in range(1, 5):
        tc = ToolCall(
            id=f"tc_{idx}",
            name="search",
            arguments={"query": f"topic {idx}"},
            raw_arguments=f'{{"query":"topic {idx}"}}',
        )
        store.append_entries(
            "s_tokens",
            [
                MessageEntry(message=UserMessage(content=f"Turn {idx} question " + ("A" * 160))),
                MessageEntry(message=AssistantMessage(content="", tool_calls=[tc])),
                MessageEntry(
                    message=ToolMessage(
                        tool_call_id=f"tc_{idx}",
                        tool_name="search",
                        output=f"Result {idx} " + ("B" * 160),
                        ok=True,
                        metadata={"query": f"topic {idx}", "doc_ids": [f"doc_{idx}"]},
                    )
                ),
                MessageEntry(message=AssistantMessage(content=f"Turn {idx} answer " + ("C" * 160))),
            ],
        )

    builder = WindowContextBuilder(
        ContextConfig(
            context_window_tokens=600,
            compaction_trigger_ratio=0.75,
            compaction_low_watermark_ratio=0.50,
            compaction_protected_turns=2,
        )
    )
    # Turn-start build() must NOT run LLM compaction or emit pending CompactionEntry.
    snapshot = builder.build(
        "s_tokens",
        "Next question",
        base_system_prompt="SYS",
        store=store,
    )
    assert isinstance(snapshot, ContextSnapshot)
    assert snapshot.pending_entries == []
    assert snapshot.estimated_tokens >= 450
    assert snapshot.usage_ratio >= 0.75

    class _FakeCompactionRunner:
        async def compact(self, req: LLMRequest) -> str:
            return (
                "## Goal & Constraints\nFind topics.\n\n"
                "## Decisions & State Evolution\n- Topic 1 checked.\n\n"
                "## Completed Work\n- Ran search.\n\n"
                "## Active Context & Open Items\n- Continue."
            )

    outcome = await builder.maybe_compact_after_turn(
        "s_tokens",
        base_system_prompt="SYS",
        store=store,
        runner=_FakeCompactionRunner(),
    )
    assert outcome.compacted is True
    assert outcome.entry is not None
    assert outcome.entry.mode == "structured"
    assert outcome.entry.compacted_turns == 2  # k=4, protected=2 -> compacts Turns 1 & 2, keeps Turns 3 & 4
    assert outcome.entry.compacted_count == 8
    assert "search: topic 1 -> [doc_1]" in outcome.entry.deterministic_facts.tool_facts
    assert "search: topic 2 -> [doc_2]" in outcome.entry.deterministic_facts.tool_facts
    store.append_entry("s_tokens", outcome.entry)

    rebuilt_snapshot = builder.build(
        "s_tokens",
        "Next question",
        base_system_prompt="SYS",
        store=store,
    )
    validate_protocol_sequence(rebuilt_snapshot.history)
    # Kept Turns 3 and 4 (8 messages), never split mid tool-call pair.
    assert [m.role for m in rebuilt_snapshot.history] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert "<compaction_summary>" in rebuilt_snapshot.history[0].content  # type: ignore[union-attr]
    assert "<deterministic_facts>" in rebuilt_snapshot.history[0].content  # type: ignore[union-attr]


async def test_tool_pruning_preserves_anchors_for_followup_6_plus_turns_later(
    tmp_path: Path,
) -> None:
    # Create a large workspace doc for read_docs to return a verbose body.
    doc_file = tmp_path / "docs" / "architecture.md"
    doc_file.parent.mkdir(parents=True, exist_ok=True)
    doc_lines = [f"Line {i}: architecture detail for module_{i} " + ("x" * 20) for i in range(1, 35)]
    doc_file.write_text("\n".join(doc_lines), encoding="utf-8")

    class _AnchorFollowupAdapter:
        def __init__(self) -> None:
            self.requests: list[LLMRequest] = []
            self.turn_counter = 0

        async def stream(self, req: LLMRequest) -> AsyncIterator[AssistantEvent]:
            self.requests.append(req)
            last_msg = req.messages[-1]

            if isinstance(last_msg, UserMessage) and "Read architecture and add todo" in last_msg.content:
                self.turn_counter = 1
                yield AssistantDone(
                    text="",
                    tool_calls=[
                        ToolCall(
                            id="call_read_1",
                            name="read_docs",
                            arguments={"path": "docs/architecture.md", "start_line": 1, "max_lines": 30},
                            raw_arguments='{"path":"docs/architecture.md","start_line":1,"max_lines":30}',
                        ),
                        ToolCall(
                            id="call_todo_1",
                            name="todo_add",
                            arguments={"title": "Audit architecture doc section " + ("Z" * 160)},
                            raw_arguments="{}",
                        ),
                    ],
                    finish_reason="tool_calls",
                )
                return

            if isinstance(last_msg, ToolMessage) and self.turn_counter == 1:
                yield AssistantDone(
                    text="Read docs/architecture.md and created todo_1.",
                    finish_reason="stop",
                )
                return

            if isinstance(last_msg, UserMessage) and "Complete the early architecture todo" in last_msg.content:
                self.turn_counter = 8
                # Historical ToolMessages remain append-only and unmutated (pruned=False) for prefix-cache invariance.
                tool_msgs = [m for m in req.messages if isinstance(m, ToolMessage)]
                assert len(tool_msgs) == 2
                assert all(m.pruned is False for m in tool_msgs)
                read_tool_msg, todo_tool_msg = tool_msgs
                assert "docs/architecture.md" in read_tool_msg.output
                assert "Line 25: architecture detail" in read_tool_msg.output
                assert read_tool_msg.metadata["doc_path"] == "docs/architecture.md"
                assert "todo_1" in todo_tool_msg.output
                assert todo_tool_msg.metadata["todo_id"] == "todo_1"

                yield AssistantDone(
                    text="",
                    tool_calls=[
                        ToolCall(
                            id="call_complete_1",
                            name="todo_complete",
                            arguments={"todo_id": todo_tool_msg.metadata["todo_id"]},
                            raw_arguments='{"todo_id":"todo_1"}',
                        )
                    ],
                    finish_reason="tool_calls",
                )
                return

            if isinstance(last_msg, ToolMessage) and self.turn_counter == 8:
                yield AssistantDone(
                    text=f"Completed early todo via anchor: {last_msg.output}",
                    finish_reason="stop",
                )
                return

            yield AssistantDone(text="Intermediate acknowledgement.", finish_reason="stop")

    adapter = _AnchorFollowupAdapter()
    builder = WindowContextBuilder(ContextConfig())
    harness = AgentHarness(tmp_path, adapter, context_builder=builder)

    res1, _ = await harness.run_turn("s_prune", "Read architecture and add todo")
    assert res1.status == "completed"

    # 6 intermediate turns so Turn 1 falls well beyond keep_recent_full_tool_turns=3.
    for i in range(2, 8):
        r, _ = await harness.run_turn("s_prune", f"Filler question {i}")
        assert r.status == "completed"

    res8, _ = await harness.run_turn("s_prune", "Complete the early architecture todo")
    assert res8.status == "completed"
    assert "todo_1" in res8.final_answer

    # Disk entries remain unpruned with original full output.
    disk_tool_entries = [
        e.message
        for e in harness.get_entries("s_prune")
        if isinstance(e, MessageEntry) and isinstance(e.message, ToolMessage)
    ]
    assert len(disk_tool_entries) == 3
    assert all(m.pruned is False for m in disk_tool_entries)
    assert "Line 25: architecture detail" in disk_tool_entries[0].output


async def test_restart_reconstruction_memory_dedup_and_chat_history_filtering(
    tmp_path: Path,
) -> None:
    doc_path = tmp_path / "notes.md"
    doc_path.write_text("line one\nline two\n", encoding="utf-8")

    adapter_1 = FakeAdapter(
        steps=[
            AssistantDone(
                text="",
                tool_calls=[
                    ToolCall(
                        id="c_read",
                        name="read_docs",
                        arguments={"path": "notes.md", "start_line": 1, "max_lines": 10},
                        raw_arguments='{"path":"notes.md"}',
                    )
                ],
                finish_reason="tool_calls",
            ),
            AssistantDone(text="已阅读 notes.md。", finish_reason="stop"),
            AssistantDone(text="好的，以后会使用中文简洁回答。", finish_reason="stop"),
        ]
    )
    harness_1 = AgentHarness(tmp_path, adapter_1, system_prompt="Base Prompt")
    await harness_1.run_turn("s_restart", "Remember I prefer concise answers and read notes.md")
    # Repeat the exact same preference cue to verify deduplication.
    await harness_1.run_turn("s_restart", "Remember I prefer concise answers and read notes.md")

    memories_after_first = harness_1.get_memories("s_restart")
    contents = [m.content for m in memories_after_first]
    assert contents.count("Remember I prefer concise answers and read notes.md") == 1
    assert all(m.source == "user_input" for m in memories_after_first)
    assert not any(m.source == "tool:read_docs" for m in memories_after_first)

    # Simulate process restart with a fresh harness instance.
    adapter_2 = FakeAdapter(
        steps=[AssistantDone(text="重启后上下文完整。", finish_reason="stop")]
    )
    harness_2 = AgentHarness(tmp_path, adapter_2, system_prompt="Base Prompt")
    res_restart, _ = await harness_2.run_turn("s_restart", "notes.md 里有什么？")
    assert res_restart.status == "completed"

    rebuilt_req = adapter_2.requests[0]
    validate_protocol_sequence(rebuilt_req.messages)
    assert rebuilt_req.system_prompt == "Base Prompt"
    assert "## Memory" not in rebuilt_req.system_prompt

    active_user = rebuilt_req.messages[-1]
    assert isinstance(active_user, UserMessage)
    assert active_user.content == "notes.md 里有什么？"
    rendered_user = active_user.to_llm_content()
    assert "<system-reminder>" in rendered_user
    assert "[Memory]" in rendered_user
    assert "notes.md" in rendered_user
    assert "user_input" in rendered_user

    # get_chat_history(include_compaction=False) excludes ToolMessage and CompactionEntry.
    harness_2.store.append_entry(
        "s_restart",
        CompactionEntry(
            summary="Synthetic compaction",
            first_kept_entry_id=harness_2.get_entries("s_restart")[1].entry_id,
            compacted_count=1,
        ),
    )
    chat_only = harness_2.get_chat_history("s_restart", include_compaction=False)
    assert all(isinstance(item, MessageEntry) for item in chat_only)
    assert all(item.message.role in ("user", "assistant") for item in chat_only)
    assert not any(isinstance(item, CompactionEntry) for item in chat_only)
    assert not any(isinstance(item, SessionHeaderEntry) for item in chat_only)

    with_comp = harness_2.get_chat_history("s_restart", include_compaction=True)
    assert any(isinstance(item, CompactionEntry) for item in with_comp)


def test_memory_recall_scores_keyword_overlap_and_drops_unrelated(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.create_session(session_id="s_mem")
    base_time = datetime(2026, 12, 16, 10, 0, tzinfo=timezone.utc)
    store.append_memories(
        "s_mem",
        [
            MemoryItem(
                content="User prefers metric units for weather.",
                source="user_input",
                timestamp=base_time,
            ),
            MemoryItem(
                content="Deploy services with uv sync.",
                source="user_input",
                timestamp=base_time + timedelta(minutes=1),
            ),
            MemoryItem(
                content="Prepare release notes before Friday.",
                source="user_input",
                timestamp=base_time + timedelta(minutes=2),
            ),
        ],
    )

    mgr = LightweightMemoryManager(top_k=2, min_score=0.25)
    recalled = mgr.recall("s_mem", "What units should weather use?", store=store)
    assert len(recalled) == 1
    assert recalled[0].content == "User prefers metric units for weather."

    # Completely unrelated query must return [] rather than forcing top_k noise.
    assert mgr.recall("s_mem", "Calculate 12 * 34", store=store) == []

    # Empty turn_result with error status should not extract memories.
    err_result = TurnResult(turn_id="t1", session_id="s_mem", status="error")
    assert mgr.record_turn("s_mem", err_result, user_input="记住这个错误输入", store=store) == []


async def test_harness_from_config_and_helpers(tmp_path: Path) -> None:
    cfg = load_config(openai_api_key="sk-offline-test", openai_model="gpt-test-mini", max_steps=5)

    # Without adapter, from_config builds OpenAIAdapter(cfg) without making network calls.
    default_harness = AgentHarness.from_config(cfg, cwd=tmp_path)
    assert isinstance(default_harness.adapter, OpenAIAdapter)
    assert isinstance(default_harness.context_builder, WindowContextBuilder)
    assert isinstance(default_harness.memory_manager, LightweightMemoryManager)
    assert default_harness.config.openai_model == "gpt-test-mini"

    # With injected FakeAdapter, runs offline end-to-end and writes memory.md (not session.jsonl).
    fake = FakeAdapter(steps=[AssistantDone(text="收到。", finish_reason="stop")])
    harness = AgentHarness.from_config(cfg, cwd=tmp_path, adapter=fake)
    res, _ = await harness.run_turn("s_cfg", "记住：我是后端工程师")
    assert res.status == "completed"
    memories = harness.get_memories("s_cfg")
    assert len(memories) == 1
    assert memories[0].content == "记住：我是后端工程师"
    mem_path = harness.get_memory_path("s_cfg")
    assert mem_path.name == "memory.md"
    assert mem_path.exists()
    raw_session = harness.store.session_path("s_cfg").read_text(encoding="utf-8")
    assert '"type":"memory"' not in raw_session
    assert '"type": "memory"' not in raw_session


def _extract_imports(file_path: Path) -> list[str]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    return imported


def test_session_modules_enforce_one_way_dependency_boundaries() -> None:
    import smallest_agent.session as session_pkg
    import smallest_agent.session.context as context_mod
    import smallest_agent.session.memory as memory_mod
    import smallest_agent.session.store as store_mod

    forbidden_prefixes = (
        "smallest_agent.llm",
        "smallest_agent.tools",
        "smallest_agent.runtime",
        "smallest_agent.harness",
        "smallest_agent.ui",
    )
    for mod in (session_pkg, store_mod, context_mod, memory_mod):
        assert mod.__file__ is not None
        for imp in _extract_imports(Path(mod.__file__)):
            for prefix in forbidden_prefixes:
                assert not imp.startswith(prefix), f"{mod.__name__} must not import {imp}"


async def test_frozen_system_prompt_across_restarts_and_legacy_fallback(tmp_path: Path) -> None:
    adapter_1 = FakeAdapter(steps=[AssistantDone(text="Turn 1 ok", finish_reason="stop")])
    harness_1 = AgentHarness(tmp_path, adapter_1, system_prompt="Frozen Prompt V1")
    await harness_1.run_turn("s_frozen", "hello")

    entries = harness_1.get_entries("s_frozen")
    header = entries[0]
    assert isinstance(header, SessionHeaderEntry)
    assert header.system_prompt == "Frozen Prompt V1"

    # Restart with a different default system_prompt: existing session MUST keep Frozen Prompt V1.
    adapter_2 = FakeAdapter(steps=[AssistantDone(text="Turn 2 ok", finish_reason="stop")])
    harness_2 = AgentHarness(tmp_path, adapter_2, system_prompt="New Global Prompt V2")
    await harness_2.run_turn("s_frozen", "follow up")
    assert adapter_2.requests[0].system_prompt == "Frozen Prompt V1"

    # Legacy session.jsonl without system_prompt field (system_prompt == "") falls back to base_system_prompt.
    store = SessionStore(tmp_path)
    legacy_path = store.session_path("s_legacy")
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_path.write_text(
        '{"type":"session_header","entry_id":"h1","timestamp":"2026-12-01T00:00:00Z",'
        '"session_id":"s_legacy","title":"Legacy","created_at":"2026-12-01T00:00:00Z"}\n'
        '{"type":"message","entry_id":"m1","timestamp":"2026-12-01T00:00:01Z",'
        '"message":{"role":"user","content":"old q","timestamp":"2026-12-01T00:00:01Z"}}\n'
        '{"type":"message","entry_id":"m2","timestamp":"2026-12-01T00:00:02Z",'
        '"message":{"role":"assistant","content":"old a","tool_calls":[],"interrupted":false,"timestamp":"2026-12-01T00:00:02Z"}}\n',
        encoding="utf-8",
    )
    adapter_3 = FakeAdapter(steps=[AssistantDone(text="Legacy ok", finish_reason="stop")])
    harness_3 = AgentHarness(tmp_path, adapter_3, system_prompt="Fallback Prompt V2")
    res_legacy, _ = await harness_3.run_turn("s_legacy", "new q")
    assert res_legacy.status == "completed"
    assert adapter_3.requests[0].system_prompt == "Fallback Prompt V2"


async def test_prefix_cache_invariance_across_multiturn_tools_and_reminders(tmp_path: Path) -> None:
    cfg = load_config(openai_api_key="sk-test", max_tool_output_chars=8000)
    oa = OpenAIAdapter(settings=cfg)

    tc_calc = ToolCall(
        id="call_c1",
        name="calculator",
        arguments={"expression": "21 * 2"},
        raw_arguments='{"expression":"21 * 2"}',
    )
    tc_todo = ToolCall(
        id="call_t1",
        name="todo_add",
        arguments={"title": "Verify prefix cache"},
        raw_arguments='{"title":"Verify prefix cache"}',
    )
    adapter_1 = FakeAdapter(
        steps=[
            # Turn 1: calculator tool call -> final answer
            AssistantDone(text="", tool_calls=[tc_calc], finish_reason="tool_calls"),
            AssistantDone(text="21 * 2 = 42.", finish_reason="stop"),
            # Turn 2: todo_add tool call -> final answer
            AssistantDone(text="", tool_calls=[tc_todo], finish_reason="tool_calls"),
            AssistantDone(text="Added todo_1.", finish_reason="stop"),
            # Turn 3: plain answer (sees [Todos] reminder from Turn 2 todo_add)
            AssistantDone(text="Noted todo_1.", finish_reason="stop"),
            # Turn 4: plain answer (no todo change in Turn 3 -> NO [Todos] spam)
            AssistantDone(text="All clear.", finish_reason="stop"),
        ]
    )
    harness_1 = AgentHarness(tmp_path, adapter_1, config=cfg, system_prompt="Static Sys")

    await harness_1.run_turn("s_prefix", "Compute 21 * 2")
    await harness_1.run_turn("s_prefix", "Add a todo for prefix cache")
    await harness_1.run_turn("s_prefix", "Any open todos?")
    await harness_1.run_turn("s_prefix", "Just checking in")

    # Simulate restart for Turn 5: should re-inject open todo snapshot on resume, while preserving prior wire prefix.
    adapter_2 = FakeAdapter(steps=[AssistantDone(text="Resumed cleanly.", finish_reason="stop")])
    harness_2 = AgentHarness(tmp_path, adapter_2, config=cfg, system_prompt="Different Sys Ignored")
    await harness_2.run_turn("s_prefix", "After restart")

    all_requests = [*adapter_1.requests, *adapter_2.requests]
    wire_sequences = [oa.build_messages(req) for req in all_requests]

    # Every request has the exact same frozen system_prompt and strictly extends the previous wire prefix.
    for req in all_requests:
        assert req.system_prompt == "Static Sys"
    for prev_wire, next_wire in zip(wire_sequences, wire_sequences[1:]):
        assert next_wire[: len(prev_wire)] == prev_wire

    # Turn 1 had no reminders (no empty <system-reminder> shell); Turn 3 received [Todos];
    # Turn 4 did NOT repeat [Todos]; Turn 5 (resume) re-injected [Todos].
    turn1_user_wire = wire_sequences[0][-1]["content"]
    turn3_user_wire = wire_sequences[4][-1]["content"]
    turn4_user_wire = wire_sequences[5][-1]["content"]
    turn5_user_wire = wire_sequences[6][-1]["content"]
    assert turn1_user_wire == "Compute 21 * 2"
    assert "<system-reminder>" in turn3_user_wire
    assert "[Todos]" in turn3_user_wire
    assert "todo_1: Verify prefix cache" in turn3_user_wire
    assert "[Todos]" not in turn4_user_wire
    assert "<system-reminder>" in turn5_user_wire
    assert "[Todos]" in turn5_user_wire
    assert "todo_1: Verify prefix cache" in turn5_user_wire

    # UI get_chat_history() exposes pure UserMessage.content without <system-reminder>.
    chat = harness_2.get_chat_history("s_prefix")
    user_entries = [e.message for e in chat if isinstance(e, MessageEntry) and isinstance(e.message, UserMessage)]
    assert [m.content for m in user_entries] == [
        "Compute 21 * 2",
        "Add a todo for prefix cache",
        "Any open todos?",
        "Just checking in",
        "After restart",
    ]
    assert all("<system-reminder>" not in m.content for m in user_entries)


async def test_compaction_entry_with_empty_first_kept_id_anchors_next_turn_without_disk_mutation(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path)
    store.create_session(session_id="s_anchor", system_prompt="Anchor Sys")
    store.append_entries(
        "s_anchor",
        [
            MessageEntry(message=UserMessage(content="Old U1")),
            MessageEntry(message=AssistantMessage(content="Old A1")),
            CompactionEntry(
                summary="User asked Old U1 and got Old A1.",
                first_kept_entry_id="",
                compacted_count=2,
            ),
        ],
    )
    cfg = load_config(openai_api_key="sk-test")
    oa = OpenAIAdapter(settings=cfg)
    adapter = FakeAdapter(
        steps=[
            AssistantDone(text="Answering U2.", finish_reason="stop"),
            AssistantDone(text="Answering U3.", finish_reason="stop"),
        ]
    )
    harness = AgentHarness(tmp_path, adapter, config=cfg, system_prompt="Ignored")
    res2, _ = await harness.run_turn("s_anchor", "New U2")
    assert res2.status == "completed"
    res3, _ = await harness.run_turn("s_anchor", "New U3")
    assert res3.status == "completed"

    wire_u2 = oa.build_messages(adapter.requests[0])
    wire_u3 = oa.build_messages(adapter.requests[1])
    assert "<compaction_summary>" in wire_u2[1]["content"]
    assert "Old U1" in wire_u2[1]["content"]
    assert "New U2" in wire_u2[1]["content"]
    # Turn 3 replay of U2 matches Turn 2's U2 byte-for-byte!
    assert wire_u3[: len(wire_u2)] == wire_u2

    # Disk MessageEntry for U2 stays pure!
    chat = harness.get_chat_history("s_anchor", include_compaction=False)
    user_contents = [
        e.message.content
        for e in chat
        if isinstance(e, MessageEntry) and isinstance(e.message, UserMessage)
    ]
    assert user_contents == ["Old U1", "New U2", "New U3"]


async def test_post_compaction_reinjects_open_todos_without_spamming_next_turn(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path)
    store.create_session(session_id="s_post_comp", system_prompt="Sys")
    todos_file = store.session_path("s_post_comp").parent / "todos.json"
    todos_file.write_text(
        '{"next_seq": 2, "items": [{"id": "todo_1", "title": "Ship Slice 10", "status": "open"}]}\n',
        encoding="utf-8",
    )

    adapter = FakeAdapter(
        steps=[
            AssistantDone(text="Noted.", finish_reason="stop"),
            AssistantDone(text="Still noted.", finish_reason="stop"),
            AssistantDone(text="Post compaction noted.", finish_reason="stop"),
            AssistantDone(text="Steady state.", finish_reason="stop"),
        ]
    )
    harness = AgentHarness(
        tmp_path,
        adapter,
        memory_manager=LightweightMemoryManager(top_k=0),
        system_prompt="Sys",
    )

    # Turn 1 (first seen with todos) injects open todos; Turn 2 (unchanged) does not repeat.
    await harness.run_turn("s_post_comp", "U1")
    await harness.run_turn("s_post_comp", "U2")
    assert any("[Todos]" in r for r in adapter.requests[0].messages[-1].reminders)  # type: ignore[union-attr]
    assert adapter.requests[1].messages[-1].reminders == []  # type: ignore[union-attr]

    # Simulate a CompactionEntry persisted right after Turn 2: Turn 3 (post-compaction) re-injects open todos,
    # while Turn 4 does not spam again.
    entries = store.load_entries("s_post_comp")
    first_kept = next(e.entry_id for e in entries if isinstance(e, MessageEntry) and e.message.content == "U2")
    store.append_entry(
        "s_post_comp",
        CompactionEntry(summary="U1 compacted", first_kept_entry_id=first_kept, compacted_count=2),
    )

    await harness.run_turn("s_post_comp", "U3")
    await harness.run_turn("s_post_comp", "U4")

    u3 = adapter.requests[2].messages[-1]
    u4 = adapter.requests[3].messages[-1]
    assert isinstance(u3, UserMessage) and isinstance(u4, UserMessage)
    assert any("[Todos]" in r and "todo_1: Ship Slice 10" in r for r in u3.reminders)
    assert u4.reminders == []


async def test_memory_markdown_user_edits_preserved_and_recalled(tmp_path: Path) -> None:
    adapter = FakeAdapter(
        steps=[
            AssistantDone(text="已记录数据库偏好。", finish_reason="stop"),
            AssistantDone(text="已按照测试工具偏好执行。", finish_reason="stop"),
            AssistantDone(text="这是无关天气回答。", finish_reason="stop"),
        ]
    )
    harness = AgentHarness(tmp_path, adapter, system_prompt="Base")

    res1, _ = await harness.run_turn("s_edit", "记住：本地开发默认连接 PostgreSQL 数据库")
    assert res1.status == "completed"

    mem_path = harness.get_memory_path("s_edit")
    assert mem_path.exists()
    original_md = mem_path.read_text(encoding="utf-8")

    # User hand-edits memory.md with a heading, HTML comment, plain bullet, and plain line.
    custom_md = (
        f"{original_md}"
        "\n## Manual Notes\n"
        "<!-- keep this comment intact -->\n"
        "- 以后跑测试一律使用 uv run pytest\n"
        "1. 团队文档统一放 docs 目录\n"
    )
    mem_path.write_text(custom_md, encoding="utf-8")

    # Query matching user-edited bullet recalls it cleanly as source="user".
    res2, ev2 = await harness.run_turn("s_edit", "记住：运行 uv pytest 测试时顺便检查覆盖率")
    assert res2.status == "completed"
    req2_user = adapter.requests[1].messages[-1]
    assert isinstance(req2_user, UserMessage)
    assert any("uv run pytest" in r and "[user]" in r for r in req2_user.reminders)
    assert any("uv run pytest" in m for m in ev2[0].recalled_memories)  # type: ignore[union-attr]

    # Auto-append from turn 2 must preserve user's custom headings/comments/bullets byte-for-byte.
    after_append_md = mem_path.read_text(encoding="utf-8")
    assert after_append_md.startswith(custom_md)
    assert "<!-- keep this comment intact -->" in after_append_md
    assert "## Manual Notes" in after_append_md

    # Deleting a line from memory.md immediately stops recalling it; unrelated query injects nothing.
    mem_path.write_text("# Session Memory\n\n- 仅保留 PostgreSQL 连接配置\n", encoding="utf-8")
    res3, _ = await harness.run_turn("s_edit", "查询杭州明天天气")
    assert res3.status == "completed"
    req3_user = adapter.requests[2].messages[-1]
    assert isinstance(req3_user, UserMessage)
    assert not any("[Memory]" in r for r in req3_user.reminders)


async def test_memory_threshold_filters_noise_and_tool_chatter_and_isolates_sessions(
    tmp_path: Path,
) -> None:
    (tmp_path / "notes.md").write_text("hello world\n", encoding="utf-8")

    # 1. Tool calls (todo_add / read_docs) no longer pollute memory.md
    adapter_tools = FakeAdapter(
        steps=[
            AssistantDone(
                text="",
                tool_calls=[
                    ToolCall(
                        id="c_todo",
                        name="todo_add",
                        arguments={"title": "Buy milk"},
                        raw_arguments='{"title":"Buy milk"}',
                    ),
                    ToolCall(
                        id="c_doc",
                        name="read_docs",
                        arguments={"path": "notes.md"},
                        raw_arguments='{"path":"notes.md"}',
                    ),
                ],
                finish_reason="tool_calls",
            ),
            AssistantDone(text="工具执行完成。", finish_reason="stop"),
        ]
    )
    harness_tools = AgentHarness(tmp_path, adapter_tools, system_prompt="Base")
    await harness_tools.run_turn("s_tools", "帮我加一个买牛奶待办并读 notes.md")
    assert harness_tools.get_memories("s_tools") == []
    assert not harness_tools.get_memory_path("s_tools").exists()

    # 2. Strict threshold & noise filtering ("宁缺毋滥")
    store = SessionStore(tmp_path)
    store.create_session(session_id="s_thresh")
    store.append_memories(
        "s_thresh",
        [
            MemoryItem(content="记住：我喜欢喝拿铁咖啡", source="user_input"),
            MemoryItem(
                content="Remember the deployment pipeline uses docker buildx for arm64 images",
                source="user_input",
            ),
        ],
    )
    mgr = LightweightMemoryManager(top_k=5, min_score=0.25)

    # Single-char CJK noise ("我"/"的"/"在") and cue words ("记住"/"什么") must NOT trigger recall.
    assert mgr.recall("s_thresh", "我在想今天做什么", store=store) == []
    # English stopwords ("the", "for") must NOT trigger recall.
    assert mgr.recall("s_thresh", "What is the plan for lunch?", store=store) == []
    # Long query with 1 incidental keyword out of 6+ tokens -> 1/6 = 0.167 < 0.25 -> filtered out.
    assert (
        mgr.recall(
            "s_thresh",
            "Explain python async cancel handler architecture images",
            store=store,
        )
        == []
    )
    # Relevant query passes threshold cleanly.
    hits = mgr.recall("s_thresh", "arm64 docker buildx", store=store)
    assert len(hits) == 1
    assert "docker buildx" in hits[0].content

    # Configurable min_score via AgentConfig
    strict_cfg = load_config(memory_recall_top_k=3, memory_recall_min_score=0.9)
    strict_harness = AgentHarness(tmp_path, FakeAdapter(steps=[]), config=strict_cfg)
    assert isinstance(strict_harness.memory_manager, LightweightMemoryManager)
    assert strict_harness.memory_manager.min_score == 0.9
    # Partial overlap (1/3 = 0.33 < 0.9) is rejected when threshold is raised to 0.9.
    assert strict_harness.memory_manager.recall("s_thresh", "拿铁价格多少", store=store) == []

    # 3. Session isolation: s_other has its own empty memory.md and cannot recall s_thresh's items.
    assert mgr.recall("s_other", "arm64 docker buildx", store=store) == []

    # 4. Markdown link bullet must not be misparsed as [source] metadata.
    from smallest_agent.session import parse_memory_markdown

    parsed_links = parse_memory_markdown("- [Python docs](https://docs.python.org) are primary reference\n")
    assert len(parsed_links) == 1
    assert parsed_links[0].source == "user"
    assert parsed_links[0].content == "[Python docs](https://docs.python.org) are primary reference"
