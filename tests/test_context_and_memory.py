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
    LLMRequest,
    MemoryEntry,
    MessageEntry,
    SessionHeaderEntry,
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
    steps = []
    for idx in range(1, 13):
        steps.append(AssistantDone(text=f"第 {idx} 轮回复：已记录核心要点 {idx}。", finish_reason="stop"))

    adapter = FakeAdapter(steps=steps)
    builder = WindowContextBuilder(
        ContextConfig(
            max_recent_turns=4,
            max_history_chars=5000,
            keep_recent_full_tool_turns=2,
            pruned_tool_output_chars=120,
            summary_max_chars=1500,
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

    for turn_idx in range(2, 13):
        res, _ = await harness.run_turn("s_compact", f"第 {turn_idx} 个问题：请确认进度 {turn_idx}")
        assert res.status == "completed"

    entries = harness.get_entries("s_compact")
    compactions = [e for e in entries if isinstance(e, CompactionEntry)]
    memories = harness.get_memories("s_compact")
    message_entries = [e for e in entries if isinstance(e, MessageEntry)]

    # Compaction occurred multiple times (folding prior summary + newly compacted turns).
    assert len(compactions) >= 2
    assert len(memories) >= 1
    assert memories[0].source == "user_input"
    assert memories[0].timestamp.tzinfo is not None

    # Old entries remain completely intact in session.jsonl (append-only: 12 user + 12 assistant = 24).
    assert len(message_entries) == 24
    validate_protocol_sequence([e.message for e in message_entries])

    # Inspect the final LLMRequest (turn 12) for strict slot ordering & window budget.
    final_req = adapter.requests[-1]
    validate_protocol_sequence(final_req.messages)
    user_msgs_in_window = [m for m in final_req.messages if isinstance(m, UserMessage)]
    # At most max_recent_turns (4) historical turns plus the incoming turn 12 user message.
    assert len(user_msgs_in_window[:-1]) <= 4
    assert user_msgs_in_window[-1].content.startswith("第 12 个问题")

    base_pos = final_req.system_prompt.index("Base System Prompt")
    mem_pos = final_req.system_prompt.index("## Memory")
    sum_pos = final_req.system_prompt.index("## Conversation Summary")
    assert base_pos < mem_pos < sum_pos
    assert f"[{memories[0].source} | " in final_req.system_prompt
    assert "记住：以后回答我都要简明扼要" in final_req.system_prompt
    # Earlier turns folded into the summary remain present.
    assert "第 2 个问题" in final_req.system_prompt
    assert "第 7 个问题" in final_req.system_prompt


def test_compaction_triggers_on_max_history_chars_and_keeps_atomic_pairs(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.create_session(session_id="s_chars", title="Char Budget")

    # 3 turns with tool calls: within max_recent_turns=8, but exceeding max_history_chars=450.
    for idx in range(1, 4):
        tc = ToolCall(
            id=f"tc_{idx}",
            name="search",
            arguments={"query": f"topic {idx}"},
            raw_arguments=f'{{"query":"topic {idx}"}}',
        )
        store.append_entries(
            "s_chars",
            [
                MessageEntry(message=UserMessage(content=f"Turn {idx} question " + ("A" * 120))),
                MessageEntry(message=AssistantMessage(content="", tool_calls=[tc])),
                MessageEntry(
                    message=ToolMessage(
                        tool_call_id=f"tc_{idx}",
                        tool_name="search",
                        output=f"Result {idx} " + ("B" * 120),
                        ok=True,
                        metadata={"doc_id": f"doc_{idx}"},
                    )
                ),
                MessageEntry(message=AssistantMessage(content=f"Turn {idx} answer " + ("C" * 120))),
            ],
        )

    builder = WindowContextBuilder(
        ContextConfig(
            max_recent_turns=8,
            max_history_chars=450,
            keep_recent_full_tool_turns=1,
            pruned_tool_output_chars=80,
        )
    )
    snapshot = builder.build(
        "s_chars",
        "Next question",
        base_system_prompt="SYS",
        store=store,
    )
    assert isinstance(snapshot, ContextSnapshot)
    assert len(snapshot.pending_entries) == 1
    compaction = snapshot.pending_entries[0]
    assert isinstance(compaction, CompactionEntry)
    assert compaction.compacted_count == 8  # 2 oldest turns * 4 MessageEntries each
    validate_protocol_sequence(snapshot.history)
    # Kept only Turn 3 (4 messages), never split mid tool-call pair.
    assert [m.role for m in snapshot.history] == ["user", "assistant", "tool", "assistant"]
    assert "Turn 1 question" in compaction.summary
    assert "Turn 2 question" in compaction.summary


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
                # Resolve todo_1 and doc_path from pruned older ToolMessages in req.messages.
                tool_msgs = [m for m in req.messages if isinstance(m, ToolMessage)]
                assert len(tool_msgs) == 2
                assert all(m.pruned is True for m in tool_msgs)
                read_tool_msg, todo_tool_msg = tool_msgs
                assert "docs/architecture.md" in read_tool_msg.output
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
    builder = WindowContextBuilder(
        ContextConfig(
            max_recent_turns=10,
            max_history_chars=20000,
            keep_recent_full_tool_turns=3,
            pruned_tool_output_chars=140,
        )
    )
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
    assert any(m.source == "tool:read_docs" and "notes.md" in m.content for m in memories_after_first)

    # Simulate process restart with a fresh harness instance.
    adapter_2 = FakeAdapter(
        steps=[AssistantDone(text="重启后上下文完整。", finish_reason="stop")]
    )
    harness_2 = AgentHarness(tmp_path, adapter_2, system_prompt="Base Prompt")
    res_restart, _ = await harness_2.run_turn("s_restart", "notes.md 里有什么？")
    assert res_restart.status == "completed"

    rebuilt_req = adapter_2.requests[0]
    validate_protocol_sequence(rebuilt_req.messages)
    assert "## Memory" in rebuilt_req.system_prompt
    assert "notes.md" in rebuilt_req.system_prompt
    assert "tool:read_docs" in rebuilt_req.system_prompt

    # get_chat_history(include_compaction=False) excludes ToolMessage, MemoryEntry, and CompactionEntry.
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
    assert not any(isinstance(item, MemoryEntry) for item in chat_only)
    assert not any(isinstance(item, CompactionEntry) for item in chat_only)
    assert not any(isinstance(item, SessionHeaderEntry) for item in chat_only)

    with_comp = harness_2.get_chat_history("s_restart", include_compaction=True)
    assert any(isinstance(item, CompactionEntry) for item in with_comp)


def test_memory_recall_scores_keyword_overlap_above_recency(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.create_session(session_id="s_mem")
    base_time = datetime(2026, 12, 16, 10, 0, tzinfo=timezone.utc)
    store.append_entries(
        "s_mem",
        [
            MemoryEntry(
                content="User prefers metric units for weather.",
                source="user_input",
                timestamp=base_time,
            ),
            MemoryEntry(
                content="Created todo todo_1: Buy groceries",
                source="tool:todo_add",
                timestamp=base_time + timedelta(minutes=1),
            ),
            MemoryEntry(
                content="Created todo todo_2: Prepare release notes",
                source="tool:todo_add",
                timestamp=base_time + timedelta(minutes=2),
            ),
        ],
    )

    mgr = LightweightMemoryManager(top_k=2)
    recalled = mgr.recall("s_mem", "What units should weather use?", store=store)
    assert len(recalled) == 2
    assert recalled[0].content == "User prefers metric units for weather."
    assert recalled[1].content == "Created todo todo_2: Prepare release notes"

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

    # With injected FakeAdapter, runs offline end-to-end and exposes get_entries / get_memories.
    fake = FakeAdapter(steps=[AssistantDone(text="收到。", finish_reason="stop")])
    harness = AgentHarness.from_config(cfg, cwd=tmp_path, adapter=fake)
    res, _ = await harness.run_turn("s_cfg", "记住：我是后端工程师")
    assert res.status == "completed"
    assert len(harness.get_memories("s_cfg")) == 1
    assert any(isinstance(e, MemoryEntry) for e in harness.get_entries("s_cfg"))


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
