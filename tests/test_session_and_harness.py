"""Offline tests for Slice 5: SessionStore, Tracer, AgentHarness, and TurnStream."""

from __future__ import annotations

import ast
import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import Field

from smallest_agent.config import load_config
from smallest_agent.driver import TurnStream, chat, run_chat
from smallest_agent.harness import AgentHarness, PreparedTurn
from smallest_agent.llm.base import ProviderError
from smallest_agent.llm.fake_adapter import FakeAdapter
from smallest_agent.runtime.tracer import DELTA_EVENT_TYPES, Tracer
from smallest_agent.session.store import PersistedSessionState, SessionStore
from smallest_agent.tools import (
    AgentTool,
    ToolArgs,
    ToolExecutionOutput,
    ToolPromptSpec,
    build_default_registry,
)
from smallest_agent.types import (
    AgentEvent,
    AssistantDone,
    AssistantEndEvent,
    AssistantEvent,
    AssistantMessage,
    CompactionEntry,
    ContextCompactedEvent,
    DeterministicFacts,
    LLMRequest,
    MemoryItem,
    MessageEntry,
    SessionHeaderEntry,
    SessionStateSummary,
    TextDelta,
    ThinkingDelta,
    TokenUsage,
    ToolCall,
    ToolCallDelta,
    ToolContext,
    ToolEndEvent,
    ToolMessage,
    TurnEndEvent,
    TurnStartEvent,
    UserMessage,
    validate_protocol_sequence,
)


class _BlockingToolArgs(ToolArgs):
    label: str = Field(..., description="Label for the blocking operation.")


class _BlockingTool(AgentTool[_BlockingToolArgs]):
    name = "blocking_step"
    args_model = _BlockingToolArgs
    read_only = True
    prompt_spec = ToolPromptSpec(
        summary="Wait until cancelled or released for deterministic cancel tests.",
        when_to_use=["Testing cooperative cancellation during tool execution."],
        when_not_to_use=["Normal user tasks."],
        boundaries=["Test double only."],
        examples=[("Run blocking step", {"label": "step1"})],
    )

    def __init__(self, started: asyncio.Event, release: asyncio.Event) -> None:
        self._started = started
        self._release = release

    async def execute(self, args: _BlockingToolArgs, ctx: ToolContext) -> ToolExecutionOutput:
        self._started.set()
        await self._release.wait()
        return ToolExecutionOutput(output=f"finished:{args.label}")


class _ConcurrentWindowAdapter:
    """Deterministic adapter proving parallel execution across independent sessions."""

    def __init__(self) -> None:
        self.requests_by_prompt: dict[str, list[LLMRequest]] = {}
        self._win1_entered = asyncio.Event()
        self._win2_entered = asyncio.Event()

    async def stream(self, req: LLMRequest) -> AsyncIterator[AssistantEvent]:
        first_user = next(m.content for m in req.messages if isinstance(m, UserMessage))
        self.requests_by_prompt.setdefault(first_user, []).append(req)
        tool_msgs = [m for m in req.messages if isinstance(m, ToolMessage)]

        if "上海天气" in first_user:
            if len(tool_msgs) == 0:
                self._win1_entered.set()
                await asyncio.wait_for(self._win2_entered.wait(), timeout=2.0)
                call = ToolCall(
                    id="win1_c1",
                    name="weather",
                    arguments={"city": "上海"},
                    raw_arguments='{"city":"上海"}',
                )
                yield AssistantDone(
                    text="",
                    thought="Window 1 internal reasoning",
                    tool_calls=[call],
                    finish_reason="tool_calls",
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                )
                return
            if len(tool_msgs) == 1:
                call = ToolCall(
                    id="win1_c2",
                    name="todo_add",
                    arguments={"title": "上海天气关注与带伞"},
                    raw_arguments='{"title":"上海天气关注与带伞"}',
                )
                yield AssistantDone(
                    text="",
                    tool_calls=[call],
                    finish_reason="tool_calls",
                )
                return
            yield AssistantDone(
                text=f"窗口1完成：{tool_msgs[0].output} | {tool_msgs[1].output}",
                finish_reason="stop",
            )
            return

        if "写周报" in first_user:
            if len(tool_msgs) == 0:
                self._win2_entered.set()
                await asyncio.wait_for(self._win1_entered.wait(), timeout=2.0)
                call = ToolCall(
                    id="win2_c1",
                    name="todo_add",
                    arguments={"title": "撰写本周工作周报"},
                    raw_arguments='{"title":"撰写本周工作周报"}',
                )
                yield AssistantDone(
                    text="",
                    thought="Window 2 internal reasoning",
                    tool_calls=[call],
                    finish_reason="tool_calls",
                    usage=TokenUsage(prompt_tokens=12, completion_tokens=6, total_tokens=18),
                )
                return
            yield AssistantDone(
                text=f"窗口2完成：{tool_msgs[0].output}",
                finish_reason="stop",
            )
            return

        raise AssertionError(f"Unexpected user prompt: {first_user!r}")


async def test_concurrent_multisession_isolation_for_window1_and_window2(tmp_path: Path) -> None:
    adapter = _ConcurrentWindowAdapter()
    harness = AgentHarness(tmp_path, adapter)

    (res1, _events1), (res2, _events2) = await asyncio.gather(
        harness.run_turn("win1", "查上海天气并记待办", session_title="窗口1"),
        harness.run_turn("win2", "写周报记待办", session_title="窗口2"),
    )

    assert res1.status == "completed"
    assert res2.status == "completed"
    assert "上海" in res1.final_answer
    assert "周报" in res2.final_answer

    # Strict disk layout isolation under <cwd>/.smallest-agent/sessions/<session_id>/
    win1_dir = tmp_path / ".smallest-agent" / "sessions" / "win1"
    win2_dir = tmp_path / ".smallest-agent" / "sessions" / "win2"
    for sdir in (win1_dir, win2_dir):
        assert (sdir / "session.jsonl").exists()
        assert (sdir / "todos.json").exists()
        assert (sdir / "traces.jsonl").exists()

    win1_todos = (win1_dir / "todos.json").read_text(encoding="utf-8")
    win2_todos = (win2_dir / "todos.json").read_text(encoding="utf-8")
    assert "上海天气关注与带伞" in win1_todos
    assert "撰写本周工作周报" not in win1_todos
    assert "撰写本周工作周报" in win2_todos
    assert "上海天气关注与带伞" not in win2_todos

    win1_session_raw = (win1_dir / "session.jsonl").read_text(encoding="utf-8")
    win2_session_raw = (win2_dir / "session.jsonl").read_text(encoding="utf-8")
    assert "写周报记待办" not in win1_session_raw
    assert "查上海天气并记待办" not in win2_session_raw

    win1_traces_raw = (win1_dir / "traces.jsonl").read_text(encoding="utf-8")
    win2_traces_raw = (win2_dir / "traces.jsonl").read_text(encoding="utf-8")
    assert "Window 1 internal reasoning" in win1_traces_raw
    assert "Window 2 internal reasoning" not in win1_traces_raw
    assert "Window 2 internal reasoning" in win2_traces_raw
    assert "Window 1 internal reasoning" not in win2_traces_raw

    validate_protocol_sequence(harness.store.rebuild_messages("win1"))
    validate_protocol_sequence(harness.store.rebuild_messages("win2"))

    sessions = harness.list_sessions()
    assert {s.session_id for s in sessions} == {"win1", "win2"}


async def test_restart_recovery_followups_and_thought_isolation(tmp_path: Path) -> None:
    secret_thought = "SECRET_THOUGHT_MUST_NEVER_LEAK_TO_CONTEXT"
    tc_calc = ToolCall(
        id="call_calc_1",
        name="calculator",
        arguments={"expression": "6 * 7"},
        raw_arguments='{"expression":"6 * 7"}',
    )
    adapter_1 = FakeAdapter(
        steps=[
            [
                ThinkingDelta(delta=secret_thought),
                TextDelta(delta=""),
                AssistantDone(
                    text="",
                    thought=secret_thought,
                    tool_calls=[tc_calc],
                    finish_reason="tool_calls",
                    usage=TokenUsage(prompt_tokens=20, completion_tokens=8, total_tokens=28),
                ),
            ],
            AssistantDone(
                text="计算结果是 42。",
                thought="SECOND_STEP_THOUGHT",
                tool_calls=[],
                finish_reason="stop",
                usage=TokenUsage(prompt_tokens=30, completion_tokens=10, total_tokens=40),
            ),
        ]
    )
    harness_1 = AgentHarness(tmp_path, adapter_1, system_prompt="Custom System Prompt")
    res_1, _ = await harness_1.run_turn("win1", "帮我算 6*7")
    assert res_1.status == "completed"
    assert res_1.final_answer == "计算结果是 42。"

    # Construct a completely fresh harness pointing to the same cwd (simulating process restart)
    tc_todo = ToolCall(
        id="call_todo_add",
        name="todo_add",
        arguments={"title": "复核 42"},
        raw_arguments='{"title":"复核 42"}',
    )
    adapter_2 = FakeAdapter(
        steps=[
            # Follow-up 1: plain text follow-up
            AssistantDone(text="刚才的答案确实是 42。", finish_reason="stop"),
            # Follow-up 2: tool-using follow-up
            AssistantDone(text="", tool_calls=[tc_todo], finish_reason="tool_calls"),
            AssistantDone(text="已帮你把复核 42 加入待办。", finish_reason="stop"),
        ]
    )
    harness_2 = AgentHarness(tmp_path, adapter_2, system_prompt="Custom System Prompt")

    res_2, _ = await harness_2.run_turn("win1", "再确认一下刚才的结果")
    assert res_2.status == "completed"
    assert res_2.final_answer == "刚才的答案确实是 42。"

    res_3, _ = await harness_2.run_turn("win1", "把它记进待办")
    assert res_3.status == "completed"
    assert res_3.final_answer == "已帮你把复核 42 加入待办。"

    # Verify protocol validity across rebuilt history and every follow-up LLMRequest
    rebuilt = harness_2.store.rebuild_messages("win1")
    validate_protocol_sequence(rebuilt)
    assert len(rebuilt) == 10  # turn1 (user, asst+tc, tool, asst) + turn2 (user, asst) + turn3 (user, asst+tc, tool, asst)

    first_followup_req = adapter_2.requests[0]
    assert first_followup_req.system_prompt == "Custom System Prompt"
    validate_protocol_sequence(first_followup_req.messages)
    assert [m.role for m in first_followup_req.messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
    ]

    # Verify thought is in traces.jsonl ONLY, never in session.jsonl or follow-up LLMRequests
    session_raw = harness_2.store.session_path("win1").read_text(encoding="utf-8")
    assert secret_thought not in session_raw
    assert "SECOND_STEP_THOUGHT" not in session_raw
    for entry in harness_2.store.load_entries("win1"):
        if isinstance(entry, MessageEntry) and isinstance(entry.message, AssistantMessage):
            assert not hasattr(entry.message, "thought")
            assert "thought" not in entry.message.model_dump()

    for req in adapter_2.requests:
        assert secret_thought not in req.model_dump_json()
        assert "SECOND_STEP_THOUGHT" not in req.model_dump_json()

    traces = harness_2.read_traces("win1")
    assistant_traces = [t for t in traces if isinstance(t.event, AssistantEndEvent)]
    assert any(t.event.thought == secret_thought for t in assistant_traces)
    assert any(
        t.event.usage == TokenUsage(prompt_tokens=20, completion_tokens=8, total_tokens=28)
        for t in assistant_traces
    )


async def test_cooperative_mid_tool_cancel_via_turn_stream_and_followup(tmp_path: Path) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    registry = build_default_registry()
    registry.register(_BlockingTool(started, release))

    tc1 = ToolCall(
        id="tc_block_1",
        name="blocking_step",
        arguments={"label": "first"},
        raw_arguments='{"label":"first"}',
    )
    tc2 = ToolCall(
        id="tc_block_2",
        name="blocking_step",
        arguments={"label": "second"},
        raw_arguments='{"label":"second"}',
    )
    adapter = FakeAdapter(
        steps=[
            AssistantDone(text="", tool_calls=[tc1, tc2], finish_reason="tool_calls"),
            AssistantDone(text="收到，已继续完成。", finish_reason="stop"),
        ]
    )
    harness = AgentHarness(tmp_path, adapter, registry=registry)

    stream = chat(harness, "sess_cancel", "执行阻塞工具")
    assert isinstance(stream, TurnStream)

    async def _cancel_after_start() -> None:
        await started.wait()
        stream.cancel("用户中断")

    canceller = asyncio.create_task(_cancel_after_start())
    events: list[AgentEvent] = []
    async for ev in stream:
        events.append(ev)
    await canceller

    assert stream.result is not None
    assert stream.result.status == "interrupted"
    assert isinstance(events[-1], TurnEndEvent)
    assert events[-1].result.status == "interrupted"

    tool_ends = [ev for ev in events if isinstance(ev, ToolEndEvent)]
    assert len(tool_ends) == 2
    assert tool_ends[0].skipped is False
    assert tool_ends[0].result.interrupted is True
    assert tool_ends[0].result.output == ""
    assert tool_ends[0].result.error == "用户中断"
    assert tool_ends[1].skipped is True
    assert tool_ends[1].result.interrupted is True
    assert tool_ends[1].result.output == ""
    assert tool_ends[1].result.error == "用户中断"

    rebuilt = harness.store.rebuild_messages("sess_cancel")
    validate_protocol_sequence(rebuilt)
    tool_msgs = [m for m in rebuilt if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 2
    assert all(m.interrupted and m.error == "用户中断" and m.output == "" for m in tool_msgs)

    # Normal follow-up turn works cleanly and sees the paired interrupted ToolMessages
    followup_res, _ = await harness.run_turn("sess_cancel", "继续吧")
    assert followup_res.status == "completed"
    assert followup_res.final_answer == "收到，已继续完成。"
    validate_protocol_sequence(adapter.requests[-1].messages)
    assert any(
        isinstance(m, ToolMessage) and m.interrupted and m.error == "用户中断"
        for m in adapter.requests[-1].messages
    )


async def test_get_chat_history_filters_tool_header_memory_and_optional_compaction(
    tmp_path: Path,
) -> None:
    tc = ToolCall(
        id="call_calc",
        name="calculator",
        arguments={"expression": "1 + 2"},
        raw_arguments='{"expression":"1 + 2"}',
    )
    adapter = FakeAdapter(
        steps=[
            AssistantDone(text="", tool_calls=[tc], finish_reason="tool_calls"),
            AssistantDone(text="结果是 3。", finish_reason="stop"),
        ]
    )
    harness = AgentHarness(tmp_path, adapter)
    res, _ = await harness.run_turn("sess_hist", "算 1+2", session_title="过滤测试")
    assert res.status == "completed"

    entries_before = harness.store.load_entries("sess_hist")
    first_kept = entries_before[1].entry_id
    harness.store.append_memories(
        "sess_hist",
        [MemoryItem(content="User prefers concise math answers.", source="turn_1")],
    )
    harness.store.append_entries(
        "sess_hist",
        [
            CompactionEntry(
                summary="Earlier arithmetic.",
                first_kept_entry_id=first_kept,
                compacted_count=1,
            ),
        ],
    )

    chat_only = harness.get_chat_history("sess_hist")
    assert len(chat_only) == 3  # user, assistant(tool_call), assistant(final)
    assert all(isinstance(item, MessageEntry) for item in chat_only)
    assert [item.message.role for item in chat_only] == ["user", "assistant", "assistant"]
    assert not any(
        isinstance(item, MessageEntry) and isinstance(item.message, ToolMessage)
        for item in chat_only
    )
    assert not any(isinstance(item, SessionHeaderEntry) for item in chat_only)
    assert len(harness.get_memories("sess_hist")) == 1

    with_compaction = harness.get_chat_history("sess_hist", include_compaction=True)
    assert len(with_compaction) == 4
    assert isinstance(with_compaction[-1], CompactionEntry)


async def test_mid_stream_provider_error_does_not_persist_broken_sequence(tmp_path: Path) -> None:
    adapter = FakeAdapter(
        steps=[
            [
                TextDelta(delta="halfway"),
                ToolCallDelta(index=0, call_id="c_bad", name="calculator", arguments_delta='{"exp'),
                ProviderError("STREAM_BROKEN", "Socket closed mid-stream", retryable=False, partial=True),
            ],
            AssistantDone(text="恢复成功。", finish_reason="stop"),
        ]
    )
    harness = AgentHarness(tmp_path, adapter)

    res_err, events_err = await harness.run_turn("sess_err", "第一次请求")
    assert res_err.status == "error"
    assert res_err.error is not None
    assert res_err.error.code == "STREAM_BROKEN"
    assert isinstance(events_err[-1], TurnEndEvent)

    # session.jsonl should contain ONLY header + user message (no uncommitted/partial assistant message)
    entries = harness.store.load_entries("sess_err")
    assert len(entries) == 2
    assert isinstance(entries[0], SessionHeaderEntry)
    assert isinstance(entries[1], MessageEntry)
    assert isinstance(entries[1].message, UserMessage)
    validate_protocol_sequence(harness.store.rebuild_messages("sess_err"))

    # Traces still captured the error lifecycle
    traces = harness.read_traces("sess_err")
    assert any(
        isinstance(t.event, AssistantEndEvent) and t.event.finish_reason == "error"
        for t in traces
    )
    assert any(
        isinstance(t.event, TurnEndEvent) and t.event.result.status == "error"
        for t in traces
    )

    # Next turn recovers cleanly
    res_ok, _ = await harness.run_turn("sess_err", "重试一次")
    assert res_ok.status == "completed"
    assert res_ok.final_answer == "恢复成功。"
    validate_protocol_sequence(harness.store.rebuild_messages("sess_err"))


async def test_same_session_turns_serialize_via_session_lock(tmp_path: Path) -> None:
    in_flight = 0
    max_concurrent = 0

    class _OverlapCheckAdapter:
        async def stream(self, req: LLMRequest) -> AsyncIterator[AssistantEvent]:
            nonlocal in_flight, max_concurrent
            in_flight += 1
            max_concurrent = max(max_concurrent, in_flight)
            try:
                await asyncio.sleep(0.02)
                last_user = [m.content for m in req.messages if isinstance(m, UserMessage)][-1]
                yield AssistantDone(text=f"reply:{last_user}", finish_reason="stop")
            finally:
                in_flight -= 1

    harness = AgentHarness(tmp_path, _OverlapCheckAdapter())
    r1, r2 = await asyncio.gather(
        harness.run_turn("same_sid", "first"),
        harness.run_turn("same_sid", "second"),
    )
    assert r1[0].status == "completed"
    assert r2[0].status == "completed"
    assert max_concurrent == 1
    rebuilt = harness.store.rebuild_messages("same_sid")
    validate_protocol_sequence(rebuilt)
    assert len(rebuilt) == 4


def test_tracer_delta_filtering_and_session_store_guards(tmp_path: Path) -> None:
    tracer_default = Tracer(tmp_path, trace_deltas=False)
    turn_start = TurnStartEvent(
        turn_id="t1",
        step=0,
        session_id="s1",
        user_message=UserMessage(content="hi"),
    )
    delta_ev = TextDelta(delta="chunk")
    del delta_ev
    from smallest_agent.types import TextDeltaEvent, ThinkingDeltaEvent, ToolCallDeltaEvent

    assert tracer_default.record("s1", turn_start) is not None
    assert tracer_default.record("s1", ThinkingDeltaEvent(turn_id="t1", step=1, delta="hmm")) is None
    assert tracer_default.record("s1", TextDeltaEvent(turn_id="t1", step=1, delta="hi")) is None
    assert (
        tracer_default.record(
            "s1",
            ToolCallDeltaEvent(turn_id="t1", step=1, index=0, arguments_delta="{}"),
        )
        is None
    )
    records_default = tracer_default.read_traces("s1")
    assert len(records_default) == 1
    assert records_default[0].event_type == "turn_start"

    tracer_verbose = Tracer(tmp_path, trace_deltas=True)
    assert tracer_verbose.record("s2", TextDeltaEvent(turn_id="t2", step=1, delta="abc")) is not None
    records_verbose = tracer_verbose.read_traces("s2")
    assert len(records_verbose) == 1
    assert records_verbose[0].event_type in DELTA_EVENT_TYPES

    store = SessionStore(tmp_path)
    created = store.create_session(title="Alpha", session_id="alpha")
    assert created.session_id == "alpha"
    with pytest.raises(FileExistsError):
        store.create_session(title="Duplicate", session_id="alpha")
    assert store.ensure_session("alpha", title="Ignored").entry_id == created.entry_id

    for bad_id in ("", " ", ".", "..", "../escape", "a/b", r"a\b"):
        with pytest.raises(ValueError):
            store.session_path(bad_id)
        with pytest.raises(ValueError):
            tracer_default.trace_path(bad_id)


def _extract_imports(file_path: Path) -> list[str]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    return imported


def test_slice5_one_way_dependency_boundaries() -> None:
    pkg_root = Path(__file__).resolve().parents[1] / "src" / "smallest_agent"
    session_dir = pkg_root / "session"
    runtime_dir = pkg_root / "runtime"

    session_forbidden = (
        "smallest_agent.llm",
        "smallest_agent.tools",
        "smallest_agent.runtime",
        "smallest_agent.harness",
        "smallest_agent.driver",
        "smallest_agent.ui",
    )
    for py_file in sorted(session_dir.glob("*.py")):
        for imp in _extract_imports(py_file):
            assert not imp.startswith(session_forbidden), (
                f"{py_file.name} must not import {imp}"
            )

    runtime_forbidden = (
        "smallest_agent.session",
        "smallest_agent.harness",
        "smallest_agent.driver",
        "smallest_agent.ui",
    )
    for py_file in sorted(runtime_dir.glob("*.py")):
        for imp in _extract_imports(py_file):
            assert not imp.startswith(runtime_forbidden), (
                f"{py_file.name} must not import {imp}"
            )
            if py_file.name == "tracer.py":
                assert not imp.startswith(("smallest_agent.llm", "smallest_agent.tools")), (
                    f"tracer.py must not import {imp}"
                )

    for imp in _extract_imports(pkg_root / "harness.py"):
        assert not imp.startswith(("smallest_agent.driver", "smallest_agent.ui")), (
            f"harness.py must not import {imp}"
        )

    driver_forbidden = (
        "openai",
        "smallest_agent.llm",
        "smallest_agent.tools",
        "smallest_agent.runtime",
        "smallest_agent.session",
        "smallest_agent.ui",
    )
    for imp in _extract_imports(pkg_root / "driver.py"):
        assert not imp.startswith(driver_forbidden), (
            f"driver.py must not import {imp}"
        )


def test_harness_accepts_config_overrides_and_reads_empty_traces(tmp_path: Path) -> None:
    cfg = load_config(max_steps=3)
    harness = AgentHarness(tmp_path, FakeAdapter(steps=[]), config=cfg)
    assert harness.config.max_steps == 3
    assert harness.read_traces("missing-session") == []
    assert harness.get_chat_history("missing-session") == []
    assert harness.list_sessions() == []


def test_session_store_header_snapshot_and_load_todos_snapshot(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    created = store.create_session(
        title="Frozen",
        session_id="s_hdr",
        system_prompt="Frozen Header Prompt",
        context_window_tokens=65536,
    )
    assert created.system_prompt == "Frozen Header Prompt"
    assert created.context_window_tokens == 65536
    ensured = store.ensure_session(
        "s_hdr",
        title="Ignored",
        system_prompt="Different Prompt",
        context_window_tokens=1000,
    )
    assert ensured.system_prompt == "Frozen Header Prompt"
    assert ensured.context_window_tokens == 65536

    assert store.load_todos_snapshot("s_hdr") == []
    todos_file = store.session_path("s_hdr").parent / "todos.json"
    todos_file.write_text(
        '{"next_seq": 2, "items": [{"id": "todo_1", "title": "Check store", "status": "open"}]}\n',
        encoding="utf-8",
    )
    snap = store.load_todos_snapshot("s_hdr")
    assert snap == [{"id": "todo_1", "title": "Check store", "status": "open"}]

    with pytest.raises(ValueError):
        store.load_todos_snapshot("../escape")


async def test_abnormal_previous_turn_reminders_for_error_max_steps_and_interrupted(
    tmp_path: Path,
) -> None:
    # 1. Error turn -> next turn gets [Previous Turn] error reminder; turn after that clears it.
    adapter_err = FakeAdapter(
        steps=[
            [ProviderError("STREAM_BROKEN", "Upstream drop", retryable=False, partial=False)],
            AssistantDone(text="Recovered.", finish_reason="stop"),
            AssistantDone(text="Normal follow-up.", finish_reason="stop"),
        ]
    )
    harness_err = AgentHarness(tmp_path, adapter_err, system_prompt="Sys")
    r_err, _ = await harness_err.run_turn("s_abn_err", "Turn 1 fails")
    assert r_err.status == "error"

    r_rec, _ = await harness_err.run_turn("s_abn_err", "Turn 2 recovers")
    assert r_rec.status == "completed"
    u2 = adapter_err.requests[1].messages[-1]
    assert isinstance(u2, UserMessage)
    assert u2.content == "Turn 2 recovers"
    assert any("[Previous Turn]" in rem and "status=error" in rem and "STREAM_BROKEN" in rem for rem in u2.reminders)

    r_ok, _ = await harness_err.run_turn("s_abn_err", "Turn 3 normal")
    assert r_ok.status == "completed"
    u3 = adapter_err.requests[2].messages[-1]
    assert isinstance(u3, UserMessage)
    assert u3.reminders == []

    # 2. max_steps turn -> next turn gets [Previous Turn] max_steps reminder.
    tc = ToolCall(
        id="tc_max_1",
        name="calculator",
        arguments={"expression": "1 + 1"},
        raw_arguments='{"expression":"1 + 1"}',
    )
    adapter_max = FakeAdapter(
        steps=[
            AssistantDone(text="", tool_calls=[tc], finish_reason="tool_calls"),
            AssistantDone(text="Done after max_steps.", finish_reason="stop"),
        ]
    )
    harness_max = AgentHarness(tmp_path, adapter_max, system_prompt="Sys")
    r_max, _ = await harness_max.run_turn("s_abn_max", "Loop", max_steps=1)
    assert r_max.status == "max_steps"

    r_after_max, _ = await harness_max.run_turn("s_abn_max", "Continue")
    assert r_after_max.status == "completed"
    u_after_max = adapter_max.requests[1].messages[-1]
    assert isinstance(u_after_max, UserMessage)
    assert any("[Previous Turn]" in rem and "status=max_steps" in rem for rem in u_after_max.reminders)

    # 3. Interrupted turn -> persisted on disk MessageEntry with pure content & reminder.
    started = asyncio.Event()
    release = asyncio.Event()
    registry = build_default_registry()
    registry.register(_BlockingTool(started, release))
    tc_block = ToolCall(
        id="tc_blk",
        name="blocking_step",
        arguments={"label": "wait"},
        raw_arguments='{"label":"wait"}',
    )
    adapter_int = FakeAdapter(
        steps=[
            AssistantDone(text="", tool_calls=[tc_block], finish_reason="tool_calls"),
            AssistantDone(text="Resumed.", finish_reason="stop"),
        ]
    )
    harness_int = AgentHarness(tmp_path, adapter_int, registry=registry)
    stream = chat(harness_int, "s_abn_int", "Block")

    async def _do_cancel() -> None:
        await started.wait()
        stream.cancel("用户中断")

    cancel_task = asyncio.create_task(_do_cancel())
    async for _ in stream:
        pass
    await cancel_task
    assert stream.result is not None and stream.result.status == "interrupted"

    r_after_int, _ = await harness_int.run_turn("s_abn_int", "Continue after cancel")
    assert r_after_int.status == "completed"
    u_after_int = adapter_int.requests[1].messages[-1]
    assert isinstance(u_after_int, UserMessage)
    assert any("[Previous Turn]" in rem and "status=interrupted" in rem for rem in u_after_int.reminders)
    chat_hist = harness_int.get_chat_history("s_abn_int")
    persisted_u2 = [
        e.message for e in chat_hist if isinstance(e, MessageEntry) and isinstance(e.message, UserMessage)
    ][-1]
    assert persisted_u2.content == "Continue after cancel"
    assert persisted_u2.reminders == u_after_int.reminders


async def test_turn_stream_emits_context_compacted_before_turn_end_and_traces(tmp_path: Path) -> None:
    cfg = load_config(
        openai_api_key="sk-test",
        context_window_tokens=8000,
        compaction_trigger_ratio=0.75,
        compaction_low_watermark_ratio=0.50,
        compaction_protected_turns=2,
    )
    valid_summary = (
        "## Goal & Constraints\nTest harness wiring.\n\n"
        "## Decisions & State Evolution\n- Keep it clean.\n\n"
        "## Completed Work\n- Answered turn 1.\n\n"
        "## Active Context & Open Items\n- Ready for turn 2."
    )
    adapter = FakeAdapter(
        steps=[
            # Turn 1: below 75% (5900 < 6000) -> no compaction
            AssistantDone(
                text="First reply.",
                finish_reason="stop",
                usage=TokenUsage(prompt_tokens=5850, completion_tokens=50, total_tokens=5900),
            ),
            # Turn 2: reaches 75% (5980 + 60 = 6040 >= 6000) -> triggers compaction at turn end
            AssistantDone(
                text="Second reply.",
                finish_reason="stop",
                usage=TokenUsage(prompt_tokens=5980, completion_tokens=60, total_tokens=6040),
            ),
            # Compaction call via AdapterCompactionRunner
            [
                TextDelta(delta=valid_summary[:40]),
                TextDelta(delta=valid_summary[40:]),
                AssistantDone(text=valid_summary, finish_reason="stop"),
            ],
        ]
    )
    harness = AgentHarness(tmp_path, adapter, config=cfg, system_prompt="Sys")

    res1, ev1 = await harness.run_turn("s_harness_comp", "Turn 1")
    assert res1.status == "completed"
    assert not any(isinstance(e, ContextCompactedEvent) for e in ev1)

    res2, ev2 = await harness.run_turn("s_harness_comp", "Turn 2")
    assert res2.status == "completed"
    comp_indices = [i for i, e in enumerate(ev2) if isinstance(e, ContextCompactedEvent)]
    turn_end_indices = [i for i, e in enumerate(ev2) if isinstance(e, TurnEndEvent)]
    assert len(comp_indices) == 1
    assert len(turn_end_indices) == 1
    assert comp_indices[0] < turn_end_indices[0]

    comp_ev = ev2[comp_indices[0]]
    assert isinstance(comp_ev, ContextCompactedEvent)
    assert comp_ev.mode == "structured"
    assert comp_ev.trigger == "threshold"
    assert comp_ev.tokens_before == 6040

    traces = harness.read_traces("s_harness_comp")
    trace_types = [t.event_type for t in traces]
    assert "context_compacted" in trace_types
    assert trace_types.index("context_compacted") < len(trace_types) - 1
    assert trace_types[-1] == "turn_end"


async def test_session_state_aggregation_and_non_mutating_inspect(tmp_path: Path) -> None:
    cfg = load_config(
        openai_api_key="sk-test",
        context_window_tokens=8000,
        compaction_trigger_ratio=0.75,
        compaction_low_watermark_ratio=0.50,
    )
    adapter_1 = FakeAdapter(
        steps=[
            AssistantDone(
                text="",
                tool_calls=[
                    ToolCall(
                        id="tc_todo_state",
                        name="todo_add",
                        arguments={"title": "Keep state intact"},
                        raw_arguments='{"title":"Keep state intact"}',
                    )
                ],
                finish_reason="tool_calls",
                usage=TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
            ),
            AssistantDone(
                text="Added todo_1.",
                finish_reason="stop",
                usage=TokenUsage(prompt_tokens=1500, completion_tokens=100, total_tokens=1600),
            ),
        ]
    )
    harness_1 = AgentHarness(
        tmp_path,
        adapter_1,
        config=cfg,
        system_prompt="Frozen State Prompt",
    )
    created = harness_1.create_session(title="State Test", session_id="s_state")
    assert created.system_prompt == "Frozen State Prompt"
    assert created.context_window_tokens == 8000

    res1, _ = await harness_1.run_turn("s_state", "记住：测试状态聚合")
    assert res1.status == "completed"

    # Append a CompactionEntry to verify active_compaction & compaction_count aggregation
    entries_before = harness_1.store.load_entries("s_state")
    first_kept = next(e.entry_id for e in entries_before if isinstance(e, MessageEntry))
    comp_entry = CompactionEntry(
        mode="structured",
        trigger="threshold",
        summary=(
            "## Goal & Constraints\nKeep state.\n\n"
            "## Decisions & State Evolution\n- None.\n\n"
            "## Completed Work\n- Added todo.\n\n"
            "## Active Context & Open Items\n- todo_1."
        ),
        deterministic_facts=DeterministicFacts(todo_refs=["todo_1 [open]: Keep state intact"]),
        first_kept_entry_id=first_kept,
        compacted_count=0,
        compacted_turns=0,
        revision=1,
        tokens_before=1600,
        tokens_after=600,
    )
    harness_1.store.append_entry("s_state", comp_entry)

    persisted = harness_1.store.load_session_state("s_state")
    assert isinstance(persisted, PersistedSessionState)
    assert persisted.header is not None
    assert persisted.header.system_prompt == "Frozen State Prompt"
    assert len(persisted.compactions) == 1
    assert persisted.active_compaction == comp_entry
    assert len(persisted.memories) == 1
    assert len(persisted.todos) == 1
    assert persisted.todos[0]["id"] == "todo_1"
    assert persisted.todos[0]["title"] == "Keep state intact"
    assert persisted.todos[0]["status"] == "open"

    with pytest.raises(ValueError):
        harness_1.store.load_session_state("../bad")

    # Restart with a fresh harness and inspect get_session_state() BEFORE running the next turn.
    adapter_2 = FakeAdapter(steps=[AssistantDone(text="Resumed ok.", finish_reason="stop")])
    harness_2 = AgentHarness(tmp_path, adapter_2, config=cfg, system_prompt="Other Prompt")

    summary = harness_2.get_session_state("s_state")
    assert isinstance(summary, SessionStateSummary)
    assert summary.session_id == "s_state"
    assert summary.title == "State Test"
    assert summary.context_window_tokens == 8000
    assert summary.estimated_tokens > 0
    assert 0.0 < summary.usage_ratio < 1.0
    assert summary.compaction_count == 1
    assert summary.active_compaction == comp_entry
    assert summary.todos == persisted.todos
    assert len(summary.memories) == 1
    assert summary.traces_count == len(harness_2.read_traces("s_state"))

    # Inspecting state MUST NOT mutate _seen_sessions or falsely clear is_resume!
    assert "s_state" not in harness_2._seen_sessions
    res2, _ = await harness_2.run_turn("s_state", "Next question after inspect")
    assert res2.status == "completed"
    sent_user = adapter_2.requests[0].messages[-1]
    assert isinstance(sent_user, UserMessage)
    assert any("[Todos]" in r and "todo_1: Keep state intact" in r for r in sent_user.reminders)

    # Non-existent session returns clean empty summary without creating disk files
    missing = harness_2.get_session_state("does-not-exist")
    assert missing.estimated_tokens == 0
    assert missing.usage_ratio == 0.0
    assert not harness_2.store.session_exists("does-not-exist")


def test_corrupted_todos_json_degrades_gracefully_and_no_private_context_imports(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path)
    store.create_session(session_id="s_corrupt_null")
    todos_null = store.session_path("s_corrupt_null").parent / "todos.json"
    todos_null.write_text('{"items": null}', encoding="utf-8")
    assert store.load_todos_snapshot("s_corrupt_null") == []
    assert store.load_session_state("s_corrupt_null").todos == []

    store.create_session(session_id="s_corrupt_bytes")
    todos_bytes = store.session_path("s_corrupt_bytes").parent / "todos.json"
    todos_bytes.write_bytes(b"\xff\xfe\xfa\xfb")
    assert store.load_todos_snapshot("s_corrupt_bytes") == []
    assert store.load_session_state("s_corrupt_bytes").todos == []

    # Verify harness.py and driver.py never import private (`_`-prefixed) symbols from session.context.
    pkg_root = Path(__file__).resolve().parents[1] / "src" / "smallest_agent"
    for module_name in ("harness.py", "driver.py"):
        mod_path = pkg_root / module_name
        tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "smallest_agent.session.context":
                for alias in node.names:
                    assert not alias.name.startswith("_"), (
                        f"{module_name} must not import private symbol {alias.name} from session.context"
                    )


async def test_driver_chat_run_chat_prepare_context_and_aclose_releases_lock(
    tmp_path: Path,
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    registry = build_default_registry()
    registry.register(_BlockingTool(started, release))

    tc_block = ToolCall(
        id="tc_aclose",
        name="blocking_step",
        arguments={"label": "wait"},
        raw_arguments='{"label":"wait"}',
    )
    adapter = FakeAdapter(
        steps=[
            AssistantDone(text="", tool_calls=[tc_block], finish_reason="tool_calls"),
            AssistantDone(text="Done after aclose.", finish_reason="stop"),
            AssistantDone(text="Run chat complete.", finish_reason="stop"),
        ]
    )
    harness = AgentHarness(tmp_path, adapter, registry=registry)

    # 1. Explicit prepare_turn_context seam returns PreparedTurn with AgentContext
    prepared = harness.prepare_turn_context("s_prep", "Inspect context", turn_id="t_prep")
    assert isinstance(prepared, PreparedTurn)
    assert prepared.context.turn_id == "t_prep"
    assert prepared.context.user_input == "Inspect context"
    assert prepared.turn_start.turn_id == "t_prep"

    # 2. Early aclose() on driver.chat() unwinds execute_turn and releases session lock
    stream = chat(harness, "s_aclose", "Start blocking")
    seen_types: list[str] = []
    async for ev in stream:
        seen_types.append(ev.type)
        if ev.type == "tool_start":
            await stream.aclose()
            break
    assert "tool_start" in seen_types

    # Subsequent run_chat() on same session_id acquires the lock without deadlocking
    res1, evs1 = await run_chat(harness, "s_aclose", "Next turn")
    assert res1.status == "completed"
    assert res1.final_answer == "Done after aclose."
    assert isinstance(evs1[-1], TurnEndEvent)

    res2, _ = await run_chat(harness, "s_aclose", "Third turn")
    assert res2.status == "completed"
    assert res2.final_answer == "Run chat complete."


def test_prepare_turn_context_loads_entries_once_per_turn(tmp_path: Path) -> None:
    class _CountingStore(SessionStore):
        def __init__(self, cwd: Path) -> None:
            super().__init__(cwd)
            self.load_calls = 0

        def load_entries(self, session_id: str) -> list[Any]:
            self.load_calls += 1
            return super().load_entries(session_id)

    store = _CountingStore(tmp_path)
    harness = AgentHarness(
        tmp_path,
        FakeAdapter(steps=[]),
        store=store,
        system_prompt="Frozen sys",
    )

    prepared1 = harness.prepare_turn_context("s_once", "First message", turn_id="t1")
    assert store.load_calls == 1
    assert prepared1.context.system_prompt == "Frozen sys"
    assert prepared1.context.history == []
    assert prepared1.user_entry.message.content == "First message"

    store.append_entry("s_once", MessageEntry(message=AssistantMessage(content="Ack")))
    store.load_calls = 0

    prepared2 = harness.prepare_turn_context("s_once", "Second message", turn_id="t2")
    assert store.load_calls == 1
    assert prepared2.context.system_prompt == "Frozen sys"
    assert [m.role for m in prepared2.context.history] == ["user", "assistant"]
    assert prepared2.context.history[0].content == "First message"
    assert prepared2.context.history[1].content == "Ack"
    assert prepared2.user_entry.message.content == "Second message"
