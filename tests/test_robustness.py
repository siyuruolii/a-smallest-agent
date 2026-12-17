"""Offline robustness and minimal exception-handling regression tests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from textual.widgets import RichLog, Static

from smallest_agent.config import load_config
from smallest_agent.driver import chat
from smallest_agent.harness import AgentHarness
from smallest_agent.llm.fake_adapter import FakeAdapter
from smallest_agent.runtime.loop import PermissionDecision, run_loop
from smallest_agent.runtime.tracer import Tracer
from smallest_agent.session import ContextConfig, SessionStore, WindowContextBuilder
from smallest_agent.tools import CalculatorTool, ToolRegistry, build_default_registry
from smallest_agent.types import (
    AgentContext,
    AgentEvent,
    AssistantDone,
    AssistantEndEvent,
    AssistantEvent,
    AssistantMessage,
    LLMRequest,
    MemoryItem,
    MessageEntry,
    ProtocolValidationError,
    StepEndEvent,
    TextDelta,
    ToolCall,
    ToolContext,
    ToolEndEvent,
    TurnEndEvent,
    TurnResult,
    TurnStartEvent,
    UserMessage,
)
from smallest_agent.ui.cli import run_cli
from smallest_agent.ui.errors import error_info_from_exception, format_user_error
from smallest_agent.ui.tui import SmallestAgentApp
from smallest_agent.ui.tui import main as tui_main


def _assert_symmetric_events(events: list[AgentEvent]) -> None:
    stack: list[tuple[str, int, str | None]] = []
    for ev in events:
        if ev.type == "turn_start":
            stack.append(("turn", ev.step, None))
        elif ev.type == "turn_end":
            assert stack and stack[-1][0] == "turn"
            stack.pop()
        elif ev.type == "step_start":
            stack.append(("step", ev.step, None))
        elif ev.type == "step_end":
            assert stack and stack[-1] == ("step", ev.step, None)
            stack.pop()
        elif ev.type == "assistant_start":
            stack.append(("assistant", ev.step, None))
        elif ev.type == "assistant_end":
            assert stack and stack[-1] == ("assistant", ev.step, None)
            stack.pop()
        elif ev.type == "tool_start":
            stack.append(("tool", ev.step, ev.call.id))
        elif ev.type == "tool_end":
            if ev.skipped:
                assert not any(kind == "tool" and cid == ev.call.id for kind, _, cid in stack)
            else:
                assert stack and stack[-1] == ("tool", ev.step, ev.call.id)
                stack.pop()
    assert stack == []
    assert isinstance(events[-1], TurnEndEvent)


def _make_context(tmp_path: Path, user_input: str = "hello") -> AgentContext:
    return AgentContext(
        turn_id="turn-robust",
        system_prompt="You are helpful.",
        history=[],
        user_input=user_input,
        tool_context=ToolContext(session_id="s-robust", cwd=tmp_path),
        max_steps=4,
    )


async def test_run_loop_handles_sync_and_midstream_unexpected_adapter_errors(tmp_path: Path) -> None:
    class _SyncCrashAdapter:
        def stream(self, req: LLMRequest) -> AsyncIterator[AssistantEvent]:
            raise RuntimeError("adapter exploded synchronously")

    class _MidStreamCrashAdapter:
        async def stream(self, req: LLMRequest) -> AsyncIterator[AssistantEvent]:
            yield TextDelta(delta="partial text ")
            raise ValueError("unexpected parser crash mid-stream")

    registry = ToolRegistry()
    registry.register(CalculatorTool())

    events_sync = [
        ev async for ev in run_loop(_make_context(tmp_path), _SyncCrashAdapter(), registry)
    ]
    _assert_symmetric_events(events_sync)
    end_sync = events_sync[-1]
    assert isinstance(end_sync, TurnEndEvent)
    assert end_sync.result.status == "error"
    assert end_sync.error is not None
    assert end_sync.error.code == "INTERNAL_ERROR"
    assert "exploded synchronously" in end_sync.error.message
    assert any(
        isinstance(e, AssistantEndEvent) and e.finish_reason == "error" for e in events_sync
    )
    assert any(isinstance(e, StepEndEvent) and e.outcome == "error" for e in events_sync)

    events_mid = [
        ev async for ev in run_loop(_make_context(tmp_path), _MidStreamCrashAdapter(), registry)
    ]
    _assert_symmetric_events(events_mid)
    end_mid = events_mid[-1]
    assert isinstance(end_mid, TurnEndEvent)
    assert end_mid.result.status == "error"
    assert end_mid.error is not None
    assert end_mid.error.code == "INTERNAL_ERROR"
    assert end_mid.error.details.get("partial") is True


async def test_run_loop_permission_policy_exception_fails_closed_and_recovers(tmp_path: Path) -> None:
    class _CrashingPolicy:
        def check(self, tool: Any, args: Any, ctx: ToolContext) -> PermissionDecision:
            raise RuntimeError("policy backend offline")

    registry = ToolRegistry()
    registry.register(CalculatorTool())
    adapter = FakeAdapter(
        steps=[
            AssistantDone(
                tool_calls=[ToolCall(id="call_1", name="calculator", arguments={"expression": "1+1"})],
                finish_reason="tool_calls",
            ),
            AssistantDone(text="Tool was denied safely.", finish_reason="stop"),
        ]
    )

    events = [
        ev
        async for ev in run_loop(
            _make_context(tmp_path, "compute 1+1"),
            adapter,
            registry,
            permission_policy=_CrashingPolicy(),
        )
    ]
    _assert_symmetric_events(events)
    tool_ends = [ev for ev in events if isinstance(ev, ToolEndEvent)]
    assert len(tool_ends) == 1
    assert tool_ends[0].result.ok is False
    assert tool_ends[0].result.error_code == "PERMISSION_DENIED"
    assert "policy backend offline" in (tool_ends[0].result.error or "")

    turn_end = events[-1]
    assert isinstance(turn_end, TurnEndEvent)
    assert turn_end.result.status == "completed"
    assert turn_end.result.final_answer == "Tool was denied safely."


async def test_tracer_degrades_on_write_oserror_and_skips_corrupted_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracer = Tracer(tmp_path)
    harness = AgentHarness(
        tmp_path,
        FakeAdapter(steps=[AssistantDone(text="Still works.", finish_reason="stop")]),
        tracer=tracer,
    )

    with pytest.raises(ValueError):
        tracer.trace_path("../escape")

    # Simulate OSError when appending to traces.jsonl.
    orig_open = Path.open

    def _failing_trace_open(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if self.name == "traces.jsonl" and "a" in mode:
            raise OSError("disk full")
        return orig_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _failing_trace_open)
    result, _ = await harness.run_turn("s_trace_err", "hello")
    assert result.status == "completed"
    assert result.final_answer == "Still works."
    monkeypatch.undo()

    # Now write one valid trace and append corrupted lines to traces.jsonl.
    ev = TurnStartEvent(
        turn_id="t1",
        step=0,
        session_id="s_corrupt_trace",
        user_message=UserMessage(content="hi"),
    )
    assert tracer.record("s_corrupt_trace", ev) is not None
    tpath = tracer.trace_path("s_corrupt_trace")
    with tpath.open("a", encoding="utf-8") as f:
        f.write("{corrupted json line\n")
        f.write('{"event_type": "missing_fields"}\n')
    records = tracer.read_traces("s_corrupt_trace")
    assert len(records) == 1
    assert records[0].turn_id == "t1"


def test_session_store_skips_corrupted_lines_and_broken_sessions(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.create_session(title="Healthy", session_id="s_healthy")
    store.append_entry("s_healthy", MessageEntry(message=UserMessage(content="u1")))
    spath = store.session_path("s_healthy")
    with spath.open("a", encoding="utf-8") as f:
        f.write('{"type": "message", "broken": \n')
        f.write('{"type": "unknown_entry"}\n')
    store.append_entry("s_healthy", MessageEntry(message=AssistantMessage(content="a1")))

    entries = store.load_entries("s_healthy")
    assert len(entries) == 3
    history = store.get_chat_history("s_healthy")
    assert len(history) == 2

    # Create another session directory with corrupted/non-UTF8 bytes in session.jsonl.
    broken_dir = store.sessions_root / "s_broken"
    broken_dir.mkdir(parents=True, exist_ok=True)
    (broken_dir / "session.jsonl").write_bytes(b"\xff\xfe\xfd\nnot-json\n")

    listed = store.list_sessions()
    assert [h.session_id for h in listed] == ["s_healthy"]


async def test_harness_degrades_non_critical_memory_and_compaction_failures(tmp_path: Path) -> None:
    class _BrokenMemoryManager:
        def recall(
            self, session_id: str, user_input: str, *, store: SessionStore
        ) -> list[MemoryItem]:
            raise RuntimeError("memory recall failed")

        def record_turn(
            self,
            session_id: str,
            turn_result: TurnResult,
            *,
            user_input: str,
            store: SessionStore,
        ) -> list[MemoryItem]:
            raise RuntimeError("memory record failed")

    class _BrokenPostTurnCompactionBuilder(WindowContextBuilder):
        async def maybe_compact_after_turn(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("compaction runner crashed")

    harness = AgentHarness(
        tmp_path,
        FakeAdapter(steps=[AssistantDone(text="Main answer ok.", finish_reason="stop")]),
        memory_manager=_BrokenMemoryManager(),
        context_builder=_BrokenPostTurnCompactionBuilder(ContextConfig()),
    )

    result, events = await harness.run_turn("s_hooks", "test prompt")
    assert result.status == "completed"
    assert result.final_answer == "Main answer ok."
    assert isinstance(events[-1], TurnEndEvent)
    assert events[-1].result.status == "completed"


async def test_harness_drive_catches_protocol_and_storage_errors_and_releases_lock(
    tmp_path: Path,
) -> None:
    # 1. ProtocolValidationError in persisted session -> clean PROTOCOL_ERROR TurnEndEvent
    store = SessionStore(tmp_path)
    store.create_session(session_id="s_proto")
    # Write a dangling AssistantMessage with tool_calls (missing ToolMessage) directly to session.jsonl
    bad_entry = MessageEntry(
        message=AssistantMessage(
            content="",
            tool_calls=[ToolCall(id="call_orphan", name="calculator", arguments={"expression": "1+1"})],
        )
    )
    store.append_entry("s_proto", bad_entry)

    harness = AgentHarness(
        tmp_path,
        FakeAdapter(steps=[AssistantDone(text="Should not run.", finish_reason="stop")]),
        store=store,
    )
    stream = chat(harness, "s_proto", "next question")
    events = [ev async for ev in stream]
    assert len(events) == 1
    assert isinstance(events[0], TurnEndEvent)
    assert events[0].result.status == "error"
    assert events[0].error is not None
    assert events[0].error.code == "PROTOCOL_ERROR"
    assert stream.result is not None
    assert stream.result.error is not None
    assert stream.result.error.code == "PROTOCOL_ERROR"

    # 2. Storage OSError inside _drive() -> clean STORAGE_ERROR TurnEndEvent and lock released
    class _FailingAppendStore(SessionStore):
        def __init__(self, cwd: Path) -> None:
            super().__init__(cwd)
            self.fail = True

        def append_entries(self, session_id: str, entries: Sequence[Any]) -> None:
            if self.fail:
                raise OSError("read-only filesystem")
            super().append_entries(session_id, entries)

    flaky_store = _FailingAppendStore(tmp_path)
    harness2 = AgentHarness(
        tmp_path,
        FakeAdapter(steps=[AssistantDone(text="Recovered after storage fix.", finish_reason="stop")]),
        store=flaky_store,
    )
    res_err, evs_err = await harness2.run_turn("s_io", "first")
    assert res_err.status == "error"
    assert res_err.error is not None
    assert res_err.error.code == "STORAGE_ERROR"
    assert isinstance(evs_err[-1], TurnEndEvent)

    # Lock must be released so a second turn on the same session succeeds once storage recovers.
    flaky_store.fail = False
    res_ok, _ = await asyncio.wait_for(harness2.run_turn("s_io", "second"), timeout=2.0)
    assert res_ok.status == "completed"
    assert res_ok.final_answer == "Recovered after storage fix."


async def test_harness_mid_turn_persistence_failure_preserves_closed_steps_and_closes_active_step(
    tmp_path: Path,
) -> None:
    class _FailOnSecondStepStore(SessionStore):
        def __init__(self, cwd: Path) -> None:
            super().__init__(cwd)
            self.step_writes = 0

        def append_entries(self, session_id: str, entries: Sequence[Any]) -> None:
            if any(
                isinstance(e, MessageEntry) and isinstance(e.message, AssistantMessage)
                for e in entries
            ):
                self.step_writes += 1
                if self.step_writes == 2:
                    raise OSError("disk full on step 2")
            super().append_entries(session_id, entries)

    adapter = FakeAdapter(
        steps=[
            AssistantDone(
                tool_calls=[ToolCall(id="c1", name="calculator", arguments={"expression": "2+2"})],
                finish_reason="tool_calls",
            ),
            AssistantDone(
                tool_calls=[ToolCall(id="c2", name="calculator", arguments={"expression": "3+3"})],
                finish_reason="tool_calls",
            ),
        ]
    )
    harness = AgentHarness(tmp_path, adapter, store=_FailOnSecondStepStore(tmp_path))
    result, events = await harness.run_turn("s_mid_io", "two steps")

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "STORAGE_ERROR"
    assert result.steps_executed == 1
    assert len(result.new_messages) == 3  # UserMessage + Step 1 AssistantMessage + ToolMessage

    step_ends = [e for e in events if isinstance(e, StepEndEvent)]
    assert len(step_ends) == 2
    assert step_ends[0].step == 1
    assert step_ends[0].outcome == "continue"
    assert step_ends[1].step == 2
    assert step_ends[1].outcome == "error"
    assert isinstance(events[-1], TurnEndEvent)


async def test_cli_handles_invalid_config_and_bad_commands_without_crashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MAX_STEPS", "0")
    err_outputs: list[str] = []
    exit_code = await run_cli(cwd=tmp_path, demo=True, output_writer=err_outputs.append)
    assert exit_code == 1
    rendered = "".join(err_outputs)
    assert "[error]" in rendered
    assert "配置参数无效" in rendered

    monkeypatch.delenv("MAX_STEPS", raising=False)

    # Invalid session_id passed to run_cli returns exit code 1 with readable error.
    bad_sess_outputs: list[str] = []
    bad_sess_code = await run_cli(
        cwd=tmp_path,
        session_id="../bad",
        demo=True,
        output_writer=bad_sess_outputs.append,
    )
    assert bad_sess_code == 1
    assert "[error]" in "".join(bad_sess_outputs)

    inputs = iter(["/switch ../bad", "/status", "hello", "/exit"])

    async def _reader(_prompt: str) -> str:
        return next(inputs)

    class _StatusCrashHarness(AgentHarness):
        def get_session_state(self, session_id: str) -> Any:
            raise OSError("status read failed")

    ok_outputs: list[str] = []
    harness = _StatusCrashHarness(
        tmp_path,
        FakeAdapter(steps=[AssistantDone(text="Hello back!", finish_reason="stop")]),
        config=load_config(openai_api_key="sk-test"),
    )
    code_ok = await run_cli(
        harness=harness,
        input_reader=_reader,
        output_writer=ok_outputs.append,
    )
    assert code_ok == 0
    full_out = "".join(ok_outputs)
    assert "Session not found: ../bad" in full_out
    assert "[error]" in full_out
    assert "Hello back!" in full_out
    assert "Bye." in full_out


async def test_tui_worker_catches_unexpected_stream_error_and_stays_usable(tmp_path: Path) -> None:
    class _ExplodingHarness(AgentHarness):
        def __init__(self, cwd: Path) -> None:
            super().__init__(
                cwd,
                FakeAdapter(steps=[AssistantDone(text="Recovered in TUI.", finish_reason="stop")]),
                config=load_config(openai_api_key="sk-test"),
            )
            self.should_explode = True

        def execute_turn(self, session_id: str, user_input: str, **kwargs: Any) -> Any:
            if self.should_explode:
                self.should_explode = False
                raise RuntimeError("unexpected execute_turn boom")
            return super().execute_turn(session_id, user_input, **kwargs)

    harness = _ExplodingHarness(tmp_path)
    app = SmallestAgentApp(harness=harness)

    async with app.run_test() as pilot:
        await pilot.pause()
        app._run_turn_worker(app.current_session_id, "first try")
        await app.workers.wait_for_complete()
        await pilot.pause()

        chat_text = " ".join(" ".join(line.text for line in app.query_one("#chat-log", RichLog).lines).split())
        assert "[Error]" in chat_text
        assert "unexpected execute_turn boom" in chat_text
        assert str(app.query_one("#streaming-preview", Static).content) == ""
        assert app.current_session_id not in app._active_streams

        # Second turn succeeds because active stream lock/state was cleaned up.
        app._run_turn_worker(app.current_session_id, "second try")
        await app.workers.wait_for_complete()
        await pilot.pause()

        chat_text_after = " ".join(" ".join(line.text for line in app.query_one("#chat-log", RichLog).lines).split())
        assert "Assistant: Recovered in TUI." in chat_text_after


def test_tui_main_exits_nonzero_on_invalid_session_id(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        tui_main(["--cwd", str(tmp_path), "--session", "../bad", "--demo"])
    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert "[error]" in captured.err


async def test_tui_worker_catches_status_bar_read_error_at_turn_start(tmp_path: Path) -> None:
    class _StateCrashHarness(AgentHarness):
        def __init__(self, cwd: Path) -> None:
            super().__init__(
                cwd,
                FakeAdapter(steps=[AssistantDone(text="Should not run", finish_reason="stop")]),
                config=load_config(openai_api_key="sk-test"),
            )
            self.fail_state = False

        def get_session_state(self, session_id: str) -> Any:
            if self.fail_state:
                raise OSError("cannot read session state")
            return super().get_session_state(session_id)

    harness = _StateCrashHarness(tmp_path)
    app = SmallestAgentApp(harness=harness)

    async with app.run_test() as pilot:
        await pilot.pause()
        harness.fail_state = True
        app._run_turn_worker(app.current_session_id, "hello")
        await app.workers.wait_for_complete()
        await pilot.pause()

        chat_text = " ".join(" ".join(line.text for line in app.query_one("#chat-log", RichLog).lines).split())
        assert "[Error]" in chat_text
        assert "cannot read session state" in chat_text
        assert app.current_session_id not in app._active_streams


def test_error_info_from_exception_and_formatting() -> None:
    proto_err = error_info_from_exception(ProtocolValidationError("bad pairing"))
    assert proto_err.code == "PROTOCOL_ERROR"
    assert "协议不一致" in format_user_error(proto_err)

    io_err = error_info_from_exception(OSError("permission denied"))
    assert io_err.code == "STORAGE_ERROR"
    assert "存储读写失败" in format_user_error(io_err)
