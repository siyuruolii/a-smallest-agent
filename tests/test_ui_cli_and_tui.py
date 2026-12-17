"""Offline tests for Slice 8: AST layering checks, thin async CLI, and Textual TUI."""

from __future__ import annotations

import ast
import asyncio
import json
import signal
from pathlib import Path
from typing import Any

import pytest
from pydantic import Field
from textual.widgets import Button, Input, ListView, RichLog, Static

from smallest_agent.config import load_config
from smallest_agent.harness import AgentHarness
from smallest_agent.llm.fake_adapter import FakeAdapter
from smallest_agent.tools import (
    AgentTool,
    ToolArgs,
    ToolExecutionOutput,
    ToolPromptSpec,
    build_default_registry,
)
from smallest_agent.types import (
    AssistantDone,
    AssistantMessage,
    CompactionEntry,
    ContextCompactedEvent,
    DeterministicFacts,
    ErrorInfo,
    LLMRequest,
    MemoryItem,
    MessageEntry,
    TextDelta,
    ThinkingDelta,
    TokenUsage,
    ToolCall,
    ToolCallDelta,
    ToolContext,
    ToolMessage,
    TurnEndEvent,
    TurnResult,
    TurnStartEvent,
    UserMessage,
)
from smallest_agent.ui.cli import build_harness, run_cli
from smallest_agent.ui.tui import SessionListItem, SmallestAgentApp

UI_DIR = Path(__file__).resolve().parents[1] / "src" / "smallest_agent" / "ui"
FORBIDDEN_MODULE_PREFIXES = (
    "openai",
    "smallest_agent.llm",
    "smallest_agent.tools",
    "smallest_agent.runtime",
    "smallest_agent.session",
)


class _BlockingArgs(ToolArgs):
    label: str = Field(..., description="Operation label.")


class _BlockingTool(AgentTool[_BlockingArgs]):
    name = "blocking_op"
    args_model = _BlockingArgs
    read_only = True
    prompt_spec = ToolPromptSpec(
        summary="Wait until released or cancelled.",
        when_to_use=["Cooperative cancellation testing."],
        when_not_to_use=["Production tasks."],
        boundaries=["Test helper only."],
        examples=[("Wait", {"label": "work"})],
    )

    def __init__(self, started: asyncio.Event, release: asyncio.Event) -> None:
        self._started = started
        self._release = release

    async def execute(self, args: _BlockingArgs, ctx: ToolContext) -> ToolExecutionOutput:
        self._started.set()
        await self._release.wait()
        return ToolExecutionOutput(output=f"done:{args.label}")


def _collect_imports(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def _make_tool_then_answer_adapter(
    *,
    thought_step1: str = "Need calculator to compute 6 * 7.",
    thought_step2: str = "Got calculator result 42.",
    final_answer: str = "The answer is 42.",
) -> FakeAdapter:
    call = ToolCall(
        id="call_calc_1",
        name="calculator",
        arguments={"expression": "6 * 7"},
        raw_arguments='{"expression": "6 * 7"}',
    )

    def step1(_req: LLMRequest) -> list[Any]:
        return [
            ThinkingDelta(delta=thought_step1),
            ToolCallDelta(index=0, call_id=call.id, name=call.name, arguments_delta=call.raw_arguments),
            AssistantDone(
                text="",
                thought=thought_step1,
                tool_calls=[call],
                finish_reason="tool_calls",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=8, total_tokens=18),
            ),
        ]

    def step2(req: LLMRequest) -> list[Any]:
        tool_msgs = [m for m in req.messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 1
        assert "42" in tool_msgs[0].output
        return [
            ThinkingDelta(delta=thought_step2),
            TextDelta(delta=final_answer[:10]),
            TextDelta(delta=final_answer[10:]),
            AssistantDone(
                text=final_answer,
                thought=thought_step2,
                tool_calls=[],
                finish_reason="stop",
                usage=TokenUsage(prompt_tokens=15, completion_tokens=10, total_tokens=25),
            ),
        ]

    return FakeAdapter([step1, step2])


def test_ui_layer_ast_imports_and_no_threaded_workers() -> None:
    py_files = sorted(UI_DIR.glob("*.py"))
    assert py_files, "Expected files under src/smallest_agent/ui/"

    for py_file in py_files:
        imported = _collect_imports(py_file)
        for mod in imported:
            for forbidden in FORBIDDEN_MODULE_PREFIXES:
                assert mod != forbidden and not mod.startswith(f"{forbidden}."), (
                    f"{py_file.name} imported forbidden module {mod!r}"
                )

    tui_path = UI_DIR / "tui.py"
    tui_tree = ast.parse(tui_path.read_text(encoding="utf-8"), filename=str(tui_path))
    work_decorators: list[ast.Call] = []
    for node in ast.walk(tui_tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call):
                    func_name = (
                        dec.func.id
                        if isinstance(dec.func, ast.Name)
                        else dec.func.attr
                        if isinstance(dec.func, ast.Attribute)
                        else None
                    )
                    if func_name == "work":
                        work_decorators.append(dec)
                        for kw in dec.keywords:
                            if kw.arg == "thread":
                                assert isinstance(kw.value, ast.Constant)
                                assert kw.value.value is False, (
                                    "tui.py must not use @work(thread=True)"
                                )
    assert work_decorators, "Expected at least one native @work async worker in tui.py"


async def test_cli_multi_session_history_and_streaming(tmp_path: Path) -> None:
    def multi_turn_script(req: LLMRequest) -> list[Any]:
        user_msgs = [m.content for m in req.messages if isinstance(m, UserMessage)]
        tool_msgs = [m for m in req.messages if isinstance(m, ToolMessage)]
        latest_user = user_msgs[-1]
        if latest_user == "compute":
            if not tool_msgs:
                call = ToolCall(
                    id="c_win1",
                    name="calculator",
                    arguments={"expression": "6 * 7"},
                    raw_arguments='{"expression":"6 * 7"}',
                )
                return [
                    ThinkingDelta(delta="Calculating 6 * 7"),
                    ToolCallDelta(index=0, call_id=call.id, name=call.name, arguments_delta=call.raw_arguments),
                    AssistantDone(text="", thought="Calculating 6 * 7", tool_calls=[call], finish_reason="tool_calls"),
                ]
            return [
                ThinkingDelta(delta="Done"),
                TextDelta(delta="Win1 "),
                TextDelta(delta="result=42"),
                AssistantDone(text="Win1 result=42", thought="Done", finish_reason="stop"),
            ]
        return [
            TextDelta(delta=f"Reply:{latest_user}"),
            AssistantDone(text=f"Reply:{latest_user}", finish_reason="stop"),
        ]

    harness = AgentHarness(
        tmp_path,
        FakeAdapter([multi_turn_script, multi_turn_script, multi_turn_script]),
        config=load_config(),
    )
    win1 = harness.create_session(title="Window 1", session_id="win1")

    commands = iter(
        [
            "/help",
            "compute",
            "/status",
            "/new Window 2",
            "hello win2",
            "/sessions",
            f"/switch {win1.session_id}",
            "/history",
            "/quit",
        ]
    )
    outputs: list[str] = []

    async def fake_reader(_prompt: str) -> str:
        try:
            return next(commands)
        except StopIteration as exc:
            raise EOFError from exc

    exit_code = await run_cli(
        harness=harness,
        session_id=win1.session_id,
        input_reader=fake_reader,
        output_writer=outputs.append,
    )
    assert exit_code == 0

    rendered = "".join(outputs)
    assert "[thinking] Calculating 6 * 7" in rendered
    assert "[tool:start] calculator" in rendered
    assert "[tool:end] calculator [ok]" in rendered
    assert "[assistant] Win1 result=42" in rendered
    assert "[turn:end] status=completed" in rendered
    assert "Compactions: 0" in rendered
    assert "Created and switched to session:" in rendered
    assert "Window 1" in rendered
    assert "Window 2" in rendered
    assert f"Switched to session: {win1.session_id}" in rendered

    history_section = rendered.split(f"Switched to session: {win1.session_id}")[1]
    assert "[user] compute" in history_section
    assert "[assistant] Win1 result=42" in history_section
    assert "RAW_TOOL_SECRET" not in history_section
    assert '"expression"' not in history_section
    assert "hello win2" not in history_section

    sessions = harness.list_sessions()
    assert len(sessions) == 2
    win2_id = next(s.session_id for s in sessions if s.session_id != win1.session_id)
    win2_history = harness.get_chat_history(win2_id)
    assert [e.message.content for e in win2_history if isinstance(e, MessageEntry)] == [
        "hello win2",
        "Reply:hello win2",
    ]


async def test_cli_cooperative_sigint_cancellation(tmp_path: Path) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    registry = build_default_registry()
    registry.register(_BlockingTool(started, release))

    call = ToolCall(
        id="call_block_1",
        name="blocking_op",
        arguments={"label": "slow"},
        raw_arguments='{"label":"slow"}',
    )
    adapter = FakeAdapter(
        [
            [
                ThinkingDelta(delta="Starting slow op"),
                AssistantDone(text="", thought="Starting slow op", tool_calls=[call], finish_reason="tool_calls"),
            ]
        ]
    )
    harness = AgentHarness(tmp_path, adapter, registry=registry, config=load_config())

    prompts = iter(["run blocking", "/exit"])
    outputs: list[str] = []

    async def fake_reader(_prompt: str) -> str:
        return next(prompts)

    async def trigger_sigint() -> None:
        await asyncio.wait_for(started.wait(), timeout=2.0)
        handler = signal.getsignal(signal.SIGINT)
        assert callable(handler)
        handler(signal.SIGINT, None)

    sigint_task = asyncio.create_task(trigger_sigint())
    try:
        exit_code = await run_cli(
            harness=harness,
            session_id="cli-cancel",
            input_reader=fake_reader,
            output_writer=outputs.append,
        )
    finally:
        release.set()
        await sigint_task

    assert exit_code == 0
    rendered = "".join(outputs)
    assert "[interrupt] Cancelling turn (用户中断)..." in rendered
    assert "[tool:end] blocking_op [interrupted]" in rendered
    assert "[turn:end] status=interrupted" in rendered

    entries = harness.get_entries("cli-cancel")
    tool_entries = [
        e.message for e in entries if isinstance(e, MessageEntry) and isinstance(e.message, ToolMessage)
    ]
    assert len(tool_entries) == 1
    assert tool_entries[0].interrupted is True
    assert tool_entries[0].output == ""
    assert tool_entries[0].error == "用户中断"


async def test_cli_demo_mode_offline(tmp_path: Path) -> None:
    harness = build_harness(cwd=tmp_path, demo=True)
    prompts = iter(["check weather in Shanghai", "/exit"])
    outputs: list[str] = []

    async def fake_reader(_prompt: str) -> str:
        return next(prompts)

    exit_code = await run_cli(
        harness=harness,
        session_id="demo-cli",
        demo=True,
        input_reader=fake_reader,
        output_writer=outputs.append,
    )
    assert exit_code == 0
    rendered = "".join(outputs)
    assert "[tool:start] weather" in rendered
    assert "[assistant] [demo]" in rendered
    assert "[turn:end] status=completed" in rendered


async def test_tui_multi_session_tool_inspector_and_history_filter(tmp_path: Path) -> None:
    def scripted_steps(req: LLMRequest) -> list[Any]:
        user_msgs = [m.content for m in req.messages if isinstance(m, UserMessage)]
        tool_msgs = [m for m in req.messages if isinstance(m, ToolMessage)]
        latest = user_msgs[-1]
        if "6 * 7" in latest:
            if not tool_msgs:
                call = ToolCall(
                    id="tui_calc_1",
                    name="calculator",
                    arguments={"expression": "6 * 7"},
                    raw_arguments='{"expression":"6 * 7"}',
                )
                return [
                    ThinkingDelta(delta="Computing 6 * 7 in TUI"),
                    ToolCallDelta(index=0, call_id=call.id, name=call.name, arguments_delta=call.raw_arguments),
                    AssistantDone(
                        text="",
                        thought="Computing 6 * 7 in TUI",
                        tool_calls=[call],
                        finish_reason="tool_calls",
                    ),
                ]
            return [
                ThinkingDelta(delta="Calculator finished"),
                TextDelta(delta="Result is 42."),
                AssistantDone(text="Result is 42.", thought="Calculator finished", finish_reason="stop"),
            ]
        return [
            ThinkingDelta(delta="Direct answer"),
            TextDelta(delta=f"Win2 says: {latest}"),
            AssistantDone(text=f"Win2 says: {latest}", thought="Direct answer", finish_reason="stop"),
        ]

    harness = AgentHarness(
        tmp_path,
        FakeAdapter([scripted_steps, scripted_steps, scripted_steps]),
        config=load_config(),
    )
    win1 = harness.create_session(title="Window 1", session_id="win1")
    harness.store.append_memories(
        win1.session_id,
        [MemoryItem(content="User prefers concise calculator outputs.", source="test")],
    )

    app = SmallestAgentApp(harness=harness, cwd=tmp_path, session_id=win1.session_id)
    async with app.run_test() as pilot:
        chat_input = app.query_one("#chat-input", Input)
        chat_input.value = "Remember my calculator preference and calculate 6 * 7"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        chat_log = app.query_one("#chat-log", RichLog)
        chat_text = "\n".join(line.text for line in chat_log.lines)
        assert "User: Remember my calculator preference and calculate 6 * 7" in chat_text
        assert "Assistant: Result is 42." in chat_text
        assert "[tool:start]" not in chat_text
        assert '"expression"' not in chat_text

        inspector_log = app.query_one("#inspector-log", RichLog)
        inspector_text = "\n".join(line.text for line in inspector_log.lines)
        assert "[thought] Computing 6 * 7 in TUI" in inspector_text
        assert "[tool:start] calculator" in inspector_text
        assert "[tool:end] calculator [ok]" in inspector_text
        assert "[memory:recalled]" in inspector_text

        summary_widget = app.query_one("#inspector-summary", Static)
        summary_text = str(summary_widget.content)
        assert "Ctx:" in summary_text
        assert "Compactions:" in summary_text
        assert "Todos:" in summary_text
        assert "Traces:" in summary_text
        assert "Memories:" in summary_text
        traces = harness.read_traces(win1.session_id)
        memories = harness.get_memories(win1.session_id)
        state = harness.get_session_state(win1.session_id)
        expected_pct = max(0, round(state.usage_ratio * 100))
        open_todos = sum(1 for item in state.todos if item.get("status") == "open")
        assert (
            f"Ctx: {expected_pct}% | Compactions: {state.compaction_count} | "
            f"Todos: {open_todos} open | Memories: {len(memories)} | Traces: {len(traces)}"
        ) == summary_text
        assert len(traces) > 0
        assert len(memories) >= 1

        # Create Window 2 via New Session button
        await pilot.click("#new-session-btn")
        await pilot.pause()
        win2_id = app.current_session_id
        assert win2_id != win1.session_id

        chat_log_win2 = "\n".join(line.text for line in chat_log.lines)
        assert "Result is 42." not in chat_log_win2

        chat_input.value = "hello window 2"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        chat_log_win2 = "\n".join(line.text for line in chat_log.lines)
        assert "Assistant: Win2 says: hello window 2" in chat_log_win2
        assert "Result is 42." not in chat_log_win2

        # Switch back to Window 1 via ListView selection
        session_list = app.query_one("#session-list", ListView)
        win1_index = next(
            idx
            for idx, item in enumerate(session_list.children)
            if isinstance(item, SessionListItem) and item.session_id == win1.session_id
        )
        session_list.index = win1_index
        session_list.action_select_cursor()
        await pilot.pause()

        assert app.current_session_id == win1.session_id
        restored_chat = "\n".join(line.text for line in chat_log.lines)
        assert "Assistant: Result is 42." in restored_chat
        assert "hello window 2" not in restored_chat
        restored_inspector = "\n".join(line.text for line in inspector_log.lines)
        assert "[memory] User prefers concise calculator outputs." in restored_inspector
        assert "[tool:end] calculator [ok]" in restored_inspector


async def test_tui_cooperative_interrupt_ctrl_x(tmp_path: Path) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    registry = build_default_registry()
    registry.register(_BlockingTool(started, release))

    call = ToolCall(
        id="tui_block_1",
        name="blocking_op",
        arguments={"label": "wait"},
        raw_arguments=json.dumps({"label": "wait"}),
    )
    adapter = FakeAdapter(
        [
            [
                ThinkingDelta(delta="Running blocking tool"),
                AssistantDone(
                    text="",
                    thought="Running blocking tool",
                    tool_calls=[call],
                    finish_reason="tool_calls",
                ),
            ]
        ]
    )
    harness = AgentHarness(tmp_path, adapter, registry=registry, config=load_config())

    app = SmallestAgentApp(harness=harness, cwd=tmp_path, session_id="tui-cancel")
    try:
        async with app.run_test() as pilot:
            chat_input = app.query_one("#chat-input", Input)
            chat_input.value = "start blocking task"
            await pilot.press("enter")

            await asyncio.wait_for(started.wait(), timeout=2.0)
            await pilot.press("ctrl+x")
            await app.workers.wait_for_complete()
            await pilot.pause()

            status_text = str(app.query_one("#status-bar", Static).content)
            assert "Status: interrupted" in status_text

            inspector_text = "\n".join(
                line.text for line in app.query_one("#inspector-log", RichLog).lines
            )
            assert "[tool:end] blocking_op [interrupted]" in inspector_text

            tool_msgs = [
                e.message
                for e in harness.get_entries("tui-cancel")
                if isinstance(e, MessageEntry) and isinstance(e.message, ToolMessage)
            ]
            assert len(tool_msgs) == 1
            assert tool_msgs[0].interrupted is True
            assert tool_msgs[0].output == ""
            assert tool_msgs[0].error == "用户中断"
    finally:
        release.set()


async def test_tui_multisession_state_reconstruction_and_restart_recovery(tmp_path: Path) -> None:
    cfg = load_config(openai_api_key="sk-test", context_window_tokens=8000)
    (tmp_path / "notes.md").write_text("alpha\nbeta\n", encoding="utf-8")

    # Seed Window 1 with real tool calls, reminders, structured compaction, memory, todos, and a failed turn
    tc_read = ToolCall(
        id="c_read_1",
        name="read_docs",
        arguments={"path": "notes.md", "start_line": 1, "max_lines": 10},
        raw_arguments='{"path":"notes.md"}',
    )
    tc_todo1 = ToolCall(
        id="c_todo_1",
        name="todo_add",
        arguments={"title": "Audit notes.md"},
        raw_arguments='{"title":"Audit notes.md"}',
    )
    tc_todo2 = ToolCall(
        id="c_todo_2",
        name="todo_add",
        arguments={"title": "Ship release"},
        raw_arguments='{"title":"Ship release"}',
    )
    tc_done1 = ToolCall(
        id="c_todo_done",
        name="todo_complete",
        arguments={"todo_id": "todo_1"},
        raw_arguments='{"todo_id":"todo_1"}',
    )
    adapter_seed = FakeAdapter(
        steps=[
            [
                ThinkingDelta(delta="Inspecting notes and tracking todos."),
                AssistantDone(
                    text="",
                    thought="Inspecting notes and tracking todos.",
                    tool_calls=[tc_read, tc_todo1, tc_todo2, tc_done1],
                    finish_reason="tool_calls",
                    usage=TokenUsage(prompt_tokens=1200, completion_tokens=80, total_tokens=1280),
                ),
            ],
            AssistantDone(
                text="Checked notes.md and updated todos.",
                thought="Finished inspecting.",
                finish_reason="stop",
                usage=TokenUsage(prompt_tokens=1900, completion_tokens=100, total_tokens=2000),
            ),
        ]
    )
    harness_seed = AgentHarness(tmp_path, adapter_seed, config=cfg, system_prompt="Frozen TUI Prompt")
    harness_seed.create_session(title="Window 1", session_id="win1")
    harness_seed.store.append_memories(
        "win1",
        [MemoryItem(content="Always inspect notes.md before deploying.", source="user_input")],
    )
    res_w1, _ = await harness_seed.run_turn("win1", "Read notes and manage todos")
    assert res_w1.status == "completed"

    # Append a structured CompactionEntry with DeterministicFacts + matching ContextCompactedEvent
    w1_entries = harness_seed.store.load_entries("win1")
    first_kept_w1 = next(e.entry_id for e in w1_entries if isinstance(e, MessageEntry))
    comp_w1 = CompactionEntry(
        mode="structured",
        trigger="threshold",
        summary=(
            "## Goal & Constraints\nAudit notes.\n\n"
            "## Decisions & State Evolution\n- Initial -> Verified.\n\n"
            "## Completed Work\n- Read notes.md.\n\n"
            "## Active Context & Open Items\n- todo_2 open."
        ),
        deterministic_facts=DeterministicFacts(
            files_read=["notes.md (lines 1-2 of 2)"],
            todo_refs=["todo_1 [open -> done]: Audit notes.md", "todo_2 [open]: Ship release"],
        ),
        first_kept_entry_id=first_kept_w1,
        compacted_count=2,
        compacted_turns=1,
        revision=1,
        tokens_before=6100,
        tokens_after=2400,
    )
    harness_seed.store.append_entry("win1", comp_w1)
    harness_seed.tracer.record(
        "win1",
        ContextCompactedEvent(
            turn_id="t_comp_1",
            step=2,
            mode="structured",
            trigger="threshold",
            revision=1,
            tokens_before=6100,
            tokens_after=2400,
            compacted_turns=1,
        ),
    )

    # Also add a failed turn in win1 (persisted UserMessage + TurnStartEvent/TurnEndEvent error in traces)
    failed_user_msg = UserMessage(content="Trigger failure", reminders=["[Todos] 1 open"])
    harness_seed.store.append_entry("win1", MessageEntry(message=failed_user_msg))
    harness_seed.tracer.record(
        "win1",
        TurnStartEvent(turn_id="t_err_1", step=0, session_id="win1", user_message=failed_user_msg),
    )
    err_info = ErrorInfo(code="TIMEOUT", message="Upstream timed out after 30s")
    harness_seed.tracer.record(
        "win1",
        TurnEndEvent(
            turn_id="t_err_1",
            step=1,
            result=TurnResult(turn_id="t_err_1", session_id="win1", status="error", error=err_info),
            error=err_info,
        ),
    )

    # Seed Window 2 with isolated todos, sliding_window compaction, and different chat
    harness_seed.create_session(title="Window 2", session_id="win2")
    (harness_seed.store.session_path("win2").parent / "todos.json").write_text(
        '{"next_seq": 2, "items": [{"id": "todo_1", "title": "Win2 exclusive task", "status": "open"}]}\n',
        encoding="utf-8",
    )
    harness_seed.store.append_entries(
        "win2",
        [
            MessageEntry(message=UserMessage(content="Win2 question")),
            MessageEntry(message=AssistantMessage(content="Win2 answer")),
            CompactionEntry(
                mode="sliding_window",
                trigger="threshold",
                summary="",
                deterministic_facts=DeterministicFacts(tool_facts=["calculator: 2 + 2 = 4"]),
                first_kept_entry_id="",
                compacted_count=2,
                compacted_turns=1,
                revision=1,
                tokens_before=6200,
                tokens_after=3100,
                fallback_reason="timeout",
            ),
        ],
    )

    # Fresh harness & fresh SmallestAgentApp simulating restart
    harness_restarted = AgentHarness(tmp_path, FakeAdapter([]), config=cfg, system_prompt="Frozen TUI Prompt")
    app = SmallestAgentApp(harness=harness_restarted, cwd=tmp_path, session_id="win1")

    async with app.run_test() as pilot:
        await pilot.pause()

        chat_log = app.query_one("#chat-log", RichLog)
        status_bar = app.query_one("#status-bar", Static)
        inspector_summary = app.query_one("#inspector-summary", Static)
        inspector_log = app.query_one("#inspector-log", RichLog)

        w1_chat = " ".join(line.text.strip() for line in chat_log.lines)
        assert "User: Read notes and manage todos" in w1_chat
        assert "Assistant: Checked notes.md and updated todos." in w1_chat
        assert "Compacted: structured #1 | trigger=threshold | turns=1 | 6100 -> 2400 tokens" in w1_chat
        assert "User: Trigger failure" in w1_chat
        assert "[Error] 模型请求超时" in w1_chat
        assert "<system-reminder>" not in w1_chat
        assert "<compaction_summary>" not in w1_chat

        w1_status = str(status_bar.content)
        w1_state = harness_restarted.get_session_state("win1")
        w1_pct = max(0, round(w1_state.usage_ratio * 100))
        assert f"Session: win1 | Ctx: {w1_pct}% ({w1_state.estimated_tokens}/8000) | Status: Ready" == w1_status

        w1_summary = str(inspector_summary.content)
        assert (
            f"Ctx: {w1_pct}% | Compactions: 1 | Todos: 1 open | "
            f"Memories: {len(w1_state.memories)} | Traces: {w1_state.traces_count}"
        ) == w1_summary

        w1_inspector = " ".join(line.text.strip() for line in inspector_log.lines)
        assert "[compaction:active] mode=structured trigger=threshold rev=1 turns=1 tokens=6100->2400" in w1_inspector
        assert "## Goal & Constraints" in w1_inspector
        assert "<deterministic_facts>" in w1_inspector
        assert "notes.md (lines 1-2 of 2)" in w1_inspector
        assert "[todo] [done] todo_1: Audit notes.md" in w1_inspector
        assert "[todo] [open] todo_2: Ship release" in w1_inspector
        assert "[memory] Always inspect notes.md before deploying." in w1_inspector
        assert "[thought] Inspecting notes and tracking todos." in w1_inspector
        assert "[tool:start] read_docs" in w1_inspector
        assert "[tool:end] read_docs [ok]" in w1_inspector
        assert "[context_compacted] mode=structured" in w1_inspector
        assert "[error] code=TIMEOUT message=Upstream timed out after 30s" in w1_inspector
        assert "Win2 exclusive task" not in w1_inspector

        # Switch to Window 2 via ListView
        session_list = app.query_one("#session-list", ListView)
        win2_index = next(
            idx
            for idx, item in enumerate(session_list.children)
            if isinstance(item, SessionListItem) and item.session_id == "win2"
        )
        session_list.index = win2_index
        session_list.action_select_cursor()
        await pilot.pause()

        assert app.current_session_id == "win2"
        w2_chat = " ".join(line.text.strip() for line in chat_log.lines)
        assert "User: Win2 question" in w2_chat
        assert "Assistant: Win2 answer" in w2_chat
        assert "Compacted: sliding_window fallback #1 | trigger=threshold | turns=1 | 6200 -> 3100 tokens | timeout" in w2_chat
        assert "Checked notes.md" not in w2_chat

        w2_inspector = " ".join(line.text.strip() for line in inspector_log.lines)
        assert "[todo] [open] todo_1: Win2 exclusive task" in w2_inspector
        assert "calculator: 2 + 2 = 4" in w2_inspector
        assert "Ship release" not in w2_inspector
        assert "[thought] Inspecting notes and tracking todos." not in w2_inspector

        # Create a brand new Session 3 via button and verify clean state
        await pilot.click("#new-session-btn")
        await pilot.pause()
        assert app.current_session_id not in ("win1", "win2")
        assert "\n".join(line.text for line in chat_log.lines).strip() == ""
        s3_summary = str(inspector_summary.content)
        assert "Compactions: 0 | Todos: 0 open | Memories: 0 | Traces: 0" in s3_summary


async def test_tui_live_turn_updates_context_ratio_and_compaction_summary(tmp_path: Path) -> None:
    cfg = load_config(
        openai_api_key="sk-test",
        context_window_tokens=8000,
        compaction_trigger_ratio=0.75,
        compaction_low_watermark_ratio=0.50,
        compaction_protected_turns=2,
    )
    valid_summary = (
        "## Goal & Constraints\nLive TUI compaction.\n\n"
        "## Decisions & State Evolution\n- Compacted in live turn.\n\n"
        "## Completed Work\n- Answered turn 1 and turn 2.\n\n"
        "## Active Context & Open Items\n- Ready for turn 3."
    )
    adapter = FakeAdapter(
        steps=[
            AssistantDone(
                text="Reply 1.",
                finish_reason="stop",
                usage=TokenUsage(prompt_tokens=2000, completion_tokens=50, total_tokens=2050),
            ),
            AssistantDone(
                text="Reply 2.",
                finish_reason="stop",
                usage=TokenUsage(prompt_tokens=6000, completion_tokens=50, total_tokens=6050),
            ),
            AssistantDone(text=valid_summary, finish_reason="stop"),
        ]
    )
    harness = AgentHarness(tmp_path, adapter, config=cfg, system_prompt="Sys")
    harness.create_session(title="Live Ctx", session_id="live_ctx")

    app = SmallestAgentApp(harness=harness, cwd=tmp_path, session_id="live_ctx")
    async with app.run_test() as pilot:
        chat_input = app.query_one("#chat-input", Input)
        status_bar = app.query_one("#status-bar", Static)
        inspector_summary = app.query_one("#inspector-summary", Static)

        chat_input.value = "First live turn"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "Ctx: 26% (2050/8000)" in str(status_bar.content)
        assert "Compactions: 0" in str(inspector_summary.content)

        chat_input.value = "Second live turn triggers compaction"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        chat_text = " ".join(line.text.strip() for line in app.query_one("#chat-log", RichLog).lines)
        assert "Compacted: structured #1 | trigger=threshold" in chat_text
        assert "Compactions: 1" in str(inspector_summary.content)
        state = harness.get_session_state("live_ctx")
        expected_pct = max(0, round(state.usage_ratio * 100))
        assert f"Ctx: {expected_pct}% ({state.estimated_tokens}/8000)" in str(status_bar.content)

        # Live ContextCompactedEvent also renders active compaction summary into Inspector.
        live_inspector = "\n".join(
            line.text for line in app.query_one("#inspector-log", RichLog).lines
        )
        assert "[compaction:active] mode=structured trigger=threshold rev=1" in live_inspector
        assert "Live TUI compaction." in live_inspector


async def test_tui_plain_text_widgets_ignore_rich_markup_closing_tags(tmp_path: Path) -> None:
    adapter = FakeAdapter(
        steps=[
            [
                ThinkingDelta(delta="Inspect [/red] regex"),
                TextDelta(delta="Result contains [/foo] tag"),
                AssistantDone(
                    text="Result contains [/foo] tag",
                    thought="Inspect [/red] regex",
                    finish_reason="stop",
                ),
            ]
        ]
    )
    harness = AgentHarness(tmp_path, adapter, config=load_config())
    harness.create_session(title="Session [/bar]", session_id="s_markup")

    app = SmallestAgentApp(harness=harness, cwd=tmp_path, session_id="s_markup")
    async with app.run_test() as pilot:
        chat_input = app.query_one("#chat-input", Input)
        chat_input.value = "test [/baz]"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        chat_text = "\n".join(line.text for line in app.query_one("#chat-log", RichLog).lines)
        assert "Assistant: Result contains [/foo] tag" in chat_text
        assert "Status: completed" in str(app.query_one("#status-bar", Static).content)


async def test_tui_reloads_overflow_compaction_before_error_in_causal_order(
    tmp_path: Path,
) -> None:
    from smallest_agent.llm.base import ProviderError

    cfg = load_config(openai_api_key="sk-test", context_window_tokens=8000)
    overflow_exc = ProviderError("CONTEXT_LENGTH_EXCEEDED", "prompt exceeded limit", retryable=False)
    valid_summary = (
        "## Goal & Constraints\nRetry overflow test.\n\n"
        "## Decisions & State Evolution\n- Compacted before retry.\n\n"
        "## Completed Work\n- Turn 1.\n\n"
        "## Active Context & Open Items\n- Turn 2 retry."
    )
    adapter = FakeAdapter(
        steps=[
            AssistantDone(text="Turn 1 ok " + ("Y" * 800), finish_reason="stop"),
            overflow_exc,
            AssistantDone(text=valid_summary, finish_reason="stop"),
            overflow_exc,
        ]
    )
    harness = AgentHarness(tmp_path, adapter, config=cfg, system_prompt="Sys")
    await harness.run_turn("s_err_order", "First turn " + ("X" * 800))
    res2, _ = await harness.run_turn("s_err_order", "Second turn fails after overflow compaction")
    assert res2.status == "error"

    restarted = SmallestAgentApp(harness=harness, cwd=tmp_path, session_id="s_err_order")
    async with restarted.run_test() as pilot:
        await pilot.pause()
        lines = [line.text.strip() for line in restarted.query_one("#chat-log", RichLog).lines]
        u2_idx = next(
            i for i, t in enumerate(lines) if "User: Second turn fails after overflow compaction" in t
        )
        comp_idx = next(i for i, t in enumerate(lines) if "trigger=context_overflow" in t)
        err_idx = next(i for i, t in enumerate(lines) if t.startswith("[Error]"))
        assert u2_idx < comp_idx < err_idx
