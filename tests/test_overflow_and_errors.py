"""Offline tests for Slice 12: context-overflow forced compaction recovery and UI error rendering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from textual.widgets import Input, RichLog, Static

from smallest_agent.config import load_config
from smallest_agent.harness import AgentHarness
from smallest_agent.llm.base import ProviderError
from smallest_agent.llm.fake_adapter import FakeAdapter
from smallest_agent.session import ContextConfig, SessionStore, WindowContextBuilder
from smallest_agent.types import (
    AssistantDone,
    AssistantMessage,
    CompactionEntry,
    ContextCompactedEvent,
    ContextSnapshot,
    ErrorInfo,
    LLMRequest,
    MessageEntry,
    TextDelta,
    TokenUsage,
    ToolCall,
    ToolMessage,
    TurnEndEvent,
    UserMessage,
    validate_protocol_sequence,
)
from smallest_agent.ui.cli import run_cli
from smallest_agent.ui.errors import format_user_error
from smallest_agent.ui.tui import SmallestAgentApp


def _structured_summary(note: str = "Forced overflow checkpoint.") -> str:
    return (
        "## Goal & Constraints\n"
        f"- {note}\n\n"
        "## Decisions & State Evolution\n"
        "- Kept current turn intact.\n\n"
        "## Completed Work\n"
        "- Summarized prior turns.\n\n"
        "## Active Context & Open Items\n"
        "- Continue current turn."
    )


def _seed_prior_turns(store: SessionStore, session_id: str, num_turns: int, *, char_len: int = 320) -> None:
    store.create_session(session_id=session_id, system_prompt="Frozen Sys")
    entries: list[MessageEntry] = []
    for idx in range(1, num_turns + 1):
        entries.extend(
            [
                MessageEntry(message=UserMessage(content=f"Prior U{idx} " + ("X" * char_len))),
                MessageEntry(message=AssistantMessage(content=f"Prior A{idx} " + ("Y" * char_len))),
            ]
        )
    store.append_entries(session_id, entries)


async def test_step1_overflow_recovers_via_forced_compaction_without_duplicating_user_message(
    tmp_path: Path,
) -> None:
    cfg = load_config(
        openai_api_key="sk-test",
        context_window_tokens=8000,
        compaction_trigger_ratio=0.75,
        compaction_low_watermark_ratio=0.50,
        compaction_protected_turns=2,
    )
    store = SessionStore(tmp_path)
    sid = "overflow_step1"
    _seed_prior_turns(store, sid, num_turns=3, char_len=280)

    seen_requests: list[LLMRequest] = []

    def _script(req: LLMRequest) -> AssistantDone:
        seen_requests.append(req)
        last = req.messages[-1]
        if isinstance(last, UserMessage) and "## Goal & Constraints" in last.content:
            return AssistantDone(text=_structured_summary("Step1 overflow recovery"), finish_reason="stop")
        if len(seen_requests) == 1:
            raise ProviderError(
                "CONTEXT_LENGTH_EXCEEDED",
                "This model's maximum context length is exceeded.",
                retryable=False,
            )
        return AssistantDone(text="Recovered after forced compaction.", finish_reason="stop")

    adapter = FakeAdapter([_script, _script, _script])
    harness = AgentHarness(tmp_path, adapter, config=cfg, store=store, system_prompt="Frozen Sys")

    result, events = await harness.run_turn(sid, "Current question")

    assert result.status == "completed"
    assert result.final_answer == "Recovered after forced compaction."
    assert len(seen_requests) == 3

    comp_events = [e for e in events if isinstance(e, ContextCompactedEvent)]
    assert len(comp_events) == 1
    assert comp_events[0].trigger == "context_overflow"
    assert comp_events[0].mode == "structured"

    # Exactly one TurnEndEvent, and it came after ContextCompactedEvent.
    turn_ends = [e for e in events if isinstance(e, TurnEndEvent)]
    assert len(turn_ends) == 1
    assert events.index(comp_events[0]) < events.index(turn_ends[0])

    # Current turn UserMessage must NOT be duplicated on disk or in retry prompt.
    disk_users = [
        e.message.content
        for e in harness.get_entries(sid)
        if isinstance(e, MessageEntry) and isinstance(e.message, UserMessage)
    ]
    assert disk_users.count("Current question") == 1

    retry_req = seen_requests[-1]
    retry_user_texts = [m.content for m in retry_req.messages if isinstance(m, UserMessage)]
    assert sum(1 for t in retry_user_texts if "Current question" in t) == 1
    assert any("<compaction_summary>" in t for t in retry_user_texts)

    compactions = [e for e in harness.get_entries(sid) if isinstance(e, CompactionEntry)]
    assert len(compactions) == 1
    assert compactions[0].trigger == "context_overflow"
    assert compactions[0].mode == "structured"


async def test_mid_turn_step2_overflow_preserves_closed_tool_steps_and_completes(
    tmp_path: Path,
) -> None:
    cfg = load_config(
        openai_api_key="sk-test",
        context_window_tokens=8000,
        compaction_trigger_ratio=0.75,
        compaction_low_watermark_ratio=0.50,
        compaction_protected_turns=2,
        max_steps=4,
    )
    store = SessionStore(tmp_path)
    sid = "overflow_step2"
    _seed_prior_turns(store, sid, num_turns=3, char_len=280)

    call = ToolCall(
        id="tc_mid_1",
        name="calculator",
        arguments={"expression": "6 * 7"},
        raw_arguments='{"expression":"6 * 7"}',
    )
    phase = {"step": 0}

    def _script(req: LLMRequest) -> AssistantDone:
        last = req.messages[-1]
        if isinstance(last, UserMessage) and "## Goal & Constraints" in last.content:
            return AssistantDone(text=_structured_summary("Mid-turn recovery"), finish_reason="stop")
        phase["step"] += 1
        if phase["step"] == 1:
            return AssistantDone(text="", tool_calls=[call], finish_reason="tool_calls")
        if phase["step"] == 2:
            raise ProviderError(
                "CONTEXT_LENGTH_EXCEEDED",
                "prompt is too long at step 2",
                retryable=False,
            )
        # Retry step must contain the current turn's UserMessage + Assistant(tool_calls) + ToolMessage(42),
        # with no duplicated UserMessage.
        validate_protocol_sequence(req.messages)
        user_hits = [m for m in req.messages if isinstance(m, UserMessage) and "Compute 6*7" in m.content]
        assert len(user_hits) == 1
        tool_msgs = [m for m in req.messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 1
        assert tool_msgs[0].output == "42"
        return AssistantDone(text="Final answer is 42.", finish_reason="stop")

    adapter = FakeAdapter([_script, _script, _script, _script])
    harness = AgentHarness(tmp_path, adapter, config=cfg, store=store, system_prompt="Frozen Sys")

    result, events = await harness.run_turn(sid, "Compute 6*7")

    assert result.status == "completed"
    assert result.final_answer == "Final answer is 42."
    assert result.steps_executed == 2
    assert any(isinstance(e, ContextCompactedEvent) and e.trigger == "context_overflow" for e in events)

    # Disk entries stay strictly protocol-valid and do not duplicate the current UserMessage.
    rebuilt = store.rebuild_messages(sid)
    validate_protocol_sequence(rebuilt)
    disk_users = [m.content for m in rebuilt if isinstance(m, UserMessage)]
    assert disk_users.count("Compute 6*7") == 1


async def test_force_compact_on_overflow_shrinks_protection_2_to_1_to_0_and_anchors_current_turn(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path)
    sid = "shrink_prot"
    store.create_session(session_id=sid, system_prompt="Sys")

    # Prior turns: T1 & T2 small, T3 & T4 huge (~400 chars each), plus current turn U_curr.
    entries = [
        MessageEntry(message=UserMessage(content="U1 tiny")),
        MessageEntry(message=AssistantMessage(content="A1 tiny")),
        MessageEntry(message=UserMessage(content="U2 tiny")),
        MessageEntry(message=AssistantMessage(content="A2 tiny")),
        MessageEntry(message=UserMessage(content="U3 " + ("M" * 400))),
        MessageEntry(message=AssistantMessage(content="A3 " + ("N" * 400))),
        MessageEntry(message=UserMessage(content="U4 " + ("P" * 400))),
        MessageEntry(message=AssistantMessage(content="A4 " + ("Q" * 400))),
    ]
    curr_user = MessageEntry(message=UserMessage(content="Current huge turn " + ("R" * 400)))
    entries.append(curr_user)
    store.append_entries(sid, entries)

    # trigger_tokens = int(1000 * 0.75) = 750; with U3+U4+U_curr kept (~600 tokens) + summary (~90) < 750?
    # Use small window 450 (trigger=337) so only protected=0 (compacting all T1..T4) brings tokens_after < 337.
    builder = WindowContextBuilder(
        ContextConfig(
            context_window_tokens=450,
            compaction_trigger_ratio=0.75,
            compaction_low_watermark_ratio=0.50,
            compaction_protected_turns=2,
        )
    )
    calls: list[LLMRequest] = []

    class _CountingRunner:
        async def compact(self, req: LLMRequest) -> str:
            calls.append(req)
            return _structured_summary("Shrunk")

    outcome = await builder.force_compact_on_overflow(
        sid,
        base_system_prompt="Sys",
        store=store,
        runner=_CountingRunner(),
        current_turn_user_entry_id=curr_user.entry_id,
    )

    assert len(calls) == 3  # tried protected 2 -> 1 -> 0
    assert outcome.compacted is True
    assert outcome.entry is not None
    assert outcome.entry.trigger == "context_overflow"
    assert outcome.entry.mode == "structured"
    assert outcome.entry.compacted_turns == 4
    assert outcome.entry.first_kept_entry_id == curr_user.entry_id

    store.append_entry(sid, outcome.entry)
    _, rebuilt_history = builder.rebuild_active_window(sid, base_system_prompt="Sys", store=store)
    assert len(rebuilt_history) == 1
    assert isinstance(rebuilt_history[0], UserMessage)
    assert "<compaction_summary>" in rebuilt_history[0].content
    assert "Current huge turn" in rebuilt_history[0].content


@pytest.mark.parametrize(
    "failure_mode",
    [
        "no_prior_turns",
        "runner_overflow",
        "runner_error",
        "bad_summary",
        "retry_still_overflows",
        "non_window_builder",
    ],
)
async def test_overflow_recovery_failures_never_use_sliding_window_and_return_readable_error(
    tmp_path: Path,
    failure_mode: str,
) -> None:
    cfg = load_config(
        openai_api_key="sk-test",
        context_window_tokens=8000,
        compaction_trigger_ratio=0.75,
        compaction_low_watermark_ratio=0.50,
        compaction_protected_turns=2,
    )
    store = SessionStore(tmp_path)
    sid = f"fail_{failure_mode}"
    if failure_mode == "no_prior_turns":
        store.create_session(session_id=sid, system_prompt="Sys")
    else:
        _seed_prior_turns(store, sid, num_turns=2, char_len=280)

    overflow_err = ProviderError(
        "CONTEXT_LENGTH_EXCEEDED",
        "maximum context length exceeded",
        retryable=False,
    )

    def _adapter_step(req: LLMRequest) -> AssistantDone:
        last = req.messages[-1]
        if isinstance(last, UserMessage) and "## Goal & Constraints" in last.content:
            if failure_mode == "runner_overflow":
                raise ProviderError("CONTEXT_LENGTH_EXCEEDED", "compaction prompt too long", retryable=False)
            if failure_mode == "runner_error":
                raise ProviderError("SERVER_ERROR", "upstream 500 during compaction", retryable=False)
            if failure_mode == "bad_summary":
                return AssistantDone(text="not structured headings", finish_reason="stop")
            if failure_mode == "retry_still_overflows":
                return AssistantDone(text=_structured_summary("Compacted once"), finish_reason="stop")
        raise overflow_err

    adapter = FakeAdapter([_adapter_step, _adapter_step, _adapter_step])

    if failure_mode == "non_window_builder":
        class _DummyBuilder:
            def build(self, session_id: str, user_input: str, *, base_system_prompt: str, store: SessionStore, recalled_memories: Any = ()) -> ContextSnapshot:
                return ContextSnapshot(system_prompt=base_system_prompt, history=[])

        harness = AgentHarness(
            tmp_path,
            adapter,
            config=cfg,
            store=store,
            context_builder=_DummyBuilder(),
        )
    else:
        harness = AgentHarness(tmp_path, adapter, config=cfg, store=store)

    result, events = await harness.run_turn(sid, "Trigger overflow")

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "CONTEXT_OVERFLOW_COMPACTION_FAILED"
    assert "上下文长度超出模型限制" in result.error.message

    compactions = [e for e in harness.get_entries(sid) if isinstance(e, CompactionEntry)]
    if failure_mode == "retry_still_overflows":
        assert len(compactions) == 1
        assert compactions[0].mode == "structured"
        assert compactions[0].trigger == "context_overflow"
        assert len(adapter.requests) == 3  # step1 overflow + 1 compaction + 1 retry overflow (no loop)
    else:
        assert compactions == []
        assert not any(isinstance(e, ContextCompactedEvent) for e in events)
        # Never falls back to sliding_window!
        assert all(c.mode != "sliding_window" for c in compactions)


def test_format_user_error_covers_common_error_codes() -> None:
    for code in (
        "CONTEXT_OVERFLOW_COMPACTION_FAILED",
        "CONTEXT_LENGTH_EXCEEDED",
        "TIMEOUT",
        "RATE_LIMIT",
        "AUTHENTICATION_ERROR",
        "CONNECTION_ERROR",
        "UNKNOWN_CUSTOM_CODE",
    ):
        msg = format_user_error(ErrorInfo(code=code, message="raw detail"))
        assert msg
        assert isinstance(msg, str)
        if code == "CONTEXT_OVERFLOW_COMPACTION_FAILED":
            assert "上下文长度超出模型限制" in msg
        elif code == "CONTEXT_LENGTH_EXCEEDED":
            assert "超出模型最大窗口限制" in msg
        elif code == "TIMEOUT":
            assert "超时" in msg
        elif code == "RATE_LIMIT":
            assert "速率限制" in msg
        elif code == "AUTHENTICATION_ERROR":
            assert "认证失败" in msg
        elif code == "CONNECTION_ERROR":
            assert "连接" in msg


async def test_tui_and_cli_render_overflow_failure_and_compaction_events(tmp_path: Path) -> None:
    # 1. TUI: forced compaction failure on 0 prior turns renders readable Chinese error in all panes.
    overflow_exc = ProviderError("CONTEXT_LENGTH_EXCEEDED", "prompt is too long", retryable=False)
    tui_harness = AgentHarness(
        tmp_path / "tui_err",
        FakeAdapter([overflow_exc]),
        config=load_config(openai_api_key="sk-test"),
    )
    app = SmallestAgentApp(harness=tui_harness, cwd=tmp_path / "tui_err", session_id="tui_err_s")
    async with app.run_test() as pilot:
        chat_input = app.query_one("#chat-input", Input)
        chat_input.value = "Huge first message"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        chat_text = "\n".join(line.text for line in app.query_one("#chat-log", RichLog).lines)
        status_text = str(app.query_one("#status-bar", Static).content)
        inspector_text = "\n".join(line.text for line in app.query_one("#inspector-log", RichLog).lines)

        assert "[Error] 上下文长度超出模型限制" in chat_text
        assert "Status: error (CONTEXT_OVERFLOW_COMPACTION_FAILED)" in status_text
        assert "[error] code=CONTEXT_OVERFLOW_COMPACTION_FAILED" in inspector_text

        # Reloading session view replays the persisted trace error in inspector-log.
        app._load_session_view("tui_err_s")
        reloaded_inspector = "\n".join(
            line.text for line in app.query_one("#inspector-log", RichLog).lines
        )
        assert "[error] code=CONTEXT_OVERFLOW_COMPACTION_FAILED" in reloaded_inspector

    # 2. TUI: ContextCompactedEvent renders divider in #chat-log and summary in #inspector-log.
    tui_ok_dir = tmp_path / "tui_ok"
    store_ok = SessionStore(tui_ok_dir)
    _seed_prior_turns(store_ok, "tui_ok_s", num_turns=2, char_len=240)

    def _recover_script(req: LLMRequest) -> list[Any]:
        last = req.messages[-1]
        if isinstance(last, UserMessage) and "## Goal & Constraints" in last.content:
            return [AssistantDone(text=_structured_summary("TUI compacted"), finish_reason="stop")]
        if not hasattr(_recover_script, "fired"):
            _recover_script.fired = True  # type: ignore[attr-defined]
            raise overflow_exc
        return [TextDelta(delta="TUI recovered."), AssistantDone(text="TUI recovered.", finish_reason="stop")]

    tui_ok_harness = AgentHarness(
        tui_ok_dir,
        FakeAdapter([_recover_script, _recover_script, _recover_script]),
        config=load_config(openai_api_key="sk-test", context_window_tokens=8000),
        store=store_ok,
    )
    app_ok = SmallestAgentApp(harness=tui_ok_harness, cwd=tui_ok_dir, session_id="tui_ok_s")
    async with app_ok.run_test() as pilot:
        chat_input = app_ok.query_one("#chat-input", Input)
        chat_input.value = "Recover in TUI"
        await pilot.press("enter")
        await app_ok.workers.wait_for_complete()
        await pilot.pause()

        chat_text = "\n".join(line.text for line in app_ok.query_one("#chat-log", RichLog).lines)
        inspector_text = "\n".join(line.text for line in app_ok.query_one("#inspector-log", RichLog).lines)
        assert "Compacted: structured" in chat_text
        assert "Assistant: TUI recovered." in chat_text
        assert "[context_compacted] mode=structured trigger=context_overflow" in inspector_text

    # 3. CLI: _TurnPrinter prints [compacted] and [error] readable Chinese message.
    cli_dir = tmp_path / "cli_err"
    cli_harness = AgentHarness(
        cli_dir,
        FakeAdapter([overflow_exc]),
        config=load_config(openai_api_key="sk-test"),
    )
    prompts = iter(["Huge CLI prompt", "/exit"])
    outputs: list[str] = []

    async def _fake_reader(_prompt: str) -> str:
        return next(prompts)

    exit_code = await run_cli(
        harness=cli_harness,
        session_id="cli_err_s",
        input_reader=_fake_reader,
        output_writer=outputs.append,
    )
    assert exit_code == 0
    cli_rendered = "".join(outputs)
    assert "[error] 上下文长度超出模型限制" in cli_rendered
    assert "[turn:end] status=error" in cli_rendered

    # 4. CLI: ContextCompactedEvent prints [compacted] line during recovery.
    cli_ok_dir = tmp_path / "cli_ok"
    store_cli_ok = SessionStore(cli_ok_dir)
    _seed_prior_turns(store_cli_ok, "cli_ok_s", num_turns=2, char_len=240)

    def _cli_recover_script(req: LLMRequest) -> list[Any]:
        last = req.messages[-1]
        if isinstance(last, UserMessage) and "## Goal & Constraints" in last.content:
            return [AssistantDone(text=_structured_summary("CLI compacted"), finish_reason="stop")]
        if not hasattr(_cli_recover_script, "fired"):
            _cli_recover_script.fired = True  # type: ignore[attr-defined]
            raise overflow_exc
        return [TextDelta(delta="CLI recovered."), AssistantDone(text="CLI recovered.", finish_reason="stop")]

    cli_ok_harness = AgentHarness(
        cli_ok_dir,
        FakeAdapter([_cli_recover_script, _cli_recover_script, _cli_recover_script]),
        config=load_config(openai_api_key="sk-test", context_window_tokens=8000),
        store=store_cli_ok,
    )
    prompts_ok = iter(["Recover CLI", "/exit"])
    outputs_ok: list[str] = []

    async def _fake_reader_ok(_prompt: str) -> str:
        return next(prompts_ok)

    exit_ok = await run_cli(
        harness=cli_ok_harness,
        session_id="cli_ok_s",
        input_reader=_fake_reader_ok,
        output_writer=outputs_ok.append,
    )
    assert exit_ok == 0
    cli_ok_rendered = "".join(outputs_ok)
    assert "[compacted] mode=structured trigger=context_overflow" in cli_ok_rendered
    assert "[assistant] CLI recovered." in cli_ok_rendered


async def test_overflow_forced_compaction_scales_provider_usage_and_rejects_raw_bloat(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path)
    store.create_session("s_scale", system_prompt="Sys")
    store.append_entries(
        "s_scale",
        [
            MessageEntry(message=UserMessage(content="中文历史问题 " + ("甲" * 120))),
            MessageEntry(message=AssistantMessage(content="中文历史回答 " + ("乙" * 120))),
            MessageEntry(message=UserMessage(content="当前问题")),
        ],
    )
    user_entry_id = store.load_entries("s_scale")[-1].entry_id

    # With 9 default tools (~2490 heuristic tokens), uncalibrated raw_after is ~2650.
    # Provider reported a much smaller calibrated usage (2200 tokens) on the prior turn.
    from smallest_agent.tools import build_default_registry

    tools = build_default_registry().definitions()
    builder = WindowContextBuilder(
        ContextConfig(
            context_window_tokens=8000,
            compaction_trigger_ratio=0.75,
            compaction_protected_turns=2,
        )
    )

    class _Runner:
        def __init__(self, text: str) -> None:
            self.text = text

        async def compact(self, _req: LLMRequest) -> str:
            return self.text

    # Genuine reduction (estimated_before > raw_after) MUST succeed on scaled tokens_after.
    outcome_ok = await builder.force_compact_on_overflow(
        "s_scale",
        base_system_prompt="Sys",
        store=store,
        runner=_Runner(_structured_summary("Concise.")),
        current_turn_user_entry_id=user_entry_id,
        tools=tools,
        latest_usage=TokenUsage(prompt_tokens=2100, completion_tokens=100, total_tokens=2200),
    )
    assert outcome_ok.compacted is True
    assert outcome_ok.entry is not None
    assert outcome_ok.entry.tokens_before >= 2200
    assert outcome_ok.entry.tokens_after < outcome_ok.entry.tokens_before

    # Bloated summary (raw_after >= estimated_before) MUST still be rejected even if scaled < limit.
    outcome_bloat = await builder.force_compact_on_overflow(
        "s_scale",
        base_system_prompt="Sys",
        store=store,
        runner=_Runner(_structured_summary("Bloated " + ("Z" * 3000))),
        current_turn_user_entry_id=user_entry_id,
        tools=tools,
        latest_usage=TokenUsage(prompt_tokens=5000, completion_tokens=100, total_tokens=5100),
    )
    assert outcome_bloat.compacted is False
    assert "insufficient token reduction" in (outcome_bloat.error_reason or "")
