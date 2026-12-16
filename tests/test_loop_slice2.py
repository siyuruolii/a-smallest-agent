"""Offline tests for Slice 2 cooperative cancellation checkpoints and Stage 2 HITL gate."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from pydantic import Field, TypeAdapter

from smallest_agent.llm.fake_adapter import FakeAdapter
from smallest_agent.runtime.loop import PermissionDecision, run_loop
from smallest_agent.tools import (
    AgentTool,
    CalculatorTool,
    ToolArgs,
    ToolExecutionOutput,
    ToolPromptSpec,
    ToolRegistry,
)
from smallest_agent.types import (
    AgentContext,
    AgentEvent,
    AssistantDone,
    AssistantEndEvent,
    AssistantMessage,
    CancelToken,
    StepEndEvent,
    TextDelta,
    ThinkingDelta,
    ToolApprovalRequestedEvent,
    ToolApprovalResolvedEvent,
    ToolCall,
    ToolCallDelta,
    ToolContext,
    ToolEndEvent,
    ToolMessage,
    ToolStartEvent,
    TurnEndEvent,
    validate_protocol_sequence,
)


def _assert_symmetric_events(events: list[AgentEvent]) -> None:
    """Verify strict nested Start/End and approval lifecycle pairing."""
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
        elif ev.type == "tool_approval_requested":
            assert stack and stack[-1] == ("tool", ev.step, ev.call_id)
            stack.append(("approval", ev.step, ev.call_id))
        elif ev.type == "tool_approval_resolved":
            assert stack and stack[-1] == ("approval", ev.step, ev.call_id)
            stack.pop()
        elif ev.type == "tool_end":
            if ev.skipped:
                assert not any(kind == "tool" and cid == ev.call.id for kind, _, cid in stack)
            else:
                assert stack and stack[-1] == ("tool", ev.step, ev.call.id)
                stack.pop()
    assert stack == [], f"Unclosed lifecycle events remain: {stack}"
    assert isinstance(events[-1], TurnEndEvent)


def _make_context(
    tmp_path: Path,
    user_input: str,
    *,
    max_steps: int = 8,
    tool_timeout_s: float = 5.0,
) -> AgentContext:
    return AgentContext(
        turn_id="turn-slice2",
        system_prompt="You are a careful assistant.",
        history=[],
        user_input=user_input,
        tool_context=ToolContext(session_id="sess-slice2", cwd=tmp_path),
        max_steps=max_steps,
        tool_timeout_s=tool_timeout_s,
    )


class _WriteActionArgs(ToolArgs):
    target: str = Field(..., description="Target resource name.")


class _SpyWriteTool(AgentTool[_WriteActionArgs]):
    name = "write_note"
    args_model = _WriteActionArgs
    read_only = False
    prompt_spec = ToolPromptSpec(
        summary="Write a note to a target resource.",
        when_to_use=["When explicitly saving a note."],
        when_not_to_use=["When reading existing files."],
        boundaries=["Mutating test double."],
        examples=[("Save a note", {"target": "memo.txt"})],
    )

    def __init__(self) -> None:
        self.executed_targets: list[str] = []

    async def execute(self, args: _WriteActionArgs, ctx: ToolContext) -> ToolExecutionOutput:
        self.executed_targets.append(args.target)
        return ToolExecutionOutput(output=f"wrote:{args.target}", metadata={"target": args.target})


class _SlowCancelArgs(ToolArgs):
    delay_s: float = Field(..., gt=0, description="Duration to sleep in seconds.")


class _SlowCancelTool(AgentTool[_SlowCancelArgs]):
    name = "slow_task"
    args_model = _SlowCancelArgs
    read_only = True
    prompt_spec = ToolPromptSpec(
        summary="Sleep for testing cooperative cancellation.",
        when_to_use=["Testing tool interruption."],
        when_not_to_use=["Normal execution."],
        boundaries=["Test double only."],
        examples=[("Sleep briefly", {"delay_s": 0.1})],
    )

    def __init__(self, cancel_on_run: CancelToken | None = None) -> None:
        self._cancel_on_run = cancel_on_run
        self.started_count = 0
        self.completed_count = 0

    async def execute(self, args: _SlowCancelArgs, ctx: ToolContext) -> ToolExecutionOutput:
        self.started_count += 1
        if self._cancel_on_run is not None:
            self._cancel_on_run.cancel()
        await asyncio.sleep(args.delay_s)
        self.completed_count += 1
        return ToolExecutionOutput(output="finished")


class _ReadOnlyPolicy:
    """Allow read-only tools and return a configured decision for mutating tools."""

    def __init__(self, mutating_decision: PermissionDecision) -> None:
        self._mutating_decision = mutating_decision

    def check(self, tool: AgentTool[Any], args: ToolArgs, ctx: ToolContext) -> PermissionDecision:
        return "ALLOW" if tool.read_only else self._mutating_decision


class _ScriptedApprovalGate:
    def __init__(self, approved: bool, reason: str | None = None) -> None:
        self._approved = approved
        self._reason = reason
        self.requests: list[tuple[str, str, dict[str, Any]]] = []

    async def request_approval(
        self,
        tool: AgentTool[Any],
        args: ToolArgs,
        call: ToolCall,
        ctx: ToolContext,
    ) -> tuple[bool, str | None]:
        self.requests.append((call.id, tool.name, args.model_dump()))
        return self._approved, self._reason


def test_approval_events_roundtrip_in_agent_event_union() -> None:
    adapter = TypeAdapter(AgentEvent)
    req_ev = ToolApprovalRequestedEvent(
        turn_id="t1",
        step=1,
        call_id="c1",
        tool_name="write_note",
        arguments={"target": "plan.md"},
        raw_arguments='{"target": "plan.md"}',
    )
    res_ev = ToolApprovalResolvedEvent(
        turn_id="t1",
        step=1,
        call_id="c1",
        tool_name="write_note",
        approved=False,
        reason="Denied by user",
    )

    for ev in (req_ev, res_ev):
        restored = adapter.validate_json(ev.model_dump_json())
        assert restored == ev


async def test_checkpoint1_cancel_before_llm_call(tmp_path: Path) -> None:
    registry = ToolRegistry()
    registry.register(CalculatorTool())

    # 1. Cancelled before step 1 LLM invocation
    cancel_before_step1 = CancelToken()
    cancel_before_step1.cancel()
    adapter_unused = FakeAdapter(steps=[AssistantDone(text="never")])

    events = [
        ev
        async for ev in run_loop(
            _make_context(tmp_path, "Compute 1+1"),
            adapter_unused,
            registry,
            cancel=cancel_before_step1,
        )
    ]
    _assert_symmetric_events(events)
    assert adapter_unused.requests == []
    turn_end = events[-1]
    assert isinstance(turn_end, TurnEndEvent)
    assert turn_end.result.status == "interrupted"
    assert turn_end.result.steps_executed == 0
    validate_protocol_sequence(turn_end.result.new_messages)

    # 2. Cancelled after step 1 finishes, before step 2 LLM invocation
    cancel_before_step2 = CancelToken()
    tc = ToolCall(id="c1", name="calculator", arguments={"expression": "2+3"})
    adapter_two_steps = FakeAdapter(
        steps=[
            AssistantDone(text="", tool_calls=[tc], finish_reason="tool_calls"),
            AssistantDone(text="Should not run step 2", tool_calls=[], finish_reason="stop"),
        ]
    )
    events_step2: list[AgentEvent] = []
    async for ev in run_loop(
        _make_context(tmp_path, "Compute 2+3"),
        adapter_two_steps,
        registry,
        cancel=cancel_before_step2,
    ):
        events_step2.append(ev)
        if isinstance(ev, StepEndEvent) and ev.step == 1 and ev.outcome == "continue":
            cancel_before_step2.cancel()

    _assert_symmetric_events(events_step2)
    assert len(adapter_two_steps.requests) == 1
    turn_end2 = events_step2[-1]
    assert isinstance(turn_end2, TurnEndEvent)
    assert turn_end2.result.status == "interrupted"
    assert turn_end2.result.steps_executed == 1
    validate_protocol_sequence(turn_end2.result.new_messages)


async def test_checkpoint2_cancel_mid_stream_discards_incomplete_tool_calls(tmp_path: Path) -> None:
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    cancel = CancelToken()

    async def _mid_stream(_req: object):
        yield ThinkingDelta(delta="Thinking...")
        yield TextDelta(delta="Partial response ")
        yield TextDelta(delta="so far")
        yield ToolCallDelta(
            index=0,
            call_id="tc_incomplete",
            name="calculator",
            arguments_delta='{"expression": "1+',
        )
        cancel.cancel()
        await asyncio.sleep(0.05)
        yield AssistantDone(
            text="Should never complete",
            tool_calls=[ToolCall(id="tc_incomplete", name="calculator", arguments=None)],
            finish_reason="tool_calls",
        )

    class _SlowMidAdapter:
        def stream(self, req: object):
            return _mid_stream(req)

    events = [
        ev
        async for ev in run_loop(
            _make_context(tmp_path, "Stream and cancel"),
            _SlowMidAdapter(),
            registry,
            cancel=cancel,
        )
    ]
    _assert_symmetric_events(events)

    assistant_end = next(ev for ev in events if isinstance(ev, AssistantEndEvent))
    assert assistant_end.finish_reason == "interrupted"
    assert assistant_end.thought == "Thinking..."
    assert assistant_end.message.content == "Partial response so far"
    assert assistant_end.message.tool_calls == []
    assert assistant_end.message.interrupted is True

    step_end = next(ev for ev in events if isinstance(ev, StepEndEvent))
    assert step_end.outcome == "interrupted"

    turn_end = events[-1]
    assert isinstance(turn_end, TurnEndEvent)
    assert turn_end.result.status == "interrupted"
    validate_protocol_sequence(turn_end.result.new_messages)
    assistant_msgs = [m for m in turn_end.result.new_messages if isinstance(m, AssistantMessage)]
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0].content == "Partial response so far"
    assert assistant_msgs[0].tool_calls == []
    assert assistant_msgs[0].interrupted is True


async def test_checkpoint3_three_tool_calls_cancel_during_tc2(tmp_path: Path) -> None:
    cancel = CancelToken()
    slow_tool = _SlowCancelTool(cancel_on_run=cancel)
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(slow_tool)

    tc1 = ToolCall(id="tc1", name="calculator", arguments={"expression": "6 * 7"})
    tc2 = ToolCall(id="tc2", name="slow_task", arguments={"delay_s": 1.0})
    tc3 = ToolCall(id="tc3", name="calculator", arguments={"expression": "10 + 10"})

    adapter = FakeAdapter(
        steps=[
            AssistantDone(
                text="",
                tool_calls=[tc1, tc2, tc3],
                finish_reason="tool_calls",
            )
        ]
    )

    events = [
        ev
        async for ev in run_loop(
            _make_context(tmp_path, "Run 3 tools"),
            adapter,
            registry,
            cancel=cancel,
        )
    ]
    _assert_symmetric_events(events)

    tool_starts = [ev for ev in events if isinstance(ev, ToolStartEvent)]
    assert [ev.call.id for ev in tool_starts] == ["tc1", "tc2"]

    tool_ends = [ev for ev in events if isinstance(ev, ToolEndEvent)]
    assert [ev.call.id for ev in tool_ends] == ["tc1", "tc2", "tc3"]

    assert tool_ends[0].skipped is False
    assert tool_ends[0].result.ok is True
    assert tool_ends[0].result.output == "42"

    assert tool_ends[1].skipped is False
    assert tool_ends[1].result.ok is False
    assert tool_ends[1].result.output == ""
    assert tool_ends[1].result.error_code == "INTERRUPTED"
    assert tool_ends[1].result.error == "用户中断"
    assert tool_ends[1].result.interrupted is True

    assert tool_ends[2].skipped is True
    assert tool_ends[2].duration_ms == 0
    assert tool_ends[2].result.ok is False
    assert tool_ends[2].result.output == ""
    assert tool_ends[2].result.error_code == "INTERRUPTED"
    assert tool_ends[2].result.error == "用户中断"
    assert tool_ends[2].result.interrupted is True

    assert slow_tool.started_count == 1
    assert slow_tool.completed_count == 0

    turn_end = events[-1]
    assert isinstance(turn_end, TurnEndEvent)
    assert turn_end.result.status == "interrupted"
    validate_protocol_sequence(turn_end.result.new_messages)

    tool_msgs = [m for m in turn_end.result.new_messages if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_msgs] == ["tc1", "tc2", "tc3"]
    assert tool_msgs[1].output == "" and tool_msgs[1].error == "用户中断" and tool_msgs[1].interrupted is True
    assert tool_msgs[2].output == "" and tool_msgs[2].error == "用户中断" and tool_msgs[2].interrupted is True


async def test_stage2_deny_returns_permission_denied_and_llm_recovers(tmp_path: Path) -> None:
    write_tool = _SpyWriteTool()
    registry = ToolRegistry()
    registry.register(write_tool)
    registry.register(CalculatorTool())

    denied_call = ToolCall(id="c_deny", name="write_note", arguments={"target": "secret.txt"})
    allowed_call = ToolCall(id="c_calc", name="calculator", arguments={"expression": "3 + 4"})

    adapter = FakeAdapter(
        steps=[
            AssistantDone(text="", tool_calls=[denied_call], finish_reason="tool_calls"),
            AssistantDone(text="", tool_calls=[allowed_call], finish_reason="tool_calls"),
            AssistantDone(text="Used calculator instead: 7", tool_calls=[], finish_reason="stop"),
        ]
    )

    events = [
        ev
        async for ev in run_loop(
            _make_context(tmp_path, "Write or calculate"),
            adapter,
            registry,
            permission_policy=_ReadOnlyPolicy("DENY"),
        )
    ]
    _assert_symmetric_events(events)

    assert write_tool.executed_targets == []
    assert not any(
        isinstance(ev, (ToolApprovalRequestedEvent, ToolApprovalResolvedEvent)) for ev in events
    )

    tool_ends = [ev for ev in events if isinstance(ev, ToolEndEvent)]
    assert len(tool_ends) == 2
    assert tool_ends[0].result.ok is False
    assert tool_ends[0].result.output == ""
    assert tool_ends[0].result.error_code == "PERMISSION_DENIED"
    assert tool_ends[1].result.ok is True
    assert tool_ends[1].result.output == "7"

    step2_tool_msg = next(m for m in adapter.requests[1].messages if isinstance(m, ToolMessage))
    payload = json.loads(step2_tool_msg.to_llm_content())
    assert payload["error_code"] == "PERMISSION_DENIED"

    turn_end = events[-1]
    assert isinstance(turn_end, TurnEndEvent)
    assert turn_end.result.status == "completed"
    assert turn_end.result.final_answer == "Used calculator instead: 7"
    validate_protocol_sequence(turn_end.result.new_messages)


async def test_stage2_ask_approved_executes_stage3(tmp_path: Path) -> None:
    write_tool = _SpyWriteTool()
    registry = ToolRegistry()
    registry.register(write_tool)
    gate = _ScriptedApprovalGate(approved=True, reason="User confirmed write")

    call = ToolCall(
        id="c_ask_ok",
        name="write_note",
        arguments={"target": "notes.md"},
        raw_arguments='{"target": "notes.md"}',
    )
    adapter = FakeAdapter(
        steps=[
            AssistantDone(text="", tool_calls=[call], finish_reason="tool_calls"),
            AssistantDone(text="Saved notes.md.", tool_calls=[], finish_reason="stop"),
        ]
    )

    events = [
        ev
        async for ev in run_loop(
            _make_context(tmp_path, "Save note"),
            adapter,
            registry,
            permission_policy=_ReadOnlyPolicy("ASK"),
            approval_gate=gate,
        )
    ]
    _assert_symmetric_events(events)

    assert gate.requests == [("c_ask_ok", "write_note", {"target": "notes.md"})]
    assert write_tool.executed_targets == ["notes.md"]

    tool_span_types = [
        ev.type
        for ev in events
        if isinstance(
            ev,
            (ToolStartEvent, ToolApprovalRequestedEvent, ToolApprovalResolvedEvent, ToolEndEvent),
        )
    ]
    assert tool_span_types == [
        "tool_start",
        "tool_approval_requested",
        "tool_approval_resolved",
        "tool_end",
    ]

    req_ev = next(ev for ev in events if isinstance(ev, ToolApprovalRequestedEvent))
    assert req_ev.call_id == "c_ask_ok"
    assert req_ev.tool_name == "write_note"
    assert req_ev.arguments == {"target": "notes.md"}
    assert req_ev.raw_arguments == '{"target": "notes.md"}'

    res_ev = next(ev for ev in events if isinstance(ev, ToolApprovalResolvedEvent))
    assert res_ev.approved is True
    assert res_ev.reason == "User confirmed write"

    tool_end = next(ev for ev in events if isinstance(ev, ToolEndEvent))
    assert tool_end.result.ok is True
    assert tool_end.result.output == "wrote:notes.md"

    turn_end = events[-1]
    assert isinstance(turn_end, TurnEndEvent)
    assert turn_end.result.status == "completed"
    validate_protocol_sequence(turn_end.result.new_messages)


async def test_stage2_ask_rejected_returns_user_rejected_and_llm_adapts(tmp_path: Path) -> None:
    write_tool = _SpyWriteTool()
    registry = ToolRegistry()
    registry.register(write_tool)
    gate = _ScriptedApprovalGate(approved=False, reason="Do not modify workspace")

    call = ToolCall(
        id="c_ask_no",
        name="write_note",
        arguments={"target": "prod.txt"},
        raw_arguments='{"target": "prod.txt"}',
    )
    adapter = FakeAdapter(
        steps=[
            AssistantDone(text="", tool_calls=[call], finish_reason="tool_calls"),
            AssistantDone(
                text="Understood, I will not write prod.txt.",
                tool_calls=[],
                finish_reason="stop",
            ),
        ]
    )

    events = [
        ev
        async for ev in run_loop(
            _make_context(tmp_path, "Write prod.txt"),
            adapter,
            registry,
            permission_policy=_ReadOnlyPolicy("ASK"),
            approval_gate=gate,
        )
    ]
    _assert_symmetric_events(events)

    assert write_tool.executed_targets == []

    res_ev = next(ev for ev in events if isinstance(ev, ToolApprovalResolvedEvent))
    assert res_ev.call_id == "c_ask_no"
    assert res_ev.approved is False
    assert res_ev.reason == "Do not modify workspace"

    tool_end = next(ev for ev in events if isinstance(ev, ToolEndEvent))
    assert tool_end.result.ok is False
    assert tool_end.result.output == ""
    assert tool_end.result.error_code == "USER_REJECTED"
    assert tool_end.result.error == "Do not modify workspace"
    assert tool_end.result.hint is not None
    assert "do not force-repeat" in tool_end.result.hint.lower()

    step2_tool_msg = next(m for m in adapter.requests[1].messages if isinstance(m, ToolMessage))
    payload = json.loads(step2_tool_msg.to_llm_content())
    assert payload["error_code"] == "USER_REJECTED"

    turn_end = events[-1]
    assert isinstance(turn_end, TurnEndEvent)
    assert turn_end.result.status == "completed"
    assert turn_end.result.final_answer == "Understood, I will not write prod.txt."
    validate_protocol_sequence(turn_end.result.new_messages)


async def test_stage2_ask_cancelled_during_hitl_wait_reconciles_remaining_calls(
    tmp_path: Path,
) -> None:
    write_tool = _SpyWriteTool()
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(write_tool)

    cancel = CancelToken()
    gate_entered = asyncio.Event()
    gate_release = asyncio.Event()

    class _BlockingApprovalGate:
        async def request_approval(
            self,
            tool: AgentTool[Any],
            args: ToolArgs,
            call: ToolCall,
            ctx: ToolContext,
        ) -> tuple[bool, str | None]:
            gate_entered.set()
            await gate_release.wait()
            return True, "Should never reach"

    tc1 = ToolCall(id="tc1", name="calculator", arguments={"expression": "1 + 1"})
    tc2 = ToolCall(
        id="tc2",
        name="write_note",
        arguments={"target": "blocked.txt"},
        raw_arguments='{"target": "blocked.txt"}',
    )
    tc3 = ToolCall(id="tc3", name="calculator", arguments={"expression": "2 + 2"})

    adapter = FakeAdapter(
        steps=[
            AssistantDone(text="", tool_calls=[tc1, tc2, tc3], finish_reason="tool_calls"),
        ]
    )

    async def _cancel_while_waiting() -> None:
        await gate_entered.wait()
        cancel.cancel()

    canceller = asyncio.create_task(_cancel_while_waiting())
    try:
        events = [
            ev
            async for ev in run_loop(
                _make_context(tmp_path, "Run 3 tools with HITL"),
                adapter,
                registry,
                cancel=cancel,
                permission_policy=_ReadOnlyPolicy("ASK"),
                approval_gate=_BlockingApprovalGate(),
            )
        ]
    finally:
        if not canceller.done():
            canceller.cancel()
        await asyncio.gather(canceller, return_exceptions=True)

    _assert_symmetric_events(events)
    assert write_tool.executed_targets == []

    tool_starts = [ev for ev in events if isinstance(ev, ToolStartEvent)]
    assert [ev.call.id for ev in tool_starts] == ["tc1", "tc2"]

    resolved = next(ev for ev in events if isinstance(ev, ToolApprovalResolvedEvent))
    assert resolved.call_id == "tc2"
    assert resolved.approved is False
    assert resolved.reason == "用户中断"

    tool_ends = [ev for ev in events if isinstance(ev, ToolEndEvent)]
    assert [ev.call.id for ev in tool_ends] == ["tc1", "tc2", "tc3"]

    assert tool_ends[0].skipped is False and tool_ends[0].result.ok is True
    assert tool_ends[0].result.output == "2"

    assert tool_ends[1].skipped is False
    assert tool_ends[1].result.ok is False
    assert tool_ends[1].result.output == ""
    assert tool_ends[1].result.error_code == "INTERRUPTED"
    assert tool_ends[1].result.error == "用户中断"
    assert tool_ends[1].result.interrupted is True

    assert tool_ends[2].skipped is True
    assert tool_ends[2].duration_ms == 0
    assert tool_ends[2].result.ok is False
    assert tool_ends[2].result.output == ""
    assert tool_ends[2].result.error_code == "INTERRUPTED"
    assert tool_ends[2].result.error == "用户中断"
    assert tool_ends[2].result.interrupted is True

    turn_end = events[-1]
    assert isinstance(turn_end, TurnEndEvent)
    assert turn_end.result.status == "interrupted"
    validate_protocol_sequence(turn_end.result.new_messages)


async def test_stage2_ask_with_no_gate_returns_permission_denied(tmp_path: Path) -> None:
    write_tool = _SpyWriteTool()
    registry = ToolRegistry()
    registry.register(write_tool)

    call = ToolCall(id="c_no_gate", name="write_note", arguments={"target": "memo.txt"})
    adapter = FakeAdapter(
        steps=[
            AssistantDone(text="", tool_calls=[call], finish_reason="tool_calls"),
            AssistantDone(
                text="Cannot write because no approval gate is configured.",
                tool_calls=[],
                finish_reason="stop",
            ),
        ]
    )

    events = [
        ev
        async for ev in run_loop(
            _make_context(tmp_path, "Write without gate"),
            adapter,
            registry,
            permission_policy=_ReadOnlyPolicy("ASK"),
            approval_gate=None,
        )
    ]
    _assert_symmetric_events(events)

    assert write_tool.executed_targets == []
    assert not any(
        isinstance(ev, (ToolApprovalRequestedEvent, ToolApprovalResolvedEvent)) for ev in events
    )

    tool_end = next(ev for ev in events if isinstance(ev, ToolEndEvent))
    assert tool_end.result.ok is False
    assert tool_end.result.output == ""
    assert tool_end.result.error_code == "PERMISSION_DENIED"
    assert tool_end.result.hint is not None
    assert "no approval gate" in tool_end.result.hint.lower()

    turn_end = events[-1]
    assert isinstance(turn_end, TurnEndEvent)
    assert turn_end.result.status == "completed"
    validate_protocol_sequence(turn_end.result.new_messages)
