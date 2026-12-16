"""Offline end-to-end tests for Slice 1 stateless runtime/loop.py."""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path

from smallest_agent.llm.base import ProviderError
from smallest_agent.llm.fake_adapter import FakeAdapter
from smallest_agent.runtime.loop import run_loop
from smallest_agent.tools import AgentTool, CalculatorTool, ToolArgs, ToolExecutionOutput, ToolPromptSpec, ToolRegistry
from pydantic import Field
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
    TokenUsage,
    ToolCall,
    ToolCallDelta,
    ToolContext,
    ToolEndEvent,
    ToolMessage,
    TurnEndEvent,
    validate_protocol_sequence,
)


def _assert_symmetric_events(events: list[AgentEvent]) -> None:
    """Verify strict nested Start/End lifecycle pairing across the whole event stream."""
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
    assert stack == [], f"Unclosed lifecycle events remain: {stack}"
    assert isinstance(events[-1], TurnEndEvent)


def _make_context(tmp_path: Path, user_input: str, *, max_steps: int = 8, tool_timeout_s: float = 5.0) -> AgentContext:
    return AgentContext(
        turn_id="turn-1",
        system_prompt="You are a concise assistant.\n\n## Memory\n- User prefers exact numbers.",
        history=[],
        user_input=user_input,
        tool_context=ToolContext(session_id="sess-1", cwd=tmp_path),
        max_steps=max_steps,
        tool_timeout_s=tool_timeout_s,
    )


async def test_direct_answer_flow_and_thought_isolation(tmp_path: Path) -> None:
    registry = ToolRegistry()
    registry.register(CalculatorTool())

    adapter = FakeAdapter(
        steps=[
            [
                ThinkingDelta(delta="Let me think quietly."),
                TextDelta(delta="Hello "),
                TextDelta(delta="world!"),
                AssistantDone(
                    text="Hello world!",
                    thought="Let me think quietly.",
                    tool_calls=[],
                    finish_reason="stop",
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                ),
            ]
        ]
    )

    events = [ev async for ev in run_loop(_make_context(tmp_path, "Say hi"), adapter, registry)]
    _assert_symmetric_events(events)

    turn_end = events[-1]
    assert isinstance(turn_end, TurnEndEvent)
    assert turn_end.result.status == "completed"
    assert turn_end.result.final_answer == "Hello world!"
    assert turn_end.result.steps_executed == 1
    assert turn_end.result.usage.total_tokens == 15

    # Thought is emitted on AssistantEndEvent for live UI/trace, NEVER persisted on AssistantMessage
    assistant_end = next(ev for ev in events if isinstance(ev, AssistantEndEvent))
    assert assistant_end.thought == "Let me think quietly."
    assert not hasattr(assistant_end.message, "thought")
    assert "thought" not in assistant_end.message.model_dump()

    # system_prompt kept separate from messages; tools exported cleanly
    assert len(adapter.requests) == 1
    req = adapter.requests[0]
    assert "## Memory" in req.system_prompt
    assert len(req.messages) == 1
    assert req.messages[0].role == "user"
    assert [t.name for t in req.tools] == ["calculator"]
    validate_protocol_sequence(turn_end.result.new_messages)


async def test_multistep_calculator_execution(tmp_path: Path) -> None:
    registry = ToolRegistry()
    registry.register(CalculatorTool())

    tc = ToolCall(id="call_calc_1", name="calculator", arguments={"expression": "(12 + 8) * sqrt(16)"})
    adapter = FakeAdapter(
        steps=[
            [
                ToolCallDelta(index=0, call_id="call_calc_1", name="calculator", arguments_delta='{"expression": "(12 + 8) * sqrt(16)"}'),
                AssistantDone(
                    text="",
                    thought="Need calculator.",
                    tool_calls=[tc],
                    finish_reason="tool_calls",
                    usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
                ),
            ],
            [
                TextDelta(delta="The result is 80.0."),
                AssistantDone(
                    text="The result is 80.0.",
                    thought="",
                    tool_calls=[],
                    finish_reason="stop",
                    usage=TokenUsage(prompt_tokens=35, completion_tokens=8, total_tokens=43),
                ),
            ],
        ]
    )

    events = [
        ev async for ev in run_loop(_make_context(tmp_path, "Compute (12+8)*sqrt(16)"), adapter, registry)
    ]
    _assert_symmetric_events(events)

    turn_end = events[-1]
    assert isinstance(turn_end, TurnEndEvent)
    assert turn_end.result.status == "completed"
    assert turn_end.result.steps_executed == 2
    assert turn_end.result.final_answer == "The result is 80.0."
    assert turn_end.result.usage.total_tokens == 73
    validate_protocol_sequence(turn_end.result.new_messages)

    # Step 2 LLMRequest receives user -> assistant(tool_calls) -> tool(output="80.0")
    step2_msgs = adapter.requests[1].messages
    assert [m.role for m in step2_msgs] == ["user", "assistant", "tool"]
    assert isinstance(step2_msgs[2], ToolMessage)
    assert step2_msgs[2].ok is True
    assert step2_msgs[2].to_llm_content() == "80.0"


async def test_stage1_self_healing_errors_and_llm_recovery(tmp_path: Path) -> None:
    registry = ToolRegistry()
    registry.register(CalculatorTool())

    bad_calls = [
        ToolCall(id="c_unknown", name="nonexistent_tool", arguments={}),
        ToolCall(
            id="c_bad_json",
            name="calculator",
            arguments=None,
            raw_arguments="{not valid json",
            parse_error="Expecting property name",
        ),
        ToolCall(
            id="c_bad_args",
            name="calculator",
            arguments={"expr": "2+2"},
        ),
    ]
    good_call = ToolCall(id="c_good", name="calculator", arguments={"expression": "2 + 2"})

    adapter = FakeAdapter(
        steps=[
            AssistantDone(text="", tool_calls=bad_calls, finish_reason="tool_calls"),
            AssistantDone(text="", tool_calls=[good_call], finish_reason="tool_calls"),
            AssistantDone(text="Recovered: 4", tool_calls=[], finish_reason="stop"),
        ]
    )

    events = [ev async for ev in run_loop(_make_context(tmp_path, "2+2?"), adapter, registry)]
    _assert_symmetric_events(events)

    turn_end = events[-1]
    assert isinstance(turn_end, TurnEndEvent)
    assert turn_end.result.status == "completed"
    assert turn_end.result.final_answer == "Recovered: 4"
    validate_protocol_sequence(turn_end.result.new_messages)

    tool_ends = [ev for ev in events if isinstance(ev, ToolEndEvent)]
    assert [ev.result.error_code for ev in tool_ends[:3]] == [
        "UNKNOWN_TOOL",
        "INVALID_JSON",
        "INVALID_ARGUMENTS",
    ]
    assert tool_ends[3].result.ok is True
    assert tool_ends[3].result.output == "4"

    # Step 2 request carries structured JSON error + hint so LLM can self-correct
    step2_tool_msgs = [m for m in adapter.requests[1].messages if isinstance(m, ToolMessage)]
    assert len(step2_tool_msgs) == 3
    unknown_payload = json.loads(step2_tool_msgs[0].to_llm_content())
    assert unknown_payload["error_code"] == "UNKNOWN_TOOL"
    assert "calculator" in unknown_payload["hint"]


async def test_max_steps_executes_last_step_tools_and_preserves_protocol(tmp_path: Path) -> None:
    registry = ToolRegistry()
    registry.register(CalculatorTool())

    tc1 = ToolCall(id="c1", name="calculator", arguments={"expression": "1+1"})
    tc2 = ToolCall(id="c2", name="calculator", arguments={"expression": "2+2"})

    adapter = FakeAdapter(
        steps=[
            AssistantDone(text="", tool_calls=[tc1], finish_reason="tool_calls"),
            AssistantDone(text="", tool_calls=[tc2], finish_reason="tool_calls"),
            AssistantDone(text="Should never be requested", tool_calls=[], finish_reason="stop"),
        ]
    )

    events = [
        ev async for ev in run_loop(_make_context(tmp_path, "Loop forever", max_steps=2), adapter, registry)
    ]
    _assert_symmetric_events(events)

    assert len(adapter.requests) == 2
    turn_end = events[-1]
    assert isinstance(turn_end, TurnEndEvent)
    assert turn_end.result.status == "max_steps"
    assert turn_end.result.steps_executed == 2

    # Step 2's tool call still ran and paired with ToolMessage before exiting
    step_ends = [ev for ev in events if isinstance(ev, StepEndEvent)]
    assert [se.outcome for se in step_ends] == ["continue", "max_steps"]
    tool_ends = [ev for ev in events if isinstance(ev, ToolEndEvent)]
    assert [te.result.output for te in tool_ends] == ["2", "4"]
    validate_protocol_sequence(turn_end.result.new_messages)


async def test_provider_error_converges_cleanly_to_error_turn_end(tmp_path: Path) -> None:
    registry = ToolRegistry()
    registry.register(CalculatorTool())

    adapter = FakeAdapter(
        steps=[
            [
                TextDelta(delta="Partial before crash"),
                ProviderError("STREAM_BROKEN", "Upstream socket closed", retryable=False, partial=True),
            ]
        ]
    )

    events = [ev async for ev in run_loop(_make_context(tmp_path, "Hi"), adapter, registry)]
    _assert_symmetric_events(events)

    turn_end = events[-1]
    assert isinstance(turn_end, TurnEndEvent)
    assert turn_end.result.status == "error"
    assert turn_end.error is not None
    assert turn_end.error.code == "STREAM_BROKEN"
    assert turn_end.error.details == {"partial": True}
    validate_protocol_sequence(turn_end.result.new_messages)


async def test_cooperative_cancellation_at_checkpoints(tmp_path: Path) -> None:
    registry = ToolRegistry()
    registry.register(CalculatorTool())

    # 1. Pre-step cancel
    cancel_pre = CancelToken()
    cancel_pre.cancel()
    adapter_unused = FakeAdapter(steps=[AssistantDone(text="never")])
    events_pre = [
        ev async for ev in run_loop(_make_context(tmp_path, "Hi"), adapter_unused, registry, cancel=cancel_pre)
    ]
    _assert_symmetric_events(events_pre)
    assert isinstance(events_pre[-1], TurnEndEvent)
    assert events_pre[-1].result.status == "interrupted"
    assert adapter_unused.requests == []

    # 2. Mid-stream cancel drops incomplete ToolCallDelta
    cancel_mid = CancelToken()

    async def _slow_stream(_req: object):
        yield TextDelta(delta="Partial")
        yield ToolCallDelta(index=0, call_id="half_tc", name="calculator", arguments_delta='{"expr')
        cancel_mid.cancel()
        await asyncio.sleep(0.05)
        yield AssistantDone(text="Should not arrive", tool_calls=[], finish_reason="stop")

    class _MidCancelAdapter:
        def stream(self, req):
            return _slow_stream(req)

    events_mid = [
        ev async for ev in run_loop(_make_context(tmp_path, "Hi"), _MidCancelAdapter(), registry, cancel=cancel_mid)
    ]
    _assert_symmetric_events(events_mid)
    turn_end_mid = events_mid[-1]
    assert isinstance(turn_end_mid, TurnEndEvent)
    assert turn_end_mid.result.status == "interrupted"
    validate_protocol_sequence(turn_end_mid.result.new_messages)
    assistant_msgs = [m for m in turn_end_mid.result.new_messages if isinstance(m, AssistantMessage)]
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0].tool_calls == []
    assert assistant_msgs[0].interrupted is True


async def test_stage3_tool_timeout_and_multitool_cancel_reconciliation(tmp_path: Path) -> None:
    class SlowArgs(ToolArgs):
        delay_s: float = Field(..., gt=0, description="Sleep duration in seconds.")

    class SlowTool(AgentTool[SlowArgs]):
        name = "slow_tool"
        args_model = SlowArgs
        prompt_spec = ToolPromptSpec(
            summary="Sleep for a configured duration.",
            when_to_use=["Testing timeout and cancellation."],
            when_not_to_use=["Normal math."],
            boundaries=["Test tool only."],
            examples=[("Sleep briefly", {"delay_s": 0.01})],
        )

        def __init__(self, cancel_on_run: CancelToken | None = None) -> None:
            self._cancel_on_run = cancel_on_run

        async def execute(self, args: SlowArgs, ctx: ToolContext) -> ToolExecutionOutput:
            if self._cancel_on_run is not None:
                self._cancel_on_run.cancel()
            await asyncio.sleep(args.delay_s)
            return ToolExecutionOutput(output="slept")

    # 1. Stage 3 timeout
    reg_timeout = ToolRegistry()
    reg_timeout.register(SlowTool())
    adapter_timeout = FakeAdapter(
        steps=[
            AssistantDone(
                text="",
                tool_calls=[ToolCall(id="t_slow", name="slow_tool", arguments={"delay_s": 1.0})],
                finish_reason="tool_calls",
            ),
            AssistantDone(text="Handled timeout.", tool_calls=[], finish_reason="stop"),
        ]
    )
    events_timeout = [
        ev
        async for ev in run_loop(
            _make_context(tmp_path, "Slow", tool_timeout_s=0.05),
            adapter_timeout,
            reg_timeout,
        )
    ]
    _assert_symmetric_events(events_timeout)
    tool_end = next(ev for ev in events_timeout if isinstance(ev, ToolEndEvent))
    assert tool_end.result.ok is False
    assert tool_end.result.error_code == "TIMEOUT"
    assert isinstance(events_timeout[-1], TurnEndEvent)
    assert events_timeout[-1].result.status == "completed"

    # 2. Multi-tool [tc1, tc2] interrupted during tc1 -> tc2 skipped=True with paired ToolMessage
    cancel_multi = CancelToken()
    reg_multi = ToolRegistry()
    reg_multi.register(SlowTool(cancel_on_run=cancel_multi))
    reg_multi.register(CalculatorTool())
    adapter_multi = FakeAdapter(
        steps=[
            AssistantDone(
                text="",
                tool_calls=[
                    ToolCall(id="tc1", name="slow_tool", arguments={"delay_s": 1.0}),
                    ToolCall(id="tc2", name="calculator", arguments={"expression": "1+1"}),
                ],
                finish_reason="tool_calls",
            )
        ]
    )
    events_multi = [
        ev
        async for ev in run_loop(
            _make_context(tmp_path, "Run two tools"),
            adapter_multi,
            reg_multi,
            cancel=cancel_multi,
        )
    ]
    _assert_symmetric_events(events_multi)
    tool_ends = [ev for ev in events_multi if isinstance(ev, ToolEndEvent)]
    assert len(tool_ends) == 2
    assert tool_ends[0].call.id == "tc1" and tool_ends[0].skipped is False
    assert tool_ends[0].result.interrupted is True
    assert tool_ends[1].call.id == "tc2" and tool_ends[1].skipped is True
    assert tool_ends[1].result.interrupted is True
    assert tool_ends[1].result.error == "用户中断"
    assert isinstance(events_multi[-1], TurnEndEvent)
    assert events_multi[-1].result.status == "interrupted"
    validate_protocol_sequence(events_multi[-1].result.new_messages)


def _extract_imports(file_path: Path) -> list[str]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    return imported


def test_one_way_dependency_boundaries() -> None:
    import smallest_agent.runtime.loop as loop_mod
    import smallest_agent.tools.registry as reg_mod

    loop_imports = _extract_imports(Path(loop_mod.__file__))
    for imp in loop_imports:
        assert not imp.startswith("openai")
        assert not imp.startswith("smallest_agent.session")
        assert not imp.startswith("smallest_agent.ui")
        assert not imp.startswith("smallest_agent.harness")
        assert imp != "smallest_agent.runtime.tracer"

    tool_imports = _extract_imports(Path(reg_mod.__file__))
    for imp in tool_imports:
        assert not imp.startswith("smallest_agent.llm")
        assert not imp.startswith("smallest_agent.runtime")
        assert not imp.startswith("smallest_agent.session")
        assert not imp.startswith("smallest_agent.ui")
        assert not imp.startswith("smallest_agent.harness")
