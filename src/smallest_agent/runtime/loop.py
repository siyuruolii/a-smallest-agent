"""Stateless 4-step async generator agent loop with symmetric AgentEvent stream."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import suppress
from typing import Any

from smallest_agent.llm.base import ProviderAdapter, ProviderError
from smallest_agent.runtime.tool_pipeline import (
    AllowAllPermissionPolicy,
    PermissionDecision,
    ToolApprovalGate,
    ToolPermissionPolicy,
    _elapsed_ms,
    reconcile_interrupted_tool_calls,
    run_tool_calls_pipeline,
)
from smallest_agent.tools.registry import ToolRegistry
from smallest_agent.types import (
    AgentContext,
    AgentEvent,
    AssistantDone,
    AssistantEndEvent,
    AssistantMessage,
    AssistantStartEvent,
    CancelToken,
    ErrorInfo,
    LLMRequest,
    Message,
    StepEndEvent,
    StepStartEvent,
    TextDelta,
    TextDeltaEvent,
    ThinkingDelta,
    ThinkingDeltaEvent,
    TokenUsage,
    ToolCallDelta,
    ToolCallDeltaEvent,
    ToolEndEvent,
    ToolMessage,
    TurnEndEvent,
    TurnResult,
    TurnStartEvent,
    TurnStatus,
    UserMessage,
    validate_protocol_sequence,
)

__all__ = [
    "AllowAllPermissionPolicy",
    "PermissionDecision",
    "ToolApprovalGate",
    "ToolPermissionPolicy",
    "reconcile_interrupted_tool_calls",
    "run_loop",
]

_CANCELLED_SENTINEL = object()
_STREAM_ENDED_SENTINEL = object()


async def _close_async_iter(aiter: AsyncIterator[Any]) -> None:
    aclose = getattr(aiter, "aclose", None)
    if callable(aclose):
        with suppress(Exception):
            await aclose()


async def _next_stream_item(
    aiter: AsyncIterator[Any],
    cancel: CancelToken | None,
) -> Any:
    """Await next item from `aiter`, racing against `cancel.wait()` when provided."""
    if cancel is None:
        try:
            return await aiter.__anext__()
        except StopAsyncIteration:
            return _STREAM_ENDED_SENTINEL

    if cancel.is_cancelled:
        return _CANCELLED_SENTINEL

    next_task = asyncio.create_task(aiter.__anext__())
    cancel_task = asyncio.create_task(cancel.wait())
    try:
        done, _ = await asyncio.wait(
            {next_task, cancel_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if cancel_task in done or cancel.is_cancelled:
            if not next_task.done():
                next_task.cancel()
            with suppress(asyncio.CancelledError, StopAsyncIteration):
                await next_task
            return _CANCELLED_SENTINEL

        cancel_task.cancel()
        with suppress(asyncio.CancelledError):
            await cancel_task
        try:
            return next_task.result()
        except StopAsyncIteration:
            return _STREAM_ENDED_SENTINEL
    except BaseException:
        for task in (next_task, cancel_task):
            if not task.done():
                task.cancel()
            with suppress(BaseException):
                await task
        raise


async def run_loop(
    ctx: AgentContext,
    adapter: ProviderAdapter,
    registry: ToolRegistry,
    cancel: CancelToken | None = None,
    *,
    permission_policy: ToolPermissionPolicy | None = None,
    approval_gate: ToolApprovalGate | None = None,
    emit_turn_start: bool = True,
    append_user_input: bool = True,
    step_offset: int = 0,
) -> AsyncIterator[AgentEvent]:
    """Stateless 4-step agent loop yielding symmetric AgentEvent lifecycle events."""
    validate_protocol_sequence(ctx.history)
    policy = permission_policy or AllowAllPermissionPolicy()
    if append_user_input:
        user_message = UserMessage(content=ctx.user_input, reminders=list(ctx.user_reminders))
        wire_user_content = (
            f"{ctx.user_compaction_block.strip()}\n\n{ctx.user_input}"
            if ctx.user_compaction_block.strip()
            else ctx.user_input
        )
        wire_user_message = (
            user_message.model_copy(update={"content": wire_user_content})
            if ctx.user_compaction_block.strip()
            else user_message
        )
        conversation: list[Message] = [*ctx.history, wire_user_message]
        new_messages: list[Message] = [user_message]
    else:
        user_message = next(
            (m for m in reversed(ctx.history) if isinstance(m, UserMessage)),
            UserMessage(content=ctx.user_input, reminders=list(ctx.user_reminders)),
        )
        conversation = list(ctx.history)
        new_messages = []
    tool_definitions = registry.definitions()

    if emit_turn_start:
        yield TurnStartEvent(
            turn_id=ctx.turn_id,
            step=0,
            session_id=ctx.tool_context.session_id,
            user_message=user_message,
            recalled_memories=[],
        )

    total_usage = TokenUsage()
    steps_executed = 0
    final_answer = ""
    turn_status: TurnStatus = "completed"
    turn_error: ErrorInfo | None = None

    for local_step in range(1, ctx.max_steps + 1):
        # Checkpoint 1: cooperative cancellation before invoking LLM
        if cancel is not None and cancel.is_cancelled:
            turn_status = "interrupted"
            break

        step_t0 = time.monotonic()
        step = step_offset + local_step
        steps_executed = local_step
        yield StepStartEvent(turn_id=ctx.turn_id, step=step)

        req = LLMRequest(
            system_prompt=ctx.system_prompt,
            messages=list(conversation),
            tools=tool_definitions,
            model=ctx.model,
            temperature=ctx.temperature,
            timeout_s=ctx.request_timeout_s,
        )

        # Step 2: Stream assistant response
        assistant_t0 = time.monotonic()
        yield AssistantStartEvent(turn_id=ctx.turn_id, step=step)

        partial_text_parts: list[str] = []
        partial_thought_parts: list[str] = []
        done_event: AssistantDone | None = None
        stream_cancelled = False
        provider_error: ProviderError | None = None

        stream_iter: AsyncIterator[Any] | None = None
        try:
            stream_iter = adapter.stream(req)
            while True:
                item = await _next_stream_item(stream_iter, cancel)
                if item is _CANCELLED_SENTINEL:
                    stream_cancelled = True
                    break
                if item is _STREAM_ENDED_SENTINEL:
                    provider_error = ProviderError(
                        code="INCOMPLETE_STREAM",
                        message="Provider stream ended without AssistantDone.",
                        retryable=False,
                        partial=bool(partial_text_parts or partial_thought_parts),
                    )
                    break

                if isinstance(item, ThinkingDelta):
                    partial_thought_parts.append(item.delta)
                    yield ThinkingDeltaEvent(turn_id=ctx.turn_id, step=step, delta=item.delta)
                elif isinstance(item, TextDelta):
                    partial_text_parts.append(item.delta)
                    yield TextDeltaEvent(turn_id=ctx.turn_id, step=step, delta=item.delta)
                elif isinstance(item, ToolCallDelta):
                    yield ToolCallDeltaEvent(
                        turn_id=ctx.turn_id,
                        step=step,
                        index=item.index,
                        call_id=item.call_id,
                        name=item.name,
                        arguments_delta=item.arguments_delta,
                    )
                elif isinstance(item, AssistantDone):
                    done_event = item
                    break
        except asyncio.CancelledError:
            raise
        except ProviderError as exc:
            provider_error = exc
        except Exception as exc:
            provider_error = ProviderError(
                code="INTERNAL_ERROR",
                message=str(exc) or type(exc).__name__,
                retryable=False,
                partial=bool(partial_text_parts or partial_thought_parts),
            )
        finally:
            if stream_iter is not None:
                await _close_async_iter(stream_iter)

        # Checkpoint 2 convergence: cancelled mid-stream (discard incomplete tool_calls)
        if stream_cancelled:
            partial_text = "".join(partial_text_parts)
            partial_thought = "".join(partial_thought_parts)
            assistant_msg = AssistantMessage(
                content=partial_text,
                tool_calls=[],
                interrupted=True,
            )
            if partial_text:
                conversation.append(assistant_msg)
                new_messages.append(assistant_msg)
            yield AssistantEndEvent(
                turn_id=ctx.turn_id,
                step=step,
                message=assistant_msg,
                thought=partial_thought,
                finish_reason="interrupted",
                usage=None,
                duration_ms=_elapsed_ms(assistant_t0),
            )
            yield StepEndEvent(
                turn_id=ctx.turn_id,
                step=step,
                outcome="interrupted",
                duration_ms=_elapsed_ms(step_t0),
            )
            turn_status = "interrupted"
            break

        # ProviderError convergence
        if provider_error is not None or done_event is None:
            err = provider_error or ProviderError(
                code="INCOMPLETE_STREAM",
                message="Provider stream did not produce AssistantDone.",
                retryable=False,
                partial=bool(partial_text_parts or partial_thought_parts),
            )
            partial_text = "".join(partial_text_parts)
            partial_thought = "".join(partial_thought_parts)
            assistant_msg = AssistantMessage(
                content=partial_text,
                tool_calls=[],
                interrupted=False,
            )
            yield AssistantEndEvent(
                turn_id=ctx.turn_id,
                step=step,
                message=assistant_msg,
                thought=partial_thought,
                finish_reason="error",
                usage=None,
                duration_ms=_elapsed_ms(assistant_t0),
            )
            yield StepEndEvent(
                turn_id=ctx.turn_id,
                step=step,
                outcome="error",
                duration_ms=_elapsed_ms(step_t0),
            )
            turn_status = "error"
            turn_error = err.to_error_info()
            break

        if done_event.usage is not None:
            total_usage = total_usage + done_event.usage

        assistant_msg = AssistantMessage(
            content=done_event.text,
            tool_calls=list(done_event.tool_calls),
            interrupted=False,
        )
        conversation.append(assistant_msg)
        new_messages.append(assistant_msg)

        yield AssistantEndEvent(
            turn_id=ctx.turn_id,
            step=step,
            message=assistant_msg,
            thought=done_event.thought,
            finish_reason=done_event.finish_reason,
            usage=done_event.usage,
            duration_ms=_elapsed_ms(assistant_t0),
        )

        # Step 3: Direct answer when no tool calls
        if not assistant_msg.tool_calls:
            final_answer = assistant_msg.content
            turn_status = "completed"
            yield StepEndEvent(
                turn_id=ctx.turn_id,
                step=step,
                outcome="completed",
                duration_ms=_elapsed_ms(step_t0),
            )
            break

        # Step 4: Sequential multi-stage tool pipeline
        step_interrupted = False
        pipeline_iter = run_tool_calls_pipeline(
            turn_id=ctx.turn_id,
            step=step,
            calls=assistant_msg.tool_calls,
            registry=registry,
            policy=policy,
            approval_gate=approval_gate,
            tool_ctx=ctx.tool_context,
            default_timeout_s=ctx.tool_timeout_s,
            cancel=cancel,
        )
        try:
            async for tool_event in pipeline_iter:
                yield tool_event
                if isinstance(tool_event, ToolEndEvent):
                    tool_msg = ToolMessage.from_result(tool_event.result)
                    conversation.append(tool_msg)
                    new_messages.append(tool_msg)
                    if tool_event.result.interrupted:
                        step_interrupted = True
        finally:
            await _close_async_iter(pipeline_iter)

        if step_interrupted:
            turn_status = "interrupted"
            yield StepEndEvent(
                turn_id=ctx.turn_id,
                step=step,
                outcome="interrupted",
                duration_ms=_elapsed_ms(step_t0),
            )
            break

        if local_step == ctx.max_steps:
            turn_status = "max_steps"
            yield StepEndEvent(
                turn_id=ctx.turn_id,
                step=step,
                outcome="max_steps",
                duration_ms=_elapsed_ms(step_t0),
            )
            break

        yield StepEndEvent(
            turn_id=ctx.turn_id,
            step=step,
            outcome="continue",
            duration_ms=_elapsed_ms(step_t0),
        )

    turn_result = TurnResult(
        turn_id=ctx.turn_id,
        session_id=ctx.tool_context.session_id,
        status=turn_status,
        final_answer=final_answer,
        steps_executed=steps_executed,
        new_messages=new_messages,
        usage=total_usage,
        error=turn_error,
    )
    yield TurnEndEvent(
        turn_id=ctx.turn_id,
        step=(step_offset + steps_executed) if steps_executed > 0 else 0,
        result=turn_result,
        error=turn_error,
    )
