"""Stateless 4-step async generator agent loop with symmetric AgentEvent stream."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import suppress
from typing import Any, Literal, Protocol

from smallest_agent.llm.base import ProviderAdapter, ProviderError
from smallest_agent.tools.base import AgentTool, ToolArgs, ToolExecutionError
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
    ToolApprovalRequestedEvent,
    ToolApprovalResolvedEvent,
    ToolCall,
    ToolCallDelta,
    ToolCallDeltaEvent,
    ToolContext,
    ToolEndEvent,
    ToolMessage,
    ToolResult,
    ToolStartEvent,
    TurnEndEvent,
    TurnResult,
    TurnStartEvent,
    TurnStatus,
    UserMessage,
    validate_protocol_sequence,
)

PermissionDecision = Literal["ALLOW", "DENY", "ASK"]


class ToolPermissionPolicy(Protocol):
    """Extension seam for Stage 2 permission checks."""

    def check(self, tool: AgentTool[Any], args: ToolArgs, ctx: ToolContext) -> PermissionDecision: ...


class AllowAllPermissionPolicy:
    """Default zero-blocking Stage 2 policy."""

    def check(self, tool: AgentTool[Any], args: ToolArgs, ctx: ToolContext) -> PermissionDecision:
        return "ALLOW"


class ToolApprovalGate(Protocol):
    """Extension seam for Stage 2 HITL approval on ASK permission decisions."""

    async def request_approval(
        self,
        tool: AgentTool[Any],
        args: ToolArgs,
        call: ToolCall,
        ctx: ToolContext,
    ) -> tuple[bool, str | None]: ...


_CANCELLED_SENTINEL = object()
_STREAM_ENDED_SENTINEL = object()


def _elapsed_ms(start_monotonic: float) -> int:
    return max(0, int((time.monotonic() - start_monotonic) * 1000))


def reconcile_interrupted_tool_calls(
    pending_calls: Sequence[ToolCall],
    reason: str = "用户中断",
) -> list[ToolResult]:
    """Build paired interrupted ToolResults for pending/unexecuted tool calls."""
    return [
        ToolResult(
            tool_call_id=tc.id,
            tool_name=tc.name,
            ok=False,
            output="",
            error_code="INTERRUPTED",
            error=reason,
            interrupted=True,
            duration_ms=0,
        )
        for tc in pending_calls
    ]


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


def _interrupted_tool_result(call: ToolCall, reason: str, duration_ms: int) -> ToolResult:
    return ToolResult(
        tool_call_id=call.id,
        tool_name=call.name,
        ok=False,
        output="",
        error_code="INTERRUPTED",
        error=reason,
        interrupted=True,
        duration_ms=duration_ms,
    )


async def _execute_stage3_tool(
    tool: AgentTool[Any],
    validated_args: ToolArgs,
    call: ToolCall,
    tool_ctx: ToolContext,
    timeout_s: float,
    cancel: CancelToken | None,
) -> tuple[ToolResult, bool]:
    """Execute Stage 3 controlled tool call with timeout and cooperative CancelToken race."""
    t0 = time.monotonic()
    if cancel is not None and cancel.is_cancelled:
        return _interrupted_tool_result(call, cancel.reason, _elapsed_ms(t0)), True

    exec_task = asyncio.create_task(tool.execute(validated_args, tool_ctx))

    async def _await_with_timeout() -> Any:
        return await asyncio.wait_for(exec_task, timeout=timeout_s)

    runner_task = asyncio.create_task(_await_with_timeout())
    cancel_task = asyncio.create_task(cancel.wait()) if cancel is not None else None
    try:
        if cancel_task is None or cancel is None:
            out = await runner_task
        else:
            done, _ = await asyncio.wait(
                {runner_task, cancel_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel_task in done or cancel.is_cancelled:
                if not runner_task.done():
                    runner_task.cancel()
                with suppress(BaseException):
                    await runner_task
                return _interrupted_tool_result(call, cancel.reason, _elapsed_ms(t0)), True
            cancel_task.cancel()
            with suppress(asyncio.CancelledError):
                await cancel_task
            out = runner_task.result()

        return (
            ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=True,
                output=out.output,
                metadata=out.metadata,
                duration_ms=_elapsed_ms(t0),
            ),
            False,
        )
    except TimeoutError:
        return (
            ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                output="",
                error_code="TIMEOUT",
                error=f"Tool '{call.name}' timed out after {timeout_s}s.",
                hint="Reduce workload or retry with narrower parameters.",
                duration_ms=_elapsed_ms(t0),
            ),
            False,
        )
    except ToolExecutionError as exc:
        return (
            ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                output="",
                error_code=exc.code,
                error=exc.message,
                hint=exc.hint,
                duration_ms=_elapsed_ms(t0),
            ),
            False,
        )
    except Exception as exc:
        return (
            ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                output="",
                error_code="EXECUTION_ERROR",
                error=f"Tool '{call.name}' failed: {exc}",
                hint="Review arguments and try again.",
                duration_ms=_elapsed_ms(t0),
            ),
            False,
        )
    finally:
        if cancel_task is not None and not cancel_task.done():
            cancel_task.cancel()
            with suppress(asyncio.CancelledError):
                await cancel_task
        if not runner_task.done():
            runner_task.cancel()
            with suppress(BaseException):
                await runner_task
        if not exec_task.done():
            exec_task.cancel()
            with suppress(BaseException):
                await exec_task


async def _await_approval_with_cancel(
    approval_gate: ToolApprovalGate,
    tool: AgentTool[Any],
    validated_args: ToolArgs,
    call: ToolCall,
    tool_ctx: ToolContext,
    cancel: CancelToken | None,
) -> tuple[bool, str | None, bool, Exception | None]:
    """Await Stage 2 HITL approval, racing against CancelToken when provided."""
    if cancel is not None and cancel.is_cancelled:
        return False, cancel.reason, True, None

    approval_task = asyncio.create_task(
        approval_gate.request_approval(tool, validated_args, call, tool_ctx)
    )
    cancel_task = asyncio.create_task(cancel.wait()) if cancel is not None else None
    try:
        if cancel_task is None or cancel is None:
            try:
                approved, reason = await approval_task
            except Exception as exc:
                return False, None, False, exc
            return approved, reason, False, None

        done, _ = await asyncio.wait(
            {approval_task, cancel_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if cancel_task in done or cancel.is_cancelled:
            if not approval_task.done():
                approval_task.cancel()
            with suppress(asyncio.CancelledError):
                await approval_task
            return False, cancel.reason, True, None

        cancel_task.cancel()
        with suppress(asyncio.CancelledError):
            await cancel_task
        try:
            approved, reason = approval_task.result()
        except Exception as exc:
            return False, None, False, exc
        return approved, reason, False, None
    finally:
        if cancel_task is not None and not cancel_task.done():
            cancel_task.cancel()
            with suppress(asyncio.CancelledError):
                await cancel_task
        if not approval_task.done():
            approval_task.cancel()
            with suppress(asyncio.CancelledError):
                await approval_task


def _prepare_tool_execution(
    registry: ToolRegistry,
    policy: ToolPermissionPolicy,
    call: ToolCall,
    tool_ctx: ToolContext,
    tool_t0: float,
) -> tuple[AgentTool[Any] | None, ToolArgs | None, PermissionDecision | None, ToolResult | None]:
    """Run Stage 1 (lookup + typed validation) and Stage 2 permission policy evaluation."""
    tool = registry.get(call.name)
    if tool is None:
        available = ", ".join(registry.list_names()) or "(none)"
        return (
            None,
            None,
            None,
            ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                output="",
                error_code="UNKNOWN_TOOL",
                error=f"Unknown tool '{call.name}'.",
                hint=f"Available tools: {available}.",
                duration_ms=_elapsed_ms(tool_t0),
            ),
        )

    validated_args, validation_error = registry.validate_call(tool, call)
    if validation_error is not None or validated_args is None:
        result = (
            validation_error.model_copy(update={"duration_ms": _elapsed_ms(tool_t0)})
            if validation_error is not None
            else ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                output="",
                error_code="INVALID_ARGUMENTS",
                error="Failed to validate tool arguments.",
                duration_ms=_elapsed_ms(tool_t0),
            )
        )
        return tool, None, None, result

    try:
        decision = policy.check(tool, validated_args, tool_ctx)
    except Exception as exc:
        return (
            tool,
            validated_args,
            "DENY",
            ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                output="",
                error_code="PERMISSION_DENIED",
                error=f"Permission policy failed for tool '{call.name}': {exc}",
                hint="Choose an allowed read-only tool or adjust request.",
                duration_ms=_elapsed_ms(tool_t0),
            ),
        )
    if decision not in ("ALLOW", "ASK"):
        return (
            tool,
            validated_args,
            "DENY",
            ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                output="",
                error_code="PERMISSION_DENIED",
                error=f"Permission denied for tool '{call.name}'.",
                hint="Choose an allowed read-only tool or adjust request.",
                duration_ms=_elapsed_ms(tool_t0),
            ),
        )

    return tool, validated_args, decision, None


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
        for idx, call in enumerate(assistant_msg.tool_calls):
            # Stage 0: pre-dispatch cancellation check
            if cancel is not None and cancel.is_cancelled:
                reconciled = reconcile_interrupted_tool_calls(
                    assistant_msg.tool_calls[idx:],
                    reason=cancel.reason,
                )
                for skipped_call, skipped_result in zip(
                    assistant_msg.tool_calls[idx:],
                    reconciled,
                    strict=True,
                ):
                    yield ToolEndEvent(
                        turn_id=ctx.turn_id,
                        step=step,
                        call=skipped_call,
                        result=skipped_result,
                        duration_ms=0,
                        skipped=True,
                    )
                    tool_msg = ToolMessage.from_result(skipped_result)
                    conversation.append(tool_msg)
                    new_messages.append(tool_msg)
                step_interrupted = True
                break

            yield ToolStartEvent(turn_id=ctx.turn_id, step=step, call=call)
            tool_t0 = time.monotonic()

            tool, validated_args, decision, shortcircuit_result = _prepare_tool_execution(
                registry=registry,
                policy=policy,
                call=call,
                tool_ctx=ctx.tool_context,
                tool_t0=tool_t0,
            )
            was_interrupted = False
            result: ToolResult | None = shortcircuit_result

            if result is None and (tool is None or validated_args is None):
                result = ToolResult(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    ok=False,
                    output="",
                    error_code="EXECUTION_ERROR",
                    error="Tool execution could not be initialized.",
                    duration_ms=_elapsed_ms(tool_t0),
                )

            if result is None and decision == "ASK":
                assert tool is not None and validated_args is not None
                if approval_gate is None:
                    result = ToolResult(
                        tool_call_id=call.id,
                        tool_name=call.name,
                        ok=False,
                        output="",
                        error_code="PERMISSION_DENIED",
                        error=f"Approval required for tool '{call.name}', but no approval gate is configured.",
                        hint="No approval gate is configured to confirm this action; choose an allowed tool or inform the user.",
                        duration_ms=_elapsed_ms(tool_t0),
                    )
                else:
                    yield ToolApprovalRequestedEvent(
                        turn_id=ctx.turn_id,
                        step=step,
                        call_id=call.id,
                        tool_name=call.name,
                        arguments=validated_args.model_dump(),
                        raw_arguments=call.raw_arguments,
                    )
                    approved, approval_reason, was_interrupted, gate_error = await _await_approval_with_cancel(
                        approval_gate=approval_gate,
                        tool=tool,
                        validated_args=validated_args,
                        call=call,
                        tool_ctx=ctx.tool_context,
                        cancel=cancel,
                    )
                    if was_interrupted:
                        cancel_reason = cancel.reason if cancel is not None else "用户中断"
                        yield ToolApprovalResolvedEvent(
                            turn_id=ctx.turn_id,
                            step=step,
                            call_id=call.id,
                            tool_name=call.name,
                            approved=False,
                            reason=cancel_reason,
                        )
                        result = _interrupted_tool_result(call, cancel_reason, _elapsed_ms(tool_t0))
                    elif gate_error is not None:
                        err_reason = f"Approval gate error: {gate_error}"
                        yield ToolApprovalResolvedEvent(
                            turn_id=ctx.turn_id,
                            step=step,
                            call_id=call.id,
                            tool_name=call.name,
                            approved=False,
                            reason=err_reason,
                        )
                        result = ToolResult(
                            tool_call_id=call.id,
                            tool_name=call.name,
                            ok=False,
                            output="",
                            error_code="PERMISSION_DENIED",
                            error=f"Approval gate failed for tool '{call.name}': {gate_error}",
                            hint="Approval could not be obtained; choose an allowed tool or try again later.",
                            duration_ms=_elapsed_ms(tool_t0),
                        )
                    elif not approved:
                        yield ToolApprovalResolvedEvent(
                            turn_id=ctx.turn_id,
                            step=step,
                            call_id=call.id,
                            tool_name=call.name,
                            approved=False,
                            reason=approval_reason,
                        )
                        result = ToolResult(
                            tool_call_id=call.id,
                            tool_name=call.name,
                            ok=False,
                            output="",
                            error_code="USER_REJECTED",
                            error=approval_reason or f"User rejected execution of tool '{call.name}'.",
                            hint="User rejected this tool call. Respect the user's decision and do not force-repeat the same call.",
                            duration_ms=_elapsed_ms(tool_t0),
                        )
                    else:
                        yield ToolApprovalResolvedEvent(
                            turn_id=ctx.turn_id,
                            step=step,
                            call_id=call.id,
                            tool_name=call.name,
                            approved=True,
                            reason=approval_reason,
                        )

            if result is None:
                assert tool is not None and validated_args is not None
                # Stage 3: Controlled execution with timeout and cancellation race
                timeout_s = tool.timeout_s if tool.timeout_s is not None else ctx.tool_timeout_s
                result, was_interrupted = await _execute_stage3_tool(
                    tool=tool,
                    validated_args=validated_args,
                    call=call,
                    tool_ctx=ctx.tool_context,
                    timeout_s=timeout_s,
                    cancel=cancel,
                )

            yield ToolEndEvent(
                turn_id=ctx.turn_id,
                step=step,
                call=call,
                result=result,
                duration_ms=result.duration_ms,
                skipped=False,
            )
            tool_msg = ToolMessage.from_result(result)
            conversation.append(tool_msg)
            new_messages.append(tool_msg)

            if was_interrupted:
                reason = cancel.reason if cancel is not None else "用户中断"
                remaining = assistant_msg.tool_calls[idx + 1 :]
                for skipped_call, skipped_result in zip(
                    remaining,
                    reconcile_interrupted_tool_calls(remaining, reason=reason),
                    strict=True,
                ):
                    yield ToolEndEvent(
                        turn_id=ctx.turn_id,
                        step=step,
                        call=skipped_call,
                        result=skipped_result,
                        duration_ms=0,
                        skipped=True,
                    )
                    skipped_msg = ToolMessage.from_result(skipped_result)
                    conversation.append(skipped_msg)
                    new_messages.append(skipped_msg)
                step_interrupted = True
                break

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
