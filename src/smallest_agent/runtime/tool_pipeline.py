"""Tool permission policies, HITL approval gate, and 3-stage tool execution pipeline."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import suppress
from typing import Any, Literal, Protocol

from smallest_agent.tools.base import AgentTool, ToolArgs, ToolExecutionError
from smallest_agent.tools.registry import ToolRegistry
from smallest_agent.types import (
    AgentEvent,
    CancelToken,
    ToolApprovalRequestedEvent,
    ToolApprovalResolvedEvent,
    ToolCall,
    ToolContext,
    ToolEndEvent,
    ToolResult,
    ToolStartEvent,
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


def _skipped_tool_end_events(
    *,
    turn_id: str,
    step: int,
    pending_calls: Sequence[ToolCall],
    reason: str,
) -> list[ToolEndEvent]:
    reconciled = reconcile_interrupted_tool_calls(pending_calls, reason=reason)
    return [
        ToolEndEvent(
            turn_id=turn_id,
            step=step,
            call=skipped_call,
            result=skipped_result,
            duration_ms=0,
            skipped=True,
        )
        for skipped_call, skipped_result in zip(pending_calls, reconciled, strict=True)
    ]


async def run_tool_calls_pipeline(
    *,
    turn_id: str,
    step: int,
    calls: Sequence[ToolCall],
    registry: ToolRegistry,
    policy: ToolPermissionPolicy,
    approval_gate: ToolApprovalGate | None,
    tool_ctx: ToolContext,
    default_timeout_s: float,
    cancel: CancelToken | None,
) -> AsyncIterator[AgentEvent]:
    """Execute sequential multi-stage tool calls, yielding symmetric tool & approval events."""
    for idx, call in enumerate(calls):
        # Stage 0: pre-dispatch cancellation check
        if cancel is not None and cancel.is_cancelled:
            for skipped_ev in _skipped_tool_end_events(
                turn_id=turn_id,
                step=step,
                pending_calls=calls[idx:],
                reason=cancel.reason,
            ):
                yield skipped_ev
            return

        yield ToolStartEvent(turn_id=turn_id, step=step, call=call)
        tool_t0 = time.monotonic()

        tool, validated_args, decision, shortcircuit_result = _prepare_tool_execution(
            registry=registry,
            policy=policy,
            call=call,
            tool_ctx=tool_ctx,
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
                    turn_id=turn_id,
                    step=step,
                    call_id=call.id,
                    tool_name=call.name,
                    arguments=validated_args.model_dump(),
                    raw_arguments=call.raw_arguments,
                )
                approved, approval_reason, was_interrupted, gate_error = (
                    await _await_approval_with_cancel(
                        approval_gate=approval_gate,
                        tool=tool,
                        validated_args=validated_args,
                        call=call,
                        tool_ctx=tool_ctx,
                        cancel=cancel,
                    )
                )
                if was_interrupted:
                    cancel_reason = cancel.reason if cancel is not None else "用户中断"
                    yield ToolApprovalResolvedEvent(
                        turn_id=turn_id,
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
                        turn_id=turn_id,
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
                        turn_id=turn_id,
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
                        turn_id=turn_id,
                        step=step,
                        call_id=call.id,
                        tool_name=call.name,
                        approved=True,
                        reason=approval_reason,
                    )

        if result is None:
            assert tool is not None and validated_args is not None
            # Stage 3: Controlled execution with timeout and cancellation race
            timeout_s = tool.timeout_s if tool.timeout_s is not None else default_timeout_s
            result, was_interrupted = await _execute_stage3_tool(
                tool=tool,
                validated_args=validated_args,
                call=call,
                tool_ctx=tool_ctx,
                timeout_s=timeout_s,
                cancel=cancel,
            )

        yield ToolEndEvent(
            turn_id=turn_id,
            step=step,
            call=call,
            result=result,
            duration_ms=result.duration_ms,
            skipped=False,
        )

        if was_interrupted:
            reason = cancel.reason if cancel is not None else "用户中断"
            for skipped_ev in _skipped_tool_end_events(
                turn_id=turn_id,
                step=step,
                pending_calls=calls[idx + 1 :],
                reason=reason,
            ):
                yield skipped_ev
            return
