"""Stateful orchestration entry point: AgentHarness, TurnStream, and Slice 6 seams."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, Protocol
from weakref import WeakKeyDictionary

from smallest_agent.config import AgentConfig, load_config
from smallest_agent.llm.base import ProviderAdapter
from smallest_agent.llm.openai_adapter import OpenAIAdapter
from smallest_agent.runtime.loop import (
    ToolApprovalGate,
    ToolPermissionPolicy,
    run_loop,
)
from smallest_agent.runtime.tracer import Tracer, TraceRecord
from smallest_agent.session.context import (
    CompactionRunner,
    ContextConfig,
    WindowContextBuilder,
    build_turn_reminders,
    detect_previous_turn_abnormality,
    is_post_compaction_boundary,
    previous_turn_mutated_todos,
)
from smallest_agent.session.memory import LightweightMemoryManager
from smallest_agent.session.store import SessionStore
from smallest_agent.tools import ToolRegistry, build_default_registry
from smallest_agent.types import (
    AgentContext,
    AgentEvent,
    AssistantDone,
    AssistantEndEvent,
    AssistantMessage,
    CancelToken,
    CompactionEntry,
    ContextCompactedEvent,
    ContextSnapshot,
    ErrorInfo,
    LLMRequest,
    MemoryEntry,
    Message,
    MessageEntry,
    ProtocolValidationError,
    SessionEntry,
    SessionHeaderEntry,
    SessionStateSummary,
    StepEndEvent,
    StepOutcome,
    StepStartEvent,
    TextDelta,
    TokenUsage,
    ToolContext,
    ToolEndEvent,
    ToolMessage,
    TurnEndEvent,
    TurnResult,
    TurnStartEvent,
    UserMessage,
    new_id,
    validate_protocol_sequence,
)

DEFAULT_SYSTEM_PROMPT = (
    "You are a concise, accurate, tool-using assistant. "
    "Use the available tools when needed, inspect tool results carefully, "
    "and answer directly once you have enough information."
)


class ContextBuilder(Protocol):
    """Extension seam for Slice 6 context reconstruction, pruning, and compaction."""

    def build(
        self,
        session_id: str,
        user_input: str,
        *,
        base_system_prompt: str,
        store: SessionStore,
        recalled_memories: Sequence[MemoryEntry] = (),
    ) -> ContextSnapshot: ...


class MemoryManager(Protocol):
    """Extension seam for Slice 6 lightweight memory recall and extraction."""

    def recall(
        self,
        session_id: str,
        user_input: str,
        *,
        store: SessionStore,
    ) -> list[MemoryEntry]: ...

    def record_turn(
        self,
        session_id: str,
        turn_result: TurnResult,
        *,
        user_input: str,
        store: SessionStore,
    ) -> list[MemoryEntry]: ...


async def _close_async_iter(aiter: AsyncIterator[Any]) -> None:
    aclose = getattr(aiter, "aclose", None)
    if callable(aclose):
        with suppress(Exception):
            await aclose()


class AdapterCompactionRunner:
    """Thin `CompactionRunner` adapter wrapping `ProviderAdapter.stream(req)`."""

    def __init__(self, adapter: ProviderAdapter, *, timeout_s: float = 45.0) -> None:
        self._adapter = adapter
        self._timeout_s = timeout_s

    async def compact(self, req: LLMRequest) -> str:
        effective_timeout = (
            req.timeout_s if "timeout_s" in req.model_fields_set else self._timeout_s
        )
        effective_req = (
            req
            if "timeout_s" in req.model_fields_set
            else req.model_copy(update={"timeout_s": effective_timeout})
        )

        async def _collect() -> str:
            text_parts: list[str] = []
            done_text: str | None = None
            stream_iter = self._adapter.stream(effective_req)
            try:
                async for event in stream_iter:
                    if isinstance(event, TextDelta):
                        text_parts.append(event.delta)
                    elif isinstance(event, AssistantDone):
                        done_text = event.text
                        break
            finally:
                await _close_async_iter(stream_iter)
            if done_text is not None:
                return done_text
            return "".join(text_parts)

        return await asyncio.wait_for(_collect(), timeout=effective_timeout)


def _resolve_calibrated_usage(
    entries: Sequence[SessionEntry],
    traces: Sequence[TraceRecord],
) -> tuple[TokenUsage | None, list[Message]]:
    """Find latest post-compaction `AssistantEndEvent.usage` and subsequent persisted messages."""
    latest_compaction_idx = -1
    for idx, entry in enumerate(entries):
        if isinstance(entry, CompactionEntry):
            latest_compaction_idx = idx
    active_msg_entries = [
        e for e in entries[latest_compaction_idx + 1 :] if isinstance(e, MessageEntry)
    ]
    if not active_msg_entries:
        return None, []

    for rec in reversed(traces):
        ev = rec.event
        if isinstance(ev, ContextCompactedEvent):
            break
        if not isinstance(ev, AssistantEndEvent):
            continue
        if ev.finish_reason == "error" or ev.usage is None:
            continue
        if ev.usage.prompt_tokens + ev.usage.completion_tokens <= 0:
            continue
        for match_idx in range(len(active_msg_entries) - 1, -1, -1):
            if active_msg_entries[match_idx].message == ev.message:
                subsequent = [e.message for e in active_msg_entries[match_idx + 1 :]]
                return ev.usage, subsequent
    return None, []


def _persist_closed_step(
    store: SessionStore,
    session_id: str,
    outcome: StepOutcome,
    assistant_msg: AssistantMessage | None,
    tool_msgs: Sequence[ToolMessage],
) -> None:
    """Persist a closed step's messages atomically only when protocol-valid and paired."""
    if assistant_msg is None or outcome == "error":
        return

    if assistant_msg.tool_calls:
        if len(tool_msgs) != len(assistant_msg.tool_calls):
            return
        step_messages: list[Message] = [assistant_msg, *tool_msgs]
        validate_protocol_sequence(step_messages)
        store.append_entries(
            session_id,
            [MessageEntry(message=msg) for msg in step_messages],
        )
        return

    if tool_msgs:
        return

    if outcome == "completed" or assistant_msg.content != "":
        store.append_entry(session_id, MessageEntry(message=assistant_msg))


def _error_info_from_turn_exception(exc: Exception) -> ErrorInfo:
    if isinstance(exc, ProtocolValidationError):
        return ErrorInfo(
            code="PROTOCOL_ERROR",
            message=str(exc) or "Session message protocol validation failed.",
            retryable=False,
        )
    if isinstance(exc, (OSError, UnicodeDecodeError)):
        return ErrorInfo(
            code="STORAGE_ERROR",
            message=str(exc) or "Session storage I/O error.",
            retryable=False,
        )
    return ErrorInfo(
        code="INTERNAL_ERROR",
        message=str(exc) or type(exc).__name__,
        retryable=False,
    )


def _build_overflow_failure_turn_end(
    *,
    turn_id: str,
    session_id: str,
    steps_executed: int,
    new_messages: list[Message],
    usage: TokenUsage,
    upstream_error: ErrorInfo,
    failure_reason: str,
    attempt_phase: str,
) -> TurnEndEvent:
    """Build a terminal `TurnEndEvent` with `CONTEXT_OVERFLOW_COMPACTION_FAILED`."""
    if attempt_phase == "retry":
        msg = (
            "上下文长度超出模型限制，强制压缩后重试仍超过模型窗口上限。"
            "请缩短单次输入、分步使用游标读取大文件，或新建 Session 后重试。"
        )
    elif attempt_phase == "unsupported":
        msg = (
            "上下文长度超出模型限制，且当前上下文构建器不支持强制压缩。"
            "请缩短单次输入、分步使用游标读取大文件，或新建 Session 后重试。"
        )
    else:
        msg = (
            f"上下文长度超出模型限制，且强制压缩未能释放足够空间（{failure_reason}）。"
            "请缩短单次输入、分步使用游标读取大文件，或新建 Session 后重试。"
        )
    err_info = ErrorInfo(
        code="CONTEXT_OVERFLOW_COMPACTION_FAILED",
        message=msg,
        retryable=False,
        details={
            "upstream_code": upstream_error.code,
            "upstream_message": upstream_error.message,
            "failure_reason": failure_reason,
            "phase": attempt_phase,
        },
    )
    result = TurnResult(
        turn_id=turn_id,
        session_id=session_id,
        status="error",
        final_answer="",
        steps_executed=steps_executed,
        new_messages=new_messages,
        usage=usage,
        error=err_info,
    )
    return TurnEndEvent(
        turn_id=turn_id,
        step=steps_executed,
        result=result,
        error=err_info,
    )


class TurnStream:
    """Async event stream handle for a single turn with cooperative cancellation."""

    def __init__(
        self,
        *,
        turn_id: str,
        session_id: str,
        user_input: str,
        cwd: Path,
        lock_provider: Callable[[], asyncio.Lock],
        adapter: ProviderAdapter,
        registry: ToolRegistry,
        store: SessionStore,
        tracer: Tracer,
        context_builder: ContextBuilder,
        memory_manager: MemoryManager | None,
        base_system_prompt: str,
        max_steps: int,
        model: str | None,
        temperature: float | None,
        request_timeout_s: float,
        tool_timeout_s: float,
        permission_policy: ToolPermissionPolicy | None,
        approval_gate: ToolApprovalGate | None,
        session_title: str = "",
        context_window_tokens: int | None = None,
        seen_sessions: set[str] | None = None,
        last_todos_by_session: dict[str, list[dict[str, Any]]] | None = None,
        compaction_runner: CompactionRunner | None = None,
        compaction_timeout_s: float = 45.0,
    ) -> None:
        self.turn_id = turn_id
        self.session_id = session_id
        self._user_input = user_input
        self._cwd = cwd
        self._lock_provider = lock_provider
        self._adapter = adapter
        self._registry = registry
        self._store = store
        self._tracer = tracer
        self._context_builder = context_builder
        self._memory_manager = memory_manager
        self._base_system_prompt = base_system_prompt
        self._max_steps = max_steps
        self._model = model
        self._temperature = temperature
        self._request_timeout_s = request_timeout_s
        self._tool_timeout_s = tool_timeout_s
        self._permission_policy = permission_policy
        self._approval_gate = approval_gate
        self._session_title = session_title
        self._context_window_tokens = context_window_tokens
        self._seen_sessions = seen_sessions if seen_sessions is not None else set()
        self._last_todos_by_session = (
            last_todos_by_session if last_todos_by_session is not None else {}
        )
        self._compaction_runner = compaction_runner
        self._compaction_timeout_s = compaction_timeout_s

        self._cancel_token = CancelToken()
        self._result: TurnResult | None = None
        self._aiter: AsyncIterator[AgentEvent] | None = None

    @property
    def result(self) -> TurnResult | None:
        """Final `TurnResult`, populated as soon as `TurnEndEvent` is yielded."""
        return self._result

    def cancel(self, reason: str = "用户中断") -> None:
        """Request cooperative cancellation of this turn at the next safe checkpoint."""
        self._cancel_token.cancel(reason)

    def __aiter__(self) -> TurnStream:
        return self

    async def __anext__(self) -> AgentEvent:
        if self._aiter is None:
            self._aiter = self._drive()
        return await self._aiter.__anext__()

    async def aclose(self) -> None:
        """Close the underlying stream generator and release the session lock."""
        if self._aiter is not None:
            await _close_async_iter(self._aiter)

    async def __aenter__(self) -> TurnStream:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    def _get_compaction_runner(self) -> CompactionRunner:
        return self._compaction_runner or AdapterCompactionRunner(
            self._adapter,
            timeout_s=self._compaction_timeout_s,
        )

    def _resolve_previous_turn_status(
        self,
        entries: Sequence[SessionEntry],
        traces: Sequence[TraceRecord] | None = None,
    ) -> tuple[str | None, str | None]:
        if not any(isinstance(e, MessageEntry) for e in entries):
            return None, None
        if traces is None:
            traces = self._tracer.read_traces(self.session_id)
        turn_starts = [r for r in traces if isinstance(r.event, TurnStartEvent)]
        turn_ends = [r for r in traces if isinstance(r.event, TurnEndEvent)]
        if turn_starts and (not turn_ends or turn_starts[-1].turn_id != turn_ends[-1].turn_id):
            return "error", "previous turn did not finish cleanly"
        if turn_ends:
            last_end = turn_ends[-1].event
            assert isinstance(last_end, TurnEndEvent)
            status = last_end.result.status
            if status in ("interrupted", "max_steps", "error"):
                err = last_end.error or last_end.result.error
                if err is not None:
                    detail = f"{err.code}: {err.message}" if err.code else err.message
                    return status, detail
                return status, None
            return None, None
        return detect_previous_turn_abnormality(entries), None

    async def _drive(self) -> AsyncIterator[AgentEvent]:
        async with self._lock_provider():
            prior_completed_steps = 0
            prior_new_messages: list[Message] = []
            prior_usage = TokenUsage()
            attempt_completed_steps = 0
            attempt_new_messages: list[Message] = []
            attempt_usage = TokenUsage()
            active_step: int | None = None
            turn_end_emitted = False
            try:
                header = self._store.ensure_session(
                    self.session_id,
                    title=self._session_title,
                    system_prompt=self._base_system_prompt,
                    context_window_tokens=self._context_window_tokens,
                )
                effective_base_prompt = (
                    header.system_prompt if header.system_prompt != "" else self._base_system_prompt
                )
                entries_before = self._store.load_entries(self.session_id)
                traces_before = self._tracer.read_traces(self.session_id)
                tool_definitions = self._registry.definitions()

                recalled: list[MemoryEntry] = []
                if self._memory_manager is not None:
                    try:
                        recalled = self._memory_manager.recall(
                            self.session_id,
                            self._user_input,
                            store=self._store,
                        )
                    except Exception:
                        recalled = []

                prev_status, prev_error = self._resolve_previous_turn_status(
                    entries_before, traces=traces_before
                )

                if isinstance(self._context_builder, WindowContextBuilder):
                    turn_start_usage, turn_start_subseq = _resolve_calibrated_usage(
                        entries_before, traces_before
                    )
                    snapshot = self._context_builder.build(
                        self.session_id,
                        self._user_input,
                        base_system_prompt=effective_base_prompt,
                        store=self._store,
                        recalled_memories=recalled,
                        tools=tool_definitions,
                        latest_usage=turn_start_usage,
                        subsequent_messages=turn_start_subseq,
                        previous_turn_status=prev_status,
                        previous_turn_error=prev_error,
                    )
                    reminders = list(snapshot.user_reminders)
                else:
                    snapshot = self._context_builder.build(
                        self.session_id,
                        self._user_input,
                        base_system_prompt=effective_base_prompt,
                        store=self._store,
                        recalled_memories=recalled,
                    )
                    latest_compaction = next(
                        (e for e in reversed(entries_before) if isinstance(e, CompactionEntry)),
                        None,
                    )
                    todos = self._store.load_todos_snapshot(self.session_id)
                    has_prior_messages = any(isinstance(e, MessageEntry) for e in entries_before)
                    is_resume = (self.session_id not in self._seen_sessions) and has_prior_messages
                    prev_todos = self._last_todos_by_session.get(self.session_id)
                    todos_changed = (
                        previous_turn_mutated_todos(entries_before)
                        or (prev_todos is not None and todos != prev_todos)
                        or (prev_todos is None and not is_resume and bool(todos))
                    )
                    post_compaction = is_post_compaction_boundary(
                        entries_before, snapshot.pending_entries
                    )
                    reminders = build_turn_reminders(
                        recalled_memories=recalled,
                        todos=todos,
                        todos_changed=todos_changed,
                        is_resume=is_resume,
                        post_compaction=post_compaction,
                        previous_turn_status=prev_status,
                        previous_turn_error=prev_error,
                        sliding_window_compaction=latest_compaction,
                    )
                    for item in snapshot.user_reminders:
                        if item not in reminders:
                            reminders.append(item)
                    self._seen_sessions.add(self.session_id)
                    self._last_todos_by_session[self.session_id] = todos

                if snapshot.pending_entries:
                    self._store.append_entries(self.session_id, snapshot.pending_entries)

                user_message = UserMessage(content=self._user_input, reminders=reminders)
                user_entry = MessageEntry(message=user_message)
                turn_start = TurnStartEvent(
                    turn_id=self.turn_id,
                    step=0,
                    session_id=self.session_id,
                    user_message=user_message,
                    recalled_memories=list(snapshot.recalled_memories),
                )
                self._store.append_entry(self.session_id, user_entry)
                self._tracer.record(self.session_id, turn_start)
                yield turn_start

                current_ctx = AgentContext(
                    turn_id=self.turn_id,
                    system_prompt=snapshot.system_prompt,
                    history=list(snapshot.history),
                    user_input=self._user_input,
                    user_reminders=reminders,
                    user_compaction_block=snapshot.compaction_block,
                    tool_context=ToolContext(session_id=self.session_id, cwd=self._cwd),
                    max_steps=self._max_steps,
                    model=self._model,
                    temperature=self._temperature,
                    request_timeout_s=self._request_timeout_s,
                    tool_timeout_s=self._tool_timeout_s,
                )

                forced_compaction_attempted = False
                append_user_input = True
                step_offset = 0
                prior_new_messages = [user_message]
                last_closed_usage: TokenUsage | None = None
                msgs_after_closed_usage: list[Message] = []

                while True:
                    loop_iter = run_loop(
                        current_ctx,
                        self._adapter,
                        self._registry,
                        cancel=self._cancel_token,
                        permission_policy=self._permission_policy,
                        approval_gate=self._approval_gate,
                        emit_turn_start=False,
                        append_user_input=append_user_input,
                        step_offset=step_offset,
                    )
                    step_assistant_msg: AssistantMessage | None = None
                    step_tool_msgs: list[ToolMessage] = []
                    step_assistant_usage: TokenUsage | None = None
                    attempt_completed_steps = 0
                    attempt_new_messages: list[Message] = []
                    attempt_usage = TokenUsage()
                    retry_after_compaction = False
                    try:
                        async for event in loop_iter:
                            if isinstance(event, TurnEndEvent):
                                err = event.error or event.result.error
                                is_overflow = (
                                    event.result.status == "error"
                                    and err is not None
                                    and err.code == "CONTEXT_LENGTH_EXCEEDED"
                                )
                                if is_overflow and not self._cancel_token.is_cancelled:
                                    if (
                                        not forced_compaction_attempted
                                        and isinstance(self._context_builder, WindowContextBuilder)
                                    ):
                                        forced_compaction_attempted = True
                                        if last_closed_usage is not None:
                                            cp_usage = last_closed_usage
                                            cp_subseq = msgs_after_closed_usage
                                        else:
                                            cp_usage, cp_subseq = _resolve_calibrated_usage(
                                                self._store.load_entries(self.session_id),
                                                self._tracer.read_traces(self.session_id),
                                            )
                                        runner = self._get_compaction_runner()
                                        outcome = await self._context_builder.force_compact_on_overflow(
                                            self.session_id,
                                            base_system_prompt=effective_base_prompt,
                                            store=self._store,
                                            runner=runner,
                                            current_turn_user_entry_id=user_entry.entry_id,
                                            tools=tool_definitions,
                                            latest_usage=cp_usage,
                                            subsequent_messages=cp_subseq,
                                            model=self._model,
                                            turn_id=self.turn_id,
                                            step=event.step,
                                        )
                                        if (
                                            outcome.compacted
                                            and outcome.entry is not None
                                            and outcome.event is not None
                                        ):
                                            self._store.append_entry(self.session_id, outcome.entry)
                                            compacted_ev = outcome.event.model_copy(
                                                update={"turn_id": self.turn_id, "step": event.step}
                                            )
                                            self._tracer.record(self.session_id, compacted_ev)
                                            yield compacted_ev

                                            rebuilt_prompt, rebuilt_history = (
                                                self._context_builder.rebuild_active_window(
                                                    self.session_id,
                                                    base_system_prompt=effective_base_prompt,
                                                    store=self._store,
                                                )
                                            )
                                            prior_completed_steps += attempt_completed_steps
                                            prior_new_messages.extend(attempt_new_messages)
                                            prior_usage = prior_usage + attempt_usage
                                            attempt_completed_steps = 0
                                            attempt_new_messages = []
                                            attempt_usage = TokenUsage()
                                            last_closed_usage = None
                                            msgs_after_closed_usage = []
                                            append_user_input = False
                                            step_offset = prior_completed_steps
                                            remaining_steps = max(
                                                1, self._max_steps - prior_completed_steps
                                            )
                                            current_ctx = current_ctx.model_copy(
                                                update={
                                                    "system_prompt": rebuilt_prompt,
                                                    "history": rebuilt_history,
                                                    "user_compaction_block": "",
                                                    "max_steps": remaining_steps,
                                                }
                                            )
                                            retry_after_compaction = True
                                            break

                                        failure_reason = (
                                            outcome.error_reason or "forced compaction failed"
                                        )
                                        final_event = _build_overflow_failure_turn_end(
                                            turn_id=self.turn_id,
                                            session_id=self.session_id,
                                            steps_executed=(
                                                prior_completed_steps + event.result.steps_executed
                                            ),
                                            new_messages=[*prior_new_messages, *attempt_new_messages],
                                            usage=prior_usage + event.result.usage,
                                            upstream_error=err,
                                            failure_reason=failure_reason,
                                            attempt_phase="compaction",
                                        )
                                    else:
                                        final_event = _build_overflow_failure_turn_end(
                                            turn_id=self.turn_id,
                                            session_id=self.session_id,
                                            steps_executed=(
                                                prior_completed_steps + event.result.steps_executed
                                            ),
                                            new_messages=[*prior_new_messages, *attempt_new_messages],
                                            usage=prior_usage + event.result.usage,
                                            upstream_error=err,
                                            failure_reason=(
                                                "context still exceeded model limit after forced compaction"
                                                if forced_compaction_attempted
                                                else "active context builder does not support forced compaction"
                                            ),
                                            attempt_phase=(
                                                "retry"
                                                if forced_compaction_attempted
                                                else "unsupported"
                                            ),
                                        )
                                elif prior_completed_steps > 0 or not append_user_input:
                                    merged_result = event.result.model_copy(
                                        update={
                                            "steps_executed": (
                                                prior_completed_steps + event.result.steps_executed
                                            ),
                                            "new_messages": [
                                                *prior_new_messages,
                                                *event.result.new_messages,
                                            ],
                                            "usage": prior_usage + event.result.usage,
                                        }
                                    )
                                    final_event = event.model_copy(
                                        update={
                                            "step": merged_result.steps_executed,
                                            "result": merged_result,
                                        }
                                    )
                                else:
                                    final_event = event

                                self._result = final_event.result
                                if self._memory_manager is not None:
                                    try:
                                        new_memories = self._memory_manager.record_turn(
                                            self.session_id,
                                            final_event.result,
                                            user_input=self._user_input,
                                            store=self._store,
                                        )
                                        if new_memories:
                                            self._store.append_entries(self.session_id, new_memories)
                                    except Exception:
                                        pass

                                if (
                                    isinstance(self._context_builder, WindowContextBuilder)
                                    and final_event.result.status in ("completed", "max_steps")
                                    and not self._cancel_token.is_cancelled
                                ):
                                    try:
                                        if last_closed_usage is not None:
                                            cp_usage = last_closed_usage
                                            cp_subseq = msgs_after_closed_usage
                                        else:
                                            cp_usage, cp_subseq = _resolve_calibrated_usage(
                                                self._store.load_entries(self.session_id),
                                                self._tracer.read_traces(self.session_id),
                                            )
                                        runner = self._get_compaction_runner()
                                        outcome = await self._context_builder.maybe_compact_after_turn(
                                            self.session_id,
                                            base_system_prompt=effective_base_prompt,
                                            store=self._store,
                                            runner=runner,
                                            tools=tool_definitions,
                                            latest_usage=cp_usage,
                                            subsequent_messages=cp_subseq,
                                            model=self._model,
                                            turn_id=self.turn_id,
                                            step=final_event.step,
                                        )
                                        if (
                                            outcome.compacted
                                            and outcome.entry is not None
                                            and outcome.event is not None
                                        ):
                                            self._store.append_entry(self.session_id, outcome.entry)
                                            compacted_ev = outcome.event.model_copy(
                                                update={"turn_id": self.turn_id, "step": final_event.step}
                                            )
                                            self._tracer.record(self.session_id, compacted_ev)
                                            yield compacted_ev
                                    except Exception:
                                        pass

                                self._tracer.record(self.session_id, final_event)
                                turn_end_emitted = True
                                yield final_event
                                break

                            self._tracer.record(self.session_id, event)
                            if isinstance(event, StepStartEvent):
                                active_step = event.step
                                step_assistant_msg = None
                                step_tool_msgs = []
                                step_assistant_usage = None
                            elif isinstance(event, AssistantEndEvent):
                                step_assistant_msg = event.message
                                step_assistant_usage = event.usage
                            elif isinstance(event, ToolEndEvent):
                                step_tool_msgs.append(ToolMessage.from_result(event.result))
                            elif isinstance(event, StepEndEvent):
                                _persist_closed_step(
                                    self._store,
                                    self.session_id,
                                    event.outcome,
                                    step_assistant_msg,
                                    step_tool_msgs,
                                )
                                if event.outcome != "error" and step_assistant_msg is not None:
                                    attempt_completed_steps += 1
                                    if step_assistant_usage is not None:
                                        attempt_usage = attempt_usage + step_assistant_usage
                                    if step_assistant_msg.tool_calls and len(step_tool_msgs) == len(
                                        step_assistant_msg.tool_calls
                                    ):
                                        closed_msgs: list[Message] = [
                                            step_assistant_msg,
                                            *step_tool_msgs,
                                        ]
                                    elif not step_tool_msgs and (
                                        event.outcome == "completed"
                                        or step_assistant_msg.content != ""
                                    ):
                                        closed_msgs = [step_assistant_msg]
                                    else:
                                        closed_msgs = []
                                    attempt_new_messages.extend(closed_msgs)

                                    if (
                                        step_assistant_usage is not None
                                        and (
                                            step_assistant_usage.prompt_tokens
                                            + step_assistant_usage.completion_tokens
                                        )
                                        > 0
                                    ):
                                        last_closed_usage = step_assistant_usage
                                        msgs_after_closed_usage = list(step_tool_msgs)
                                    elif last_closed_usage is not None:
                                        msgs_after_closed_usage.extend(closed_msgs)
                                step_assistant_msg = None
                                step_tool_msgs = []
                                step_assistant_usage = None
                                active_step = None
                            yield event
                    finally:
                        await _close_async_iter(loop_iter)

                    if not retry_after_compaction:
                        break
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if turn_end_emitted:
                    return
                if active_step is not None:
                    step_end_err = StepEndEvent(
                        turn_id=self.turn_id,
                        step=active_step,
                        outcome="error",
                        duration_ms=0,
                    )
                    with suppress(Exception):
                        self._tracer.record(self.session_id, step_end_err)
                    yield step_end_err
                total_steps = prior_completed_steps + attempt_completed_steps
                total_messages = [*prior_new_messages, *attempt_new_messages]
                total_usage = prior_usage + attempt_usage
                err_info = _error_info_from_turn_exception(exc)
                result = TurnResult(
                    turn_id=self.turn_id,
                    session_id=self.session_id,
                    status="error",
                    final_answer="",
                    steps_executed=total_steps,
                    new_messages=total_messages,
                    usage=total_usage,
                    error=err_info,
                )
                self._result = result
                err_event = TurnEndEvent(
                    turn_id=self.turn_id,
                    step=total_steps,
                    result=result,
                    error=err_info,
                )
                with suppress(Exception):
                    self._tracer.record(self.session_id, err_event)
                yield err_event


class AgentHarness:
    """Single stateful runtime orchestrator for CLI, TUI, and integration tests."""

    def __init__(
        self,
        cwd: Path,
        adapter: ProviderAdapter,
        *,
        registry: ToolRegistry | None = None,
        config: AgentConfig | None = None,
        store: SessionStore | None = None,
        tracer: Tracer | None = None,
        system_prompt: str | None = None,
        context_builder: ContextBuilder | None = None,
        memory_manager: MemoryManager | None = None,
        default_permission_policy: ToolPermissionPolicy | None = None,
        default_approval_gate: ToolApprovalGate | None = None,
        compaction_runner: CompactionRunner | None = None,
    ) -> None:
        self.cwd = Path(cwd).resolve()
        self.config = config or load_config()
        self.adapter = adapter
        self.registry = registry if registry is not None else build_default_registry()
        self.store = store if store is not None else SessionStore(self.cwd)
        self.tracer = tracer if tracer is not None else Tracer(self.cwd)
        configured_prompt = getattr(self.config, "system_prompt", None)
        self.system_prompt = (
            system_prompt
            if system_prompt is not None
            else (configured_prompt or DEFAULT_SYSTEM_PROMPT)
        )
        self.context_builder: ContextBuilder = (
            context_builder
            if context_builder is not None
            else WindowContextBuilder(
                ContextConfig(
                    context_window_tokens=self.config.context_window_tokens,
                    compaction_trigger_ratio=self.config.compaction_trigger_ratio,
                    compaction_low_watermark_ratio=self.config.compaction_low_watermark_ratio,
                    compaction_protected_turns=self.config.compaction_protected_turns,
                    compaction_timeout_s=self.config.compaction_timeout_s,
                    max_tool_output_chars=self.config.max_tool_output_chars,
                )
            )
        )
        self.compaction_runner: CompactionRunner = (
            compaction_runner
            if compaction_runner is not None
            else AdapterCompactionRunner(
                self.adapter,
                timeout_s=self.config.compaction_timeout_s,
            )
        )
        self.memory_manager: MemoryManager | None = (
            memory_manager if memory_manager is not None else LightweightMemoryManager()
        )
        self.default_permission_policy = default_permission_policy
        self.default_approval_gate = default_approval_gate
        self._locks_by_loop: WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Lock]] = (
            WeakKeyDictionary()
        )
        self._seen_sessions: set[str] = set()
        self._last_todos_by_session: dict[str, list[dict[str, Any]]] = {}

    def _get_session_lock(self, session_id: str) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        loop_locks = self._locks_by_loop.get(loop)
        if loop_locks is None:
            loop_locks = {}
            self._locks_by_loop[loop] = loop_locks
        lock = loop_locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            loop_locks[session_id] = lock
        return lock

    @classmethod
    def from_config(
        cls,
        config: AgentConfig | None = None,
        *,
        cwd: Path | None = None,
        adapter: ProviderAdapter | None = None,
        **kwargs: Any,
    ) -> AgentHarness:
        """Instantiate `AgentHarness` from `AgentConfig`, defaulting to `OpenAIAdapter(config)`."""
        resolved_config = config if config is not None else load_config()
        resolved_cwd = Path.cwd() if cwd is None else Path(cwd)
        resolved_adapter: ProviderAdapter = (
            adapter if adapter is not None else OpenAIAdapter(resolved_config)
        )
        return cls(resolved_cwd, resolved_adapter, config=resolved_config, **kwargs)

    def create_session(self, title: str = "", session_id: str | None = None) -> SessionHeaderEntry:
        """Create a new persisted session."""
        return self.store.create_session(
            title=title,
            session_id=session_id,
            system_prompt=self.system_prompt,
            context_window_tokens=getattr(self.config, "context_window_tokens", None),
        )

    def list_sessions(self) -> list[SessionHeaderEntry]:
        """List all persisted sessions in `cwd`."""
        return self.store.list_sessions()

    def get_chat_history(
        self,
        session_id: str,
        *,
        include_compaction: bool = False,
    ) -> list[MessageEntry | CompactionEntry]:
        """Return UI-filtered chat history for `session_id`."""
        return self.store.get_chat_history(session_id, include_compaction=include_compaction)

    def get_entries(self, session_id: str) -> list[SessionEntry]:
        """Return all persisted `SessionEntry` records for `session_id`."""
        return self.store.load_entries(session_id)

    def get_memories(self, session_id: str) -> list[MemoryEntry]:
        """Return all persisted `MemoryEntry` records for `session_id`."""
        return [
            entry
            for entry in self.store.load_entries(session_id)
            if isinstance(entry, MemoryEntry)
        ]

    def read_traces(self, session_id: str) -> list[TraceRecord]:
        """Read persisted runtime trace records for `session_id`."""
        return self.tracer.read_traces(session_id)

    def get_session_state(self, session_id: str) -> SessionStateSummary:
        """Aggregate persisted state and calibrated token usage without mutating session state."""
        persisted = self.store.load_session_state(session_id)
        traces = self.tracer.read_traces(session_id)
        header = persisted.header
        title = header.title if header is not None else ""
        active_compaction = persisted.active_compaction

        if isinstance(self.context_builder, WindowContextBuilder):
            inspector = self.context_builder
        else:
            fallback_cwt = (
                header.context_window_tokens
                if header is not None and header.context_window_tokens is not None
                else self.config.context_window_tokens
            )
            inspector = WindowContextBuilder(
                ContextConfig(
                    context_window_tokens=fallback_cwt,
                    max_tool_output_chars=self.config.max_tool_output_chars,
                )
            )

        latest_usage, subsequent = _resolve_calibrated_usage(persisted.entries, traces)
        inspected = inspector.inspect_active_window(
            session_id,
            base_system_prompt=self.system_prompt,
            store=self.store,
            tools=self.registry.definitions(),
            latest_usage=latest_usage,
            subsequent_messages=subsequent,
        )
        return SessionStateSummary(
            session_id=persisted.session_id,
            title=title,
            estimated_tokens=inspected.estimated_tokens,
            context_window_tokens=inspected.context_window_tokens,
            usage_ratio=inspected.usage_ratio,
            compaction_count=len(persisted.compactions),
            active_compaction=active_compaction,
            todos=list(persisted.todos),
            memories=list(persisted.memories),
            traces_count=len(traces),
        )

    def stream_turn(
        self,
        session_id: str,
        user_input: str,
        *,
        permission_policy: ToolPermissionPolicy | None = None,
        approval_gate: ToolApprovalGate | None = None,
        max_steps: int | None = None,
        model: str | None = None,
        temperature: float | None = None,
        session_title: str = "",
    ) -> TurnStream:
        """Create a streaming turn handle serialized per `session_id`."""
        return TurnStream(
            turn_id=new_id(),
            session_id=session_id,
            user_input=user_input,
            cwd=self.cwd,
            lock_provider=lambda sid=session_id: self._get_session_lock(sid),
            adapter=self.adapter,
            registry=self.registry,
            store=self.store,
            tracer=self.tracer,
            context_builder=self.context_builder,
            memory_manager=self.memory_manager,
            base_system_prompt=self.system_prompt,
            max_steps=max_steps if max_steps is not None else self.config.max_steps,
            model=model if model is not None else self.config.openai_model,
            temperature=temperature,
            request_timeout_s=self.config.request_timeout_s,
            tool_timeout_s=self.config.tool_timeout_s,
            permission_policy=(
                permission_policy
                if permission_policy is not None
                else self.default_permission_policy
            ),
            approval_gate=(
                approval_gate if approval_gate is not None else self.default_approval_gate
            ),
            session_title=session_title,
            context_window_tokens=getattr(self.config, "context_window_tokens", None),
            seen_sessions=self._seen_sessions,
            last_todos_by_session=self._last_todos_by_session,
            compaction_runner=self.compaction_runner,
            compaction_timeout_s=self.config.compaction_timeout_s,
        )

    async def run_turn(
        self,
        session_id: str,
        user_input: str,
        *,
        permission_policy: ToolPermissionPolicy | None = None,
        approval_gate: ToolApprovalGate | None = None,
        max_steps: int | None = None,
        model: str | None = None,
        temperature: float | None = None,
        session_title: str = "",
    ) -> tuple[TurnResult, list[AgentEvent]]:
        """Execute a full turn and return `(TurnResult, collected_events)`."""
        stream = self.stream_turn(
            session_id,
            user_input,
            permission_policy=permission_policy,
            approval_gate=approval_gate,
            max_steps=max_steps,
            model=model,
            temperature=temperature,
            session_title=session_title,
        )
        events: list[AgentEvent] = []
        async for event in stream:
            events.append(event)
        if stream.result is None:
            raise RuntimeError("TurnStream finished without producing a TurnEndEvent result.")
        return stream.result, events
