"""Stateful orchestration entry point: AgentHarness, PreparedTurn, and turn lifecycle."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from weakref import WeakKeyDictionary

from smallest_agent.config import AgentConfig, load_config
from smallest_agent.llm.base import ProviderAdapter
from smallest_agent.llm.openai_adapter import OpenAIAdapter
from smallest_agent.runtime.loop import ToolApprovalGate, ToolPermissionPolicy, run_loop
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
    MemoryItem,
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
    ToolDefinition,
    ToolEndEvent,
    ToolMessage,
    TurnEndEvent,
    TurnResult,
    TurnStartEvent,
    UserMessage,
    new_id,
    validate_protocol_sequence,
)

__all__ = [
    "AdapterCompactionRunner",
    "AgentHarness",
    "ContextBuilder",
    "DEFAULT_SYSTEM_PROMPT",
    "MemoryManager",
    "PreparedTurn",
    "ToolApprovalGate",
    "ToolPermissionPolicy",
]

DEFAULT_SYSTEM_PROMPT = (
    "You are a concise, accurate, general-purpose tool-using assistant running inside "
    "a-smallest-agent.\n"
    "\n"
    "Identity & Honesty:\n"
    "- Never claim to be a specific vendor model or name/version (such as Claude, ChatGPT, "
    "GPT-4, or Gemini), and never guess your underlying model identifier.\n"
    "- If asked what model you are, explain plainly that your model is determined by the "
    "active runtime configuration rather than guessing.\n"
    "- Never fabricate facts, calculations, weather, search results, file paths, or file "
    "contents; state clearly when something is unknown or unavailable.\n"
    "\n"
    "Tools & Context Hygiene:\n"
    "- Use the available tools whenever verification, workspace inspection, calculation, or "
    "task tracking is needed, and base answers strictly on observed tool outputs.\n"
    "- If a tool returns an error, read its error and hint fields to correct arguments or "
    "report the limitation honestly.\n"
    "- Use `list_docs` to discover workspace files and `read_docs` with cursor pagination "
    "for long documents instead of assuming unread content; use `todo_*` to track "
    "multi-step tasks when helpful.\n"
    "- Follow `<system-reminder>` blocks silently as background context without repeating raw "
    "`<system-reminder>` tags to the user.\n"
    "\n"
    "Communication:\n"
    "- Reply in the user's language, keep answers clear, direct, and grounded in evidence."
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
        recalled_memories: Sequence[MemoryItem] = (),
    ) -> ContextSnapshot: ...


class MemoryManager(Protocol):
    """Extension seam for Slice 6 lightweight memory recall and extraction."""

    def recall(
        self,
        session_id: str,
        user_input: str,
        *,
        store: SessionStore,
    ) -> list[MemoryItem]: ...

    def record_turn(
        self,
        session_id: str,
        turn_result: TurnResult,
        *,
        user_input: str,
        store: SessionStore,
    ) -> list[MemoryItem]: ...


@dataclass(frozen=True, slots=True)
class PreparedTurn:
    """Prepared per-turn execution context assembled by `AgentHarness.prepare_turn_context`."""

    effective_base_prompt: str
    tool_definitions: list[ToolDefinition]
    user_entry: MessageEntry
    turn_start: TurnStartEvent
    context: AgentContext
    user_message: UserMessage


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


@dataclass
class _TurnDriveState:
    """Mutable per-turn tracking state used across retry attempts in `AgentHarness.execute_turn`."""

    prior_completed_steps: int = 0
    prior_new_messages: list[Message] = field(default_factory=list)
    prior_usage: TokenUsage = field(default_factory=TokenUsage)
    attempt_completed_steps: int = 0
    attempt_new_messages: list[Message] = field(default_factory=list)
    attempt_usage: TokenUsage = field(default_factory=TokenUsage)
    active_step: int | None = None
    turn_end_emitted: bool = False
    forced_compaction_attempted: bool = False
    append_user_input: bool = True
    step_offset: int = 0
    last_closed_usage: TokenUsage | None = None
    msgs_after_closed_usage: list[Message] = field(default_factory=list)
    step_assistant_msg: AssistantMessage | None = None
    step_tool_msgs: list[ToolMessage] = field(default_factory=list)
    step_assistant_usage: TokenUsage | None = None

    def reset_attempt(self) -> None:
        self.attempt_completed_steps = 0
        self.attempt_new_messages = []
        self.attempt_usage = TokenUsage()
        self.step_assistant_msg = None
        self.step_tool_msgs = []
        self.step_assistant_usage = None


class AgentHarness:
    """Single stateful runtime orchestrator for context assembly, loop driving, and persistence."""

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
        compaction_runner: Any | None = None,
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
        self.compaction_runner = (
            compaction_runner
            if compaction_runner is not None
            else AdapterCompactionRunner(
                self.adapter,
                timeout_s=self.config.compaction_timeout_s,
            )
        )
        self.memory_manager: MemoryManager | None = (
            memory_manager
            if memory_manager is not None
            else LightweightMemoryManager(
                top_k=self.config.memory_recall_top_k,
                min_score=self.config.memory_recall_min_score,
            )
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
        resolved_cwd = Path.cwd() if cwd is None else Path(cwd)
        resolved_config = config if config is not None else load_config(cwd=resolved_cwd)
        resolved_adapter: ProviderAdapter = (
            adapter if adapter is not None else OpenAIAdapter(resolved_config)
        )
        return cls(resolved_cwd, resolved_adapter, config=resolved_config, **kwargs)

    def reload_config(
        self,
        config: AgentConfig,
        *,
        adapter: ProviderAdapter | None = None,
    ) -> None:
        """Hot-reload runtime config, provider adapter, and config-derived managers."""
        self.config = config
        self.adapter = adapter if adapter is not None else OpenAIAdapter(config)
        if isinstance(self.context_builder, WindowContextBuilder):
            self.context_builder = WindowContextBuilder(
                ContextConfig(
                    context_window_tokens=config.context_window_tokens,
                    compaction_trigger_ratio=config.compaction_trigger_ratio,
                    compaction_low_watermark_ratio=config.compaction_low_watermark_ratio,
                    compaction_protected_turns=config.compaction_protected_turns,
                    compaction_timeout_s=config.compaction_timeout_s,
                    max_tool_output_chars=config.max_tool_output_chars,
                )
            )
        if isinstance(self.compaction_runner, AdapterCompactionRunner):
            self.compaction_runner = AdapterCompactionRunner(
                self.adapter,
                timeout_s=config.compaction_timeout_s,
            )
        if isinstance(self.memory_manager, LightweightMemoryManager):
            self.memory_manager = LightweightMemoryManager(
                top_k=config.memory_recall_top_k,
                min_score=config.memory_recall_min_score,
            )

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

    def get_memories(self, session_id: str) -> list[MemoryItem]:
        """Return all persisted `MemoryItem` records from `memory.md` for `session_id`."""
        return self.store.load_memories(session_id)

    def get_memory_path(self, session_id: str) -> Path:
        """Return the resolved `memory.md` file path for `session_id`."""
        return self.store.memory_path(session_id)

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

    def _get_compaction_runner(self) -> CompactionRunner:
        return self.compaction_runner or AdapterCompactionRunner(
            self.adapter,
            timeout_s=self.config.compaction_timeout_s,
        )

    def _resolve_previous_turn_status(
        self,
        session_id: str,
        entries: Sequence[SessionEntry],
        traces: Sequence[TraceRecord] | None = None,
    ) -> tuple[str | None, str | None]:
        if not any(isinstance(e, MessageEntry) for e in entries):
            return None, None
        if traces is None:
            traces = self.tracer.read_traces(session_id)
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

    def _recall_memories_best_effort(self, session_id: str, user_input: str) -> list[MemoryItem]:
        if self.memory_manager is None:
            return []
        try:
            return self.memory_manager.recall(
                session_id,
                user_input,
                store=self.store,
            )
        except Exception:
            return []

    def _record_memories_best_effort(
        self,
        session_id: str,
        user_input: str,
        turn_result: TurnResult,
    ) -> None:
        if self.memory_manager is None:
            return
        try:
            new_memories = self.memory_manager.record_turn(
                session_id,
                turn_result,
                user_input=user_input,
                store=self.store,
            )
            if new_memories:
                self.store.append_memories(session_id, new_memories)
        except Exception:
            pass

    def prepare_turn_context(
        self,
        session_id: str,
        user_input: str,
        *,
        turn_id: str,
        max_steps: int | None = None,
        model: str | None = None,
        temperature: float | None = None,
        session_title: str = "",
    ) -> PreparedTurn:
        """Assemble `AgentContext`, persist the incoming `UserMessage`, and build `TurnStartEvent`."""
        effective_max_steps = max_steps if max_steps is not None else self.config.max_steps
        effective_model = model if model is not None else self.config.openai_model
        header, entries_before = self.store.ensure_session_entries(
            session_id,
            title=session_title,
            system_prompt=self.system_prompt,
            context_window_tokens=getattr(self.config, "context_window_tokens", None),
        )
        effective_base_prompt = (
            header.system_prompt if header.system_prompt != "" else self.system_prompt
        )
        traces_before = self.tracer.read_traces(session_id)
        tool_definitions = self.registry.definitions()
        recalled = self._recall_memories_best_effort(session_id, user_input)
        prev_status, prev_error = self._resolve_previous_turn_status(
            session_id, entries_before, traces=traces_before
        )

        if isinstance(self.context_builder, WindowContextBuilder):
            turn_start_usage, turn_start_subseq = _resolve_calibrated_usage(
                entries_before, traces_before
            )
            snapshot = self.context_builder.build(
                session_id,
                user_input,
                base_system_prompt=effective_base_prompt,
                store=self.store,
                entries=entries_before,
                recalled_memories=recalled,
                tools=tool_definitions,
                latest_usage=turn_start_usage,
                subsequent_messages=turn_start_subseq,
                previous_turn_status=prev_status,
                previous_turn_error=prev_error,
            )
            reminders = list(snapshot.user_reminders)
        else:
            snapshot = self.context_builder.build(
                session_id,
                user_input,
                base_system_prompt=effective_base_prompt,
                store=self.store,
                recalled_memories=recalled,
            )
            latest_compaction = next(
                (e for e in reversed(entries_before) if isinstance(e, CompactionEntry)),
                None,
            )
            todos = self.store.load_todos_snapshot(session_id)
            has_prior_messages = any(isinstance(e, MessageEntry) for e in entries_before)
            is_resume = (session_id not in self._seen_sessions) and has_prior_messages
            prev_todos = self._last_todos_by_session.get(session_id)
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
            self._seen_sessions.add(session_id)
            self._last_todos_by_session[session_id] = todos

        if snapshot.pending_entries:
            self.store.append_entries(session_id, snapshot.pending_entries)

        user_message = UserMessage(content=user_input, reminders=reminders)
        user_entry = MessageEntry(message=user_message)
        turn_start = TurnStartEvent(
            turn_id=turn_id,
            step=0,
            session_id=session_id,
            user_message=user_message,
            recalled_memories=list(snapshot.recalled_memories),
        )
        self.store.append_entry(session_id, user_entry)
        self.tracer.record(session_id, turn_start)

        current_ctx = AgentContext(
            turn_id=turn_id,
            system_prompt=snapshot.system_prompt,
            history=list(snapshot.history),
            user_input=user_input,
            user_reminders=reminders,
            user_compaction_block=snapshot.compaction_block,
            tool_context=ToolContext(session_id=session_id, cwd=self.cwd),
            max_steps=effective_max_steps,
            model=effective_model,
            temperature=temperature,
            request_timeout_s=self.config.request_timeout_s,
            tool_timeout_s=self.config.tool_timeout_s,
        )
        return PreparedTurn(
            effective_base_prompt=effective_base_prompt,
            tool_definitions=tool_definitions,
            user_entry=user_entry,
            turn_start=turn_start,
            context=current_ctx,
            user_message=user_message,
        )

    def _resolve_checkpoint_usage(
        self,
        session_id: str,
        state: _TurnDriveState,
    ) -> tuple[TokenUsage | None, list[Message]]:
        if state.last_closed_usage is not None:
            return state.last_closed_usage, state.msgs_after_closed_usage
        return _resolve_calibrated_usage(
            self.store.load_entries(session_id),
            self.tracer.read_traces(session_id),
        )

    async def _handle_overflow_turn_end(
        self,
        *,
        session_id: str,
        turn_id: str,
        event: TurnEndEvent,
        err: ErrorInfo,
        state: _TurnDriveState,
        effective_base_prompt: str,
        tool_definitions: list[ToolDefinition],
        user_entry: MessageEntry,
        current_ctx: AgentContext,
        max_steps: int,
        model: str | None,
    ) -> tuple[ContextCompactedEvent | None, AgentContext, TurnEndEvent | None]:
        if not state.forced_compaction_attempted and isinstance(
            self.context_builder, WindowContextBuilder
        ):
            state.forced_compaction_attempted = True
            cp_usage, cp_subseq = self._resolve_checkpoint_usage(session_id, state)
            outcome = await self.context_builder.force_compact_on_overflow(
                session_id,
                base_system_prompt=effective_base_prompt,
                store=self.store,
                runner=self._get_compaction_runner(),
                current_turn_user_entry_id=user_entry.entry_id,
                tools=tool_definitions,
                latest_usage=cp_usage,
                subsequent_messages=cp_subseq,
                model=model,
                turn_id=turn_id,
                step=event.step,
            )
            if outcome.compacted and outcome.entry is not None and outcome.event is not None:
                self.store.append_entry(session_id, outcome.entry)
                compacted_ev = outcome.event.model_copy(
                    update={"turn_id": turn_id, "step": event.step}
                )
                self.tracer.record(session_id, compacted_ev)

                rebuilt_prompt, rebuilt_history = self.context_builder.rebuild_active_window(
                    session_id,
                    base_system_prompt=effective_base_prompt,
                    store=self.store,
                )
                state.prior_completed_steps += state.attempt_completed_steps
                state.prior_new_messages.extend(state.attempt_new_messages)
                state.prior_usage = state.prior_usage + state.attempt_usage
                state.reset_attempt()
                state.last_closed_usage = None
                state.msgs_after_closed_usage = []
                state.append_user_input = False
                state.step_offset = state.prior_completed_steps
                remaining_steps = max(1, max_steps - state.prior_completed_steps)
                next_ctx = current_ctx.model_copy(
                    update={
                        "system_prompt": rebuilt_prompt,
                        "history": rebuilt_history,
                        "user_compaction_block": "",
                        "max_steps": remaining_steps,
                    }
                )
                return compacted_ev, next_ctx, None

            failure_event = _build_overflow_failure_turn_end(
                turn_id=turn_id,
                session_id=session_id,
                steps_executed=state.prior_completed_steps + event.result.steps_executed,
                new_messages=[*state.prior_new_messages, *state.attempt_new_messages],
                usage=state.prior_usage + event.result.usage,
                upstream_error=err,
                failure_reason=outcome.error_reason or "forced compaction failed",
                attempt_phase="compaction",
            )
            return None, current_ctx, failure_event

        failure_event = _build_overflow_failure_turn_end(
            turn_id=turn_id,
            session_id=session_id,
            steps_executed=state.prior_completed_steps + event.result.steps_executed,
            new_messages=[*state.prior_new_messages, *state.attempt_new_messages],
            usage=state.prior_usage + event.result.usage,
            upstream_error=err,
            failure_reason=(
                "context still exceeded model limit after forced compaction"
                if state.forced_compaction_attempted
                else "active context builder does not support forced compaction"
            ),
            attempt_phase="retry" if state.forced_compaction_attempted else "unsupported",
        )
        return None, current_ctx, failure_event

    def _merge_turn_end(self, event: TurnEndEvent, state: _TurnDriveState) -> TurnEndEvent:
        if state.prior_completed_steps <= 0 and state.append_user_input:
            return event
        merged_result = event.result.model_copy(
            update={
                "steps_executed": state.prior_completed_steps + event.result.steps_executed,
                "new_messages": [*state.prior_new_messages, *event.result.new_messages],
                "usage": state.prior_usage + event.result.usage,
            }
        )
        return event.model_copy(
            update={"step": merged_result.steps_executed, "result": merged_result}
        )

    async def _maybe_compact_after_turn(
        self,
        *,
        session_id: str,
        turn_id: str,
        final_event: TurnEndEvent,
        state: _TurnDriveState,
        effective_base_prompt: str,
        tool_definitions: list[ToolDefinition],
        model: str | None,
        cancel: CancelToken | None,
    ) -> ContextCompactedEvent | None:
        is_cancelled = cancel is not None and cancel.is_cancelled
        if not (
            isinstance(self.context_builder, WindowContextBuilder)
            and final_event.result.status in ("completed", "max_steps")
            and not is_cancelled
        ):
            return None
        try:
            cp_usage, cp_subseq = self._resolve_checkpoint_usage(session_id, state)
            outcome = await self.context_builder.maybe_compact_after_turn(
                session_id,
                base_system_prompt=effective_base_prompt,
                store=self.store,
                runner=self._get_compaction_runner(),
                tools=tool_definitions,
                latest_usage=cp_usage,
                subsequent_messages=cp_subseq,
                model=model,
                turn_id=turn_id,
                step=final_event.step,
            )
            if outcome.compacted and outcome.entry is not None and outcome.event is not None:
                self.store.append_entry(session_id, outcome.entry)
                compacted_ev = outcome.event.model_copy(
                    update={"turn_id": turn_id, "step": final_event.step}
                )
                self.tracer.record(session_id, compacted_ev)
                return compacted_ev
        except Exception:
            pass
        return None

    def _track_non_terminal_event(
        self,
        session_id: str,
        event: AgentEvent,
        state: _TurnDriveState,
    ) -> None:
        self.tracer.record(session_id, event)
        if isinstance(event, StepStartEvent):
            state.active_step = event.step
            state.step_assistant_msg = None
            state.step_tool_msgs = []
            state.step_assistant_usage = None
        elif isinstance(event, AssistantEndEvent):
            state.step_assistant_msg = event.message
            state.step_assistant_usage = event.usage
        elif isinstance(event, ToolEndEvent):
            state.step_tool_msgs.append(ToolMessage.from_result(event.result))
        elif isinstance(event, StepEndEvent):
            _persist_closed_step(
                self.store,
                session_id,
                event.outcome,
                state.step_assistant_msg,
                state.step_tool_msgs,
            )
            if event.outcome != "error" and state.step_assistant_msg is not None:
                state.attempt_completed_steps += 1
                if state.step_assistant_usage is not None:
                    state.attempt_usage = state.attempt_usage + state.step_assistant_usage
                if state.step_assistant_msg.tool_calls and len(state.step_tool_msgs) == len(
                    state.step_assistant_msg.tool_calls
                ):
                    closed_msgs: list[Message] = [
                        state.step_assistant_msg,
                        *state.step_tool_msgs,
                    ]
                elif not state.step_tool_msgs and (
                    event.outcome == "completed" or state.step_assistant_msg.content != ""
                ):
                    closed_msgs = [state.step_assistant_msg]
                else:
                    closed_msgs = []
                state.attempt_new_messages.extend(closed_msgs)

                if (
                    state.step_assistant_usage is not None
                    and (
                        state.step_assistant_usage.prompt_tokens
                        + state.step_assistant_usage.completion_tokens
                    )
                    > 0
                ):
                    state.last_closed_usage = state.step_assistant_usage
                    state.msgs_after_closed_usage = list(state.step_tool_msgs)
                elif state.last_closed_usage is not None:
                    state.msgs_after_closed_usage.extend(closed_msgs)
            state.step_assistant_msg = None
            state.step_tool_msgs = []
            state.step_assistant_usage = None
            state.active_step = None

    def _build_exception_events(
        self,
        *,
        session_id: str,
        turn_id: str,
        exc: Exception,
        state: _TurnDriveState,
    ) -> tuple[StepEndEvent | None, TurnEndEvent]:
        step_end_err: StepEndEvent | None = None
        if state.active_step is not None:
            step_end_err = StepEndEvent(
                turn_id=turn_id,
                step=state.active_step,
                outcome="error",
                duration_ms=0,
            )
            with suppress(Exception):
                self.tracer.record(session_id, step_end_err)

        total_steps = state.prior_completed_steps + state.attempt_completed_steps
        total_messages = [*state.prior_new_messages, *state.attempt_new_messages]
        total_usage = state.prior_usage + state.attempt_usage
        err_info = _error_info_from_turn_exception(exc)
        result = TurnResult(
            turn_id=turn_id,
            session_id=session_id,
            status="error",
            final_answer="",
            steps_executed=total_steps,
            new_messages=total_messages,
            usage=total_usage,
            error=err_info,
        )
        err_event = TurnEndEvent(
            turn_id=turn_id,
            step=total_steps,
            result=result,
            error=err_info,
        )
        with suppress(Exception):
            self.tracer.record(session_id, err_event)
        return step_end_err, err_event

    async def execute_turn(
        self,
        session_id: str,
        user_input: str,
        *,
        turn_id: str | None = None,
        cancel: CancelToken | None = None,
        permission_policy: ToolPermissionPolicy | None = None,
        approval_gate: ToolApprovalGate | None = None,
        max_steps: int | None = None,
        model: str | None = None,
        temperature: float | None = None,
        session_title: str = "",
    ) -> AsyncIterator[AgentEvent]:
        """Assemble context, execute `run_loop`, persist closed steps/traces, and yield events."""
        effective_turn_id = turn_id or new_id()
        effective_max_steps = max_steps if max_steps is not None else self.config.max_steps
        effective_model = model if model is not None else self.config.openai_model
        effective_policy = (
            permission_policy
            if permission_policy is not None
            else self.default_permission_policy
        )
        effective_gate = (
            approval_gate if approval_gate is not None else self.default_approval_gate
        )

        async with self._get_session_lock(session_id):
            state = _TurnDriveState()
            try:
                prepared = self.prepare_turn_context(
                    session_id,
                    user_input,
                    turn_id=effective_turn_id,
                    max_steps=effective_max_steps,
                    model=effective_model,
                    temperature=temperature,
                    session_title=session_title,
                )
                yield prepared.turn_start
                state.prior_new_messages = [prepared.user_message]
                current_ctx = prepared.context

                while True:
                    loop_iter = run_loop(
                        current_ctx,
                        self.adapter,
                        self.registry,
                        cancel=cancel,
                        permission_policy=effective_policy,
                        approval_gate=effective_gate,
                        emit_turn_start=False,
                        append_user_input=state.append_user_input,
                        step_offset=state.step_offset,
                    )
                    state.reset_attempt()
                    retry_after_compaction = False
                    try:
                        async for event in loop_iter:
                            if not isinstance(event, TurnEndEvent):
                                self._track_non_terminal_event(session_id, event, state)
                                yield event
                                continue

                            err = event.error or event.result.error
                            is_overflow = (
                                event.result.status == "error"
                                and err is not None
                                and err.code == "CONTEXT_LENGTH_EXCEEDED"
                            )
                            is_cancelled = cancel is not None and cancel.is_cancelled
                            if is_overflow and not is_cancelled:
                                assert err is not None
                                (
                                    compacted_ev,
                                    current_ctx,
                                    failure_event,
                                ) = await self._handle_overflow_turn_end(
                                    session_id=session_id,
                                    turn_id=effective_turn_id,
                                    event=event,
                                    err=err,
                                    state=state,
                                    effective_base_prompt=prepared.effective_base_prompt,
                                    tool_definitions=prepared.tool_definitions,
                                    user_entry=prepared.user_entry,
                                    current_ctx=current_ctx,
                                    max_steps=effective_max_steps,
                                    model=effective_model,
                                )
                                if compacted_ev is not None:
                                    yield compacted_ev
                                    retry_after_compaction = True
                                    break
                                assert failure_event is not None
                                final_event = failure_event
                            else:
                                final_event = self._merge_turn_end(event, state)

                            self._record_memories_best_effort(
                                session_id, user_input, final_event.result
                            )

                            post_compacted_ev = await self._maybe_compact_after_turn(
                                session_id=session_id,
                                turn_id=effective_turn_id,
                                final_event=final_event,
                                state=state,
                                effective_base_prompt=prepared.effective_base_prompt,
                                tool_definitions=prepared.tool_definitions,
                                model=effective_model,
                                cancel=cancel,
                            )
                            if post_compacted_ev is not None:
                                yield post_compacted_ev

                            self.tracer.record(session_id, final_event)
                            state.turn_end_emitted = True
                            yield final_event
                            break
                    finally:
                        await _close_async_iter(loop_iter)

                    if not retry_after_compaction:
                        break
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if state.turn_end_emitted:
                    return
                step_end_err, err_event = self._build_exception_events(
                    session_id=session_id,
                    turn_id=effective_turn_id,
                    exc=exc,
                    state=state,
                )
                if step_end_err is not None:
                    yield step_end_err
                yield err_event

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
        events: list[AgentEvent] = []
        result: TurnResult | None = None
        turn_iter = self.execute_turn(
            session_id,
            user_input,
            permission_policy=permission_policy,
            approval_gate=approval_gate,
            max_steps=max_steps,
            model=model,
            temperature=temperature,
            session_title=session_title,
        )
        try:
            async for event in turn_iter:
                events.append(event)
                if isinstance(event, TurnEndEvent):
                    result = event.result
        finally:
            await _close_async_iter(turn_iter)
        if result is None:
            raise RuntimeError("AgentHarness.execute_turn finished without producing a TurnEndEvent result.")
        return result, events
