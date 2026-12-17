"""Stateful orchestration entry point: AgentHarness and Slice 6 seams."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol
from weakref import WeakKeyDictionary

from smallest_agent.config import AgentConfig, load_config
from smallest_agent.llm.base import ProviderAdapter
from smallest_agent.llm.openai_adapter import OpenAIAdapter
from smallest_agent.runtime.loop import ToolApprovalGate, ToolPermissionPolicy
from smallest_agent.runtime.tracer import Tracer, TraceRecord
from smallest_agent.session.context import ContextConfig, WindowContextBuilder
from smallest_agent.session.memory import LightweightMemoryManager
from smallest_agent.session.store import SessionStore
from smallest_agent.tools import ToolRegistry, build_default_registry
from smallest_agent.turn_stream import (
    AdapterCompactionRunner,
    TurnStream,
    _resolve_calibrated_usage,
)
from smallest_agent.types import (
    AgentEvent,
    CompactionEntry,
    ContextSnapshot,
    MemoryItem,
    MessageEntry,
    SessionEntry,
    SessionHeaderEntry,
    SessionStateSummary,
    TurnResult,
    new_id,
)

__all__ = [
    "AdapterCompactionRunner",
    "AgentHarness",
    "ContextBuilder",
    "DEFAULT_SYSTEM_PROMPT",
    "MemoryManager",
    "TurnStream",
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
