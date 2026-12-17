"""Windowed context reconstruction, between-turn structured compaction, and reminder assembly."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field, model_validator

from smallest_agent.session.compaction import (
    _FIRST_COMPACTION_PROMPT,
    _INCREMENTAL_COMPACTION_PROMPT,
    REQUIRED_COMPACTION_HEADINGS,
    CompactionOutcome,
    CompactionRunner,
    _AtomicTurn,
    _build_compaction_prompt,
    _group_atomic_turns,
    _merge_compaction_onto_first_user,
    _resolve_frozen_system_prompt,
    _slice_active_after_compaction,
    _split_turns_for_compaction,
    _validate_structured_summary,
    compact_window,
    force_compact_on_overflow,
    maybe_compact_after_turn,
    run_structured_compaction_candidate,
)
from smallest_agent.session.facts import (
    _BARE_FILE_RE,
    _SLASH_PATH_RE,
    _TODO_MUTATING_TOOLS,
    _TODO_REF_RE,
    _URL_RE,
    _collapse_whitespace,
    _dedupe_append,
    _extract_paths_and_urls_from_text,
    _extract_todo_title_from_output,
    _truncate_text,
    extract_deterministic_facts,
)
from smallest_agent.session.reminders import (
    build_turn_reminders,
    detect_previous_turn_abnormality,
    format_memory_reminders,
    format_sliding_window_reminder,
    format_todo_reminder,
    is_post_compaction_boundary,
    previous_turn_mutated_todos,
)
from smallest_agent.session.tokens import (
    _is_cjk_char,
    _scale_post_compaction_tokens,
    estimate_calibrated_tokens,
    estimate_context_tokens,
    estimate_message_tokens,
    estimate_text_tokens,
    estimate_tool_tokens,
)
from smallest_agent.types import (
    ContextSnapshot,
    DeterministicFacts,
    MemoryItem,
    Message,
    MessageEntry,
    SessionEntry,
    TokenUsage,
    ToolDefinition,
    UserMessage,
    validate_protocol_sequence,
)

if TYPE_CHECKING:
    from smallest_agent.session.store import SessionStore


class ContextConfig(BaseModel, frozen=True):
    """Token watermark and compaction parameters for `WindowContextBuilder`."""

    context_window_tokens: int = Field(default=128000, ge=256)
    compaction_trigger_ratio: float = Field(default=0.75, gt=0.0, lt=1.0)
    compaction_low_watermark_ratio: float = Field(default=0.50, gt=0.0, lt=1.0)
    compaction_protected_turns: int = Field(default=2, ge=1)
    compaction_timeout_s: float = Field(default=45.0, gt=0)
    max_tool_output_chars: int = Field(default=8000, ge=1)

    @model_validator(mode="after")
    def _validate_watermarks(self) -> ContextConfig:
        if self.compaction_low_watermark_ratio >= self.compaction_trigger_ratio:
            raise ValueError(
                "compaction_low_watermark_ratio must be strictly less than compaction_trigger_ratio."
            )
        return self


class WindowContextBuilder:
    """Reconstructs protocol-valid windowed context and runs between-turn compaction."""

    def __init__(self, config: ContextConfig | None = None) -> None:
        self.config = config or ContextConfig()
        self._seen_sessions: set[str] = set()
        self._last_todos_by_session: dict[str, list[dict[str, Any]]] = {}

    def build(
        self,
        session_id: str,
        user_input: str,
        *,
        base_system_prompt: str,
        store: SessionStore,
        entries: Sequence[SessionEntry] | None = None,
        recalled_memories: Sequence[MemoryItem] = (),
        tools: Sequence[ToolDefinition] = (),
        latest_usage: TokenUsage | None = None,
        subsequent_messages: Sequence[Message] = (),
        previous_turn_status: str | None = None,
        previous_turn_error: str | None = None,
    ) -> ContextSnapshot:
        """Deterministically reconstruct active window without triggering LLM compaction."""
        resolved_entries: list[SessionEntry] = (
            list(entries) if entries is not None else store.load_entries(session_id)
        )
        frozen_system_prompt = _resolve_frozen_system_prompt(resolved_entries, base_system_prompt)
        latest_compaction, _, active_entries = _slice_active_after_compaction(resolved_entries)

        history: list[Message] = [entry.message for entry in active_entries]
        compaction_block = latest_compaction.render_block() if latest_compaction is not None else ""
        history, remaining_compaction_block = _merge_compaction_onto_first_user(
            history, compaction_block
        )
        validate_protocol_sequence(history)

        todos = store.load_todos_snapshot(session_id)
        has_prior_messages = any(isinstance(e, MessageEntry) for e in resolved_entries)
        is_resume = (session_id not in self._seen_sessions) and has_prior_messages
        prev_todos = self._last_todos_by_session.get(session_id)
        todos_changed = (
            previous_turn_mutated_todos(resolved_entries)
            or (prev_todos is not None and todos != prev_todos)
            or (prev_todos is None and not is_resume and bool(todos))
        )
        post_compaction = is_post_compaction_boundary(resolved_entries)
        resolved_prev_status = (
            previous_turn_status
            if previous_turn_status is not None
            else detect_previous_turn_abnormality(resolved_entries)
        )
        reminders = build_turn_reminders(
            recalled_memories=recalled_memories,
            todos=todos,
            todos_changed=todos_changed,
            is_resume=is_resume,
            post_compaction=post_compaction,
            previous_turn_status=resolved_prev_status,
            previous_turn_error=previous_turn_error,
            sliding_window_compaction=latest_compaction,
        )
        self._seen_sessions.add(session_id)
        self._last_todos_by_session[session_id] = todos

        incoming_effective = (
            f"{remaining_compaction_block}\n\n{user_input}"
            if remaining_compaction_block
            else user_input
        )
        if incoming_effective or reminders:
            incoming_msg = UserMessage(content=incoming_effective, reminders=reminders)
            eval_messages = [*history, incoming_msg]
            eval_subsequent = [*subsequent_messages, incoming_msg]
        else:
            eval_messages = history
            eval_subsequent = list(subsequent_messages)

        estimated_tokens = estimate_calibrated_tokens(
            frozen_system_prompt,
            tools,
            eval_messages,
            latest_usage=latest_usage,
            subsequent_messages=eval_subsequent,
            max_tool_output_chars=self.config.max_tool_output_chars,
        )
        usage_ratio = estimated_tokens / self.config.context_window_tokens

        return ContextSnapshot(
            system_prompt=frozen_system_prompt,
            history=history,
            recalled_memories=[mem.content for mem in recalled_memories],
            pending_entries=[],
            user_reminders=reminders,
            compaction_block=remaining_compaction_block,
            estimated_tokens=estimated_tokens,
            context_window_tokens=self.config.context_window_tokens,
            usage_ratio=usage_ratio,
            active_compaction=latest_compaction,
            compaction_event=None,
        )

    def inspect_active_window(
        self,
        session_id: str,
        *,
        base_system_prompt: str,
        store: SessionStore,
        tools: Sequence[ToolDefinition] = (),
        latest_usage: TokenUsage | None = None,
        subsequent_messages: Sequence[Message] = (),
    ) -> ContextSnapshot:
        """Read-only snapshot of active window and calibrated usage without mutating session state."""
        entries = store.load_entries(session_id)
        frozen_system_prompt = _resolve_frozen_system_prompt(entries, base_system_prompt)
        latest_compaction, _, active_entries = _slice_active_after_compaction(entries)
        history: list[Message] = [entry.message for entry in active_entries]
        compaction_block = latest_compaction.render_block() if latest_compaction is not None else ""
        history, remaining_compaction_block = _merge_compaction_onto_first_user(
            history, compaction_block
        )
        validate_protocol_sequence(history)

        if not entries:
            estimated_tokens = 0
        else:
            eval_messages = (
                [UserMessage(content=remaining_compaction_block), *history]
                if remaining_compaction_block
                else history
            )
            estimated_tokens = estimate_calibrated_tokens(
                frozen_system_prompt,
                tools,
                eval_messages,
                latest_usage=latest_usage,
                subsequent_messages=subsequent_messages,
                max_tool_output_chars=self.config.max_tool_output_chars,
            )
        usage_ratio = (
            estimated_tokens / self.config.context_window_tokens
            if self.config.context_window_tokens > 0
            else 0.0
        )
        return ContextSnapshot(
            system_prompt=frozen_system_prompt,
            history=history,
            compaction_block=remaining_compaction_block,
            estimated_tokens=estimated_tokens,
            context_window_tokens=self.config.context_window_tokens,
            usage_ratio=usage_ratio,
            active_compaction=latest_compaction,
        )

    def rebuild_active_window(
        self,
        session_id: str,
        *,
        base_system_prompt: str,
        store: SessionStore,
    ) -> tuple[str, list[Message]]:
        """Reconstruct frozen system prompt and protocol-valid active history from `store`."""
        entries = store.load_entries(session_id)
        frozen_system_prompt = _resolve_frozen_system_prompt(entries, base_system_prompt)
        latest_compaction, _, active_entries = _slice_active_after_compaction(entries)
        history: list[Message] = [entry.message for entry in active_entries]
        compaction_block = latest_compaction.render_block() if latest_compaction is not None else ""
        history, _ = _merge_compaction_onto_first_user(history, compaction_block)
        validate_protocol_sequence(history)
        return frozen_system_prompt, history

    async def _run_structured_compaction_candidate(
        self,
        *,
        frozen_system_prompt: str,
        tools: Sequence[ToolDefinition],
        model: str | None,
        runner: CompactionRunner | None,
        prior_block: str,
        prior_facts: DeterministicFacts,
        current_todos: Sequence[Mapping[str, Any]],
        revision: int,
        has_prior_summary: bool,
        tokens_before: int,
        estimated_before: int,
        token_limit: int,
        compacted_turns: Sequence[_AtomicTurn],
        kept_messages: Sequence[Message],
        first_kept_entry_id: str,
        trigger: Literal["threshold", "context_overflow"],
        turn_id: str,
        step: int,
    ) -> tuple[CompactionOutcome | None, str | None, bool]:
        """Run one structured compaction candidate; return `(outcome, failure_reason, can_shrink_kept)`."""
        return await run_structured_compaction_candidate(
            config=self.config,
            frozen_system_prompt=frozen_system_prompt,
            tools=tools,
            model=model,
            runner=runner,
            prior_block=prior_block,
            prior_facts=prior_facts,
            current_todos=current_todos,
            revision=revision,
            has_prior_summary=has_prior_summary,
            tokens_before=tokens_before,
            estimated_before=estimated_before,
            token_limit=token_limit,
            compacted_turns=compacted_turns,
            kept_messages=kept_messages,
            first_kept_entry_id=first_kept_entry_id,
            trigger=trigger,
            turn_id=turn_id,
            step=step,
        )

    async def compact_window(
        self,
        session_id: str,
        *,
        base_system_prompt: str,
        store: SessionStore,
        runner: CompactionRunner | None,
        tools: Sequence[ToolDefinition] = (),
        latest_usage: TokenUsage | None = None,
        subsequent_messages: Sequence[Message] = (),
        protected_turns: int | None = None,
        trigger: Literal["threshold", "context_overflow"] = "threshold",
        allow_sliding_window_fallback: bool = True,
        model: str | None = None,
        turn_id: str = "",
        step: int = 0,
    ) -> CompactionOutcome:
        """Compact active session window with prefix-cache reuse and optional 50% sliding fallback."""
        return await compact_window(
            session_id,
            config=self.config,
            base_system_prompt=base_system_prompt,
            store=store,
            runner=runner,
            tools=tools,
            latest_usage=latest_usage,
            subsequent_messages=subsequent_messages,
            protected_turns=protected_turns,
            trigger=trigger,
            allow_sliding_window_fallback=allow_sliding_window_fallback,
            model=model,
            turn_id=turn_id,
            step=step,
        )

    async def force_compact_on_overflow(
        self,
        session_id: str,
        *,
        base_system_prompt: str,
        store: SessionStore,
        runner: CompactionRunner | None,
        current_turn_user_entry_id: str = "",
        tools: Sequence[ToolDefinition] = (),
        latest_usage: TokenUsage | None = None,
        subsequent_messages: Sequence[Message] = (),
        model: str | None = None,
        turn_id: str = "",
        step: int = 0,
    ) -> CompactionOutcome:
        """Force structured compaction over completed prior turns after model context overflow.

        Never drops current-turn entries and never falls back to sliding-window truncation.
        """
        return await force_compact_on_overflow(
            session_id,
            config=self.config,
            base_system_prompt=base_system_prompt,
            store=store,
            runner=runner,
            current_turn_user_entry_id=current_turn_user_entry_id,
            tools=tools,
            latest_usage=latest_usage,
            subsequent_messages=subsequent_messages,
            model=model,
            turn_id=turn_id,
            step=step,
        )

    async def maybe_compact_after_turn(
        self,
        session_id: str,
        *,
        base_system_prompt: str,
        store: SessionStore,
        runner: CompactionRunner | None,
        tools: Sequence[ToolDefinition] = (),
        latest_usage: TokenUsage | None = None,
        subsequent_messages: Sequence[Message] = (),
        model: str | None = None,
        turn_id: str = "",
        step: int = 0,
    ) -> CompactionOutcome:
        """Between-turn 75% checkpoint: compact only when calibrated window usage reaches trigger ratio."""
        return await maybe_compact_after_turn(
            session_id,
            config=self.config,
            base_system_prompt=base_system_prompt,
            store=store,
            runner=runner,
            tools=tools,
            latest_usage=latest_usage,
            subsequent_messages=subsequent_messages,
            model=model,
            turn_id=turn_id,
            step=step,
        )


__all__ = [
    "REQUIRED_COMPACTION_HEADINGS",
    "CompactionOutcome",
    "CompactionRunner",
    "ContextConfig",
    "WindowContextBuilder",
    "_AtomicTurn",
    "_BARE_FILE_RE",
    "_FIRST_COMPACTION_PROMPT",
    "_INCREMENTAL_COMPACTION_PROMPT",
    "_SLASH_PATH_RE",
    "_TODO_MUTATING_TOOLS",
    "_TODO_REF_RE",
    "_URL_RE",
    "_build_compaction_prompt",
    "_collapse_whitespace",
    "_dedupe_append",
    "_extract_paths_and_urls_from_text",
    "_extract_todo_title_from_output",
    "_group_atomic_turns",
    "_is_cjk_char",
    "_merge_compaction_onto_first_user",
    "_resolve_frozen_system_prompt",
    "_scale_post_compaction_tokens",
    "_slice_active_after_compaction",
    "_split_turns_for_compaction",
    "_truncate_text",
    "_validate_structured_summary",
    "build_turn_reminders",
    "detect_previous_turn_abnormality",
    "estimate_calibrated_tokens",
    "estimate_context_tokens",
    "estimate_message_tokens",
    "estimate_text_tokens",
    "estimate_tool_tokens",
    "extract_deterministic_facts",
    "format_memory_reminders",
    "format_sliding_window_reminder",
    "format_todo_reminder",
    "is_post_compaction_boundary",
    "previous_turn_mutated_todos",
]
