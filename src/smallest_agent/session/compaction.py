"""Structured between-turn and overflow compaction helpers and execution logic."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

from smallest_agent.session.facts import extract_deterministic_facts
from smallest_agent.session.tokens import (
    _scale_post_compaction_tokens,
    estimate_calibrated_tokens,
    estimate_context_tokens,
)
from smallest_agent.types import (
    AssistantMessage,
    CompactionEntry,
    ContextCompactedEvent,
    DeterministicFacts,
    LLMRequest,
    Message,
    MessageEntry,
    SessionEntry,
    SessionHeaderEntry,
    TokenUsage,
    ToolDefinition,
    UserMessage,
    validate_protocol_sequence,
)

if TYPE_CHECKING:
    from smallest_agent.session.context import ContextConfig
    from smallest_agent.session.store import SessionStore

REQUIRED_COMPACTION_HEADINGS: tuple[str, ...] = (
    "## Goal & Constraints",
    "## Decisions & State Evolution",
    "## Completed Work",
    "## Active Context & Open Items",
)

_FIRST_COMPACTION_PROMPT = (
    "Summarize ONLY the conversation turns above into a concise, high-signal structured checkpoint. "
    "Do NOT invent or speculate about turns outside this excerpt.\n\n"
    "You MUST use these exact four Markdown headings:\n"
    "## Goal & Constraints\n"
    "## Decisions & State Evolution\n"
    "## Completed Work\n"
    "## Active Context & Open Items\n\n"
    "Rules:\n"
    "1. Conflict evolution: Whenever a goal, plan, config, file path, or status changed from A to B, "
    "NEVER silently overwrite A with B — explicitly record the transition (e.g., `- A -> B (reason: ...)`).\n"
    "2. Keep file paths, tool outcomes, and open items accurate and concise; do not repeat raw tool output verbatim."
)

_INCREMENTAL_COMPACTION_PROMPT = (
    "The first message above already contains the prior baseline compaction summary (`<compaction_summary>` "
    "and `<deterministic_facts>`). Produce an UPDATED complete structured summary covering that baseline "
    "plus all subsequent turns shown above.\n\n"
    "You MUST output all four exact Markdown headings:\n"
    "## Goal & Constraints\n"
    "## Decisions & State Evolution\n"
    "## Completed Work\n"
    "## Active Context & Open Items\n\n"
    "Apply incremental ADD / MODIFY / DELETE rules:\n"
    "1. ADD: Incorporate new goals, constraints, decisions, completed work, and open items after the baseline.\n"
    "2. MODIFY (A -> B evolution): When newer turns revise or supersede an earlier item A with B, "
    "NEVER silently delete A — explicitly preserve the evolution `A -> B (reason: ...)` in `## Decisions & State Evolution`.\n"
    "3. DELETE: Remove resolved transient noise (such as fixed intermediate errors or abandoned trial attempts) "
    "while keeping the key decision evolution chain."
)


class CompactionRunner(Protocol):
    """Narrow inversion-of-control protocol for LLM-backed structured compaction."""

    async def compact(self, req: LLMRequest) -> str: ...


@dataclass(frozen=True)
class CompactionOutcome:
    """Result of a between-turn or forced window compaction attempt."""

    compacted: bool
    entry: CompactionEntry | None = None
    event: ContextCompactedEvent | None = None
    error_reason: str | None = None


@dataclass
class _AtomicTurn:
    raw_entries: list[MessageEntry]
    messages: list[Message]


def _group_atomic_turns(entries: Sequence[MessageEntry]) -> list[_AtomicTurn]:
    """Group `MessageEntry` records into atomic turns without splitting tool call pairs."""
    turns: list[_AtomicTurn] = []
    idx = 0
    total = len(entries)
    while idx < total:
        entry = entries[idx]
        msg = entry.message
        if isinstance(msg, UserMessage):
            group = [entry]
            idx += 1
            while idx < total and not isinstance(entries[idx].message, UserMessage):
                group.append(entries[idx])
                idx += 1
            turns.append(_AtomicTurn(raw_entries=group, messages=[e.message for e in group]))
        elif isinstance(msg, AssistantMessage) and msg.tool_calls:
            end_idx = min(total, idx + 1 + len(msg.tool_calls))
            group = list(entries[idx:end_idx])
            turns.append(_AtomicTurn(raw_entries=group, messages=[e.message for e in group]))
            idx = end_idx
        else:
            turns.append(_AtomicTurn(raw_entries=[entry], messages=[msg]))
            idx += 1
    return turns


def _merge_compaction_onto_first_user(
    history: list[Message],
    compaction_block: str,
) -> tuple[list[Message], str]:
    """Merge `compaction_block` onto the first kept `UserMessage` in memory only."""
    cleaned = compaction_block.strip()
    if not cleaned:
        return history, ""
    for idx, msg in enumerate(history):
        if isinstance(msg, UserMessage):
            updated = list(history)
            updated[idx] = msg.model_copy(update={"content": f"{cleaned}\n\n{msg.content}"})
            return updated, ""
    return history, cleaned


def _resolve_frozen_system_prompt(entries: Sequence[SessionEntry], base_system_prompt: str) -> str:
    header = next((e for e in entries if isinstance(e, SessionHeaderEntry)), None)
    if header is not None and header.system_prompt != "":
        return header.system_prompt
    return base_system_prompt


def _slice_active_after_compaction(
    entries: Sequence[SessionEntry],
) -> tuple[CompactionEntry | None, int | None, list[MessageEntry]]:
    latest_compaction_idx: int | None = None
    latest_compaction: CompactionEntry | None = None
    for idx, entry in enumerate(entries):
        if isinstance(entry, CompactionEntry):
            latest_compaction_idx = idx
            latest_compaction = entry

    if latest_compaction is None:
        return None, None, [e for e in entries if isinstance(e, MessageEntry)]

    start_idx = (
        next(
            (i for i, e in enumerate(entries) if e.entry_id == latest_compaction.first_kept_entry_id),
            None,
        )
        if latest_compaction.first_kept_entry_id
        else None
    )
    slice_from = start_idx if start_idx is not None else (latest_compaction_idx or 0) + 1
    active = [e for e in entries[slice_from:] if isinstance(e, MessageEntry)]
    return latest_compaction, latest_compaction_idx, active


def _split_turns_for_compaction(
    turns: Sequence[_AtomicTurn],
    protected_turns: int,
) -> tuple[list[_AtomicTurn], list[_AtomicTurn], str]:
    k = len(turns)
    if k == 0:
        return [], [], ""
    if protected_turns <= 0:
        return list(turns), [], ""
    if k > protected_turns:
        compacted = list(turns[: k - protected_turns])
        kept = list(turns[k - protected_turns :])
        return compacted, kept, kept[0].raw_entries[0].entry_id
    if k >= 2:
        compacted = list(turns[:1])
        kept = list(turns[1:])
        return compacted, kept, kept[0].raw_entries[0].entry_id
    return list(turns[:1]), [], ""


def _build_compaction_prompt(*, revision: int, has_prior_summary: bool) -> str:
    if revision >= 2 and has_prior_summary:
        return _INCREMENTAL_COMPACTION_PROMPT
    return _FIRST_COMPACTION_PROMPT


def _validate_structured_summary(
    summary: str,
    *,
    tokens_after: int,
    token_limit: int,
) -> str | None:
    if not summary.strip():
        return "compaction summary is empty"
    missing = [heading for heading in REQUIRED_COMPACTION_HEADINGS if heading not in summary]
    if missing:
        return f"compaction summary missing required headings: {', '.join(missing)}"
    if tokens_after >= token_limit:
        return f"insufficient token reduction ({tokens_after} >= {token_limit})"
    return None


async def run_structured_compaction_candidate(
    *,
    config: ContextConfig,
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
    compacted_entries = [e for t in compacted_turns for e in t.raw_entries]
    facts = extract_deterministic_facts(prior_facts, compacted_entries, current_todos)

    compacted_wire_messages = [m for t in compacted_turns for m in t.messages]
    if prior_block:
        compacted_wire_messages, _ = _merge_compaction_onto_first_user(
            compacted_wire_messages, prior_block
        )

    prompt_text = _build_compaction_prompt(
        revision=revision,
        has_prior_summary=has_prior_summary,
    )
    compaction_messages: list[Message] = [
        *compacted_wire_messages,
        UserMessage(content=prompt_text),
    ]
    validate_protocol_sequence(compaction_messages)
    compaction_req = LLMRequest(
        system_prompt=frozen_system_prompt,
        messages=compaction_messages,
        tools=list(tools),
        model=model,
        timeout_s=config.compaction_timeout_s,
    )

    if runner is None:
        return None, "no CompactionRunner configured", False

    try:
        raw_summary = await asyncio.wait_for(
            runner.compact(compaction_req),
            timeout=config.compaction_timeout_s,
        )
    except TimeoutError:
        return (
            None,
            f"compaction timed out after {config.compaction_timeout_s}s",
            False,
        )
    except asyncio.CancelledError:
        task = asyncio.current_task()
        if task is not None and task.cancelling() > 0:
            raise
        return None, "compaction cancelled", False
    except Exception as exc:
        return None, f"compaction error: {exc}", False

    cleaned_summary = raw_summary.strip()
    candidate = CompactionEntry(
        mode="structured",
        trigger=trigger,
        summary=cleaned_summary,
        deterministic_facts=facts,
        first_kept_entry_id=first_kept_entry_id,
        compacted_count=len(compacted_entries),
        compacted_turns=len(compacted_turns),
        revision=revision,
        tokens_before=tokens_before,
        tokens_after=0,
        fallback_reason=None,
    )
    rendered_block = candidate.render_block()
    post_msgs, rem_block = _merge_compaction_onto_first_user(
        list(kept_messages), rendered_block
    )
    if rem_block:
        post_msgs = [UserMessage(content=rem_block), *post_msgs]
    raw_after = estimate_context_tokens(
        frozen_system_prompt,
        tools,
        post_msgs,
        max_tool_output_chars=config.max_tool_output_chars,
    )
    tokens_after = _scale_post_compaction_tokens(
        raw_after,
        estimated_before=estimated_before,
        tokens_before=tokens_before,
    )
    validation_err = _validate_structured_summary(
        cleaned_summary,
        tokens_after=tokens_after,
        token_limit=token_limit,
    )
    if validation_err is None and trigger == "context_overflow" and estimated_before > 0:
        if raw_after >= estimated_before:
            validation_err = (
                f"insufficient token reduction on overflow "
                f"(estimated_after={raw_after} >= estimated_before={estimated_before})"
            )
    if validation_err is not None:
        can_shrink_kept = (
            validation_err.startswith("insufficient token reduction")
            and bool(cleaned_summary)
            and all(heading in cleaned_summary for heading in REQUIRED_COMPACTION_HEADINGS)
        )
        return None, validation_err, can_shrink_kept

    structured_entry = candidate.model_copy(update={"tokens_after": tokens_after})
    event = ContextCompactedEvent(
        turn_id=turn_id,
        step=step,
        mode="structured",
        trigger=trigger,
        revision=revision,
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        compacted_turns=len(compacted_turns),
        fallback_reason=None,
    )
    return CompactionOutcome(compacted=True, entry=structured_entry, event=event), None, False


async def compact_window(
    session_id: str,
    *,
    config: ContextConfig,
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
    entries = store.load_entries(session_id)
    frozen_system_prompt = _resolve_frozen_system_prompt(entries, base_system_prompt)
    latest_compaction, _, active_entries = _slice_active_after_compaction(entries)
    turns = _group_atomic_turns(active_entries)
    if not turns:
        return CompactionOutcome(compacted=False, error_reason="No active turns to compact.")

    prior_block = latest_compaction.render_block() if latest_compaction is not None else ""
    active_messages = [m for t in turns for m in t.messages]
    active_wire_messages, _ = _merge_compaction_onto_first_user(active_messages, prior_block)
    estimated_before = estimate_context_tokens(
        frozen_system_prompt,
        tools,
        active_wire_messages,
        max_tool_output_chars=config.max_tool_output_chars,
    )
    tokens_before = estimate_calibrated_tokens(
        frozen_system_prompt,
        tools,
        active_wire_messages,
        latest_usage=latest_usage,
        subsequent_messages=subsequent_messages,
        max_tool_output_chars=config.max_tool_output_chars,
    )

    eff_protected = (
        config.compaction_protected_turns
        if protected_turns is None
        else protected_turns
    )
    compacted_turns, kept_turns, first_kept_entry_id = _split_turns_for_compaction(
        turns, eff_protected
    )
    if not compacted_turns:
        return CompactionOutcome(compacted=False, error_reason="No turns selected for compaction.")

    kept_messages = [m for t in kept_turns for m in t.messages]
    prior_facts = (
        latest_compaction.deterministic_facts
        if latest_compaction is not None
        else DeterministicFacts()
    )
    current_todos = store.load_todos_snapshot(session_id)
    revision = (latest_compaction.revision + 1) if latest_compaction is not None else 1
    has_prior_summary = bool(latest_compaction and latest_compaction.summary.strip())

    trigger_tokens = int(
        config.context_window_tokens * config.compaction_trigger_ratio
    )
    token_limit = (
        trigger_tokens
        if trigger == "threshold"
        else max(1, min(trigger_tokens, tokens_before))
    )

    outcome, fallback_reason, _ = await run_structured_compaction_candidate(
        config=config,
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
    if outcome is not None:
        return outcome

    if not (trigger == "threshold" and allow_sliding_window_fallback):
        return CompactionOutcome(compacted=False, error_reason=fallback_reason)

    # Fallback: sliding window pop earliest atomic turns until <= low watermark (50%).
    low_target = int(
        config.context_window_tokens * config.compaction_low_watermark_ratio
    )
    sw_kept = list(turns)
    sw_popped: list[_AtomicTurn] = []
    sw_facts = prior_facts
    sw_tokens_after = tokens_before

    while sw_kept:
        sw_popped.append(sw_kept.pop(0))
        sw_popped_entries = [e for t in sw_popped for e in t.raw_entries]
        sw_facts = extract_deterministic_facts(prior_facts, sw_popped_entries, current_todos)
        sw_kept_msgs = [m for t in sw_kept for m in t.messages]
        validate_protocol_sequence(sw_kept_msgs)
        sw_block = sw_facts.render()
        sw_post_msgs, sw_rem = _merge_compaction_onto_first_user(sw_kept_msgs, sw_block)
        if sw_rem:
            sw_post_msgs = [UserMessage(content=sw_rem), *sw_post_msgs]
        sw_raw_after = estimate_context_tokens(
            frozen_system_prompt,
            tools,
            sw_post_msgs,
            max_tool_output_chars=config.max_tool_output_chars,
        )
        sw_tokens_after = _scale_post_compaction_tokens(
            sw_raw_after,
            estimated_before=estimated_before,
            tokens_before=tokens_before,
        )
        if sw_tokens_after <= low_target:
            break

    sw_first_kept = sw_kept[0].raw_entries[0].entry_id if sw_kept else ""
    sw_popped_count = sum(len(t.raw_entries) for t in sw_popped)
    sw_entry = CompactionEntry(
        mode="sliding_window",
        trigger="threshold",
        summary="",
        deterministic_facts=sw_facts,
        first_kept_entry_id=sw_first_kept,
        compacted_count=sw_popped_count,
        compacted_turns=len(sw_popped),
        revision=revision,
        tokens_before=tokens_before,
        tokens_after=sw_tokens_after,
        fallback_reason=fallback_reason,
    )
    sw_event = ContextCompactedEvent(
        turn_id=turn_id,
        step=step,
        mode="sliding_window",
        trigger="threshold",
        revision=revision,
        tokens_before=tokens_before,
        tokens_after=sw_tokens_after,
        compacted_turns=len(sw_popped),
        fallback_reason=fallback_reason,
    )
    return CompactionOutcome(compacted=True, entry=sw_entry, event=sw_event)


async def force_compact_on_overflow(
    session_id: str,
    *,
    config: ContextConfig,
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
    entries = store.load_entries(session_id)
    frozen_system_prompt = _resolve_frozen_system_prompt(entries, base_system_prompt)
    latest_compaction, _, active_entries = _slice_active_after_compaction(entries)

    if current_turn_user_entry_id:
        curr_idx = next(
            (i for i, e in enumerate(active_entries) if e.entry_id == current_turn_user_entry_id),
            None,
        )
        if curr_idx is not None:
            prior_entries = active_entries[:curr_idx]
            current_turn_entries = active_entries[curr_idx:]
        elif any(e.entry_id == current_turn_user_entry_id for e in entries):
            prior_entries = []
            current_turn_entries = []
        else:
            prior_entries = active_entries
            current_turn_entries = []
    else:
        prior_entries = active_entries
        current_turn_entries = []

    prior_turns = _group_atomic_turns(prior_entries)
    if not prior_turns:
        return CompactionOutcome(
            compacted=False,
            error_reason="No prior history available to compact.",
        )

    prior_block = latest_compaction.render_block() if latest_compaction is not None else ""
    current_turn_messages = [e.message for e in current_turn_entries]
    all_active_messages = [m for t in prior_turns for m in t.messages] + current_turn_messages
    all_active_wire, _ = _merge_compaction_onto_first_user(all_active_messages, prior_block)
    estimated_before = estimate_context_tokens(
        frozen_system_prompt,
        tools,
        all_active_wire,
        max_tool_output_chars=config.max_tool_output_chars,
    )
    tokens_before = estimate_calibrated_tokens(
        frozen_system_prompt,
        tools,
        all_active_wire,
        latest_usage=latest_usage,
        subsequent_messages=subsequent_messages,
        max_tool_output_chars=config.max_tool_output_chars,
    )

    prior_facts = (
        latest_compaction.deterministic_facts
        if latest_compaction is not None
        else DeterministicFacts()
    )
    current_todos = store.load_todos_snapshot(session_id)
    revision = (latest_compaction.revision + 1) if latest_compaction is not None else 1
    has_prior_summary = bool(latest_compaction and latest_compaction.summary.strip())

    trigger_tokens = int(
        config.context_window_tokens * config.compaction_trigger_ratio
    )
    token_limit = max(1, min(trigger_tokens, tokens_before))

    last_error: str | None = None
    seen_splits: set[tuple[int, str]] = set()
    for protected in (2, 1, 0):
        compacted_prior, kept_prior, kept_prior_first_id = _split_turns_for_compaction(
            prior_turns, protected
        )
        if not compacted_prior:
            continue
        first_kept_entry_id = (
            kept_prior_first_id
            if kept_prior
            else (
                current_turn_entries[0].entry_id
                if current_turn_entries
                else current_turn_user_entry_id
            )
        )
        split_key = (len(compacted_prior), first_kept_entry_id)
        if split_key in seen_splits:
            continue
        seen_splits.add(split_key)

        kept_messages = [m for t in kept_prior for m in t.messages] + current_turn_messages
        outcome, error_reason, can_shrink_kept = await run_structured_compaction_candidate(
            config=config,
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
            compacted_turns=compacted_prior,
            kept_messages=kept_messages,
            first_kept_entry_id=first_kept_entry_id,
            trigger="context_overflow",
            turn_id=turn_id,
            step=step,
        )
        if outcome is not None:
            return outcome
        last_error = error_reason
        if not can_shrink_kept:
            break

    return CompactionOutcome(
        compacted=False,
        error_reason=last_error or "Forced structured compaction failed.",
    )


async def maybe_compact_after_turn(
    session_id: str,
    *,
    config: ContextConfig,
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
    entries = store.load_entries(session_id)
    frozen_system_prompt = _resolve_frozen_system_prompt(entries, base_system_prompt)
    latest_compaction, _, active_entries = _slice_active_after_compaction(entries)
    turns = _group_atomic_turns(active_entries)
    if not turns:
        return CompactionOutcome(compacted=False)

    prior_block = latest_compaction.render_block() if latest_compaction is not None else ""
    active_messages = [m for t in turns for m in t.messages]
    active_wire_messages, _ = _merge_compaction_onto_first_user(active_messages, prior_block)
    tokens_before = estimate_calibrated_tokens(
        frozen_system_prompt,
        tools,
        active_wire_messages,
        latest_usage=latest_usage,
        subsequent_messages=subsequent_messages,
        max_tool_output_chars=config.max_tool_output_chars,
    )
    trigger_tokens = int(
        config.context_window_tokens * config.compaction_trigger_ratio
    )
    if tokens_before < trigger_tokens:
        return CompactionOutcome(compacted=False)

    return await compact_window(
        session_id,
        config=config,
        base_system_prompt=base_system_prompt,
        store=store,
        runner=runner,
        tools=tools,
        latest_usage=latest_usage,
        subsequent_messages=subsequent_messages,
        protected_turns=config.compaction_protected_turns,
        trigger="threshold",
        allow_sliding_window_fallback=True,
        model=model,
        turn_id=turn_id,
        step=step,
    )
