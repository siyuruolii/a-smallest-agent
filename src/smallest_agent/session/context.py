"""Windowed context reconstruction, between-turn structured compaction, and reminder assembly."""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

from pydantic import BaseModel, Field, model_validator

from smallest_agent.types import (
    AssistantMessage,
    CompactionEntry,
    ContextCompactedEvent,
    ContextSnapshot,
    DeterministicFacts,
    LLMRequest,
    MemoryEntry,
    Message,
    MessageEntry,
    SessionEntry,
    SessionHeaderEntry,
    TokenUsage,
    ToolDefinition,
    ToolMessage,
    UserMessage,
    validate_protocol_sequence,
)

if TYPE_CHECKING:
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

_TODO_MUTATING_TOOLS = frozenset({"todo_add", "todo_complete", "todo_delete"})

_URL_RE = re.compile(r"https?://[^\s<>\"'`\)\]]+")
_SLASH_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_:@/\\-])(?:\./)?(?:[A-Za-z_.][A-Za-z0-9_.-]*/)+[A-Za-z0-9_.-]+(?![A-Za-z0-9_.-])"
)
_BARE_FILE_RE = re.compile(
    r"(?<![A-Za-z0-9_./\\-])(?:\.?[A-Za-z0-9_-]+\.(?:py|md|markdown|json|jsonl|toml|ya?ml|txt|ts|tsx|js|jsx|css|html|sh|ps1|cfg|ini|env\.example))(?![A-Za-z0-9_./\\-])"
)
_TODO_REF_RE = re.compile(r"^(?P<id>\S+)\s+\[(?P<states>[^\]]+)\](?::\s*(?P<title>.*))?$")


class CompactionRunner(Protocol):
    """Narrow inversion-of-control protocol for LLM-backed structured compaction."""

    async def compact(self, req: LLMRequest) -> str: ...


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


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3000 <= code <= 0x303F
        or 0xFF00 <= code <= 0xFFEF
    )


def estimate_text_tokens(text: str) -> int:
    """Estimate tokens deterministically with distinct CJK (~0.8/char) vs ASCII (~0.25/char) weights."""
    if not text:
        return 0
    cjk_count = sum(1 for ch in text if _is_cjk_char(ch))
    non_cjk_count = len(text) - cjk_count
    return max(1, math.ceil(cjk_count * 0.8 + non_cjk_count * 0.25))


def estimate_message_tokens(msg: Message, *, max_tool_output_chars: int = 8000) -> int:
    """Estimate wire token cost of a single domain `Message` including framing overhead."""
    tokens = 4
    if isinstance(msg, UserMessage):
        tokens += estimate_text_tokens(msg.to_llm_content())
    elif isinstance(msg, AssistantMessage):
        tokens += estimate_text_tokens(msg.content)
        for tc in msg.tool_calls:
            raw_args = (
                tc.raw_arguments
                if tc.raw_arguments
                else json.dumps(tc.arguments or {}, ensure_ascii=False, separators=(",", ":"))
            )
            tokens += 6 + estimate_text_tokens(tc.name) + estimate_text_tokens(raw_args)
    else:
        tokens += 4 + estimate_text_tokens(msg.tool_call_id)
        tokens += estimate_text_tokens(msg.to_llm_content(max_chars=max_tool_output_chars))
    return tokens


def estimate_tool_tokens(tools: Sequence[ToolDefinition]) -> int:
    """Estimate wire token cost of registered `ToolDefinition` schemas."""
    total = 0
    for tool in tools:
        schema_str = json.dumps(tool.input_schema, ensure_ascii=False, separators=(",", ":"))
        total += (
            12
            + estimate_text_tokens(tool.name)
            + estimate_text_tokens(tool.description)
            + estimate_text_tokens(schema_str)
        )
    return total


def estimate_context_tokens(
    system_prompt: str,
    tools: Sequence[ToolDefinition],
    messages: Sequence[Message],
    *,
    max_tool_output_chars: int = 8000,
) -> int:
    """Deterministically estimate full request tokens across system prompt, tools, and messages."""
    total = 3
    if system_prompt:
        total += 4 + estimate_text_tokens(system_prompt)
    total += estimate_tool_tokens(tools)
    total += sum(
        estimate_message_tokens(m, max_tool_output_chars=max_tool_output_chars) for m in messages
    )
    return total


def estimate_calibrated_tokens(
    system_prompt: str,
    tools: Sequence[ToolDefinition],
    messages: Sequence[Message],
    *,
    latest_usage: TokenUsage | None = None,
    subsequent_messages: Sequence[Message] = (),
    max_tool_output_chars: int = 8000,
) -> int:
    """Calibrate token estimate from latest provider `usage` plus incremental messages when available."""
    if latest_usage is not None:
        observed = latest_usage.prompt_tokens + latest_usage.completion_tokens
        if observed > 0:
            delta = sum(
                estimate_message_tokens(m, max_tool_output_chars=max_tool_output_chars)
                for m in subsequent_messages
            )
            return observed + delta
    return estimate_context_tokens(
        system_prompt,
        tools,
        messages,
        max_tool_output_chars=max_tool_output_chars,
    )


def _scale_post_compaction_tokens(
    raw_after: int,
    *,
    estimated_before: int,
    tokens_before: int,
) -> int:
    """Project `raw_after` onto the provider-calibrated `tokens_before` scale when applicable."""
    if estimated_before > 0 and 0 < tokens_before < estimated_before:
        return max(1, round(raw_after * (tokens_before / estimated_before)))
    return raw_after


def _collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def _truncate_text(text: str, limit: int) -> str:
    cleaned = _collapse_whitespace(text)
    if len(cleaned) <= limit:
        return cleaned
    if limit <= 3:
        return cleaned[:limit]
    return cleaned[: limit - 3] + "..."


def _dedupe_append(target: list[str], seen: set[str], value: str) -> None:
    cleaned = value.strip()
    if cleaned and cleaned not in seen:
        seen.add(cleaned)
        target.append(cleaned)


def _extract_paths_and_urls_from_text(text: str, out: list[str], seen: set[str]) -> None:
    if not text:
        return

    def _mask_url(match: re.Match[str]) -> str:
        raw_url = match.group(0).rstrip(".,;:!?")
        _dedupe_append(out, seen, raw_url)
        return " " * len(match.group(0))

    masked = _URL_RE.sub(_mask_url, text)
    for match in _SLASH_PATH_RE.finditer(masked):
        candidate = match.group(0).rstrip(".,;:!?")
        if any(ch.isalpha() for ch in candidate):
            _dedupe_append(out, seen, candidate)
    for match in _BARE_FILE_RE.finditer(masked):
        candidate = match.group(0).rstrip(".,;:!?")
        _dedupe_append(out, seen, candidate)


def _extract_todo_title_from_output(output: str) -> str:
    # Matches patterns like "Completed todo todo_1: Title" or "Deleted todo todo_1: Title"
    if ":" in output:
        prefix, rest = output.split(":", 1)
        if "todo" in prefix.lower():
            return rest.strip()
    return ""


def extract_deterministic_facts(
    prior_facts: DeterministicFacts | None,
    compacted_entries: Sequence[MessageEntry],
    current_todos: Sequence[Mapping[str, Any]] = (),
) -> DeterministicFacts:
    """Losslessly extract deterministic paths, tool anchors, and todo evolutions from compacted entries."""
    base = prior_facts or DeterministicFacts()

    files_read: list[str] = list(base.files_read)
    files_seen: set[str] = set(files_read)

    dirs_listed: list[str] = list(base.dirs_listed)
    dirs_seen: set[str] = set(dirs_listed)

    tool_facts: list[str] = list(base.tool_facts)
    tool_facts_seen: set[str] = set(tool_facts)

    referenced_paths: list[str] = list(base.referenced_paths)
    paths_seen: set[str] = set(referenced_paths)

    todo_order: list[str] = []
    todo_titles: dict[str, str] = {}
    todo_states: dict[str, list[str]] = {}

    def _ensure_todo(tid: str) -> None:
        if tid not in todo_states:
            todo_order.append(tid)
            todo_states[tid] = []
            todo_titles[tid] = ""

    def _record_todo_state(tid: str, state: str, title: str = "") -> None:
        if not tid:
            return
        _ensure_todo(tid)
        if title and not todo_titles[tid]:
            todo_titles[tid] = title
        states = todo_states[tid]
        if state and (not states or states[-1] != state):
            states.append(state)

    for raw_ref in base.todo_refs:
        match = _TODO_REF_RE.match(raw_ref.strip())
        if match:
            tid = match.group("id")
            title = (match.group("title") or "").strip()
            _ensure_todo(tid)
            if title:
                todo_titles[tid] = title
            for st in match.group("states").split("->"):
                cleaned_st = st.strip()
                if cleaned_st:
                    _record_todo_state(tid, cleaned_st)

    call_args_by_id: dict[str, dict[str, Any]] = {}

    for entry in compacted_entries:
        msg = entry.message
        if isinstance(msg, UserMessage):
            _extract_paths_and_urls_from_text(msg.content, referenced_paths, paths_seen)
            continue

        if isinstance(msg, AssistantMessage):
            _extract_paths_and_urls_from_text(msg.content, referenced_paths, paths_seen)
            for tc in msg.tool_calls:
                args = tc.arguments or {}
                call_args_by_id[tc.id] = args
                for val in args.values():
                    if isinstance(val, str):
                        _extract_paths_and_urls_from_text(val, referenced_paths, paths_seen)
            continue

        # ToolMessage
        _extract_paths_and_urls_from_text(msg.output, referenced_paths, paths_seen)
        meta = msg.metadata
        call_args = call_args_by_id.get(msg.tool_call_id, {})

        if not msg.ok:
            continue

        if msg.tool_name == "read_docs":
            doc_path = meta.get("doc_path") or call_args.get("path")
            if isinstance(doc_path, str) and doc_path:
                _dedupe_append(referenced_paths, paths_seen, doc_path)
                total_lines = meta.get("total_lines")
                start_line = meta.get("start_line")
                end_line = meta.get("end_line")
                next_cursor = meta.get("next_cursor")
                if total_lines == 0:
                    fact = f"{doc_path} (empty)"
                elif start_line is not None and end_line is not None:
                    range_part = f"lines {start_line}-{end_line}"
                    if total_lines is not None:
                        range_part += f" of {total_lines}"
                    if next_cursor:
                        range_part += f", next_cursor={next_cursor}"
                    fact = f"{doc_path} ({range_part})"
                else:
                    fact = doc_path
                _dedupe_append(files_read, files_seen, fact)
            continue

        if msg.tool_name == "list_docs":
            subdir = meta.get("subdir")
            if not isinstance(subdir, str) or not subdir:
                raw_sub = call_args.get("subdir")
                subdir = raw_sub if isinstance(raw_sub, str) and raw_sub else "."
            dir_label = subdir if subdir == "." or subdir.endswith("/") else f"{subdir}/"
            if meta.get("next_cursor") is not None:
                dir_label = f"{dir_label} (next_cursor={meta['next_cursor']})"
            _dedupe_append(dirs_listed, dirs_seen, dir_label)
            continue

        if msg.tool_name == "todo_add":
            tid = str(meta.get("todo_id") or "")
            title = str(meta.get("title") or call_args.get("title") or "")
            status = str(meta.get("status") or "open")
            _record_todo_state(tid, status, title)
            continue

        if msg.tool_name == "todo_complete":
            tid = str(meta.get("todo_id") or call_args.get("todo_id") or "")
            title = str(meta.get("title") or _extract_todo_title_from_output(msg.output))
            _record_todo_state(tid, str(meta.get("status") or "done"), title)
            continue

        if msg.tool_name == "todo_delete":
            tid = str(meta.get("todo_id") or call_args.get("todo_id") or "")
            title = str(meta.get("title") or _extract_todo_title_from_output(msg.output))
            _record_todo_state(tid, "deleted", title)
            continue

        if msg.tool_name == "todo_list":
            continue

        if msg.tool_name == "calculator":
            expr = meta.get("expression") or call_args.get("expression")
            val = meta.get("value", msg.output)
            if expr is not None:
                _dedupe_append(tool_facts, tool_facts_seen, f"calculator: {expr} = {val}")
            elif msg.output:
                _dedupe_append(tool_facts, tool_facts_seen, f"calculator: {msg.output}")
            continue

        if msg.tool_name == "weather":
            city = meta.get("city") or call_args.get("city")
            day = meta.get("day") or call_args.get("day") or "today"
            cond = meta.get("condition")
            low = meta.get("temp_low_c")
            high = meta.get("temp_high_c")
            if city and cond:
                temp_part = f", {low}°C–{high}°C" if low is not None and high is not None else ""
                _dedupe_append(
                    tool_facts, tool_facts_seen, f"weather: {city} ({day}): {cond}{temp_part}"
                )
            elif msg.output:
                _dedupe_append(tool_facts, tool_facts_seen, f"weather: {msg.output}")
            continue

        if msg.tool_name == "search":
            query = meta.get("query") or call_args.get("query")
            doc_ids = meta.get("doc_ids")
            if query is not None:
                ids_str = ", ".join(str(d) for d in doc_ids) if doc_ids else "none"
                _dedupe_append(tool_facts, tool_facts_seen, f"search: {query} -> [{ids_str}]")
            elif msg.output:
                _dedupe_append(tool_facts, tool_facts_seen, f"search: {_truncate_text(msg.output, 120)}")
            continue

        if msg.output:
            _dedupe_append(
                tool_facts, tool_facts_seen, f"{msg.tool_name}: {_truncate_text(msg.output, 120)}"
            )

    for item in current_todos:
        tid = str(item.get("id") or "").strip()
        if not tid or tid not in todo_states:
            continue
        cur_status = str(item.get("status") or "").strip()
        cur_title = str(item.get("title") or "").strip()
        if todo_states[tid] and todo_states[tid][-1] == "deleted":
            continue
        _record_todo_state(tid, cur_status, cur_title)

    todo_refs: list[str] = []
    for tid in todo_order:
        states = todo_states[tid]
        state_str = " -> ".join(states) if states else "unknown"
        title = todo_titles[tid]
        todo_refs.append(f"{tid} [{state_str}]: {title}" if title else f"{tid} [{state_str}]")

    return DeterministicFacts(
        files_read=files_read,
        dirs_listed=dirs_listed,
        todo_refs=todo_refs,
        tool_facts=tool_facts,
        referenced_paths=referenced_paths,
    )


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


def format_memory_reminders(recalled_memories: Sequence[MemoryEntry]) -> list[str]:
    """Format recalled `MemoryEntry` items for `<system-reminder>` injection."""
    return [
        f"[Memory] [{mem.source} | {mem.timestamp.isoformat()}] {mem.content}"
        for mem in recalled_memories
    ]


def format_todo_reminder(
    todos: Sequence[Mapping[str, Any]],
    *,
    todos_changed: bool,
) -> str | None:
    """Format an open or recently-changed todo snapshot reminder line."""
    open_todos = [t for t in todos if t.get("status") == "open"]
    done_count = sum(1 for t in todos if t.get("status") == "done")
    if open_todos:
        items_str = "; ".join(
            f"{t.get('id', '?')}: {t.get('title', '')}" for t in open_todos
        )
        return f"[Todos] {len(open_todos)} open ({done_count} done): {items_str}"
    if todos_changed:
        if todos:
            return f"[Todos] All {done_count} todo(s) completed (0 open)."
        return "[Todos] Todo list is now empty (0 open)."
    return None


def previous_turn_mutated_todos(entries: Sequence[SessionEntry]) -> bool:
    """Return True if the latest persisted atomic turn ran a mutating `todo_*` tool."""
    msg_entries = [e for e in entries if isinstance(e, MessageEntry)]
    if not msg_entries:
        return False
    turns = _group_atomic_turns(msg_entries)
    if not turns:
        return False
    return any(
        isinstance(msg, ToolMessage) and msg.ok and msg.tool_name in _TODO_MUTATING_TOOLS
        for msg in turns[-1].messages
    )


def is_post_compaction_boundary(
    entries: Sequence[SessionEntry],
    pending_entries: Sequence[SessionEntry] = (),
) -> bool:
    """Return True when a `CompactionEntry` sits directly after the previous turn."""
    if any(isinstance(e, CompactionEntry) for e in pending_entries):
        return True
    last_compaction_idx = -1
    last_message_idx = -1
    for idx, entry in enumerate(entries):
        if isinstance(entry, CompactionEntry):
            last_compaction_idx = idx
        elif isinstance(entry, MessageEntry):
            last_message_idx = idx
    return last_compaction_idx > last_message_idx >= 0 or (
        last_compaction_idx >= 0 and last_message_idx == -1
    )


def detect_previous_turn_abnormality(entries: Sequence[SessionEntry]) -> str | None:
    """Infer whether the previous persisted turn ended abnormally without `traces.jsonl`."""
    msg_entries = [e for e in entries if isinstance(e, MessageEntry)]
    if not msg_entries:
        return None
    turns = _group_atomic_turns(msg_entries)
    if not turns:
        return None
    last_msgs = turns[-1].messages
    if any(
        (isinstance(m, AssistantMessage) and m.interrupted)
        or (isinstance(m, ToolMessage) and m.interrupted)
        for m in last_msgs
    ):
        return "interrupted"
    last_msg = last_msgs[-1]
    if isinstance(last_msg, AssistantMessage) and not last_msg.tool_calls:
        return None
    return "incomplete"


def format_sliding_window_reminder(fallback_reason: str | None = None) -> str:
    """Format the `<system-reminder>` notice emitted after sliding-window degradation."""
    reason_suffix = f" ({fallback_reason})" if fallback_reason else ""
    return (
        "[Context Sliding Window] Earlier conversation turns were dropped to stay within the token budget"
        f"{reason_suffix}. Rely on <deterministic_facts> and re-read workspace files or todos "
        "(read_docs / todo_list) as needed."
    )


def build_turn_reminders(
    *,
    recalled_memories: Sequence[MemoryEntry] = (),
    todos: Sequence[Mapping[str, Any]] = (),
    todos_changed: bool = False,
    is_resume: bool = False,
    post_compaction: bool = False,
    previous_turn_status: str | None = None,
    previous_turn_error: str | None = None,
    sliding_window_compaction: CompactionEntry | None = None,
) -> list[str]:
    """Assemble deterministic `<system-reminder>` items for an incoming `UserMessage`."""
    reminders = format_memory_reminders(recalled_memories)

    open_todos = [t for t in todos if t.get("status") == "open"]
    should_include_todos = todos_changed or ((is_resume or post_compaction) and bool(open_todos))
    if should_include_todos:
        todo_line = format_todo_reminder(todos, todos_changed=todos_changed)
        if todo_line:
            reminders.append(todo_line)

    if post_compaction and sliding_window_compaction is not None and sliding_window_compaction.mode == "sliding_window":
        reminders.append(format_sliding_window_reminder(sliding_window_compaction.fallback_reason))

    if previous_turn_status in ("interrupted", "max_steps", "error", "incomplete"):
        if previous_turn_error:
            reminders.append(
                f"[Previous Turn] Previous turn ended abnormally "
                f"(status={previous_turn_status}): {previous_turn_error}"
            )
        else:
            reminders.append(
                f"[Previous Turn] Previous turn ended abnormally "
                f"(status={previous_turn_status})."
            )
    return reminders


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
        recalled_memories: Sequence[MemoryEntry] = (),
        tools: Sequence[ToolDefinition] = (),
        latest_usage: TokenUsage | None = None,
        subsequent_messages: Sequence[Message] = (),
        previous_turn_status: str | None = None,
        previous_turn_error: str | None = None,
    ) -> ContextSnapshot:
        """Deterministically reconstruct active window without triggering LLM compaction."""
        entries = store.load_entries(session_id)
        frozen_system_prompt = _resolve_frozen_system_prompt(entries, base_system_prompt)
        latest_compaction, _, active_entries = _slice_active_after_compaction(entries)

        history: list[Message] = [entry.message for entry in active_entries]
        compaction_block = latest_compaction.render_block() if latest_compaction is not None else ""
        history, remaining_compaction_block = _merge_compaction_onto_first_user(
            history, compaction_block
        )
        validate_protocol_sequence(history)

        todos = store.load_todos_snapshot(session_id)
        has_prior_messages = any(isinstance(e, MessageEntry) for e in entries)
        is_resume = (session_id not in self._seen_sessions) and has_prior_messages
        prev_todos = self._last_todos_by_session.get(session_id)
        todos_changed = (
            previous_turn_mutated_todos(entries)
            or (prev_todos is not None and todos != prev_todos)
            or (prev_todos is None and not is_resume and bool(todos))
        )
        post_compaction = is_post_compaction_boundary(entries)
        resolved_prev_status = (
            previous_turn_status
            if previous_turn_status is not None
            else detect_previous_turn_abnormality(entries)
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
            timeout_s=self.config.compaction_timeout_s,
        )

        if runner is None:
            return None, "no CompactionRunner configured", False

        try:
            raw_summary = await asyncio.wait_for(
                runner.compact(compaction_req),
                timeout=self.config.compaction_timeout_s,
            )
        except TimeoutError:
            return (
                None,
                f"compaction timed out after {self.config.compaction_timeout_s}s",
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
            max_tool_output_chars=self.config.max_tool_output_chars,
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
            max_tool_output_chars=self.config.max_tool_output_chars,
        )
        tokens_before = estimate_calibrated_tokens(
            frozen_system_prompt,
            tools,
            active_wire_messages,
            latest_usage=latest_usage,
            subsequent_messages=subsequent_messages,
            max_tool_output_chars=self.config.max_tool_output_chars,
        )

        eff_protected = (
            self.config.compaction_protected_turns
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
            self.config.context_window_tokens * self.config.compaction_trigger_ratio
        )
        token_limit = (
            trigger_tokens
            if trigger == "threshold"
            else max(1, min(trigger_tokens, tokens_before))
        )

        outcome, fallback_reason, _ = await self._run_structured_compaction_candidate(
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
            self.config.context_window_tokens * self.config.compaction_low_watermark_ratio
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
                max_tool_output_chars=self.config.max_tool_output_chars,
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
            max_tool_output_chars=self.config.max_tool_output_chars,
        )
        tokens_before = estimate_calibrated_tokens(
            frozen_system_prompt,
            tools,
            all_active_wire,
            latest_usage=latest_usage,
            subsequent_messages=subsequent_messages,
            max_tool_output_chars=self.config.max_tool_output_chars,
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
            self.config.context_window_tokens * self.config.compaction_trigger_ratio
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
            outcome, error_reason, can_shrink_kept = await self._run_structured_compaction_candidate(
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
        entries = store.load_entries(session_id)
        frozen_system_prompt = _resolve_frozen_system_prompt(entries, base_system_prompt)
        latest_compaction, _, active_entries = _slice_active_after_compaction(entries)
        turns = _group_atomic_turns(active_entries)
        if not turns:
            return CompactionOutcome(compacted=False)

        prior_block = latest_compaction.render_block() if latest_compaction is not None else ""
        active_messages = [m for t in turns for m in t.messages]
        active_wire_messages, _ = _merge_compaction_onto_first_user(active_messages, prior_block)
        estimated_before = estimate_context_tokens(
            frozen_system_prompt,
            tools,
            active_wire_messages,
            max_tool_output_chars=self.config.max_tool_output_chars,
        )
        tokens_before = estimate_calibrated_tokens(
            frozen_system_prompt,
            tools,
            active_wire_messages,
            latest_usage=latest_usage,
            subsequent_messages=subsequent_messages,
            max_tool_output_chars=self.config.max_tool_output_chars,
        )
        trigger_tokens = int(
            self.config.context_window_tokens * self.config.compaction_trigger_ratio
        )
        if tokens_before < trigger_tokens:
            return CompactionOutcome(compacted=False)

        return await self.compact_window(
            session_id,
            base_system_prompt=base_system_prompt,
            store=store,
            runner=runner,
            tools=tools,
            latest_usage=latest_usage,
            subsequent_messages=subsequent_messages,
            protected_turns=self.config.compaction_protected_turns,
            trigger="threshold",
            allow_sliding_window_fallback=True,
            model=model,
            turn_id=turn_id,
            step=step,
        )
