"""Windowed context reconstruction, prefix-cache-invariant compaction, and reminder assembly."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from smallest_agent.types import (
    AssistantMessage,
    CompactionEntry,
    ContextSnapshot,
    MemoryEntry,
    Message,
    MessageEntry,
    SessionEntry,
    SessionHeaderEntry,
    ToolMessage,
    UserMessage,
    validate_protocol_sequence,
)

if TYPE_CHECKING:
    from smallest_agent.session.store import SessionStore

_PRIORITY_ANCHOR_KEYS: tuple[str, ...] = (
    "todo_id",
    "todo_ids",
    "title",
    "status",
    "doc_path",
    "line_range",
    "start_line",
    "end_line",
    "total_lines",
    "subdir",
    "city",
    "expression",
)


class ContextConfig(BaseModel, frozen=True):
    """Budget and pruning parameters for `WindowContextBuilder`."""

    max_recent_turns: int = Field(default=8, ge=1)
    max_history_chars: int = Field(default=12000, ge=1)
    keep_recent_full_tool_turns: int = Field(default=3, ge=0)
    pruned_tool_output_chars: int = Field(default=200, ge=20)
    summary_max_chars: int = Field(default=2000, ge=100)


@dataclass
class _AtomicTurn:
    raw_entries: list[MessageEntry]
    messages: list[Message]


def _collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def _truncate_text(text: str, limit: int) -> str:
    cleaned = _collapse_whitespace(text)
    if len(cleaned) <= limit:
        return cleaned
    if limit <= 3:
        return cleaned[:limit]
    return cleaned[: limit - 3] + "..."


def _format_anchor_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _format_metadata_anchors(metadata: dict[str, Any]) -> str:
    if not metadata:
        return ""
    ordered: list[tuple[str, Any]] = []
    seen: set[str] = set()
    for key in _PRIORITY_ANCHOR_KEYS:
        if key in metadata:
            ordered.append((key, metadata[key]))
            seen.add(key)
        elif key == "line_range" and "start_line" in metadata and "end_line" in metadata:
            ordered.append(("line_range", f"{metadata['start_line']}-{metadata['end_line']}"))
            seen.add("line_range")
    for key in sorted(metadata):
        if key not in seen:
            ordered.append((key, metadata[key]))
    return ", ".join(f"{k}={_format_anchor_value(v)}" for k, v in ordered)


_TODO_MUTATING_TOOLS = frozenset({"todo_add", "todo_complete", "todo_delete"})


def _message_char_cost(msg: Message) -> int:
    if isinstance(msg, UserMessage):
        return len(msg.to_llm_content())
    if isinstance(msg, AssistantMessage):
        tc_chars = sum(len(tc.name) + len(tc.raw_arguments) for tc in msg.tool_calls)
        return len(msg.content) + tc_chars
    return len(msg.output) + len(msg.error or "") + len(msg.tool_name)


def _turns_char_cost(turns: Sequence[_AtomicTurn]) -> int:
    return sum(_message_char_cost(m) for t in turns for m in t.messages)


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


def _summarize_turn(turn: _AtomicTurn) -> str:
    user_part = ""
    tool_parts: list[str] = []
    assistant_part = ""

    for entry in turn.raw_entries:
        msg = entry.message
        if isinstance(msg, UserMessage):
            user_part = _truncate_text(msg.content, 120)
        elif isinstance(msg, ToolMessage):
            anchors = _format_metadata_anchors(msg.metadata)
            status = "ok" if msg.ok else f"err:{msg.error or 'failed'}"
            label = f"{msg.tool_name}({status})"
            if anchors:
                label += f"[{anchors}]"
            tool_parts.append(label)
        elif isinstance(msg, AssistantMessage) and msg.content:
            assistant_part = _truncate_text(msg.content, 160)

    segments: list[str] = []
    if user_part:
        segments.append(f"User: {user_part}")
    if tool_parts:
        segments.append(f"Tools: {', '.join(tool_parts)}")
    if assistant_part:
        segments.append(f"Assistant: {assistant_part}")
    return "- " + " | ".join(segments) if segments else "- (empty turn)"


def _build_compaction_summary(
    prior_summary: str,
    compacted_turns: Sequence[_AtomicTurn],
    *,
    max_chars: int,
) -> str:
    lines: list[str] = []
    if prior_summary.strip():
        lines.extend(line for line in prior_summary.strip().splitlines() if line.strip())
    for turn in compacted_turns:
        lines.append(_summarize_turn(turn))

    combined = "\n".join(lines)
    if len(combined) <= max_chars:
        return combined

    # Retain newest summary lines first when folding exceeds `summary_max_chars`.
    kept_lines: list[str] = []
    used = 0
    for line in reversed(lines):
        cost = len(line) + (1 if kept_lines else 0)
        if used + cost > max_chars - 24 and kept_lines:
            break
        kept_lines.append(line)
        used += cost
    kept_lines.reverse()
    trimmed = "\n".join(kept_lines)
    if len(kept_lines) < len(lines):
        prefix = "... (earlier compacted)\n"
        if len(prefix) + len(trimmed) <= max_chars:
            return prefix + trimmed
    return trimmed[:max_chars]


def _format_compaction_block(summary: str) -> str:
    cleaned = summary.strip()
    if not cleaned:
        return ""
    return f"<compaction_summary>\n{cleaned}\n</compaction_summary>"


def _merge_compaction_onto_first_user(
    history: list[Message],
    compaction_block: str,
) -> tuple[list[Message], str]:
    """Merge `compaction_block` onto the first kept `UserMessage` in memory only."""
    if not compaction_block:
        return history, ""
    for idx, msg in enumerate(history):
        if isinstance(msg, UserMessage):
            updated = list(history)
            updated[idx] = msg.model_copy(
                update={"content": f"{compaction_block}\n\n{msg.content}"}
            )
            return updated, ""
    return history, compaction_block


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


def build_turn_reminders(
    *,
    recalled_memories: Sequence[MemoryEntry] = (),
    todos: Sequence[Mapping[str, Any]] = (),
    todos_changed: bool = False,
    is_resume: bool = False,
    post_compaction: bool = False,
    previous_turn_status: str | None = None,
    previous_turn_error: str | None = None,
) -> list[str]:
    """Assemble deterministic `<system-reminder>` items for an incoming `UserMessage`."""
    reminders = format_memory_reminders(recalled_memories)

    open_todos = [t for t in todos if t.get("status") == "open"]
    should_include_todos = todos_changed or ((is_resume or post_compaction) and bool(open_todos))
    if should_include_todos:
        todo_line = format_todo_reminder(todos, todos_changed=todos_changed)
        if todo_line:
            reminders.append(todo_line)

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
    """Reconstructs protocol-valid windowed context with frozen prompt and append-only history."""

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
    ) -> ContextSnapshot:
        del user_input
        entries = store.load_entries(session_id)

        header = next((e for e in entries if isinstance(e, SessionHeaderEntry)), None)
        frozen_system_prompt = (
            header.system_prompt
            if header is not None and header.system_prompt != ""
            else base_system_prompt
        )

        latest_compaction_idx: int | None = None
        latest_compaction: CompactionEntry | None = None
        for idx, entry in enumerate(entries):
            if isinstance(entry, CompactionEntry):
                latest_compaction_idx = idx
                latest_compaction = entry

        if latest_compaction is None:
            active_entries = [e for e in entries if isinstance(e, MessageEntry)]
            prior_summary = ""
        else:
            prior_summary = latest_compaction.summary
            start_idx = (
                next(
                    (
                        i
                        for i, e in enumerate(entries)
                        if e.entry_id == latest_compaction.first_kept_entry_id
                    ),
                    None,
                )
                if latest_compaction.first_kept_entry_id
                else None
            )
            slice_from = start_idx if start_idx is not None else (latest_compaction_idx or 0) + 1
            active_entries = [e for e in entries[slice_from:] if isinstance(e, MessageEntry)]

        turns = _group_atomic_turns(active_entries)

        compacted_turns: list[_AtomicTurn] = []
        kept_turns = list(turns)
        while len(kept_turns) > self.config.max_recent_turns or (
            _turns_char_cost(kept_turns) > self.config.max_history_chars and len(kept_turns) > 1
        ):
            compacted_turns.append(kept_turns.pop(0))

        pending_entries: list[CompactionEntry] = []
        active_summary = prior_summary
        if compacted_turns and kept_turns:
            active_summary = _build_compaction_summary(
                prior_summary,
                compacted_turns,
                max_chars=self.config.summary_max_chars,
            )
            pending_entries.append(
                CompactionEntry(
                    summary=active_summary,
                    first_kept_entry_id=kept_turns[0].raw_entries[0].entry_id,
                    compacted_count=sum(len(t.raw_entries) for t in compacted_turns),
                )
            )

        history: list[Message] = [msg for turn in kept_turns for msg in turn.messages]
        compaction_block = _format_compaction_block(active_summary)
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
        post_compaction = is_post_compaction_boundary(entries, pending_entries)
        prev_status = detect_previous_turn_abnormality(entries)
        reminders = build_turn_reminders(
            recalled_memories=recalled_memories,
            todos=todos,
            todos_changed=todos_changed,
            is_resume=is_resume,
            post_compaction=post_compaction,
            previous_turn_status=prev_status,
        )
        self._seen_sessions.add(session_id)
        self._last_todos_by_session[session_id] = todos

        return ContextSnapshot(
            system_prompt=frozen_system_prompt,
            history=history,
            recalled_memories=[mem.content for mem in recalled_memories],
            pending_entries=list(pending_entries),
            user_reminders=reminders,
            compaction_block=remaining_compaction_block,
        )
