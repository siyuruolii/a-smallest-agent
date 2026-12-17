"""Dynamic `<system-reminder>` formatting and turn-boundary detection helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from smallest_agent.session.compaction import _group_atomic_turns
from smallest_agent.session.facts import _TODO_MUTATING_TOOLS
from smallest_agent.types import (
    AssistantMessage,
    CompactionEntry,
    MemoryItem,
    MessageEntry,
    SessionEntry,
    ToolMessage,
)


def format_memory_reminders(recalled_memories: Sequence[MemoryItem]) -> list[str]:
    """Format recalled `MemoryItem` records for `<system-reminder>` injection."""
    lines: list[str] = []
    for mem in recalled_memories:
        if mem.timestamp is not None:
            lines.append(f"[Memory] [{mem.source} | {mem.timestamp.isoformat()}] {mem.content}")
        else:
            lines.append(f"[Memory] [{mem.source}] {mem.content}")
    return lines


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
    recalled_memories: Sequence[MemoryItem] = (),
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
