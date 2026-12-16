"""Windowed context reconstruction, tool-result pruning, compaction, and fixed-slot assembly."""

from __future__ import annotations

import json
from collections.abc import Sequence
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


def _prune_tool_message(msg: ToolMessage, max_chars: int) -> ToolMessage:
    if not msg.ok or len(msg.output) <= max_chars:
        return msg

    anchors = _format_metadata_anchors(msg.metadata)
    status_part = "ok=True" if msg.ok else f"ok=False, error={msg.error or 'failed'}"
    header = f"[pruned tool={msg.tool_name}, call_id={msg.tool_call_id}, {status_part}, orig_chars={len(msg.output)}"
    if anchors:
        header += f" | anchors: {anchors}"

    preview_budget = max_chars - len(header) - len(" | preview: ]")
    if preview_budget >= 20:
        preview = _truncate_text(msg.output, preview_budget)
        summary = f"{header} | preview: {preview}]"
    else:
        summary = f"{header}]"
    return msg.model_copy(update={"output": summary, "pruned": True})


def _message_char_cost(msg: Message) -> int:
    if isinstance(msg, UserMessage):
        return len(msg.content)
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


def _apply_tool_pruning(
    turns: Sequence[_AtomicTurn],
    *,
    keep_recent_full_tool_turns: int,
    pruned_tool_output_chars: int,
) -> list[_AtomicTurn]:
    total = len(turns)
    prune_before = total if keep_recent_full_tool_turns == 0 else max(0, total - keep_recent_full_tool_turns)
    result: list[_AtomicTurn] = []
    for idx, turn in enumerate(turns):
        if idx >= prune_before:
            result.append(_AtomicTurn(raw_entries=turn.raw_entries, messages=list(turn.messages)))
            continue
        pruned_msgs: list[Message] = [
            _prune_tool_message(msg, pruned_tool_output_chars) if isinstance(msg, ToolMessage) else msg
            for msg in turn.messages
        ]
        result.append(_AtomicTurn(raw_entries=turn.raw_entries, messages=pruned_msgs))
    return result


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


def _assemble_system_prompt(
    base_system_prompt: str,
    recalled_memories: Sequence[MemoryEntry],
    summary: str,
) -> str:
    if not recalled_memories and not summary.strip():
        return base_system_prompt

    sections: list[str] = []
    if base_system_prompt:
        sections.append(base_system_prompt.rstrip())
    if recalled_memories:
        mem_lines = [
            f"- [{mem.source} | {mem.timestamp.isoformat()}] {mem.content}"
            for mem in recalled_memories
        ]
        sections.append("## Memory\n" + "\n".join(mem_lines))
    if summary.strip():
        sections.append("## Conversation Summary\n" + summary.strip())
    return "\n\n".join(sections)


class WindowContextBuilder:
    """Reconstructs protocol-valid windowed context with pruning, compaction, and memory slots."""

    def __init__(self, config: ContextConfig | None = None) -> None:
        self.config = config or ContextConfig()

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
            start_idx = next(
                (i for i, e in enumerate(entries) if e.entry_id == latest_compaction.first_kept_entry_id),
                None,
            )
            slice_from = start_idx if start_idx is not None else (latest_compaction_idx or 0) + 1
            active_entries = [e for e in entries[slice_from:] if isinstance(e, MessageEntry)]

        raw_turns = _group_atomic_turns(active_entries)
        turns = _apply_tool_pruning(
            raw_turns,
            keep_recent_full_tool_turns=self.config.keep_recent_full_tool_turns,
            pruned_tool_output_chars=self.config.pruned_tool_output_chars,
        )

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
        validate_protocol_sequence(history)

        system_prompt = _assemble_system_prompt(
            base_system_prompt,
            recalled_memories,
            active_summary,
        )
        return ContextSnapshot(
            system_prompt=system_prompt,
            history=history,
            recalled_memories=[mem.content for mem in recalled_memories],
            pending_entries=list(pending_entries),
        )
