"""View-rendering and persisted-session reconstruction helpers for the Textual TUI."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from textual import events
from textual.widgets import Input, Label, ListItem, RichLog

from smallest_agent.harness import AgentHarness
from smallest_agent.types import (
    AgentEvent,
    AssistantEndEvent,
    AssistantMessage,
    CompactionEntry,
    ContextCompactedEvent,
    ErrorInfo,
    MessageEntry,
    SessionStateSummary,
    ToolEndEvent,
    ToolStartEvent,
    TurnEndEvent,
    TurnStartEvent,
    UserMessage,
)
from smallest_agent.ui.errors import (
    format_compaction_entry_chat_divider,
    format_compaction_inspector_line,
    format_tool_end_line,
    format_user_error,
)


_SYMBOL_KEY_TO_CHAR: dict[str, str] = {
    # Kitty numeric keypad keys reported without printable characters
    "add": "+",
    "subtract": "-",
    "multiply": "*",
    "divide": "/",
    "decimal": ".",
    "equal": "=",
    # ASCII punctuation keys emitted with `character=None` by Kitty CSI u
    "ampersand": "&",
    "apostrophe": "'",
    "asterisk": "*",
    "at": "@",
    "backslash": "\\",
    "circumflex_accent": "^",
    "colon": ":",
    "comma": ",",
    "dollar_sign": "$",
    "equals_sign": "=",
    "exclamation_mark": "!",
    "full_stop": ".",
    "grave_accent": "`",
    "greater_than_sign": ">",
    "left_curly_bracket": "{",
    "left_parenthesis": "(",
    "left_square_bracket": "[",
    "less_than_sign": "<",
    "minus": "-",
    "number_sign": "#",
    "percent_sign": "%",
    "plus": "+",
    "question_mark": "?",
    "quotation_mark": '"',
    "right_curly_bracket": "}",
    "right_parenthesis": ")",
    "right_square_bracket": "]",
    "semicolon": ";",
    "slash": "/",
    "tilde": "~",
    "underscore": "_",
    "vertical_line": "|",
}


def resolve_missing_printable_char(key: str) -> str | None:
    """Resolve symbol characters dropped by Textual's Kitty keyboard protocol parser."""
    base = key[6:] if key.startswith("shift+") else key
    return _SYMBOL_KEY_TO_CHAR.get(base)


class AgentInput(Input):
    """`Input` subclass restoring numpad and Kitty CSI u punctuation keys on Windows."""

    async def _on_key(self, event: events.Key) -> None:
        if not event.is_printable:
            fallback_char = resolve_missing_printable_char(event.key)
            if fallback_char is not None:
                self._restart_blink()
                event.stop()
                selection = self.selection
                if selection.is_empty:
                    self.insert_text_at_cursor(fallback_char)
                else:
                    self.replace(fallback_char, *selection)
                event.prevent_default()
                return
        await super()._on_key(event)


class SessionListItem(ListItem):
    """ListView item representing a persisted agent session."""

    def __init__(self, session_id: str, label_text: str) -> None:
        super().__init__(Label(label_text, markup=False))
        self.session_id = session_id


def format_ctx_pct(usage_ratio: float) -> int:
    """Convert a fractional context usage ratio to a clamped integer percentage."""
    return max(0, round(usage_ratio * 100))


def write_active_compaction_to_inspector(inspector_log: RichLog, comp: CompactionEntry) -> None:
    """Render the active compaction header, summary, and deterministic facts into the inspector."""
    inspector_log.write(
        f"[compaction:active] mode={comp.mode} trigger={comp.trigger} "
        f"rev={comp.revision} turns={comp.compacted_turns} "
        f"tokens={comp.tokens_before}->{comp.tokens_after}"
    )
    if comp.summary.strip():
        inspector_log.write(comp.summary.strip())
    facts_block = comp.deterministic_facts.render()
    if facts_block:
        inspector_log.write(facts_block)


class _TraceRecordLike(Protocol):
    event: AgentEvent


def _collect_failed_turns(
    traces: Sequence[_TraceRecordLike],
) -> list[tuple[UserMessage | None, ErrorInfo]]:
    turn_start_users: dict[str, UserMessage] = {}
    failed_turns: list[tuple[UserMessage | None, ErrorInfo]] = []
    for rec in traces:
        ev = rec.event
        if isinstance(ev, TurnStartEvent):
            turn_start_users[ev.turn_id] = ev.user_message
        elif isinstance(ev, TurnEndEvent):
            err = ev.error or ev.result.error
            if err is not None:
                failed_turns.append((turn_start_users.get(ev.turn_id), err))
    return failed_turns


def _populate_chat_log(
    chat_log: RichLog,
    history: Sequence[MessageEntry | CompactionEntry],
    failed_turns: list[tuple[UserMessage | None, ErrorInfo]],
) -> None:
    pending_error: ErrorInfo | None = None
    for entry in history:
        if isinstance(entry, CompactionEntry):
            if pending_error is not None and entry.trigger != "context_overflow":
                chat_log.write(f"[Error] {format_user_error(pending_error)}")
                pending_error = None
            chat_log.write(format_compaction_entry_chat_divider(entry))
            continue
        if not isinstance(entry, MessageEntry):
            continue
        msg = entry.message
        if isinstance(msg, UserMessage):
            if pending_error is not None:
                chat_log.write(f"[Error] {format_user_error(pending_error)}")
                pending_error = None
            chat_log.write(f"User: {msg.content}")
            match_idx = next(
                (
                    idx
                    for idx, (start_user, _err) in enumerate(failed_turns)
                    if start_user is not None and start_user == msg
                ),
                None,
            )
            if match_idx is not None:
                _, pending_error = failed_turns.pop(match_idx)
        elif isinstance(msg, AssistantMessage):
            if not msg.content and not msg.interrupted:
                continue
            suffix = " [interrupted]" if msg.interrupted else ""
            chat_log.write(f"Assistant: {msg.content}{suffix}")

    if pending_error is not None:
        chat_log.write(f"[Error] {format_user_error(pending_error)}")
    for _start_user, err in failed_turns:
        chat_log.write(f"[Error] {format_user_error(err)}")


def _populate_inspector_log(
    inspector_log: RichLog,
    state: SessionStateSummary,
    traces: Sequence[_TraceRecordLike],
) -> None:
    if state.active_compaction is not None:
        write_active_compaction_to_inspector(inspector_log, state.active_compaction)

    for todo in state.todos:
        tid = str(todo.get("id") or "?")
        status = str(todo.get("status") or "open")
        title = str(todo.get("title") or "")
        inspector_log.write(f"[todo] [{status}] {tid}: {title}")

    for mem in state.memories:
        inspector_log.write(f"[memory] {mem.content} (source={mem.source})")

    for rec in traces:
        ev = rec.event
        if isinstance(ev, TurnStartEvent) and ev.recalled_memories:
            inspector_log.write(f"[memory:recalled] {len(ev.recalled_memories)} item(s)")
        elif isinstance(ev, AssistantEndEvent) and ev.thought:
            inspector_log.write(f"[thought] {ev.thought}")
        elif isinstance(ev, ToolStartEvent):
            args_repr = ev.call.raw_arguments or str(ev.call.arguments or {})
            inspector_log.write(f"[tool:start] {ev.call.name}({args_repr})")
        elif isinstance(ev, ToolEndEvent):
            inspector_log.write(format_tool_end_line(ev, max_preview_chars=140))
        elif isinstance(ev, ContextCompactedEvent):
            inspector_log.write(format_compaction_inspector_line(ev))
        elif isinstance(ev, TurnEndEvent):
            err = ev.error or ev.result.error
            if err is not None:
                inspector_log.write(f"[error] code={err.code} message={err.message}")


def populate_session_view(
    harness: AgentHarness,
    session_id: str,
    *,
    chat_log: RichLog,
    inspector_log: RichLog,
) -> SessionStateSummary:
    """Reconstruct chat history and inspector state for `session_id` from persisted logs."""
    state = harness.get_session_state(session_id)
    traces = harness.read_traces(session_id)
    history = harness.get_chat_history(session_id, include_compaction=True)

    failed_turns = _collect_failed_turns(traces)
    _populate_chat_log(chat_log, history, failed_turns)
    _populate_inspector_log(inspector_log, state, traces)
    return state
