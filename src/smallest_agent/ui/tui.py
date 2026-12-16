"""Thin native-async Textual TUI adapter over `AgentHarness`."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Footer, Header, Input, Label, ListItem, ListView, RichLog, Static

from smallest_agent.config import load_config
from smallest_agent.harness import AgentHarness, TurnStream
from smallest_agent.types import (
    AssistantEndEvent,
    AssistantMessage,
    CompactionEntry,
    ContextCompactedEvent,
    ErrorInfo,
    MessageEntry,
    SessionStateSummary,
    StepStartEvent,
    TextDeltaEvent,
    ThinkingDeltaEvent,
    ToolEndEvent,
    ToolStartEvent,
    TurnEndEvent,
    TurnStartEvent,
    UserMessage,
)
from smallest_agent.ui._demo import create_demo_adapter
from smallest_agent.ui.errors import (
    error_info_from_exception,
    format_compaction_chat_divider,
    format_compaction_entry_chat_divider,
    format_compaction_inspector_line,
    format_user_error,
)


class SessionListItem(ListItem):
    """ListView item representing a persisted agent session."""

    def __init__(self, session_id: str, label_text: str) -> None:
        super().__init__(Label(label_text, markup=False))
        self.session_id = session_id


def _write_active_compaction_to_inspector(inspector_log: RichLog, comp: CompactionEntry) -> None:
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


def _format_ctx_pct(usage_ratio: float) -> int:
    return max(0, round(usage_ratio * 100))


def _format_tool_end_line(event: ToolEndEvent) -> str:
    if event.skipped:
        status = "skipped"
        detail = event.result.error or "skipped"
    elif event.result.interrupted:
        status = "interrupted"
        detail = event.result.error or "用户中断"
    elif event.result.ok:
        status = "ok"
        preview = event.result.output.replace("\n", " ").strip()
        detail = preview if len(preview) <= 140 else f"{preview[:137]}..."
    else:
        status = "error"
        detail = event.result.error or event.result.error_code or "failed"
    return f"[tool:end] {event.call.name} [{status}] ({event.duration_ms}ms): {detail}"


class SmallestAgentApp(App[None]):
    """Multi-pane Textual TUI using native `@work` async workers."""

    TITLE = "smallest-agent"
    BINDINGS = [
        Binding("ctrl+n", "new_session", "New Session", priority=True),
        Binding("ctrl+x", "interrupt", "Stop Turn", priority=True),
        Binding("ctrl+q", "quit", "Quit", priority=True),
    ]
    CSS = """
    Screen {
        layout: vertical;
    }
    #workspace {
        height: 1fr;
    }
    #sessions-pane {
        width: 28;
        border: solid $primary;
        padding: 0 1;
    }
    #chat-pane {
        width: 1fr;
        border: solid $secondary;
        padding: 0 1;
    }
    #inspector-pane {
        width: 38;
        border: solid $accent;
        padding: 0 1;
    }
    .pane-title {
        text-style: bold;
        padding: 0 0 1 0;
    }
    #new-session-btn {
        width: 100%;
        margin-bottom: 1;
    }
    #session-list {
        height: 1fr;
    }
    #chat-log {
        height: 1fr;
    }
    #streaming-preview {
        height: auto;
        color: $text-muted;
    }
    #status-bar {
        height: auto;
        background: $panel;
        padding: 0 1;
    }
    #input-bar {
        height: auto;
        padding-top: 1;
    }
    #chat-input {
        width: 1fr;
    }
    #send-btn, #stop-btn {
        width: auto;
        margin-left: 1;
    }
    #inspector-summary {
        height: auto;
        padding-bottom: 1;
    }
    #inspector-thought {
        height: auto;
        color: $text-muted;
    }
    #inspector-log {
        height: 1fr;
    }
    """

    def __init__(
        self,
        harness: AgentHarness | None = None,
        cwd: Path | None = None,
        *,
        session_id: str | None = None,
        demo: bool = False,
    ) -> None:
        super().__init__()
        if harness is not None:
            self.harness = harness
        else:
            config = load_config()
            if demo:
                self.harness = AgentHarness.from_config(
                    config,
                    cwd=cwd,
                    adapter=create_demo_adapter(),
                )
            else:
                self.harness = AgentHarness.from_config(config, cwd=cwd)
        self._initial_session_id = session_id
        self.current_session_id: str = ""
        self._active_streams: dict[str, TurnStream] = {}
        self._startup_error: Exception | None = None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        with Horizontal(id="workspace"):
            with Vertical(id="sessions-pane"):
                yield Static("Sessions", classes="pane-title")
                yield Button("+ New Session", id="new-session-btn", variant="primary")
                yield ListView(id="session-list")
            with Vertical(id="chat-pane"):
                yield Static("Chat", classes="pane-title")
                yield RichLog(id="chat-log", wrap=True, highlight=False, markup=False)
                yield Static("", id="streaming-preview", markup=False)
                yield Static("Status: Ready", id="status-bar", markup=False)
                with Horizontal(id="input-bar"):
                    yield Input(placeholder="Message agent...", id="chat-input")
                    yield Button("Send", id="send-btn", variant="success")
                    yield Button("Stop", id="stop-btn", variant="error")
            with Vertical(id="inspector-pane"):
                yield Static("Inspector", classes="pane-title")
                yield Static(
                    "Ctx: 0% | Compactions: 0 | Todos: 0 open | Memories: 0 | Traces: 0",
                    id="inspector-summary",
                    markup=False,
                )
                yield Static("", id="inspector-thought", markup=False)
                yield RichLog(id="inspector-log", wrap=True, highlight=False, markup=False)
        yield Footer()

    async def on_mount(self) -> None:
        try:
            sessions = self.harness.list_sessions()
            existing_ids = {item.session_id for item in sessions}
            if self._initial_session_id is not None:
                if self._initial_session_id not in existing_ids:
                    self.harness.create_session(title="", session_id=self._initial_session_id)
                self.current_session_id = self._initial_session_id
            elif sessions:
                self.current_session_id = sessions[0].session_id
            else:
                header = self.harness.create_session(title="Session 1")
                self.current_session_id = header.session_id

            await self._refresh_session_list()
            self._load_session_view(self.current_session_id)
            self.query_one("#chat-input", Input).focus()
        except Exception as exc:
            self._startup_error = exc
            self.exit(return_code=1)

    async def _refresh_session_list(self) -> None:
        list_view = self.query_one("#session-list", ListView)
        await list_view.clear()
        sessions = self.harness.list_sessions()
        active_index: int | None = None
        for idx, item in enumerate(sessions):
            prefix = "* " if item.session_id == self.current_session_id else "  "
            title = item.title or item.session_id[:8]
            await list_view.append(SessionListItem(item.session_id, f"{prefix}{title}"))
            if item.session_id == self.current_session_id:
                active_index = idx
        if active_index is not None:
            list_view.index = active_index

    def _render_status_bar(
        self,
        session_id: str,
        status_text: str,
        *,
        state: SessionStateSummary | None = None,
    ) -> SessionStateSummary:
        resolved = state if state is not None else self.harness.get_session_state(session_id)
        pct = _format_ctx_pct(resolved.usage_ratio)
        self.query_one("#status-bar", Static).update(
            f"Session: {session_id[:8]} | Ctx: {pct}% "
            f"({resolved.estimated_tokens}/{resolved.context_window_tokens}) | "
            f"Status: {status_text}"
        )
        return resolved

    def _load_session_view(self, session_id: str) -> None:
        chat_log = self.query_one("#chat-log", RichLog)
        streaming_preview = self.query_one("#streaming-preview", Static)
        inspector_thought = self.query_one("#inspector-thought", Static)
        inspector_log = self.query_one("#inspector-log", RichLog)

        chat_log.clear()
        streaming_preview.update("")
        inspector_thought.update("")
        inspector_log.clear()

        state = self.harness.get_session_state(session_id)
        traces = self.harness.read_traces(session_id)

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

        pending_error: ErrorInfo | None = None
        for entry in self.harness.get_chat_history(session_id, include_compaction=True):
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

        self._update_inspector_summary(session_id, state=state)

        if state.active_compaction is not None:
            _write_active_compaction_to_inspector(inspector_log, state.active_compaction)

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
                inspector_log.write(
                    f"[memory:recalled] {len(ev.recalled_memories)} item(s)"
                )
            elif isinstance(ev, AssistantEndEvent) and ev.thought:
                inspector_log.write(f"[thought] {ev.thought}")
            elif isinstance(ev, ToolStartEvent):
                args_repr = ev.call.raw_arguments or str(ev.call.arguments or {})
                inspector_log.write(f"[tool:start] {ev.call.name}({args_repr})")
            elif isinstance(ev, ToolEndEvent):
                inspector_log.write(_format_tool_end_line(ev))
            elif isinstance(ev, ContextCompactedEvent):
                inspector_log.write(format_compaction_inspector_line(ev))
            elif isinstance(ev, TurnEndEvent):
                err = ev.error or ev.result.error
                if err is not None:
                    inspector_log.write(f"[error] code={err.code} message={err.message}")

        running_tag = "Running" if session_id in self._active_streams else "Ready"
        self._render_status_bar(session_id, running_tag, state=state)

    def _update_inspector_summary(
        self,
        session_id: str,
        *,
        state: SessionStateSummary | None = None,
    ) -> SessionStateSummary:
        resolved = state if state is not None else self.harness.get_session_state(session_id)
        pct = _format_ctx_pct(resolved.usage_ratio)
        open_todos = sum(1 for item in resolved.todos if item.get("status") == "open")
        self.query_one("#inspector-summary", Static).update(
            f"Ctx: {pct}% | Compactions: {resolved.compaction_count} | "
            f"Todos: {open_todos} open | Memories: {len(resolved.memories)} | "
            f"Traces: {resolved.traces_count}"
        )
        return resolved

    def _render_error_ui(self, session_id: str, exc: Exception) -> None:
        err = error_info_from_exception(exc)
        self.query_one("#inspector-thought", Static).update("")
        self.query_one("#streaming-preview", Static).update("")
        self.query_one("#chat-log", RichLog).write(f"[Error] {format_user_error(err)}")
        self.query_one("#inspector-log", RichLog).write(
            f"[error] code={err.code} message={err.message}"
        )
        self._safe_update_status_bar(session_id, f"error ({err.code})")

    async def create_session(self, title: str = "") -> str:
        """Create a new session, switch to it, and refresh UI panes."""
        try:
            count = len(self.harness.list_sessions()) + 1
            header = self.harness.create_session(title=title or f"Session {count}")
        except Exception as exc:
            self._render_error_ui(self.current_session_id, exc)
            return self.current_session_id
        await self.switch_session(header.session_id)
        return header.session_id

    async def switch_session(self, session_id: str) -> None:
        """Switch active view to `session_id`."""
        self.current_session_id = session_id
        try:
            await self._refresh_session_list()
            self._load_session_view(session_id)
        except Exception as exc:
            self._render_error_ui(session_id, exc)
        self.query_one("#chat-input", Input).focus()

    async def action_new_session(self) -> None:
        await self.create_session()

    def _safe_update_status_bar(self, session_id: str, status_text: str) -> None:
        try:
            self._render_status_bar(session_id, status_text)
        except Exception:
            sid_prefix = session_id[:8] if session_id else "-"
            self.query_one("#status-bar", Static).update(
                f"Session: {sid_prefix} | Status: {status_text}"
            )

    def action_interrupt(self) -> None:
        stream = self._active_streams.get(self.current_session_id)
        if stream is not None:
            stream.cancel("用户中断")
            self._safe_update_status_bar(self.current_session_id, "Cancelling (用户中断)...")
        else:
            self._safe_update_status_bar(self.current_session_id, "No active turn to stop")

    @on(Button.Pressed, "#new-session-btn")
    async def _on_new_session_pressed(self) -> None:
        await self.create_session()

    @on(Button.Pressed, "#stop-btn")
    def _on_stop_pressed(self) -> None:
        self.action_interrupt()

    @on(Button.Pressed, "#send-btn")
    def _on_send_pressed(self) -> None:
        self._submit_current_input()

    @on(Input.Submitted, "#chat-input")
    def _on_input_submitted(self, _event: Input.Submitted) -> None:
        self._submit_current_input()

    @on(ListView.Selected, "#session-list")
    async def _on_session_selected(self, event: ListView.Selected) -> None:
        item = event.item
        if isinstance(item, SessionListItem) and item.session_id != self.current_session_id:
            await self.switch_session(item.session_id)

    def _submit_current_input(self) -> None:
        chat_input = self.query_one("#chat-input", Input)
        prompt = chat_input.value.strip()
        if not prompt:
            return
        target_sid = self.current_session_id
        if target_sid in self._active_streams:
            self._safe_update_status_bar(
                target_sid, "Busy (press Ctrl+X or Stop to interrupt)"
            )
            return
        chat_input.value = ""
        self._run_turn_worker(target_sid, prompt)

    @work(exclusive=False)
    async def _run_turn_worker(self, session_id: str, user_input: str) -> None:
        stream: TurnStream | None = None

        chat_log = self.query_one("#chat-log", RichLog)
        streaming_preview = self.query_one("#streaming-preview", Static)
        inspector_thought = self.query_one("#inspector-thought", Static)
        inspector_log = self.query_one("#inspector-log", RichLog)

        thought_buf = ""
        text_buf = ""
        saw_thought_delta = False
        saw_text_delta = False
        summary_updated_on_end = False

        try:
            if session_id == self.current_session_id:
                chat_log.write(f"User: {user_input}")
                self._render_status_bar(session_id, "Running")

            stream = self.harness.stream_turn(session_id, user_input)
            self._active_streams[session_id] = stream
            async for event in stream:
                is_visible = session_id == self.current_session_id
                if isinstance(event, TurnStartEvent):
                    if is_visible and event.recalled_memories:
                        inspector_log.write(
                            f"[memory:recalled] {len(event.recalled_memories)} item(s)"
                        )
                elif isinstance(event, StepStartEvent):
                    thought_buf = ""
                    text_buf = ""
                    saw_thought_delta = False
                    saw_text_delta = False
                    if is_visible:
                        self._render_status_bar(session_id, f"Running (step {event.step})")
                elif isinstance(event, ThinkingDeltaEvent):
                    saw_thought_delta = True
                    thought_buf += event.delta
                    if is_visible:
                        inspector_thought.update(f"Thinking: {thought_buf}")
                elif isinstance(event, TextDeltaEvent):
                    saw_text_delta = True
                    text_buf += event.delta
                    if is_visible:
                        streaming_preview.update(f"Assistant: {text_buf}")
                elif isinstance(event, AssistantEndEvent):
                    if not saw_thought_delta and event.thought:
                        thought_buf = event.thought
                    if not saw_text_delta and event.message.content:
                        text_buf = event.message.content
                    if is_visible:
                        inspector_thought.update("")
                        streaming_preview.update("")
                        if thought_buf:
                            inspector_log.write(f"[thought] {thought_buf}")
                        if text_buf or event.message.interrupted:
                            suffix = " [interrupted]" if event.message.interrupted else ""
                            chat_log.write(f"Assistant: {text_buf}{suffix}")
                elif isinstance(event, ToolStartEvent):
                    if is_visible:
                        args_repr = event.call.raw_arguments or str(event.call.arguments or {})
                        inspector_log.write(f"[tool:start] {event.call.name}({args_repr})")
                elif isinstance(event, ToolEndEvent):
                    if is_visible:
                        inspector_log.write(_format_tool_end_line(event))
                elif isinstance(event, ContextCompactedEvent):
                    if is_visible:
                        state = self.harness.get_session_state(session_id)
                        chat_log.write(format_compaction_chat_divider(event))
                        inspector_log.write(format_compaction_inspector_line(event))
                        if state.active_compaction is not None:
                            _write_active_compaction_to_inspector(
                                inspector_log, state.active_compaction
                            )
                        self._render_status_bar(session_id, "Running (compacted)", state=state)
                        self._update_inspector_summary(session_id, state=state)
                elif isinstance(event, TurnEndEvent):
                    if is_visible:
                        state = self.harness.get_session_state(session_id)
                        inspector_thought.update("")
                        streaming_preview.update("")
                        err = event.error or event.result.error
                        if err is not None:
                            chat_log.write(f"[Error] {format_user_error(err)}")
                            inspector_log.write(f"[error] code={err.code} message={err.message}")
                            self._render_status_bar(
                                session_id,
                                f"{event.result.status} ({err.code}) | Steps: {event.result.steps_executed}",
                                state=state,
                            )
                        else:
                            self._render_status_bar(
                                session_id,
                                f"{event.result.status} | Steps: {event.result.steps_executed}",
                                state=state,
                            )
                        self._update_inspector_summary(session_id, state=state)
                        summary_updated_on_end = True
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if session_id == self.current_session_id:
                self._render_error_ui(session_id, exc)
        finally:
            if stream is not None:
                await stream.aclose()
            self._active_streams.pop(session_id, None)
            if session_id == self.current_session_id and not summary_updated_on_end:
                try:
                    self._update_inspector_summary(session_id)
                except Exception:
                    pass


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="smallest-agent-tui",
        description="Native async Textual TUI for smallest-agent.",
    )
    parser.add_argument("--cwd", type=Path, default=None, help="Workspace directory path.")
    parser.add_argument("--session", default=None, help="Initial session ID to resume or create.")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run offline with the built-in scripted demo adapter (no API key required).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Sync TUI entry point."""
    args = _build_arg_parser().parse_args(argv)
    try:
        app = SmallestAgentApp(cwd=args.cwd, session_id=args.session, demo=args.demo)
        app.run()
    except (ValidationError, ValueError, OSError) as exc:
        err = error_info_from_exception(exc, default_code="CONFIG_ERROR")
        sys.stderr.write(f"[error] {format_user_error(err)}\n")
        raise SystemExit(1) from exc

    if app._startup_error is not None:
        default_code = (
            "CONFIG_ERROR"
            if isinstance(app._startup_error, (ValidationError, ValueError))
            else "INTERNAL_ERROR"
        )
        err = error_info_from_exception(app._startup_error, default_code=default_code)
        sys.stderr.write(f"[error] {format_user_error(err)}\n")
        raise SystemExit(1)
    if app.return_code:
        raise SystemExit(app.return_code)


if __name__ == "__main__":
    main()
