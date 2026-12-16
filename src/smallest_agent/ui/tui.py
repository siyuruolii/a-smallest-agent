"""Thin native-async Textual TUI adapter over `AgentHarness`."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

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
    ContextCompactedEvent,
    MessageEntry,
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
    format_compaction_chat_divider,
    format_compaction_inspector_line,
    format_user_error,
)


class SessionListItem(ListItem):
    """ListView item representing a persisted agent session."""

    def __init__(self, session_id: str, label_text: str) -> None:
        super().__init__(Label(label_text))
        self.session_id = session_id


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
                yield Static("", id="streaming-preview")
                yield Static("Status: Ready", id="status-bar")
                with Horizontal(id="input-bar"):
                    yield Input(placeholder="Message agent...", id="chat-input")
                    yield Button("Send", id="send-btn", variant="success")
                    yield Button("Stop", id="stop-btn", variant="error")
            with Vertical(id="inspector-pane"):
                yield Static("Inspector", classes="pane-title")
                yield Static("Traces: 0 | Memories: 0", id="inspector-summary")
                yield Static("", id="inspector-thought")
                yield RichLog(id="inspector-log", wrap=True, highlight=False, markup=False)
        yield Footer()

    async def on_mount(self) -> None:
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

    def _load_session_view(self, session_id: str) -> None:
        chat_log = self.query_one("#chat-log", RichLog)
        streaming_preview = self.query_one("#streaming-preview", Static)
        inspector_thought = self.query_one("#inspector-thought", Static)
        inspector_log = self.query_one("#inspector-log", RichLog)
        status_bar = self.query_one("#status-bar", Static)

        chat_log.clear()
        streaming_preview.update("")
        inspector_thought.update("")
        inspector_log.clear()

        for entry in self.harness.get_chat_history(session_id):
            if not isinstance(entry, MessageEntry):
                continue
            msg = entry.message
            if isinstance(msg, UserMessage):
                chat_log.write(f"User: {msg.content}")
            elif isinstance(msg, AssistantMessage):
                if not msg.content and not msg.interrupted:
                    continue
                suffix = " [interrupted]" if msg.interrupted else ""
                chat_log.write(f"Assistant: {msg.content}{suffix}")

        memories = self.harness.get_memories(session_id)
        traces = self.harness.read_traces(session_id)
        self._update_inspector_summary(session_id, traces_count=len(traces), memories_count=len(memories))

        for mem in memories:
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
        status_bar.update(f"Session: {session_id[:8]} | Status: {running_tag}")

    def _update_inspector_summary(
        self,
        session_id: str,
        *,
        traces_count: int | None = None,
        memories_count: int | None = None,
    ) -> None:
        t_count = (
            traces_count
            if traces_count is not None
            else len(self.harness.read_traces(session_id))
        )
        m_count = (
            memories_count
            if memories_count is not None
            else len(self.harness.get_memories(session_id))
        )
        self.query_one("#inspector-summary", Static).update(
            f"Traces: {t_count} | Memories: {m_count}"
        )

    async def create_session(self, title: str = "") -> str:
        """Create a new session, switch to it, and refresh UI panes."""
        count = len(self.harness.list_sessions()) + 1
        header = self.harness.create_session(title=title or f"Session {count}")
        await self.switch_session(header.session_id)
        return header.session_id

    async def switch_session(self, session_id: str) -> None:
        """Switch active view to `session_id`."""
        self.current_session_id = session_id
        await self._refresh_session_list()
        self._load_session_view(session_id)
        self.query_one("#chat-input", Input).focus()

    async def action_new_session(self) -> None:
        await self.create_session()

    def action_interrupt(self) -> None:
        stream = self._active_streams.get(self.current_session_id)
        status_bar = self.query_one("#status-bar", Static)
        if stream is not None:
            stream.cancel("用户中断")
            status_bar.update(
                f"Session: {self.current_session_id[:8]} | Cancelling (用户中断)..."
            )
        else:
            status_bar.update(
                f"Session: {self.current_session_id[:8]} | No active turn to stop"
            )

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
            self.query_one("#status-bar", Static).update(
                f"Session: {target_sid[:8]} | Busy (press Ctrl+X or Stop to interrupt)"
            )
            return
        chat_input.value = ""
        self._run_turn_worker(target_sid, prompt)

    @work(exclusive=False)
    async def _run_turn_worker(self, session_id: str, user_input: str) -> None:
        stream = self.harness.stream_turn(session_id, user_input)
        self._active_streams[session_id] = stream

        chat_log = self.query_one("#chat-log", RichLog)
        streaming_preview = self.query_one("#streaming-preview", Static)
        status_bar = self.query_one("#status-bar", Static)
        inspector_thought = self.query_one("#inspector-thought", Static)
        inspector_log = self.query_one("#inspector-log", RichLog)

        if session_id == self.current_session_id:
            chat_log.write(f"User: {user_input}")
            status_bar.update(f"Session: {session_id[:8]} | Status: Running")

        thought_buf = ""
        text_buf = ""
        saw_thought_delta = False
        saw_text_delta = False

        try:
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
                        status_bar.update(
                            f"Session: {session_id[:8]} | Status: Running (step {event.step})"
                        )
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
                        chat_log.write(format_compaction_chat_divider(event))
                        inspector_log.write(format_compaction_inspector_line(event))
                elif isinstance(event, TurnEndEvent):
                    if is_visible:
                        inspector_thought.update("")
                        streaming_preview.update("")
                        err = event.error or event.result.error
                        if err is not None:
                            chat_log.write(f"[Error] {format_user_error(err)}")
                            inspector_log.write(f"[error] code={err.code} message={err.message}")
                            status_bar.update(
                                f"Session: {session_id[:8]} | "
                                f"Status: {event.result.status} ({err.code}) | "
                                f"Steps: {event.result.steps_executed}"
                            )
                        else:
                            status_bar.update(
                                f"Session: {session_id[:8]} | "
                                f"Status: {event.result.status} | "
                                f"Steps: {event.result.steps_executed}"
                            )
                        self._update_inspector_summary(session_id)
        finally:
            await stream.aclose()
            self._active_streams.pop(session_id, None)
            if session_id == self.current_session_id:
                self._update_inspector_summary(session_id)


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
    app = SmallestAgentApp(cwd=args.cwd, session_id=args.session, demo=args.demo)
    app.run()


if __name__ == "__main__":
    main()
