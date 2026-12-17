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
from textual.widgets import Button, Footer, Header, Input, ListView, RichLog, Static

from smallest_agent.config import (
    ModelProfile,
    load_config,
    load_config_for_profile,
    load_model_profiles,
    needs_initial_setup,
    overridden_global_keys,
)
from smallest_agent.driver import TurnStream, chat
from smallest_agent.harness import AgentHarness
from smallest_agent.types import (
    AssistantEndEvent,
    ContextCompactedEvent,
    SessionStateSummary,
    StepStartEvent,
    TextDeltaEvent,
    ThinkingDeltaEvent,
    ToolEndEvent,
    ToolStartEvent,
    TurnEndEvent,
    TurnStartEvent,
)
from smallest_agent.ui._demo import create_demo_adapter
from smallest_agent.ui.config_tui import ConfigModalScreen
from smallest_agent.ui.errors import (
    error_info_from_exception,
    format_compaction_chat_divider,
    format_compaction_inspector_line,
    format_tool_end_line,
    format_user_error,
)
from smallest_agent.ui.models_tui import ModelsModalScreen
from smallest_agent.ui.tui_views import (
    AgentInput,
    SessionListItem,
    format_ctx_pct,
    populate_session_view,
    write_active_compaction_to_inspector,
)

__all__ = ["SessionListItem", "SmallestAgentApp", "main"]


class SmallestAgentApp(App[None]):
    """Multi-pane Textual TUI using native `@work` async workers."""

    TITLE = "smallest-agent"
    BINDINGS = [
        Binding("ctrl+n", "new_session", "New Session", priority=True),
        Binding("ctrl+comma", "open_settings", "Settings", priority=True),
        Binding("f2", "open_models", "Models", priority=True),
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
    #new-session-btn, #settings-btn, #models-btn {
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
        config_path: Path | None = None,
        profile: str | None = None,
    ) -> None:
        super().__init__()
        self._cwd = cwd
        self._config_path = config_path
        self._demo = demo
        self._injected_harness = harness is not None
        self._needs_onboarding = False
        self._setup_cancelled = False
        self._active_profile_name: str | None = None
        if harness is not None:
            self.harness = harness
        else:
            config = load_config(cwd=cwd, config_path=config_path, profile=profile)
            self._needs_onboarding = (not demo) and (profile is None) and needs_initial_setup(config)
            if not demo:
                if profile is not None:
                    matched = load_model_profiles(config_path=config_path).find(profile)
                    self._active_profile_name = matched.name if matched is not None else profile
                elif not self._needs_onboarding and not overridden_global_keys(
                    cwd=cwd, config_path=config_path
                ):
                    self._active_profile_name = load_model_profiles(
                        config_path=config_path
                    ).active_profile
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
        self._active_models_modal: ModelsModalScreen | None = None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        with Horizontal(id="workspace"):
            with Vertical(id="sessions-pane"):
                yield Static("Sessions", classes="pane-title")
                yield Button("+ New Session", id="new-session-btn", variant="primary")
                yield Button("Settings", id="settings-btn")
                yield Button("Models", id="models-btn")
                yield ListView(id="session-list")
            with Vertical(id="chat-pane"):
                yield Static("Chat", classes="pane-title")
                yield RichLog(id="chat-log", wrap=True, highlight=False, markup=False)
                yield Static("", id="streaming-preview", markup=False)
                yield Static("Status: Ready", id="status-bar", markup=False)
                with Horizontal(id="input-bar"):
                    yield AgentInput(placeholder="Message agent...", id="chat-input")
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

    async def _initialize_initial_session(self) -> None:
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
        self._refresh_subtitle()

    async def on_mount(self) -> None:
        try:
            self._refresh_subtitle()
            if self._needs_onboarding:
                self.push_screen(
                    ConfigModalScreen(
                        cwd=self._cwd,
                        config_path=self._config_path,
                        onboarding=True,
                    ),
                    callback=self._on_onboarding_closed,
                )
            else:
                await self._initialize_initial_session()
                self.query_one("#chat-input", Input).focus()
        except Exception as exc:
            self._startup_error = exc
            self.exit(return_code=1)

    def _has_modal_open(self) -> bool:
        return (
            isinstance(self.screen, (ConfigModalScreen, ModelsModalScreen))
            or len(self.screen_stack) > 1
        )

    def _refresh_subtitle(self) -> None:
        if self._demo:
            self.sub_title = "[demo] offline mode"
        elif self._active_profile_name:
            self.sub_title = (
                f"Model: {self.harness.config.openai_model} ({self._active_profile_name})"
            )
        else:
            self.sub_title = f"Model: {self.harness.config.openai_model}"

    async def _on_onboarding_closed(self, saved: bool | None) -> None:
        if saved:
            try:
                new_cfg = load_config(cwd=self._cwd, config_path=self._config_path)
                self.harness.reload_config(new_cfg)
                self._needs_onboarding = False
                if not overridden_global_keys(cwd=self._cwd, config_path=self._config_path):
                    self._active_profile_name = load_model_profiles(
                        config_path=self._config_path
                    ).active_profile
                else:
                    self._active_profile_name = None
                await self._initialize_initial_session()
                self._safe_update_status_bar(self.current_session_id, "Ready (配置已保存)")
                self.query_one("#chat-input", Input).focus()
            except Exception as exc:
                self._startup_error = exc
                self.exit(return_code=1)
            return
        self._setup_cancelled = True
        self.exit(return_code=1)

    def _on_settings_closed(self, saved: bool | None) -> None:
        if saved:
            if self._demo or self._injected_harness:
                self._safe_update_status_bar(
                    self.current_session_id,
                    "配置已保存到全局文件（当前为演示/测试模式）",
                )
            else:
                new_cfg = load_config(cwd=self._cwd, config_path=self._config_path)
                self.harness.reload_config(new_cfg)
                if not overridden_global_keys(cwd=self._cwd, config_path=self._config_path):
                    self._active_profile_name = load_model_profiles(
                        config_path=self._config_path
                    ).active_profile
                else:
                    self._active_profile_name = None
                self._refresh_subtitle()
                state = self._update_inspector_summary(self.current_session_id)
                self._render_status_bar(
                    self.current_session_id,
                    "Ready (配置已更新)",
                    state=state,
                )
        self.query_one("#chat-input", Input).focus()

    def _on_models_closed(self, selected: ModelProfile | None) -> None:
        modal = self._active_models_modal
        tracked_name = modal.current_profile_name if modal is not None else self._active_profile_name
        self._active_models_modal = None

        if selected is not None:
            if self._demo or self._injected_harness:
                self._active_profile_name = selected.name
                self._safe_update_status_bar(
                    self.current_session_id,
                    f"已激活模型 {selected.name}（当前为演示/测试模式）",
                )
            else:
                new_cfg, profile = load_config_for_profile(
                    selected.name,
                    cwd=self._cwd,
                    config_path=self._config_path,
                )
                self.harness.reload_config(new_cfg)
                self._active_profile_name = profile.name
                self._refresh_subtitle()
                state = self._update_inspector_summary(self.current_session_id)
                self._render_status_bar(
                    self.current_session_id,
                    f"Ready (已切换模型: {profile.name})",
                    state=state,
                )
        elif not (self._demo or self._injected_harness):
            try:
                store = load_model_profiles(config_path=self._config_path)
            except ValueError:
                store = None
            if store is not None:
                if tracked_name is not None and store.find(tracked_name) is not None:
                    new_cfg, resolved_profile = load_config_for_profile(
                        tracked_name,
                        cwd=self._cwd,
                        config_path=self._config_path,
                    )
                    next_profile_name: str | None = resolved_profile.name
                    should_check_diff = True
                elif not overridden_global_keys(cwd=self._cwd, config_path=self._config_path):
                    new_cfg = load_config(cwd=self._cwd, config_path=self._config_path)
                    next_profile_name = store.active_profile
                    should_check_diff = True
                else:
                    should_check_diff = False

                if should_check_diff:
                    cfg_changed = (
                        new_cfg.openai_model != self.harness.config.openai_model
                        or new_cfg.openai_api_key != self.harness.config.openai_api_key
                        or new_cfg.openai_base_url != self.harness.config.openai_base_url
                        or new_cfg.context_window_tokens != self.harness.config.context_window_tokens
                        or next_profile_name != self._active_profile_name
                    )
                    if cfg_changed:
                        self.harness.reload_config(new_cfg)
                        self._active_profile_name = next_profile_name
                        self._refresh_subtitle()
                        state = self._update_inspector_summary(self.current_session_id)
                        self._render_status_bar(
                            self.current_session_id,
                            "Ready (模型配置已更新)",
                            state=state,
                        )
        self.query_one("#chat-input", Input).focus()

    def action_open_settings(self) -> None:
        if self._has_modal_open():
            return
        if self._active_streams:
            self._safe_update_status_bar(
                self.current_session_id,
                "回复进行中，请等待完成或按 Ctrl+X 停止后再修改配置",
            )
            return
        self.push_screen(
            ConfigModalScreen(
                cwd=self._cwd,
                config_path=self._config_path,
                onboarding=False,
            ),
            callback=self._on_settings_closed,
        )

    def action_open_models(self) -> None:
        if self._has_modal_open():
            return
        if self._active_streams:
            self._safe_update_status_bar(
                self.current_session_id,
                "回复进行中，请等待完成或按 Ctrl+X 停止后再切换模型",
            )
            return
        modal = ModelsModalScreen(
            cwd=self._cwd,
            config_path=self._config_path,
            current_profile_name=self._active_profile_name,
        )
        self._active_models_modal = modal
        self.push_screen(modal, callback=self._on_models_closed)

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
        pct = format_ctx_pct(resolved.usage_ratio)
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

        state = populate_session_view(
            self.harness,
            session_id,
            chat_log=chat_log,
            inspector_log=inspector_log,
        )
        self._update_inspector_summary(session_id, state=state)
        running_tag = "Running" if session_id in self._active_streams else "Ready"
        self._render_status_bar(session_id, running_tag, state=state)

    def _update_inspector_summary(
        self,
        session_id: str,
        *,
        state: SessionStateSummary | None = None,
    ) -> SessionStateSummary:
        resolved = state if state is not None else self.harness.get_session_state(session_id)
        pct = format_ctx_pct(resolved.usage_ratio)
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
        if self._has_modal_open():
            return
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
        if self._has_modal_open():
            return
        stream = self._active_streams.get(self.current_session_id)
        if stream is not None:
            stream.cancel("用户中断")
            self._safe_update_status_bar(self.current_session_id, "Cancelling (用户中断)...")
        else:
            self._safe_update_status_bar(self.current_session_id, "No active turn to stop")

    @on(Button.Pressed, "#new-session-btn")
    async def _on_new_session_pressed(self) -> None:
        await self.create_session()

    @on(Button.Pressed, "#settings-btn")
    def _on_settings_pressed(self) -> None:
        self.action_open_settings()

    @on(Button.Pressed, "#models-btn")
    def _on_models_pressed(self) -> None:
        self.action_open_models()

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

            stream = chat(self.harness, session_id, user_input)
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
                        inspector_log.write(format_tool_end_line(event, max_preview_chars=140))
                elif isinstance(event, ContextCompactedEvent):
                    if is_visible:
                        state = self.harness.get_session_state(session_id)
                        chat_log.write(format_compaction_chat_divider(event))
                        inspector_log.write(format_compaction_inspector_line(event))
                        if state.active_compaction is not None:
                            write_active_compaction_to_inspector(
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
    parser.add_argument("--profile", default=None, help="Saved model profile name to use.")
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
        app = SmallestAgentApp(
            cwd=args.cwd,
            session_id=args.session,
            demo=args.demo,
            profile=args.profile,
        )
        app.run()
    except (ValidationError, ValueError, OSError) as exc:
        err = error_info_from_exception(exc, default_code="CONFIG_ERROR")
        sys.stderr.write(f"[error] {format_user_error(err)}\n")
        raise SystemExit(1) from exc

    if app._setup_cancelled:
        sys.stderr.write("已取消初始化配置。可随时运行 'asa config' 进行配置。\n")
        raise SystemExit(1)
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
