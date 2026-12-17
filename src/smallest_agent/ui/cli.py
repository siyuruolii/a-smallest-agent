"""Thin async CLI REPL adapter over `AgentHarness` with cooperative Ctrl+C cancellation."""

from __future__ import annotations

import argparse
import asyncio
import signal
import sys
from collections.abc import Awaitable, Callable, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TextIO

from pydantic import ValidationError

from smallest_agent.config import (
    load_config,
    load_config_for_profile,
    load_model_profiles,
    needs_initial_setup,
    overridden_global_keys,
    set_active_model_profile,
)
from smallest_agent.driver import TurnStream, chat
from smallest_agent.harness import AgentHarness
from smallest_agent.types import (
    AgentEvent,
    AssistantEndEvent,
    AssistantMessage,
    CompactionEntry,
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
from smallest_agent.ui._config_shared import format_override_notice
from smallest_agent.ui._demo import create_demo_adapter
from smallest_agent.ui.config_cli import (
    format_models_list,
    run_add_profile_wizard,
    run_config_wizard,
)
from smallest_agent.ui.errors import (
    error_info_from_exception,
    format_compaction_entry_chat_divider,
    format_tool_end_line,
    format_user_error,
)

InputReader = Callable[[str], Awaitable[str]]
OutputWriter = Callable[[str], None]

_HELP_TEXT = (
    "Commands:\n"
    "  /new [title]         Create a new session and switch to it\n"
    "  /sessions            List persisted sessions (* = active)\n"
    "  /switch <session_id> Switch to an existing session\n"
    "  /history             Show user/assistant chat history for active session\n"
    "  /status              Show context usage, compactions, todos, memories, and traces\n"
    "  /model [name|add]    List, switch, or add saved model profiles\n"
    "  /config              Open configuration wizard and hot-reload\n"
    "  /help                Show this help message\n"
    "  /exit, /quit         Exit the CLI"
)


def build_harness(
    cwd: Path | None = None,
    *,
    demo: bool = False,
    config_path: Path | None = None,
    profile: str | None = None,
) -> AgentHarness:
    """Create an `AgentHarness` from config, optionally using the offline demo adapter."""
    config = load_config(cwd=cwd, config_path=config_path, profile=profile)
    if demo:
        return AgentHarness.from_config(config, cwd=cwd, adapter=create_demo_adapter())
    return AgentHarness.from_config(config, cwd=cwd)


def _make_stream_writer(stream: TextIO) -> OutputWriter:
    def _write(chunk: str) -> None:
        stream.write(chunk)
        stream.flush()

    return _write


async def _default_input_reader(prompt: str) -> str:
    return await asyncio.to_thread(input, prompt)


@contextmanager
def _install_sigint_handler(
    loop: asyncio.AbstractEventLoop,
    on_sigint: Callable[[], None],
):
    """Install a cross-platform SIGINT handler that works on Windows and Unix."""
    used_loop_handler = False
    previous_handler = None
    try:
        loop.add_signal_handler(signal.SIGINT, on_sigint)
        used_loop_handler = True
    except (NotImplementedError, RuntimeError, ValueError):
        previous_handler = signal.getsignal(signal.SIGINT)

        def _threadsafe_sigint(_signum: int, _frame: object) -> None:
            if not loop.is_closed():
                loop.call_soon_threadsafe(on_sigint)

        signal.signal(signal.SIGINT, _threadsafe_sigint)

    try:
        yield
    finally:
        if used_loop_handler:
            loop.remove_signal_handler(signal.SIGINT)
        elif previous_handler is not None:
            signal.signal(signal.SIGINT, previous_handler)


class _TurnPrinter:
    """Stateful single-turn `AgentEvent` formatter for streaming CLI output."""

    def __init__(self, write: OutputWriter, *, use_ansi: bool = False) -> None:
        self._write = write
        self._use_ansi = use_ansi
        self._in_thinking = False
        self._in_text = False
        self._saw_thinking_delta = False
        self._saw_text_delta = False

    def _close_thinking(self) -> None:
        if self._in_thinking:
            if self._use_ansi:
                self._write("\033[0m")
            self._write("\n")
            self._in_thinking = False

    def _close_text(self) -> None:
        if self._in_text:
            self._write("\n")
            self._in_text = False

    def _close_open_streams(self) -> None:
        self._close_thinking()
        self._close_text()

    def handle(self, event: AgentEvent) -> None:
        if isinstance(event, TurnStartEvent):
            if event.recalled_memories:
                self._write(f"[memory] recalled {len(event.recalled_memories)} item(s)\n")
            return

        if isinstance(event, StepStartEvent):
            self._close_open_streams()
            self._saw_thinking_delta = False
            self._saw_text_delta = False
            return

        if isinstance(event, ThinkingDeltaEvent):
            self._close_text()
            if not self._in_thinking:
                if self._use_ansi:
                    self._write("\033[2m")
                self._write("[thinking] ")
                self._in_thinking = True
            self._saw_thinking_delta = True
            self._write(event.delta)
            return

        if isinstance(event, TextDeltaEvent):
            self._close_thinking()
            if not self._in_text:
                self._write("[assistant] ")
                self._in_text = True
            self._saw_text_delta = True
            self._write(event.delta)
            return

        if isinstance(event, AssistantEndEvent):
            if not self._saw_thinking_delta and event.thought:
                self._close_open_streams()
                if self._use_ansi:
                    self._write(f"\033[2m[thinking] {event.thought}\033[0m\n")
                else:
                    self._write(f"[thinking] {event.thought}\n")
            if not self._saw_text_delta and event.message.content:
                self._close_open_streams()
                self._write(f"[assistant] {event.message.content}\n")
            self._close_open_streams()
            return

        if isinstance(event, ToolStartEvent):
            self._close_open_streams()
            args_repr = event.call.raw_arguments or str(event.call.arguments or {})
            self._write(f"[tool:start] {event.call.name}({args_repr})\n")
            return

        if isinstance(event, ToolEndEvent):
            self._close_open_streams()
            self._write(f"{format_tool_end_line(event)}\n")
            return

        if isinstance(event, ContextCompactedEvent):
            self._close_open_streams()
            reason = f" ({event.fallback_reason})" if event.fallback_reason else ""
            self._write(
                f"[compacted] mode={event.mode} trigger={event.trigger} "
                f"rev={event.revision} turns={event.compacted_turns} "
                f"tokens={event.tokens_before}->{event.tokens_after}{reason}\n"
            )
            return

        if isinstance(event, TurnEndEvent):
            self._close_open_streams()
            err = event.error or event.result.error
            if err is not None:
                self._write(f"[error] {format_user_error(err)}\n")
            summary = (
                f"[turn:end] status={event.result.status} "
                f"steps={event.result.steps_executed}"
            )
            if err is not None:
                summary += f" code={err.code} error={err.message}"
            self._write(summary + "\n")


async def stream_cli_turn(
    stream: TurnStream,
    write: OutputWriter,
    *,
    use_ansi: bool = False,
) -> None:
    """Consume a `TurnStream` with cooperative Ctrl+C (`SIGINT`) cancellation."""
    loop = asyncio.get_running_loop()
    printer = _TurnPrinter(write, use_ansi=use_ansi)
    cancel_notified = False

    def _request_cancel() -> None:
        nonlocal cancel_notified
        stream.cancel("用户中断")
        if not cancel_notified:
            cancel_notified = True
            write("\n[interrupt] Cancelling turn (用户中断)...\n")

    with _install_sigint_handler(loop, _request_cancel):
        try:
            while True:
                try:
                    event = await stream.__anext__()
                except StopAsyncIteration:
                    break
                except KeyboardInterrupt:
                    _request_cancel()
                    continue
                printer.handle(event)
        finally:
            await stream.aclose()


def _resolve_initial_session(
    harness: AgentHarness,
    *,
    session_id: str | None,
    title: str,
) -> str:
    existing = harness.list_sessions()
    existing_ids = {item.session_id for item in existing}
    if session_id is not None:
        if session_id not in existing_ids:
            harness.create_session(title=title, session_id=session_id)
        return session_id
    if existing:
        return existing[0].session_id
    created = harness.create_session(title=title or "Session 1")
    return created.session_id


def _handle_command(
    raw_line: str,
    harness: AgentHarness,
    current_session_id: str,
    write: OutputWriter,
) -> tuple[str, bool]:
    parts = raw_line.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/exit", "/quit"):
        write("Bye.\n")
        return current_session_id, True

    if cmd == "/help":
        write(_HELP_TEXT + "\n")
        return current_session_id, False

    if cmd == "/new":
        header = harness.create_session(title=arg)
        title_note = f" ({header.title})" if header.title else ""
        write(f"Created and switched to session: {header.session_id}{title_note}\n")
        return header.session_id, False

    if cmd == "/sessions":
        sessions = harness.list_sessions()
        if not sessions:
            write("(no sessions)\n")
            return current_session_id, False
        for item in sessions:
            marker = "*" if item.session_id == current_session_id else " "
            title_text = item.title or "(untitled)"
            write(f"{marker} {item.session_id} | {title_text} | {item.created_at.isoformat()}\n")
        return current_session_id, False

    if cmd == "/switch":
        if not arg:
            write("Usage: /switch <session_id>\n")
            return current_session_id, False
        sessions = harness.list_sessions()
        if arg not in {item.session_id for item in sessions}:
            write(f"Session not found: {arg}\n")
            return current_session_id, False
        write(f"Switched to session: {arg}\n")
        return arg, False

    if cmd == "/history":
        history = harness.get_chat_history(current_session_id, include_compaction=True)
        if not history:
            write("(no messages)\n")
            return current_session_id, False
        for entry in history:
            if isinstance(entry, CompactionEntry):
                write(f"{format_compaction_entry_chat_divider(entry)}\n")
                continue
            if not isinstance(entry, MessageEntry):
                continue
            msg = entry.message
            if isinstance(msg, UserMessage):
                write(f"[user] {msg.content}\n")
            elif isinstance(msg, AssistantMessage):
                if not msg.content and not msg.interrupted:
                    continue
                suffix = " [interrupted]" if msg.interrupted else ""
                write(f"[assistant] {msg.content}{suffix}\n")
        return current_session_id, False

    if cmd == "/status":
        state = harness.get_session_state(current_session_id)
        pct = max(0, round(state.usage_ratio * 100))
        open_todos = sum(1 for item in state.todos if item.get("status") == "open")
        write(
            f"Session: {state.session_id} | Title: {state.title or '(untitled)'} | "
            f"Ctx: {pct}% ({state.estimated_tokens}/{state.context_window_tokens}) | "
            f"Compactions: {state.compaction_count} | Todos: {open_todos} open ({len(state.todos)} total) | "
            f"Memories: {len(state.memories)} | Traces: {state.traces_count}\n"
        )
        return current_session_id, False

    write(f"Unknown command: {cmd}. Type /help for available commands.\n")
    return current_session_id, False


async def run_cli(
    *,
    harness: AgentHarness | None = None,
    cwd: Path | None = None,
    config_path: Path | None = None,
    profile: str | None = None,
    session_id: str | None = None,
    title: str = "",
    demo: bool = False,
    input_reader: InputReader | None = None,
    secret_reader: InputReader | None = None,
    output_stream: TextIO | None = None,
    output_writer: OutputWriter | None = None,
    on_stream: Callable[[TurnStream], None] | None = None,
) -> int:
    """Run the thin async CLI REPL until `/exit`, `/quit`, or EOF."""
    target_stream = output_stream if output_stream is not None else sys.stdout
    write = output_writer if output_writer is not None else _make_stream_writer(target_stream)
    read_line = input_reader if input_reader is not None else _default_input_reader
    use_ansi = bool(output_writer is None and getattr(target_stream, "isatty", lambda: False)())

    active_profile_name: str | None = profile
    try:
        if harness is not None:
            resolved_harness = harness
        else:
            if not demo and profile is None:
                initial_cfg = load_config(cwd=cwd, config_path=config_path)
                if needs_initial_setup(initial_cfg):
                    saved = await run_config_wizard(
                        cwd=cwd,
                        config_path=config_path,
                        onboarding=True,
                        input_reader=read_line,
                        secret_reader=secret_reader,
                        output_writer=write,
                    )
                    if not saved:
                        write("未完成初始化配置。可随时运行 'asa config' 进行配置。\n")
                        return 1
            resolved_harness = build_harness(
                cwd=cwd,
                demo=demo,
                config_path=config_path,
                profile=profile,
            )
            if active_profile_name is None and not demo:
                store = load_model_profiles(config_path=config_path)
                if not overridden_global_keys(cwd=cwd, config_path=config_path):
                    active_profile_name = store.active_profile
        current_session_id = _resolve_initial_session(
            resolved_harness,
            session_id=session_id,
            title=title,
        )
    except Exception as exc:
        default_code = "CONFIG_ERROR" if isinstance(exc, (ValidationError, ValueError)) else "INTERNAL_ERROR"
        err = error_info_from_exception(exc, default_code=default_code)
        write(f"[error] {format_user_error(err)}\n")
        return 1

    mode_tag = " [demo]" if demo else ""
    model_tag = (
        ""
        if demo
        else f" | model={resolved_harness.config.openai_model}"
        + (f" ({active_profile_name})" if active_profile_name else "")
    )
    write(
        f"smallest-agent CLI{mode_tag}{model_tag} | session={current_session_id} | "
        f"type /help for commands\n"
    )

    while True:
        prompt = f"[{current_session_id[:8]}]> "
        try:
            line = await read_line(prompt)
        except EOFError:
            write("\nBye.\n")
            return 0
        except KeyboardInterrupt:
            write("\nInterrupted. Type /exit or /quit to exit.\n")
            continue

        stripped = line.strip()
        if not stripped:
            continue

        if stripped.startswith("/"):
            parts = stripped.split(maxsplit=1)
            cmd_head = parts[0].lower()
            cmd_arg = parts[1].strip() if len(parts) > 1 else ""
            if cmd_head == "/model":
                try:
                    if not cmd_arg:
                        profile_note = f" (profile={active_profile_name})" if active_profile_name else ""
                        write(f"Current model: {resolved_harness.config.openai_model}{profile_note}\n")
                        write(
                            format_models_list(
                                config_path=config_path,
                                current_profile_name=active_profile_name,
                            )
                            + "\n"
                        )
                        write("Usage: /model <name> | /model add\n")
                    elif cmd_arg.lower() == "add":
                        created = await run_add_profile_wizard(
                            cwd=cwd,
                            config_path=config_path,
                            activate=True,
                            input_reader=read_line,
                            secret_reader=secret_reader,
                            output_writer=write,
                        )
                        if created is not None:
                            if demo or harness is not None:
                                active_profile_name = created.name
                                write("模型配置已保存（当前使用预设/演示 Adapter）。\n")
                            else:
                                new_cfg, selected = load_config_for_profile(
                                    created.name,
                                    cwd=cwd,
                                    config_path=config_path,
                                )
                                resolved_harness.reload_config(new_cfg)
                                active_profile_name = selected.name
                                write(
                                    f"已切换并热重载模型：{selected.name} "
                                    f"(model={selected.model})。\n"
                                )
                                overrides = overridden_global_keys(cwd=cwd, config_path=config_path)
                                if overrides:
                                    write(
                                        "提示：当前会话已立即生效；下次启动若不加 `--profile`，"
                                        f"{format_override_notice(overrides)}\n"
                                    )
                    else:
                        _store, selected = set_active_model_profile(
                            cmd_arg,
                            config_path=config_path,
                        )
                        if demo or harness is not None:
                            active_profile_name = selected.name
                            write(
                                f"已激活配置 {selected.name} (model={selected.model}；"
                                "当前使用预设/演示 Adapter)。\n"
                            )
                        else:
                            new_cfg, selected = load_config_for_profile(
                                selected.name,
                                cwd=cwd,
                                config_path=config_path,
                            )
                            resolved_harness.reload_config(new_cfg)
                            active_profile_name = selected.name
                            write(
                                f"已切换并热重载模型：{selected.name} "
                                f"(model={selected.model})。\n"
                            )
                            overrides = overridden_global_keys(cwd=cwd, config_path=config_path)
                            if overrides:
                                write(
                                    "提示：当前会话已立即生效；下次启动若不加 `--profile`，"
                                    f"{format_override_notice(overrides)}\n"
                                )
                except Exception as exc:
                    default_code = (
                        "CONFIG_ERROR"
                        if isinstance(exc, (ValidationError, ValueError))
                        else "INTERNAL_ERROR"
                    )
                    write(
                        f"[error] {format_user_error(error_info_from_exception(exc, default_code=default_code))}\n"
                    )
                continue
            if cmd_head == "/config":
                try:
                    saved = await run_config_wizard(
                        cwd=cwd,
                        config_path=config_path,
                        onboarding=False,
                        input_reader=read_line,
                        secret_reader=secret_reader,
                        output_writer=write,
                    )
                    if saved:
                        if demo or harness is not None:
                            write("配置已保存到全局文件（当前使用预设/演示 Adapter）。\n")
                        else:
                            new_cfg = load_config(cwd=cwd, config_path=config_path)
                            resolved_harness.reload_config(new_cfg)
                            store = load_model_profiles(config_path=config_path)
                            if not overridden_global_keys(cwd=cwd, config_path=config_path):
                                active_profile_name = store.active_profile
                            else:
                                active_profile_name = None
                            write(f"配置已热重载并生效（model={new_cfg.openai_model}）。\n")
                except Exception as exc:
                    default_code = (
                        "CONFIG_ERROR"
                        if isinstance(exc, (ValidationError, ValueError))
                        else "INTERNAL_ERROR"
                    )
                    write(
                        f"[error] {format_user_error(error_info_from_exception(exc, default_code=default_code))}\n"
                    )
                continue
            try:
                current_session_id, should_exit = _handle_command(
                    stripped,
                    resolved_harness,
                    current_session_id,
                    write,
                )
            except Exception as exc:
                write(f"[error] {format_user_error(error_info_from_exception(exc))}\n")
                continue
            if should_exit:
                return 0
            continue

        try:
            stream = chat(resolved_harness, current_session_id, stripped)
            if on_stream is not None:
                on_stream(stream)
            await stream_cli_turn(stream, write, use_ansi=use_ansi)
        except Exception as exc:
            write(f"[error] {format_user_error(error_info_from_exception(exc))}\n")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="smallest-agent",
        description="Thin async CLI REPL for smallest-agent.",
    )
    parser.add_argument("--cwd", type=Path, default=None, help="Workspace directory path.")
    parser.add_argument("--session", default=None, help="Initial session ID to resume or create.")
    parser.add_argument("--title", default="", help="Optional title when creating a session.")
    parser.add_argument("--profile", default=None, help="Saved model profile name to use.")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run offline with the built-in scripted demo adapter (no API key required).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Sync CLI entry point."""
    args = _build_arg_parser().parse_args(argv)
    try:
        return asyncio.run(
            run_cli(
                cwd=args.cwd,
                profile=args.profile,
                session_id=args.session,
                title=args.title,
                demo=args.demo,
            )
        )
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        default_code = "CONFIG_ERROR" if isinstance(exc, (ValidationError, ValueError)) else "INTERNAL_ERROR"
        err = error_info_from_exception(exc, default_code=default_code)
        sys.stderr.write(f"[error] {format_user_error(err)}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
