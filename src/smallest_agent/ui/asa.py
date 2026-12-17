"""Unified `asa` command-line entrypoint routing to TUI, CLI, config, and models."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version as pkg_version
from pathlib import Path

from smallest_agent.config import (
    delete_model_profile,
    overridden_global_keys,
    set_active_model_profile,
)
from smallest_agent.ui._config_shared import format_override_notice
from smallest_agent.ui.cli import main as cli_main
from smallest_agent.ui.config_cli import (
    format_config_summary,
    format_models_list,
    run_add_profile_wizard,
    run_config_wizard,
)
from smallest_agent.ui.config_tui import ConfigApp
from smallest_agent.ui.tui import main as tui_main

_SUBCOMMANDS = frozenset({"tui", "cli", "config", "models"})


def _resolve_version() -> str:
    try:
        return pkg_version("smallest-agent")
    except PackageNotFoundError:
        return "0.1.0"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="asa",
        description="smallest-agent unified launcher (defaults to TUI).",
        epilog=(
            "Examples:\n"
            "  asa                    Start interactive Textual TUI\n"
            "  asa --profile deepseek Start TUI using a saved model profile\n"
            "  asa --demo             Start TUI offline with built-in demo adapter\n"
            "  asa cli                Start async CLI REPL\n"
            "  asa config             Open interactive configuration UI\n"
            "  asa models             List, add, switch, or remove model profiles"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"asa {_resolve_version()}",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="{tui,cli,config,models}")

    tui_parser = subparsers.add_parser(
        "tui",
        help="Start the Textual TUI (default command).",
    )
    tui_parser.add_argument("--cwd", type=Path, default=None, help="Workspace directory path.")
    tui_parser.add_argument(
        "--session",
        default=None,
        help="Initial session ID to resume or create.",
    )
    tui_parser.add_argument("--profile", default=None, help="Saved model profile name to use.")
    tui_parser.add_argument(
        "--demo",
        action="store_true",
        help="Run offline with the built-in scripted demo adapter (no API key required).",
    )

    cli_parser = subparsers.add_parser(
        "cli",
        help="Start the async CLI REPL.",
    )
    cli_parser.add_argument("--cwd", type=Path, default=None, help="Workspace directory path.")
    cli_parser.add_argument(
        "--session",
        default=None,
        help="Initial session ID to resume or create.",
    )
    cli_parser.add_argument("--title", default="", help="Optional title when creating a session.")
    cli_parser.add_argument("--profile", default=None, help="Saved model profile name to use.")
    cli_parser.add_argument(
        "--demo",
        action="store_true",
        help="Run offline with the built-in scripted demo adapter (no API key required).",
    )

    config_parser = subparsers.add_parser(
        "config",
        help="Configure API key, base URL, model, and context window settings.",
    )
    config_parser.add_argument("--cwd", type=Path, default=None, help="Workspace directory path.")
    config_parser.add_argument(
        "--cli",
        action="store_true",
        help="Force terminal wizard instead of Textual modal UI.",
    )
    config_parser.add_argument(
        "--show",
        action="store_true",
        help="Print effective configuration values (masked secrets) and sources.",
    )

    models_parser = subparsers.add_parser(
        "models",
        help="Manage saved multi-model profiles (list, use, add, remove).",
    )
    models_parser.add_argument("--cwd", type=Path, default=None, help="Workspace directory path.")
    models_sub = models_parser.add_subparsers(
        dest="models_action",
        metavar="{list,use,add,remove}",
    )

    list_parser = models_sub.add_parser("list", help="List saved model profiles.")
    list_parser.add_argument(
        "--cwd", type=Path, default=argparse.SUPPRESS, help="Workspace directory path."
    )

    use_parser = models_sub.add_parser("use", help="Activate a saved model profile.")
    use_parser.add_argument("name", help="Profile name to activate.")
    use_parser.add_argument(
        "--cwd", type=Path, default=argparse.SUPPRESS, help="Workspace directory path."
    )

    add_parser = models_sub.add_parser("add", help="Add or update a named model profile.")
    add_parser.add_argument(
        "--cwd", type=Path, default=argparse.SUPPRESS, help="Workspace directory path."
    )

    rm_parser = models_sub.add_parser(
        "remove",
        aliases=["rm"],
        help="Delete a saved model profile.",
    )
    rm_parser.add_argument("name", help="Profile name to remove.")
    rm_parser.add_argument(
        "--cwd", type=Path, default=argparse.SUPPRESS, help="Workspace directory path."
    )

    return parser


def parse_asa_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse `asa` CLI arguments, routing flag-only invocations to `tui`."""
    raw = list(sys.argv[1:] if argv is None else argv)
    parser = _build_parser()
    if raw:
        has_top_meta = any(arg in ("-h", "--help", "-V", "--version") for arg in raw)
        if not has_top_meta and raw[0].startswith("-") and raw[0] not in _SUBCOMMANDS:
            raw = ["tui", *raw]
    else:
        raw = ["tui"]
    return parser.parse_args(raw)


def _forward_tui_args(args: argparse.Namespace) -> list[str]:
    forwarded: list[str] = []
    if args.cwd is not None:
        forwarded.extend(["--cwd", str(args.cwd)])
    if args.session is not None:
        forwarded.extend(["--session", args.session])
    if getattr(args, "profile", None) is not None:
        forwarded.extend(["--profile", str(args.profile)])
    if args.demo:
        forwarded.append("--demo")
    return forwarded


def _forward_cli_args(args: argparse.Namespace) -> list[str]:
    forwarded = _forward_tui_args(args)
    if args.title:
        forwarded.extend(["--title", args.title])
    return forwarded


def _handle_models_command(args: argparse.Namespace) -> int:
    action = getattr(args, "models_action", None) or "list"
    cwd = getattr(args, "cwd", None)

    if action == "list":
        try:
            sys.stdout.write(format_models_list() + "\n")
        except ValueError as exc:
            sys.stderr.write(f"[error] {exc}\n")
            return 1
        return 0

    if action == "use":
        try:
            _store, selected = set_active_model_profile(args.name)
        except ValueError as exc:
            sys.stderr.write(f"[error] {exc}\n")
            return 1
        sys.stdout.write(f"已激活模型配置：{selected.name} (model={selected.model})。\n")
        overrides = overridden_global_keys(cwd=cwd)
        if overrides:
            sys.stdout.write(
                f"{format_override_notice(overrides)} 可使用 `asa --profile {selected.name}` 强制使用该配置。\n"
            )
        return 0

    if action == "add":
        try:
            created = asyncio.run(run_add_profile_wizard(cwd=cwd, activate=True))
        except KeyboardInterrupt:
            sys.stderr.write("\n已取消新增模型配置。\n")
            return 130
        return 0 if created is not None else 1

    if action in ("remove", "rm"):
        try:
            store = delete_model_profile(args.name)
        except ValueError as exc:
            sys.stderr.write(f"[error] {exc}\n")
            return 1
        sys.stdout.write(
            f"已删除模型配置：{args.name}（当前激活：{store.active_profile or '无'}）。\n"
        )
        return 0

    return 2


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch `asa` subcommands (`tui`, `cli`, `config`, `models`)."""
    args = parse_asa_args(argv)

    if args.command == "cli":
        return cli_main(_forward_cli_args(args))

    if args.command == "models":
        return _handle_models_command(args)

    if args.command == "config":
        if args.show:
            try:
                sys.stdout.write(format_config_summary(cwd=args.cwd) + "\n")
            except ValueError as exc:
                sys.stderr.write(f"[error] {exc}\n")
                return 1
            return 0
        is_interactive_tty = bool(sys.stdin.isatty() and sys.stdout.isatty())
        if args.cli or not is_interactive_tty:
            try:
                saved = asyncio.run(run_config_wizard(cwd=args.cwd, onboarding=False))
            except KeyboardInterrupt:
                sys.stderr.write("\n已取消配置。\n")
                return 130
            return 0 if saved else 1
        app = ConfigApp(cwd=args.cwd)
        result = app.run()
        if isinstance(result, int):
            return result
        return int(app.return_code or 0)

    try:
        tui_main(_forward_tui_args(args))
        return 0
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        return code if isinstance(code, int) else 1


if __name__ == "__main__":
    raise SystemExit(main())
