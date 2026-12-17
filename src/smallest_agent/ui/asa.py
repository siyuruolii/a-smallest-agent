"""Unified `asa` command-line entrypoint routing to TUI, CLI, and config setup."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version as pkg_version
from pathlib import Path

from smallest_agent.ui.cli import main as cli_main
from smallest_agent.ui.config_cli import format_config_summary, run_config_wizard
from smallest_agent.ui.config_tui import ConfigApp
from smallest_agent.ui.tui import main as tui_main

_SUBCOMMANDS = frozenset({"tui", "cli", "config"})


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
            "  asa --demo             Start TUI offline with built-in demo adapter\n"
            "  asa cli                Start async CLI REPL\n"
            "  asa config             Open interactive configuration UI\n"
            "  asa config --show      Show effective config and source precedence"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"asa {_resolve_version()}",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="{tui,cli,config}")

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
    if args.demo:
        forwarded.append("--demo")
    return forwarded


def _forward_cli_args(args: argparse.Namespace) -> list[str]:
    forwarded = _forward_tui_args(args)
    if args.title:
        forwarded.extend(["--title", args.title])
    return forwarded


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch `asa` subcommands (`tui`, `cli`, `config`)."""
    args = parse_asa_args(argv)

    if args.command == "cli":
        return cli_main(_forward_cli_args(args))

    if args.command == "config":
        if args.show:
            sys.stdout.write(format_config_summary(cwd=args.cwd) + "\n")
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
