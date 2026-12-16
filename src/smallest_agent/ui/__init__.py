"""Thin async CLI and native async Textual TUI adapters for smallest_agent."""

from smallest_agent.ui.cli import build_harness, main as cli_main, run_cli
from smallest_agent.ui.tui import SmallestAgentApp, main as tui_main

__all__ = [
    "SmallestAgentApp",
    "build_harness",
    "cli_main",
    "run_cli",
    "tui_main",
]
