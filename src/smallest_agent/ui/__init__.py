"""Thin async CLI, Textual TUI, and `asa` launcher adapters for smallest_agent."""

from smallest_agent.ui.asa import main as asa_main
from smallest_agent.ui.cli import build_harness, main as cli_main, run_cli
from smallest_agent.ui.tui import SmallestAgentApp, main as tui_main

__all__ = [
    "SmallestAgentApp",
    "asa_main",
    "build_harness",
    "cli_main",
    "run_cli",
    "tui_main",
]
