"""Opt-in live LLM smoke test (skipped during default offline `uv run pytest`)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from smallest_agent.config import load_config
from smallest_agent.harness import AgentHarness
from smallest_agent.types import TurnEndEvent

_PLACEHOLDER_PREFIXES = ("sk-your-", "your-", "changeme", "placeholder")


def _live_marker_enabled(markexpr: str) -> bool:
    if not markexpr:
        return False
    if re.search(r"\bnot\s+live\b", markexpr):
        return False
    return bool(re.search(r"\blive\b", markexpr))


def _has_usable_api_key(api_key: str | None) -> bool:
    if not api_key:
        return False
    normalized = api_key.strip().lower()
    if not normalized:
        return False
    return not any(normalized.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)


@pytest.mark.live
async def test_live_harness_smoke(
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    """Verify real `AgentHarness.from_config()` completes a simple turn against a live LLM."""
    markexpr = str(getattr(request.config.option, "markexpr", "") or "")
    if not _live_marker_enabled(markexpr):
        pytest.skip("Live smoke tests require explicit `-m live` selection.")

    config = load_config()
    if not _has_usable_api_key(config.openai_api_key):
        pytest.skip("OPENAI_API_KEY is missing or still set to a placeholder value.")

    harness = AgentHarness.from_config(config, cwd=tmp_path)
    session_id = "live-smoke"
    result, events = await harness.run_turn(
        session_id,
        "Compute (17 * 23) + 5 using the calculator tool if helpful, then reply concisely with the final number.",
        session_title="Live Smoke",
    )

    assert result.status == "completed"
    assert result.steps_executed >= 1
    assert result.final_answer.strip() != ""
    assert any(
        isinstance(ev, TurnEndEvent) and ev.result.status == "completed"
        for ev in events
    )
    assert harness.get_chat_history(session_id)
    assert harness.read_traces(session_id)
