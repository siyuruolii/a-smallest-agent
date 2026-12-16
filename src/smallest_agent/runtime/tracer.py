"""Append-only runtime trace collector and JSONL persistence."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from smallest_agent.types import (
    AgentEvent,
    TextDeltaEvent,
    ThinkingDeltaEvent,
    ToolCallDeltaEvent,
    new_id,
    utc_now,
)

DELTA_EVENT_TYPES = frozenset({"thinking_delta", "text_delta", "tool_call_delta"})


def _resolve_trace_path(cwd: Path, session_id: str) -> Path:
    stripped = session_id.strip()
    if (
        not stripped
        or stripped != session_id
        or stripped in (".", "..")
        or "/" in stripped
        or "\\" in stripped
        or ".." in stripped
    ):
        raise ValueError(f"Invalid session_id '{session_id}' for trace storage.")
    sessions_root = (cwd / ".smallest-agent" / "sessions").resolve()
    session_dir = (sessions_root / stripped).resolve()
    target = (session_dir / "traces.jsonl").resolve()
    if not target.is_relative_to(sessions_root) or session_dir.parent != sessions_root:
        raise ValueError(f"Session path for '{session_id}' escapes session storage root.")
    return target


class TraceRecord(BaseModel, frozen=True):
    """Structured diagnostic record persisted in `traces.jsonl`."""

    record_id: str = Field(default_factory=new_id)
    timestamp: datetime = Field(default_factory=utc_now)
    session_id: str
    turn_id: str
    step: int = 0
    event_type: str
    event: AgentEvent


class Tracer:
    """Append-only per-session JSONL tracer flushing every written record."""

    def __init__(self, cwd: Path, *, trace_deltas: bool = False) -> None:
        self.cwd = Path(cwd).resolve()
        self.trace_deltas = trace_deltas

    def trace_path(self, session_id: str) -> Path:
        """Return the resolved `traces.jsonl` path for `session_id`."""
        return _resolve_trace_path(self.cwd, session_id)

    def record(self, session_id: str, event: AgentEvent) -> TraceRecord | None:
        """Persist an `AgentEvent` to `traces.jsonl` unless it is an untraced delta."""
        if not self.trace_deltas and isinstance(
            event,
            (ThinkingDeltaEvent, TextDeltaEvent, ToolCallDeltaEvent),
        ):
            return None

        path = self.trace_path(session_id)
        entry = TraceRecord(
            record_id=event.event_id,
            timestamp=event.timestamp,
            session_id=session_id,
            turn_id=event.turn_id,
            step=event.step,
            event_type=event.type,
            event=event,
        )
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(entry.model_dump_json() + "\n")
                f.flush()
        except OSError:
            return None
        return entry

    def read_traces(self, session_id: str) -> list[TraceRecord]:
        """Read all persisted trace records for `session_id` in append order."""
        path = self.trace_path(session_id)
        try:
            if not path.exists():
                return []
            records: list[TraceRecord] = []
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    raw = line.strip()
                    if not raw:
                        continue
                    try:
                        records.append(TraceRecord.model_validate_json(raw))
                    except (ValidationError, ValueError):
                        continue
            return records
        except (OSError, UnicodeDecodeError):
            return []
