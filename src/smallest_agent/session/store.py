"""Append-only multi-session JSONL persistence and type-filtered query helpers."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from smallest_agent.session.memory import (
    MEMORY_HEADER,
    format_memory_markdown_line,
    parse_memory_markdown,
)
from smallest_agent.types import (
    CompactionEntry,
    MemoryItem,
    Message,
    MessageEntry,
    SessionEntry,
    SessionHeaderEntry,
    new_id,
    validate_protocol_sequence,
)

_SESSION_ENTRY_ADAPTER: TypeAdapter[SessionEntry] = TypeAdapter(SessionEntry)


def _validate_session_id(session_id: str) -> str:
    stripped = session_id.strip()
    if (
        not stripped
        or stripped != session_id
        or stripped in (".", "..")
        or "/" in stripped
        or "\\" in stripped
        or ".." in stripped
    ):
        raise ValueError(f"Invalid session_id '{session_id}' for session storage.")
    return stripped


class PersistedSessionState(BaseModel, frozen=True):
    """Aggregated read-only snapshot of a session's `session.jsonl` and `todos.json`."""

    session_id: str
    header: SessionHeaderEntry | None = None
    entries: list[SessionEntry] = Field(default_factory=list)
    messages: list[MessageEntry] = Field(default_factory=list)
    compactions: list[CompactionEntry] = Field(default_factory=list)
    memories: list[MemoryItem] = Field(default_factory=list)
    todos: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def active_compaction(self) -> CompactionEntry | None:
        """Return the latest persisted `CompactionEntry`, if any."""
        return self.compactions[-1] if self.compactions else None


class SessionStore:
    """Append-only per-session `session.jsonl` store anchored under `cwd`."""

    def __init__(self, cwd: Path) -> None:
        self.cwd = Path(cwd).resolve()
        self.sessions_root = (self.cwd / ".smallest-agent" / "sessions").resolve()

    def session_path(self, session_id: str) -> Path:
        """Return the resolved `session.jsonl` path for `session_id`."""
        valid_id = _validate_session_id(session_id)
        session_dir = (self.sessions_root / valid_id).resolve()
        target = (session_dir / "session.jsonl").resolve()
        if not target.is_relative_to(self.sessions_root) or session_dir.parent != self.sessions_root:
            raise ValueError(f"Session path for '{session_id}' escapes session storage root.")
        return target

    def memory_path(self, session_id: str) -> Path:
        """Return the resolved `memory.md` path for `session_id`."""
        valid_id = _validate_session_id(session_id)
        session_dir = (self.sessions_root / valid_id).resolve()
        target = (session_dir / "memory.md").resolve()
        if not target.is_relative_to(self.sessions_root) or session_dir.parent != self.sessions_root:
            raise ValueError(f"Memory path for '{session_id}' escapes session storage root.")
        return target

    def load_memories(self, session_id: str) -> list[MemoryItem]:
        """Read and parse `<cwd>/.smallest-agent/sessions/<sid>/memory.md`."""
        path = self.memory_path(session_id)
        if not path.exists():
            return []
        try:
            raw = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return []
        return parse_memory_markdown(raw)

    def append_memories(self, session_id: str, items: Sequence[MemoryItem]) -> None:
        """Atomically append `MemoryItem` bullets to `memory.md` without overwriting user edits."""
        if not items:
            return
        path = self.memory_path(session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = ""
        if path.exists():
            existing = path.read_text(encoding="utf-8")
        new_block = "".join(format_memory_markdown_line(item) + "\n" for item in items)
        if not existing.strip():
            payload = f"{MEMORY_HEADER}\n\n{new_block}"
        else:
            separator = "" if existing.endswith("\n") else "\n"
            payload = f"{existing}{separator}{new_block}"

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=".memory-",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                tmp_file.write(payload)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, path)
        except Exception:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise

    def session_exists(self, session_id: str) -> bool:
        """Return True if `session.jsonl` already exists and is non-empty."""
        path = self.session_path(session_id)
        return path.exists() and path.stat().st_size > 0

    def create_session(
        self,
        title: str = "",
        session_id: str | None = None,
        system_prompt: str = "",
        context_window_tokens: int | None = None,
    ) -> SessionHeaderEntry:
        """Create a new session with an initial `SessionHeaderEntry`."""
        sid = new_id() if session_id is None else _validate_session_id(session_id)
        if self.session_exists(sid):
            raise FileExistsError(f"Session '{sid}' already exists.")
        header = SessionHeaderEntry(
            session_id=sid,
            title=title,
            system_prompt=system_prompt,
            context_window_tokens=context_window_tokens,
        )
        self.append_entry(sid, header)
        return header

    def ensure_session_entries(
        self,
        session_id: str,
        title: str = "",
        system_prompt: str = "",
        context_window_tokens: int | None = None,
    ) -> tuple[SessionHeaderEntry, list[SessionEntry]]:
        """Return `(header, entries)` for `session_id`, initializing `session.jsonl` if missing."""
        sid = _validate_session_id(session_id)
        entries = self.load_entries(sid)
        for entry in entries:
            if isinstance(entry, SessionHeaderEntry):
                return entry, entries
        header = SessionHeaderEntry(
            session_id=sid,
            title=title,
            system_prompt=system_prompt,
            context_window_tokens=context_window_tokens,
        )
        self.append_entry(sid, header)
        entries.append(header)
        return header, entries

    def ensure_session(
        self,
        session_id: str,
        title: str = "",
        system_prompt: str = "",
        context_window_tokens: int | None = None,
    ) -> SessionHeaderEntry:
        """Return the existing `SessionHeaderEntry`, or initialize the session if missing."""
        header, _ = self.ensure_session_entries(
            session_id,
            title=title,
            system_prompt=system_prompt,
            context_window_tokens=context_window_tokens,
        )
        return header

    def load_todos_snapshot(self, session_id: str) -> list[dict[str, Any]]:
        """Read `<cwd>/.smallest-agent/sessions/<sid>/todos.json` via stdlib `json`."""
        todos_file = self.session_path(session_id).parent / "todos.json"
        if not todos_file.exists():
            return []
        try:
            raw = todos_file.read_text(encoding="utf-8").strip()
            if not raw:
                return []
            data = json.loads(raw)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return []
        if isinstance(data, dict):
            items = data.get("items", [])
        elif isinstance(data, list):
            items = data
        else:
            return []
        if not isinstance(items, list):
            return []
        return [dict(item) for item in items if isinstance(item, dict)]

    def load_session_state(self, session_id: str) -> PersistedSessionState:
        """Aggregate `session.jsonl` entries and read-only `todos.json` for `session_id`."""
        valid_id = _validate_session_id(session_id)
        entries = self.load_entries(valid_id)
        header: SessionHeaderEntry | None = None
        messages: list[MessageEntry] = []
        compactions: list[CompactionEntry] = []
        for entry in entries:
            if isinstance(entry, SessionHeaderEntry) and header is None:
                header = entry
            elif isinstance(entry, MessageEntry):
                messages.append(entry)
            elif isinstance(entry, CompactionEntry):
                compactions.append(entry)
        memories = self.load_memories(valid_id)
        todos = self.load_todos_snapshot(valid_id)
        return PersistedSessionState(
            session_id=valid_id,
            header=header,
            entries=entries,
            messages=messages,
            compactions=compactions,
            memories=memories,
            todos=todos,
        )

    def list_sessions(self) -> list[SessionHeaderEntry]:
        """List all persisted sessions sorted from newest to oldest."""
        if not self.sessions_root.exists():
            return []
        headers: list[SessionHeaderEntry] = []
        for child in self.sessions_root.iterdir():
            if not child.is_dir():
                continue
            session_file = child / "session.jsonl"
            if not session_file.exists():
                continue
            header = self._read_header_from_file(session_file)
            if header is not None:
                headers.append(header)
        headers.sort(key=lambda h: (h.created_at, h.session_id), reverse=True)
        return headers

    def _read_header_from_file(self, path: Path) -> SessionHeaderEntry | None:
        try:
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    raw = line.strip()
                    if not raw:
                        continue
                    try:
                        entry = _SESSION_ENTRY_ADAPTER.validate_json(raw)
                    except (ValidationError, ValueError):
                        continue
                    if isinstance(entry, SessionHeaderEntry):
                        return entry
        except (OSError, UnicodeDecodeError):
            return None
        return None

    def _read_entries_file(self, path: Path) -> list[SessionEntry]:
        entries: list[SessionEntry] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    entries.append(_SESSION_ENTRY_ADAPTER.validate_json(raw))
                except (ValidationError, ValueError):
                    continue
        return entries

    def load_entries(self, session_id: str) -> list[SessionEntry]:
        """Load all `SessionEntry` records for `session_id` in append order."""
        path = self.session_path(session_id)
        if not path.exists():
            return []
        return self._read_entries_file(path)

    def append_entry(self, session_id: str, entry: SessionEntry) -> None:
        """Append a single `SessionEntry` to `session.jsonl` and flush immediately."""
        self.append_entries(session_id, [entry])

    def append_entries(self, session_id: str, entries: Sequence[SessionEntry]) -> None:
        """Atomically append a batch of `SessionEntry` records and flush immediately."""
        if not entries:
            return
        path = self.session_path(session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = "".join(entry.model_dump_json() + "\n" for entry in entries)
        with path.open("a", encoding="utf-8") as f:
            f.write(payload)
            f.flush()

    def get_chat_history(
        self,
        session_id: str,
        *,
        include_compaction: bool = False,
    ) -> list[MessageEntry | CompactionEntry]:
        """Return UI-safe chat history (`user` / `assistant` messages and optional compaction markers)."""
        items: list[MessageEntry | CompactionEntry] = []
        for entry in self.load_entries(session_id):
            if isinstance(entry, MessageEntry) and entry.message.role in ("user", "assistant"):
                items.append(entry)
            elif include_compaction and isinstance(entry, CompactionEntry):
                items.append(entry)
        return items

    def rebuild_messages(self, session_id: str) -> list[Message]:
        """Reconstruct a protocol-validated `Message` sequence from persisted `MessageEntry` records."""
        messages: list[Message] = [
            entry.message
            for entry in self.load_entries(session_id)
            if isinstance(entry, MessageEntry)
        ]
        validate_protocol_sequence(messages)
        return messages
