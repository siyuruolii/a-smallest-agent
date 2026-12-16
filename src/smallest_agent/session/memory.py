"""Lightweight deterministic memory extraction, keyword+recency recall, and deduplication."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from smallest_agent.types import MemoryEntry, ToolMessage, TurnResult, utc_now

if TYPE_CHECKING:
    from smallest_agent.session.store import SessionStore

_ASCII_TOKEN_RE = re.compile(r"[a-z0-9_./-]+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")

_ZH_MEMORY_CUES: tuple[str, ...] = (
    "记住",
    "偏好",
    "以后",
    "我是",
    "我叫",
    "习惯",
    "别忘了",
    "务必",
)
_EN_MEMORY_CUE_RE = re.compile(
    r"\b(?:remember\w*|prefer\w*|preference\w*|always|from now on|my name is|i am|i'm)\b",
    re.IGNORECASE,
)


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _truncate_memory(text: str, max_chars: int) -> str:
    cleaned = " ".join(text.strip().split())
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 3:
        return cleaned[:max_chars]
    return cleaned[: max_chars - 3] + "..."


def _tokenize(text: str) -> set[str]:
    lowered = text.lower()
    tokens: set[str] = set(_ASCII_TOKEN_RE.findall(lowered))
    for run in _CJK_RUN_RE.findall(lowered):
        if len(run) == 1:
            tokens.add(run)
        else:
            for idx in range(len(run) - 1):
                tokens.add(run[idx : idx + 2])
            for ch in run:
                tokens.add(ch)
    return tokens


def _has_user_memory_cue(user_input: str) -> bool:
    if any(cue in user_input for cue in _ZH_MEMORY_CUES):
        return True
    return bool(_EN_MEMORY_CUE_RE.search(user_input))


class LightweightMemoryManager:
    """Deterministic keyword+recency memory recall and rule-based turn extraction."""

    def __init__(self, *, top_k: int = 5, max_content_chars: int = 280) -> None:
        if top_k < 0:
            raise ValueError("top_k must be >= 0")
        if max_content_chars < 20:
            raise ValueError("max_content_chars must be >= 20")
        self.top_k = top_k
        self.max_content_chars = max_content_chars

    def recall(
        self,
        session_id: str,
        user_input: str,
        *,
        store: SessionStore,
    ) -> list[MemoryEntry]:
        """Load persisted `MemoryEntry` records and return top-k scored by overlap + recency."""
        if self.top_k == 0:
            return []

        raw_memories = [
            entry
            for entry in store.load_entries(session_id)
            if isinstance(entry, MemoryEntry)
        ]
        if not raw_memories:
            return []

        deduped: dict[str, tuple[int, MemoryEntry]] = {}
        for idx, entry in enumerate(raw_memories):
            norm = _normalize_text(entry.content)
            if not norm:
                continue
            deduped[norm] = (idx, entry)

        query_tokens = _tokenize(user_input)
        scored: list[tuple[tuple[int, float, int], MemoryEntry]] = []
        for idx, entry in deduped.values():
            mem_tokens = _tokenize(f"{entry.content} {entry.source}")
            overlap = len(query_tokens & mem_tokens) if query_tokens else 0
            scored.append(((overlap, entry.timestamp.timestamp(), idx), entry))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [entry for _, entry in scored[: self.top_k]]

    def record_turn(
        self,
        session_id: str,
        turn_result: TurnResult,
        *,
        user_input: str,
        store: SessionStore,
    ) -> list[MemoryEntry]:
        """Extract new durable facts/preferences and notable tool outcomes, deduplicated."""
        if turn_result.status in ("error", "interrupted"):
            return []

        existing = [
            entry
            for entry in store.load_entries(session_id)
            if isinstance(entry, MemoryEntry)
        ]
        seen = {_normalize_text(entry.content) for entry in existing}

        candidates: list[tuple[str, str]] = []
        cleaned_input = " ".join(user_input.strip().split())
        if cleaned_input and _has_user_memory_cue(cleaned_input):
            candidates.append((cleaned_input, "user_input"))

        for msg in turn_result.new_messages:
            if not isinstance(msg, ToolMessage) or not msg.ok:
                continue
            if msg.tool_name == "todo_add":
                todo_id = str(msg.metadata.get("todo_id", "")).strip()
                title = str(msg.metadata.get("title", "")).strip()
                if todo_id and title:
                    candidates.append((f"Created todo {todo_id}: {title}", "tool:todo_add"))
                elif msg.output.strip():
                    candidates.append((msg.output.strip(), "tool:todo_add"))
            elif msg.tool_name == "read_docs":
                doc_path = str(msg.metadata.get("doc_path", "")).strip()
                if doc_path:
                    start_line = msg.metadata.get("start_line")
                    end_line = msg.metadata.get("end_line")
                    if start_line is not None and end_line is not None:
                        fact = f"Inspected doc {doc_path} (lines {start_line}-{end_line})"
                    else:
                        fact = f"Inspected doc {doc_path}"
                    candidates.append((fact, "tool:read_docs"))

        new_entries: list[MemoryEntry] = []
        for raw_content, source in candidates:
            content = _truncate_memory(raw_content, self.max_content_chars)
            norm = _normalize_text(content)
            if not norm or norm in seen:
                continue
            seen.add(norm)
            new_entries.append(
                MemoryEntry(
                    content=content,
                    source=source,
                    timestamp=utc_now(),
                )
            )
        return new_entries
