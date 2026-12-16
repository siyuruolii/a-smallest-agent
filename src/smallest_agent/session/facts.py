"""Deterministic extraction of file paths, URLs, tool anchors, and todo evolutions."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from smallest_agent.types import (
    AssistantMessage,
    DeterministicFacts,
    MessageEntry,
    UserMessage,
)

_TODO_MUTATING_TOOLS = frozenset({"todo_add", "todo_complete", "todo_delete"})

_URL_RE = re.compile(r"https?://[^\s<>\"'`\)\]]+")
_SLASH_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_:@/\\-])(?:\./)?(?:[A-Za-z_.][A-Za-z0-9_.-]*/)+[A-Za-z0-9_.-]+(?![A-Za-z0-9_.-])"
)
_BARE_FILE_RE = re.compile(
    r"(?<![A-Za-z0-9_./\\-])(?:\.?[A-Za-z0-9_-]+\.(?:py|md|markdown|json|jsonl|toml|ya?ml|txt|ts|tsx|js|jsx|css|html|sh|ps1|cfg|ini|env\.example))(?![A-Za-z0-9_./\\-])"
)
_TODO_REF_RE = re.compile(r"^(?P<id>\S+)\s+\[(?P<states>[^\]]+)\](?::\s*(?P<title>.*))?$")


def _collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def _truncate_text(text: str, limit: int) -> str:
    cleaned = _collapse_whitespace(text)
    if len(cleaned) <= limit:
        return cleaned
    if limit <= 3:
        return cleaned[:limit]
    return cleaned[: limit - 3] + "..."


def _dedupe_append(target: list[str], seen: set[str], value: str) -> None:
    cleaned = value.strip()
    if cleaned and cleaned not in seen:
        seen.add(cleaned)
        target.append(cleaned)


def _extract_paths_and_urls_from_text(text: str, out: list[str], seen: set[str]) -> None:
    if not text:
        return

    def _mask_url(match: re.Match[str]) -> str:
        raw_url = match.group(0).rstrip(".,;:!?")
        _dedupe_append(out, seen, raw_url)
        return " " * len(match.group(0))

    masked = _URL_RE.sub(_mask_url, text)
    for match in _SLASH_PATH_RE.finditer(masked):
        candidate = match.group(0).rstrip(".,;:!?")
        if any(ch.isalpha() for ch in candidate):
            _dedupe_append(out, seen, candidate)
    for match in _BARE_FILE_RE.finditer(masked):
        candidate = match.group(0).rstrip(".,;:!?")
        _dedupe_append(out, seen, candidate)


def _extract_todo_title_from_output(output: str) -> str:
    # Matches patterns like "Completed todo todo_1: Title" or "Deleted todo todo_1: Title"
    if ":" in output:
        prefix, rest = output.split(":", 1)
        if "todo" in prefix.lower():
            return rest.strip()
    return ""


def extract_deterministic_facts(
    prior_facts: DeterministicFacts | None,
    compacted_entries: Sequence[MessageEntry],
    current_todos: Sequence[Mapping[str, Any]] = (),
) -> DeterministicFacts:
    """Losslessly extract deterministic paths, tool anchors, and todo evolutions from compacted entries."""
    base = prior_facts or DeterministicFacts()

    files_read: list[str] = list(base.files_read)
    files_seen: set[str] = set(files_read)

    dirs_listed: list[str] = list(base.dirs_listed)
    dirs_seen: set[str] = set(dirs_listed)

    tool_facts: list[str] = list(base.tool_facts)
    tool_facts_seen: set[str] = set(tool_facts)

    referenced_paths: list[str] = list(base.referenced_paths)
    paths_seen: set[str] = set(referenced_paths)

    todo_order: list[str] = []
    todo_titles: dict[str, str] = {}
    todo_states: dict[str, list[str]] = {}

    def _ensure_todo(tid: str) -> None:
        if tid not in todo_states:
            todo_order.append(tid)
            todo_states[tid] = []
            todo_titles[tid] = ""

    def _record_todo_state(tid: str, state: str, title: str = "") -> None:
        if not tid:
            return
        _ensure_todo(tid)
        if title and not todo_titles[tid]:
            todo_titles[tid] = title
        states = todo_states[tid]
        if state and (not states or states[-1] != state):
            states.append(state)

    for raw_ref in base.todo_refs:
        match = _TODO_REF_RE.match(raw_ref.strip())
        if match:
            tid = match.group("id")
            title = (match.group("title") or "").strip()
            _ensure_todo(tid)
            if title:
                todo_titles[tid] = title
            for st in match.group("states").split("->"):
                cleaned_st = st.strip()
                if cleaned_st:
                    _record_todo_state(tid, cleaned_st)

    call_args_by_id: dict[str, dict[str, Any]] = {}

    for entry in compacted_entries:
        msg = entry.message
        if isinstance(msg, UserMessage):
            _extract_paths_and_urls_from_text(msg.content, referenced_paths, paths_seen)
            continue

        if isinstance(msg, AssistantMessage):
            _extract_paths_and_urls_from_text(msg.content, referenced_paths, paths_seen)
            for tc in msg.tool_calls:
                args = tc.arguments or {}
                call_args_by_id[tc.id] = args
                for val in args.values():
                    if isinstance(val, str):
                        _extract_paths_and_urls_from_text(val, referenced_paths, paths_seen)
            continue

        # ToolMessage
        _extract_paths_and_urls_from_text(msg.output, referenced_paths, paths_seen)
        meta = msg.metadata
        call_args = call_args_by_id.get(msg.tool_call_id, {})

        if not msg.ok:
            continue

        if msg.tool_name == "read_docs":
            doc_path = meta.get("doc_path") or call_args.get("path")
            if isinstance(doc_path, str) and doc_path:
                _dedupe_append(referenced_paths, paths_seen, doc_path)
                total_lines = meta.get("total_lines")
                start_line = meta.get("start_line")
                end_line = meta.get("end_line")
                next_cursor = meta.get("next_cursor")
                if total_lines == 0:
                    fact = f"{doc_path} (empty)"
                elif start_line is not None and end_line is not None:
                    range_part = f"lines {start_line}-{end_line}"
                    if total_lines is not None:
                        range_part += f" of {total_lines}"
                    if next_cursor:
                        range_part += f", next_cursor={next_cursor}"
                    fact = f"{doc_path} ({range_part})"
                else:
                    fact = doc_path
                _dedupe_append(files_read, files_seen, fact)
            continue

        if msg.tool_name == "list_docs":
            subdir = meta.get("subdir")
            if not isinstance(subdir, str) or not subdir:
                raw_sub = call_args.get("subdir")
                subdir = raw_sub if isinstance(raw_sub, str) and raw_sub else "."
            dir_label = subdir if subdir == "." or subdir.endswith("/") else f"{subdir}/"
            if meta.get("next_cursor") is not None:
                dir_label = f"{dir_label} (next_cursor={meta['next_cursor']})"
            _dedupe_append(dirs_listed, dirs_seen, dir_label)
            continue

        if msg.tool_name == "todo_add":
            tid = str(meta.get("todo_id") or "")
            title = str(meta.get("title") or call_args.get("title") or "")
            status = str(meta.get("status") or "open")
            _record_todo_state(tid, status, title)
            continue

        if msg.tool_name == "todo_complete":
            tid = str(meta.get("todo_id") or call_args.get("todo_id") or "")
            title = str(meta.get("title") or _extract_todo_title_from_output(msg.output))
            _record_todo_state(tid, str(meta.get("status") or "done"), title)
            continue

        if msg.tool_name == "todo_delete":
            tid = str(meta.get("todo_id") or call_args.get("todo_id") or "")
            title = str(meta.get("title") or _extract_todo_title_from_output(msg.output))
            _record_todo_state(tid, "deleted", title)
            continue

        if msg.tool_name == "todo_list":
            continue

        if msg.tool_name == "calculator":
            expr = meta.get("expression") or call_args.get("expression")
            val = meta.get("value", msg.output)
            if expr is not None:
                _dedupe_append(tool_facts, tool_facts_seen, f"calculator: {expr} = {val}")
            elif msg.output:
                _dedupe_append(tool_facts, tool_facts_seen, f"calculator: {msg.output}")
            continue

        if msg.tool_name == "weather":
            city = meta.get("city") or call_args.get("city")
            day = meta.get("day") or call_args.get("day") or "today"
            cond = meta.get("condition")
            low = meta.get("temp_low_c")
            high = meta.get("temp_high_c")
            if city and cond:
                temp_part = f", {low}°C–{high}°C" if low is not None and high is not None else ""
                _dedupe_append(
                    tool_facts, tool_facts_seen, f"weather: {city} ({day}): {cond}{temp_part}"
                )
            elif msg.output:
                _dedupe_append(tool_facts, tool_facts_seen, f"weather: {msg.output}")
            continue

        if msg.tool_name == "search":
            query = meta.get("query") or call_args.get("query")
            doc_ids = meta.get("doc_ids")
            if query is not None:
                ids_str = ", ".join(str(d) for d in doc_ids) if doc_ids else "none"
                _dedupe_append(tool_facts, tool_facts_seen, f"search: {query} -> [{ids_str}]")
            elif msg.output:
                _dedupe_append(tool_facts, tool_facts_seen, f"search: {_truncate_text(msg.output, 120)}")
            continue

        if msg.output:
            _dedupe_append(
                tool_facts, tool_facts_seen, f"{msg.tool_name}: {_truncate_text(msg.output, 120)}"
            )

    for item in current_todos:
        tid = str(item.get("id") or "").strip()
        if not tid or tid not in todo_states:
            continue
        cur_status = str(item.get("status") or "").strip()
        cur_title = str(item.get("title") or "").strip()
        if todo_states[tid] and todo_states[tid][-1] == "deleted":
            continue
        _record_todo_state(tid, cur_status, cur_title)

    todo_refs: list[str] = []
    for tid in todo_order:
        states = todo_states[tid]
        state_str = " -> ".join(states) if states else "unknown"
        title = todo_titles[tid]
        todo_refs.append(f"{tid} [{state_str}]: {title}" if title else f"{tid} [{state_str}]")

    return DeterministicFacts(
        files_read=files_read,
        dirs_listed=dirs_listed,
        todo_refs=todo_refs,
        tool_facts=tool_facts,
        referenced_paths=referenced_paths,
    )
