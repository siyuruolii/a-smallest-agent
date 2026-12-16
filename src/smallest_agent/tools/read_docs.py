"""CWD-confined workspace document listing and paginated reading tools."""

from __future__ import annotations

import os
import re
from pathlib import Path

from pydantic import Field

from smallest_agent.tools.base import (
    AgentTool,
    ToolArgs,
    ToolExecutionError,
    ToolExecutionOutput,
    ToolPromptSpec,
)
from smallest_agent.types import ToolContext

_MAX_TOTAL_OUTPUT_CHARS = 8000
_LIST_MAX_BODY_CHARS = 6000
_CURSOR_PATTERN = re.compile(r"(\d+):(\d+)")

_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        ".smallest-agent",
        "__pycache__",
        ".pytest_cache",
    }
)
_ALLOWED_ENV_FILES: frozenset[str] = frozenset({".env.example"})


def _is_sensitive_env_name(name: str) -> bool:
    lowered = name.lower()
    if lowered in _ALLOWED_ENV_FILES:
        return False
    return lowered == ".env" or lowered.startswith(".env.")


def _is_blocked_relative_path(rel_path: Path) -> bool:
    for part in rel_path.parts:
        if part.lower() in _IGNORED_DIRS or _is_sensitive_env_name(part):
            return True
    return False


def _resolve_within_cwd(cwd: Path, raw_path: str, *, deny_hint: str) -> tuple[Path, Path]:
    """Resolve `raw_path` against `cwd` and reject any traversal or symlink escape."""
    cleaned = raw_path.strip()
    if not cleaned:
        raise ToolExecutionError(
            "INVALID_ARGUMENTS",
            "Path must not be empty.",
            hint=deny_hint,
        )
    if "\x00" in cleaned:
        raise ToolExecutionError(
            "ACCESS_DENIED",
            "Invalid null byte in path.",
            hint=deny_hint,
        )

    root = cwd.resolve()
    candidate = Path(cleaned)
    try:
        resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    except (OSError, ValueError) as exc:
        raise ToolExecutionError(
            "ACCESS_DENIED",
            f"Path '{cleaned}' cannot be resolved safely inside the workspace.",
            hint=deny_hint,
        ) from exc

    if not resolved.is_relative_to(root):
        raise ToolExecutionError(
            "ACCESS_DENIED",
            f"Access denied: '{cleaned}' resolves outside the workspace directory.",
            hint=deny_hint,
        )
    return root, resolved


def _parse_read_cursor(raw_cursor: str) -> tuple[int, int]:
    """Parse '<line>:<char_offset>' cursor into 1-based line and 0-based char offset."""
    cleaned = raw_cursor.strip()
    match = _CURSOR_PATTERN.fullmatch(cleaned)
    if match is None:
        raise ToolExecutionError(
            "INVALID_ARGUMENTS",
            f"Invalid cursor {raw_cursor!r}: expected '<line>:<char_offset>' (e.g. '1:0' or '43:0').",
            hint="Pass cursor as '<1-based line>:<0-based char_offset>', such as '1:0'.",
        )
    line_no = int(match.group(1))
    char_offset = int(match.group(2))
    if line_no < 1:
        raise ToolExecutionError(
            "INVALID_ARGUMENTS",
            f"Invalid cursor {raw_cursor!r}: line number must be >= 1.",
            hint="Cursor line numbers are 1-based; use '1:0' to start from the beginning.",
        )
    return line_no, char_offset


def _compute_remaining_chars(lines: list[str], next_line: int, next_offset: int) -> int:
    """Estimate remaining raw characters from `(next_line, next_offset)` to EOF."""
    total_lines = len(lines)
    if next_line > total_lines:
        return 0
    if next_offset > 0:
        first_rem = max(0, len(lines[next_line - 1]) - next_offset)
        tail_rem = sum(1 + len(lines[idx - 1]) for idx in range(next_line + 1, total_lines + 1))
        return first_rem + tail_rem
    return sum(1 + len(lines[idx - 1]) for idx in range(next_line, total_lines + 1))


class ListDocsArgs(ToolArgs):
    subdir: str = Field(
        default=".",
        description="Relative directory path under the workspace root to list (default '.').",
    )
    cursor: int = Field(
        default=0,
        ge=0,
        description="Zero-based file offset to start listing from (default 0).",
    )
    limit: int = Field(
        default=200,
        ge=1,
        le=500,
        description="Maximum number of files to return in this page (1 to 500, default 200).",
    )


class ListDocsTool(AgentTool[ListDocsArgs]):
    """List workspace files safely under ctx.cwd while skipping build/VCS metadata dirs."""

    name = "list_docs"
    read_only = True
    args_model = ListDocsArgs
    prompt_spec = ToolPromptSpec(
        summary="List readable files inside the workspace directory without exposing external paths.",
        when_to_use=[
            "Discovering available documentation, config, or source files before calling read_docs.",
            "Paginating large directory listings with cursor and limit.",
        ],
        when_not_to_use=[
            "Reading the actual contents of a file (use read_docs after locating the path).",
            "Listing directories outside the current workspace.",
        ],
        boundaries=[
            "Confined strictly to ctx.cwd; '..' traversal, outside paths, and symlink escapes fail with ACCESS_DENIED.",
            "Automatically skips .git, .venv, .smallest-agent, __pycache__, and .pytest_cache.",
            "Paginated by cursor (>= 0, default 0) and limit (1..500, default 200); truncated output includes next_cursor.",
        ],
        examples=[
            ("List all files from workspace root", {"subdir": "."}),
            ("List files under docs/", {"subdir": "docs"}),
            ("Continue listing from offset 200", {"subdir": ".", "cursor": 200, "limit": 200}),
        ],
    )

    async def execute(self, args: ListDocsArgs, ctx: ToolContext) -> ToolExecutionOutput:
        root, target_dir = _resolve_within_cwd(
            ctx.cwd,
            args.subdir,
            deny_hint="Pass a relative directory inside the workspace, such as '.' or 'docs'.",
        )
        rel_target = target_dir.relative_to(root)
        if rel_target != Path(".") and _is_blocked_relative_path(rel_target):
            raise ToolExecutionError(
                "ACCESS_DENIED",
                f"Access denied: '{rel_target.as_posix()}' is inside an ignored or sensitive path.",
                hint="Pass subdir='.' or a non-ignored workspace directory to list_docs.",
            )
        if not target_dir.exists():
            raise ToolExecutionError(
                "NOT_FOUND",
                f"Directory '{args.subdir}' does not exist in the workspace.",
                hint="Call list_docs with subdir='.' to inspect available top-level files and folders.",
            )
        if not target_dir.is_dir():
            raise ToolExecutionError(
                "INVALID_ARGUMENTS",
                f"Path '{args.subdir}' is a file, not a directory.",
                hint="Pass a directory path such as '.' to list_docs, or use read_docs to read the file.",
            )

        collected: list[str] = []
        for dirpath, dirnames, filenames in os.walk(target_dir, followlinks=False):
            current_dir = Path(dirpath)
            # Prune ignored/sensitive directories and escaping or blocked symlinks before descending.
            kept_dirs: list[str] = []
            for dname in sorted(dirnames):
                sub = current_dir / dname
                if _is_blocked_relative_path(sub.relative_to(root)):
                    continue
                try:
                    if sub.is_symlink():
                        resolved_sub = sub.resolve()
                        if not resolved_sub.is_relative_to(root) or _is_blocked_relative_path(
                            resolved_sub.relative_to(root)
                        ):
                            continue
                except (OSError, ValueError):
                    continue
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                fpath = current_dir / fname
                if _is_blocked_relative_path(fpath.relative_to(root)):
                    continue
                try:
                    resolved_file = fpath.resolve()
                except (OSError, ValueError):
                    continue
                if not resolved_file.is_relative_to(root) or _is_blocked_relative_path(
                    resolved_file.relative_to(root)
                ):
                    continue
                collected.append(fpath.relative_to(root).as_posix())

        collected.sort()
        total = len(collected)
        rel_subdir = target_dir.relative_to(root).as_posix()
        if total == 0:
            if args.cursor > 0:
                raise ToolExecutionError(
                    "INVALID_ARGUMENTS",
                    f"Cursor {args.cursor} is out of range for '{rel_subdir}' (0 files found).",
                    hint="Call list_docs with cursor=0.",
                )
            return ToolExecutionOutput(
                output=f"No files found under '{rel_subdir}'.",
                metadata={
                    "subdir": rel_subdir,
                    "count": 0,
                    "total": 0,
                    "truncated": False,
                    "next_cursor": None,
                },
            )

        if args.cursor >= total:
            raise ToolExecutionError(
                "INVALID_ARGUMENTS",
                f"Cursor {args.cursor} exceeds total files ({total}) under '{rel_subdir}'.",
                hint=f"Request cursor between 0 and {total - 1}.",
            )

        sample_footer = (
            f"[TRUNCATED: showing {total} of {total} files. "
            f"Call list_docs(subdir='{rel_subdir}', cursor={total}) to continue.]"
        )
        max_body_chars = min(
            _LIST_MAX_BODY_CHARS,
            max(100, _MAX_TOTAL_OUTPUT_CHARS - 1 - len(sample_footer) - 2),
        )

        page: list[str] = []
        used_chars = 0
        for item in collected[args.cursor : args.cursor + args.limit]:
            added = len(item) if not page else 1 + len(item)
            if page and used_chars + added > max_body_chars:
                break
            page.append(item)
            used_chars += added

        shown = len(page)
        next_offset = args.cursor + shown
        truncated = next_offset < total
        next_cursor = next_offset if truncated else None

        output_lines = list(page)
        if truncated:
            output_lines.append(
                f"[TRUNCATED: showing {shown} of {total} files. "
                f"Call list_docs(subdir='{rel_subdir}', cursor={next_cursor}) to continue.]"
            )

        return ToolExecutionOutput(
            output="\n".join(output_lines),
            metadata={
                "subdir": rel_subdir,
                "count": shown,
                "total": total,
                "truncated": truncated,
                "next_cursor": next_cursor,
            },
        )


class ReadDocsArgs(ToolArgs):
    path: str = Field(
        ...,
        min_length=1,
        description="Relative path to a workspace text/markdown file, e.g. 'README.md' or 'docs/design/tools.md'.",
    )
    start_line: int = Field(
        default=1,
        ge=1,
        description="1-based line number to start reading from (minimum 1; overridden when cursor is provided).",
    )
    max_lines: int = Field(
        default=120,
        ge=1,
        le=300,
        description="Maximum number of lines to return in this page (1 to 300).",
    )
    cursor: str | None = Field(
        default=None,
        description="Optional continuation cursor in '<line>:<char_offset>' format (1-based line, 0-based char offset, e.g. '43:0' or '1:5800'); overrides start_line.",
    )
    max_chars: int = Field(
        default=6000,
        ge=200,
        le=6000,
        description="Maximum formatted body character budget per page (200 to 6000, default 6000).",
    )


class ReadDocsTool(AgentTool[ReadDocsArgs]):
    """Read paginated lines from a CWD-confined workspace text file."""

    name = "read_docs"
    read_only = True
    args_model = ReadDocsArgs
    prompt_spec = ToolPromptSpec(
        summary="Read paginated line or character ranges from a text or Markdown file inside the workspace.",
        when_to_use=[
            "Inspecting README.md, docs/, or workspace text files with line-range or cursor pagination.",
            "Resuming a truncated read from the exact cursor returned in the truncation footer (including ultra-long single lines).",
        ],
        when_not_to_use=[
            "Guessing unknown file paths without calling list_docs first.",
            "Reading files outside the workspace or fetching general web knowledge (use search).",
        ],
        boundaries=[
            "Confined strictly to ctx.cwd (rejects '..', outside absolute paths, escaping symlinks, and .env/.git/.venv/.smallest-agent paths with ACCESS_DENIED; .env.example is allowed).",
            "Budgeted by both max_lines (1..300) and max_chars (200..6000, default 6000); missing files fail with NOT_FOUND.",
            "Pass cursor='<line>:<char_offset>' (1-based line, 0-based offset) to continue from a truncated result; cursor takes precedence over start_line.",
        ],
        examples=[
            ("Read top of README.md", {"path": "README.md", "start_line": 1, "max_lines": 120}),
            ("Continue reading with cursor", {"path": "docs/design/tools.md", "cursor": "43:0", "max_chars": 6000}),
        ],
    )

    async def execute(self, args: ReadDocsArgs, ctx: ToolContext) -> ToolExecutionOutput:
        root, target_file = _resolve_within_cwd(
            ctx.cwd,
            args.path,
            deny_hint="Pass a relative path inside the workspace. Call list_docs to discover valid file paths.",
        )
        rel_obj = target_file.relative_to(root)
        rel_path = rel_obj.as_posix()
        if _is_blocked_relative_path(rel_obj):
            raise ToolExecutionError(
                "ACCESS_DENIED",
                f"Access denied: '{rel_path}' is inside an ignored or sensitive path.",
                hint="Call list_docs to inspect readable workspace files (only .env.example is readable among .env* files).",
            )
        if not target_file.exists():
            raise ToolExecutionError(
                "NOT_FOUND",
                f"File '{args.path}' does not exist in the workspace.",
                hint=(
                    "Call list_docs first to see available paths. "
                    "Top-level references often include README.md, ASSIGNMENT.md, and docs/."
                ),
            )
        if target_file.is_dir():
            raise ToolExecutionError(
                "INVALID_ARGUMENTS",
                f"Path '{args.path}' is a directory, not a file.",
                hint=f"Call list_docs with subdir={args.path!r} to list files inside it.",
            )

        parsed_cursor: tuple[int, int] | None = None
        if args.cursor is not None:
            parsed_cursor = _parse_read_cursor(args.cursor)

        try:
            content = target_file.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ToolExecutionError(
                "EXECUTION_ERROR",
                f"File '{rel_path}' is not valid UTF-8 text.",
                hint="Only UTF-8 text and Markdown documents can be read with read_docs.",
            ) from exc
        except OSError as exc:
            raise ToolExecutionError(
                "EXECUTION_ERROR",
                f"Failed to read '{rel_path}': {exc}",
                hint="Verify the file is readable and try list_docs to inspect available documents.",
            ) from exc

        lines = content.splitlines()
        total_lines = len(lines)
        if total_lines == 0:
            if parsed_cursor is not None and parsed_cursor != (1, 0):
                raise ToolExecutionError(
                    "INVALID_ARGUMENTS",
                    f"Cursor {args.cursor!r} is out of range for empty file '{rel_path}' (0 lines).",
                    hint="Use cursor='1:0' or omit cursor when reading an empty file.",
                )
            return ToolExecutionOutput(
                output=f"File: {rel_path} (empty file, 0 lines)",
                metadata={
                    "doc_path": rel_path,
                    "start_line": 1,
                    "end_line": 0,
                    "total_lines": 0,
                    "truncated": False,
                    "returned_chars": 0,
                    "remaining_chars": 0,
                    "next_cursor": None,
                    "cursor": "1:0",
                },
            )

        if parsed_cursor is not None:
            start_line, start_offset = parsed_cursor
            if start_line > total_lines:
                raise ToolExecutionError(
                    "INVALID_ARGUMENTS",
                    f"Cursor line {start_line} exceeds total lines ({total_lines}) in '{rel_path}'.",
                    hint=f"Request cursor with line between 1 and {total_lines}, e.g. '1:0'.",
                )
            first_line_len = len(lines[start_line - 1])
            if (first_line_len == 0 and start_offset > 0) or (
                first_line_len > 0 and start_offset >= first_line_len
            ):
                if first_line_len == 0:
                    offset_hint = (
                        f"Line {start_line} in '{rel_path}' is empty; "
                        f"valid char_offset is 0 (cursor='{start_line}:0')."
                    )
                else:
                    next_hint = (
                        f", or '{start_line + 1}:0' for the next line."
                        if start_line < total_lines
                        else "."
                    )
                    offset_hint = (
                        f"Line {start_line} in '{rel_path}' has {first_line_len} chars; "
                        f"use char_offset between 0 and {first_line_len - 1}{next_hint}"
                    )
                raise ToolExecutionError(
                    "INVALID_ARGUMENTS",
                    (
                        f"Cursor char_offset {start_offset} is out of range for line {start_line} "
                        f"(length {first_line_len}) in '{rel_path}'."
                    ),
                    hint=offset_hint,
                )
        else:
            start_line = args.start_line
            start_offset = 0
            if start_line > total_lines:
                raise ToolExecutionError(
                    "INVALID_ARGUMENTS",
                    f"start_line={start_line} exceeds total lines ({total_lines}) in '{rel_path}'.",
                    hint=f"Request start_line between 1 and {total_lines}.",
                )

        effective_cursor = f"{start_line}:{start_offset}"

        # Reserve headroom for header + newlines + truncation footer so total output < 8000 chars.
        sample_header = f"File: {rel_path} (lines {total_lines}-{total_lines} of {total_lines})"
        sample_footer = (
            f"[TRUNCATED: returned lines {total_lines}..{total_lines} of {total_lines} "
            f"({args.max_chars} chars; ~{len(content)} chars remaining). "
            f"To continue reading, call read_docs(path='{rel_path}', cursor='{total_lines}:{len(content)}').]"
        )
        reserved_chars = len(sample_header) + len(sample_footer) + 4
        effective_budget = min(
            args.max_chars,
            max(64, _MAX_TOTAL_OUTPUT_CHARS - 1 - reserved_chars),
        )

        first_line = lines[start_line - 1]
        rem_first = first_line[start_offset:]
        first_prefix = (
            f"{start_line}: "
            if start_offset == 0
            else f"{start_line} (part @offset={start_offset}): "
        )

        numbered: list[str] = []
        truncated = False
        next_line = start_line
        next_offset = 0
        next_cursor: str | None = None

        if len(first_prefix) + len(rem_first) <= effective_budget:
            numbered.append(f"{first_prefix}{rem_first}")
            used_chars = len(numbered[0])
            end_line = start_line
            max_end_line = min(total_lines, start_line + args.max_lines - 1)
            for line_no in range(start_line + 1, max_end_line + 1):
                candidate = f"{line_no}: {lines[line_no - 1]}"
                added_len = 1 + len(candidate)
                if used_chars + added_len > effective_budget:
                    break
                numbered.append(candidate)
                used_chars += added_len
                end_line = line_no

            if end_line < total_lines:
                truncated = True
                next_line = end_line + 1
                next_offset = 0
                next_cursor = f"{next_line}:{next_offset}"
        else:
            part_prefix = f"{start_line} (part @offset={start_offset}): "
            avail = max(1, effective_budget - len(part_prefix))
            chunk = rem_first[:avail]
            numbered.append(f"{part_prefix}{chunk}")
            end_line = start_line
            consumed_end = start_offset + len(chunk)
            if consumed_end < len(first_line):
                truncated = True
                next_line = start_line
                next_offset = consumed_end
                next_cursor = f"{next_line}:{next_offset}"
            elif start_line < total_lines:
                truncated = True
                next_line = start_line + 1
                next_offset = 0
                next_cursor = f"{next_line}:{next_offset}"

        body = "\n".join(numbered)
        returned_chars = len(body)
        remaining_chars = (
            _compute_remaining_chars(lines, next_line, next_offset) if truncated else 0
        )

        header = f"File: {rel_path} (lines {start_line}-{end_line} of {total_lines})"
        parts = [header, body]
        if truncated and next_cursor is not None:
            parts.append(
                f"[TRUNCATED: returned lines {start_line}..{end_line} of {total_lines} "
                f"({returned_chars} chars; ~{remaining_chars} chars remaining). "
                f"To continue reading, call read_docs(path='{rel_path}', cursor='{next_cursor}').]"
            )

        return ToolExecutionOutput(
            output="\n".join(parts),
            metadata={
                "doc_path": rel_path,
                "start_line": start_line,
                "end_line": end_line,
                "total_lines": total_lines,
                "truncated": truncated,
                "returned_chars": returned_chars,
                "remaining_chars": remaining_chars,
                "next_cursor": next_cursor,
                "cursor": effective_cursor,
            },
        )
