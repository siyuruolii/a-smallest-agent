"""CWD-confined workspace document listing and paginated reading tools."""

from __future__ import annotations

import os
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


class ListDocsArgs(ToolArgs):
    subdir: str = Field(
        default=".",
        description="Relative directory path under the workspace root to list (default '.').",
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
        ],
        when_not_to_use=[
            "Reading the actual contents of a file (use read_docs after locating the path).",
            "Listing directories outside the current workspace.",
        ],
        boundaries=[
            "Confined strictly to ctx.cwd; '..' traversal, outside paths, and symlink escapes fail with ACCESS_DENIED.",
            "Automatically skips .git, .venv, .smallest-agent, __pycache__, and .pytest_cache.",
        ],
        examples=[
            ("List all files from workspace root", {"subdir": "."}),
            ("List files under docs/", {"subdir": "docs"}),
        ],
    )

    async def execute(self, args: ListDocsArgs, ctx: ToolContext) -> ToolExecutionOutput:
        root, target_dir = _resolve_within_cwd(
            ctx.cwd,
            args.subdir,
            deny_hint="Pass a relative directory inside the workspace, such as '.' or 'docs'.",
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
            # Prune ignored directories and symlinks escaping the workspace before descending.
            kept_dirs: list[str] = []
            for dname in sorted(dirnames):
                if dname in _IGNORED_DIRS:
                    continue
                sub = current_dir / dname
                try:
                    if sub.is_symlink() and not sub.resolve().is_relative_to(root):
                        continue
                except (OSError, ValueError):
                    continue
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                if _is_sensitive_env_name(fname):
                    continue
                fpath = current_dir / fname
                try:
                    resolved_file = fpath.resolve()
                except (OSError, ValueError):
                    continue
                if not resolved_file.is_relative_to(root):
                    continue
                collected.append(fpath.relative_to(root).as_posix())

        collected.sort()
        rel_subdir = target_dir.relative_to(root).as_posix()
        if not collected:
            return ToolExecutionOutput(
                output=f"No files found under '{rel_subdir}'.",
                metadata={"subdir": rel_subdir, "count": 0},
            )

        return ToolExecutionOutput(
            output="\n".join(collected),
            metadata={"subdir": rel_subdir, "count": len(collected)},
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
        description="1-based line number to start reading from (minimum 1).",
    )
    max_lines: int = Field(
        default=120,
        ge=1,
        le=300,
        description="Maximum number of lines to return in this page (1 to 300).",
    )


class ReadDocsTool(AgentTool[ReadDocsArgs]):
    """Read paginated lines from a CWD-confined workspace text file."""

    name = "read_docs"
    read_only = True
    args_model = ReadDocsArgs
    prompt_spec = ToolPromptSpec(
        summary="Read paginated line ranges from a text or Markdown file inside the workspace.",
        when_to_use=[
            "Inspecting README.md, docs/, or workspace text files with explicit line-range pagination.",
        ],
        when_not_to_use=[
            "Guessing unknown file paths without calling list_docs first.",
            "Reading files outside the workspace or fetching general web knowledge (use search).",
        ],
        boundaries=[
            "Confined strictly to ctx.cwd (rejects '..', outside absolute paths, escaping symlinks, and .env/.git/.venv/.smallest-agent paths with ACCESS_DENIED; .env.example is allowed).",
            "Paginated by start_line (>= 1) and max_lines (1..300); missing files fail with NOT_FOUND.",
        ],
        examples=[
            ("Read top of README.md", {"path": "README.md", "start_line": 1, "max_lines": 120}),
            ("Read next page of design doc", {"path": "docs/design/tools.md", "start_line": 121, "max_lines": 120}),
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
            return ToolExecutionOutput(
                output=f"File: {rel_path} (empty file, 0 lines)",
                metadata={
                    "doc_path": rel_path,
                    "start_line": 1,
                    "end_line": 0,
                    "total_lines": 0,
                    "truncated": False,
                },
            )

        if args.start_line > total_lines:
            raise ToolExecutionError(
                "INVALID_ARGUMENTS",
                f"start_line={args.start_line} exceeds total lines ({total_lines}) in '{rel_path}'.",
                hint=f"Request start_line between 1 and {total_lines}.",
            )

        start_idx = args.start_line - 1
        end_idx = min(total_lines, start_idx + args.max_lines)
        truncated = end_idx < total_lines

        numbered = [f"{idx}: {lines[idx - 1]}" for idx in range(args.start_line, end_idx + 1)]
        header = f"File: {rel_path} (lines {args.start_line}-{end_idx} of {total_lines})"
        parts = [header, *numbered]
        if truncated:
            parts.append(
                f"... [truncated; call read_docs with path={rel_path!r}, "
                f"start_line={end_idx + 1}, max_lines={args.max_lines} to continue]"
            )

        return ToolExecutionOutput(
            output="\n".join(parts),
            metadata={
                "doc_path": rel_path,
                "start_line": args.start_line,
                "end_line": end_idx,
                "total_lines": total_lines,
                "truncated": truncated,
            },
        )
