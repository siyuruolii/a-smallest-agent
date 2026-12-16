"""Session- and CWD-isolated atomic todo_* CRUD tools."""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path
from typing import Literal
from weakref import WeakKeyDictionary

from pydantic import BaseModel, Field

from smallest_agent.tools.base import (
    AgentTool,
    ToolArgs,
    ToolExecutionError,
    ToolExecutionOutput,
    ToolPromptSpec,
)
from smallest_agent.types import ToolContext, utc_now

_PATH_LOCKS_BY_LOOP: WeakKeyDictionary[asyncio.AbstractEventLoop, dict[Path, asyncio.Lock]] = (
    WeakKeyDictionary()
)


class _TodoItem(BaseModel):
    id: str
    title: str
    status: Literal["open", "done"] = "open"
    created_at: str
    completed_at: str | None = None


class _TodoStoreData(BaseModel):
    next_seq: int = 1
    items: list[_TodoItem] = Field(default_factory=list)


def _get_path_lock(path: Path) -> asyncio.Lock:
    """Return a per-path asyncio.Lock scoped to the active running event loop."""
    loop = asyncio.get_running_loop()
    loop_locks = _PATH_LOCKS_BY_LOOP.get(loop)
    if loop_locks is None:
        loop_locks = {}
        _PATH_LOCKS_BY_LOOP[loop] = loop_locks
    resolved = path.resolve()
    lock = loop_locks.get(resolved)
    if lock is None:
        lock = asyncio.Lock()
        loop_locks[resolved] = lock
    return lock


def _todos_file_path(ctx: ToolContext) -> Path:
    raw_session_id = ctx.session_id
    session_id = raw_session_id.strip()
    if (
        not session_id
        or session_id != raw_session_id
        or session_id in (".", "..")
        or "/" in session_id
        or "\\" in session_id
        or ".." in session_id
        or "\x00" in session_id
    ):
        raise ToolExecutionError(
            "INVALID_ARGUMENTS",
            f"Invalid session_id '{ctx.session_id}' for todo storage.",
            hint="Use a valid alphanumeric or slug session_id without path separators.",
        )
    sessions_root = (ctx.cwd / ".smallest-agent" / "sessions").resolve()
    session_dir = (sessions_root / session_id).resolve()
    target = (session_dir / "todos.json").resolve()
    if not target.is_relative_to(sessions_root) or session_dir.parent != sessions_root:
        raise ToolExecutionError(
            "ACCESS_DENIED",
            f"Session path for '{session_id}' escapes session storage root.",
            hint="Use a valid session_id inside the workspace.",
        )
    return target


def _load_store(path: Path) -> _TodoStoreData:
    if not path.exists():
        return _TodoStoreData()
    try:
        raw = path.read_text(encoding="utf-8")
        if not raw.strip():
            return _TodoStoreData()
        return _TodoStoreData.model_validate_json(raw)
    except Exception as exc:
        raise ToolExecutionError(
            "EXECUTION_ERROR",
            f"Failed to load todo store '{path.name}': {exc}",
            hint="Inspect or reset the corrupted todos.json file for this session.",
        ) from exc


def _save_store_atomic(path: Path, data: _TodoStoreData) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = data.model_dump_json(indent=2) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=".todos-",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(payload)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, path)
    except OSError as exc:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise ToolExecutionError(
            "EXECUTION_ERROR",
            f"Failed to persist todos atomically: {exc}",
            hint="Check workspace write permissions for .smallest-agent/sessions/.",
        ) from exc


class TodoAddArgs(ToolArgs):
    title: str = Field(
        ...,
        min_length=1,
        description="Short, clear task description to add to the current session's todo list.",
    )


class TodoAddTool(AgentTool[TodoAddArgs]):
    """Add a todo item isolated to the current session_id and cwd."""

    name = "todo_add"
    read_only = False
    args_model = TodoAddArgs
    prompt_spec = ToolPromptSpec(
        summary="Add a new todo item to the current session's persistent todo list.",
        when_to_use=[
            "Tracking an actionable task or checklist step within the active session.",
        ],
        when_not_to_use=[
            "Saving cross-session long-term user preferences or facts.",
            "Listing, completing, or deleting existing todos (use todo_list, todo_complete, todo_delete).",
        ],
        boundaries=[
            "Persisted per (cwd, session_id) at .smallest-agent/sessions/<session_id>/todos.json.",
            "Requires a non-empty task title; returns the created todo_id in metadata.",
        ],
        examples=[
            ("Add a review task", {"title": "Verify schema guard tests"}),
        ],
    )

    async def execute(self, args: TodoAddArgs, ctx: ToolContext) -> ToolExecutionOutput:
        cleaned = args.title.strip()
        if not cleaned:
            raise ToolExecutionError(
                "INVALID_ARGUMENTS",
                "Todo title must not be empty.",
                hint="Provide a short, clear task description in 'title'.",
            )

        path = _todos_file_path(ctx)
        async with _get_path_lock(path):
            store = _load_store(path)
            todo_id = f"todo_{store.next_seq}"
            store.next_seq += 1
            item = _TodoItem(
                id=todo_id,
                title=cleaned,
                status="open",
                created_at=utc_now().isoformat(),
            )
            store.items.append(item)
            _save_store_atomic(path, store)

        return ToolExecutionOutput(
            output=f"Added todo {item.id}: {item.title}",
            metadata={"todo_id": item.id, "title": item.title, "status": item.status},
        )


class TodoListArgs(ToolArgs):
    status: Literal["all", "open", "done"] = Field(
        default="all",
        description="Filter todos by completion state: 'all', 'open', or 'done'.",
    )


class TodoListTool(AgentTool[TodoListArgs]):
    """List todo items for the current session_id and cwd."""

    name = "todo_list"
    read_only = True
    args_model = TodoListArgs
    prompt_spec = ToolPromptSpec(
        summary="List todo items for the current session, optionally filtered by status.",
        when_to_use=[
            "Checking existing tasks or obtaining valid todo_id values before completing or deleting a todo.",
        ],
        when_not_to_use=[
            "Querying tasks belonging to another session window.",
        ],
        boundaries=[
            "Isolated to the current (cwd, session_id).",
            "Status must be one of 'all', 'open', or 'done'.",
        ],
        examples=[
            ("List all todos in this session", {"status": "all"}),
            ("List only open todos", {"status": "open"}),
        ],
    )

    async def execute(self, args: TodoListArgs, ctx: ToolContext) -> ToolExecutionOutput:
        path = _todos_file_path(ctx)
        async with _get_path_lock(path):
            store = _load_store(path)

        items = [
            item
            for item in store.items
            if args.status == "all" or item.status == args.status
        ]
        if not items:
            return ToolExecutionOutput(
                output=f"No todos found (status='{args.status}').",
                metadata={"status": args.status, "count": 0, "todo_ids": []},
            )

        lines = [f"- [{item.status}] {item.id}: {item.title}" for item in items]
        return ToolExecutionOutput(
            output="\n".join(lines),
            metadata={
                "status": args.status,
                "count": len(items),
                "todo_ids": [item.id for item in items],
            },
        )


class TodoCompleteArgs(ToolArgs):
    todo_id: str = Field(
        ...,
        min_length=1,
        description="Unique todo_id (e.g. 'todo_1') obtained from todo_add or todo_list.",
    )


class TodoCompleteTool(AgentTool[TodoCompleteArgs]):
    """Mark a todo item as completed in the current session."""

    name = "todo_complete"
    read_only = False
    args_model = TodoCompleteArgs
    prompt_spec = ToolPromptSpec(
        summary="Mark an existing todo item in the current session as done.",
        when_to_use=[
            "A tracked task in the current session has been finished and you have its todo_id.",
        ],
        when_not_to_use=[
            "Guessing a todo_id without checking todo_list first.",
            "Permanently removing an item (use todo_delete instead).",
        ],
        boundaries=[
            "Operates only within the current (cwd, session_id).",
            "Unknown todo_id returns NOT_FOUND hinting to call todo_list.",
        ],
        examples=[
            ("Mark todo_1 as done", {"todo_id": "todo_1"}),
        ],
    )

    async def execute(self, args: TodoCompleteArgs, ctx: ToolContext) -> ToolExecutionOutput:
        todo_id = args.todo_id.strip()
        if not todo_id:
            raise ToolExecutionError(
                "INVALID_ARGUMENTS",
                "todo_id must not be empty.",
                hint="Call todo_list first to obtain a valid todo_id.",
            )

        path = _todos_file_path(ctx)
        async with _get_path_lock(path):
            store = _load_store(path)
            target = next((item for item in store.items if item.id == todo_id), None)
            if target is None:
                raise ToolExecutionError(
                    "NOT_FOUND",
                    f"Todo '{todo_id}' was not found in this session.",
                    hint="Call todo_list first to get valid todo_id values.",
                )
            if target.status == "done":
                return ToolExecutionOutput(
                    output=f"Todo {target.id} is already done: {target.title}",
                    metadata={"todo_id": target.id, "status": "done"},
                )
            target.status = "done"
            target.completed_at = utc_now().isoformat()
            _save_store_atomic(path, store)

        return ToolExecutionOutput(
            output=f"Completed todo {target.id}: {target.title}",
            metadata={"todo_id": target.id, "status": "done"},
        )


class TodoDeleteArgs(ToolArgs):
    todo_id: str = Field(
        ...,
        min_length=1,
        description="Unique todo_id (e.g. 'todo_1') obtained from todo_add or todo_list.",
    )


class TodoDeleteTool(AgentTool[TodoDeleteArgs]):
    """Delete a todo item from the current session."""

    name = "todo_delete"
    read_only = False
    args_model = TodoDeleteArgs
    prompt_spec = ToolPromptSpec(
        summary="Delete a todo item permanently from the current session's todo list.",
        when_to_use=[
            "Removing a cancelled, duplicate, or unwanted todo item by its todo_id.",
        ],
        when_not_to_use=[
            "Marking a finished task as completed (use todo_complete instead).",
            "Guessing a todo_id without calling todo_list first.",
        ],
        boundaries=[
            "Operates only within the current (cwd, session_id).",
            "Unknown todo_id returns NOT_FOUND hinting to call todo_list.",
        ],
        examples=[
            ("Delete todo_2", {"todo_id": "todo_2"}),
        ],
    )

    async def execute(self, args: TodoDeleteArgs, ctx: ToolContext) -> ToolExecutionOutput:
        todo_id = args.todo_id.strip()
        if not todo_id:
            raise ToolExecutionError(
                "INVALID_ARGUMENTS",
                "todo_id must not be empty.",
                hint="Call todo_list first to obtain a valid todo_id.",
            )

        path = _todos_file_path(ctx)
        async with _get_path_lock(path):
            store = _load_store(path)
            idx = next((i for i, item in enumerate(store.items) if item.id == todo_id), None)
            if idx is None:
                raise ToolExecutionError(
                    "NOT_FOUND",
                    f"Todo '{todo_id}' was not found in this session.",
                    hint="Call todo_list first to get valid todo_id values.",
                )
            removed = store.items.pop(idx)
            _save_store_atomic(path, store)

        return ToolExecutionOutput(
            output=f"Deleted todo {removed.id}: {removed.title}",
            metadata={"todo_id": removed.id, "deleted": True},
        )
