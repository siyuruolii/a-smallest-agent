"""Offline unit and concurrency tests for Slice 3 built-in flat atomic tools."""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from smallest_agent.tools import (
    ListDocsTool,
    ReadDocsTool,
    SearchTool,
    TodoAddTool,
    TodoCompleteTool,
    TodoDeleteTool,
    TodoListTool,
    WeatherTool,
    build_default_registry,
)
from smallest_agent.tools.base import ToolExecutionError
from smallest_agent.tools.read_docs import ListDocsArgs, ReadDocsArgs
from smallest_agent.tools.search import SearchArgs
from smallest_agent.tools.todo import TodoAddArgs, TodoCompleteArgs, TodoDeleteArgs, TodoListArgs
from smallest_agent.tools.weather import SUPPORTED_CITIES, WeatherArgs
from smallest_agent.types import ToolCall, ToolContext


def _assert_no_key_recursive(node: Any, forbidden_key: str) -> None:
    if isinstance(node, dict):
        assert forbidden_key not in node, f"Unexpected key {forbidden_key!r} in {node!r}"
        for value in node.values():
            _assert_no_key_recursive(value, forbidden_key)
    elif isinstance(node, list):
        for item in node:
            _assert_no_key_recursive(item, forbidden_key)


def test_build_default_registry_registers_all_9_tools_and_sanitizes_schemas() -> None:
    registry = build_default_registry()
    expected_names = [
        "calculator",
        "weather",
        "search",
        "list_docs",
        "read_docs",
        "todo_add",
        "todo_list",
        "todo_complete",
        "todo_delete",
    ]
    assert registry.list_names() == expected_names

    expected_read_only = {
        "calculator": True,
        "weather": True,
        "search": True,
        "list_docs": True,
        "read_docs": True,
        "todo_add": False,
        "todo_list": True,
        "todo_complete": False,
        "todo_delete": False,
    }

    defs = registry.definitions()
    assert [d.name for d in defs] == expected_names
    for definition in defs:
        assert definition.read_only is expected_read_only[definition.name]
        for section in (
            "When to use:",
            "When NOT to use:",
            "Boundaries & constraints:",
            "Examples:",
        ):
            assert section in definition.description

        schema = definition.input_schema
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert "title" not in schema
        for prop_schema in schema["properties"].values():
            assert "title" not in prop_schema
            assert "anyOf" not in prop_schema
        _assert_no_key_recursive(schema, "$defs")
        _assert_no_key_recursive(schema, "$ref")


def test_default_registry_validation_rejects_extra_and_out_of_range_args() -> None:
    registry = build_default_registry()

    weather_tool = registry.get("weather")
    assert weather_tool is not None
    _, err_day = registry.validate_call(
        weather_tool,
        ToolCall(id="c1", name="weather", arguments={"city": "Beijing", "day": "next_week"}),
    )
    assert err_day is not None
    assert err_day.error_code == "INVALID_ARGUMENTS"
    assert "today" in (err_day.hint or "")
    assert "tomorrow" in (err_day.hint or "")

    search_tool = registry.get("search")
    assert search_tool is not None
    _, err_topk = registry.validate_call(
        search_tool,
        ToolCall(id="c2", name="search", arguments={"query": "python", "top_k": 9, "extra": 1}),
    )
    assert err_topk is not None
    assert err_topk.error_code == "INVALID_ARGUMENTS"
    assert "extra" in (err_topk.error or "")
    assert "le=5" in (err_topk.hint or "")


async def test_weather_tool_deterministic_and_self_healing(tmp_path: Path) -> None:
    tool = WeatherTool()
    ctx = ToolContext(session_id="s1", cwd=tmp_path)

    out_today = await tool.execute(WeatherArgs(city="beijing", day="today"), ctx)
    out_today_2 = await tool.execute(WeatherArgs(city="Beijing", day="today"), ctx)
    assert out_today.output == out_today_2.output
    assert "Beijing (today)" in out_today.output
    assert out_today.metadata["city"] == "Beijing"
    assert out_today.metadata["day"] == "today"

    out_tomorrow = await tool.execute(WeatherArgs(city="Tokyo", day="tomorrow"), ctx)
    assert "Tokyo (tomorrow)" in out_tomorrow.output
    assert out_tomorrow.metadata["day"] == "tomorrow"

    with pytest.raises(ToolExecutionError) as exc_info:
        await tool.execute(WeatherArgs(city="Atlantis"), ctx)
    assert exc_info.value.code == "NOT_FOUND"
    for city in SUPPORTED_CITIES:
        assert city in (exc_info.value.hint or "")

    with pytest.raises(ToolExecutionError) as blank_exc:
        await tool.execute(WeatherArgs(city="   "), ctx)
    assert blank_exc.value.code == "INVALID_ARGUMENTS"
    assert blank_exc.value.hint


async def test_search_tool_matches_top_k_and_handles_empty_gracefully(tmp_path: Path) -> None:
    tool = SearchTool()
    ctx = ToolContext(session_id="s1", cwd=tmp_path)

    out = await tool.execute(SearchArgs(query="asyncio cancel", top_k=2), ctx)
    assert "[1]" in out.output
    assert "asyncio" in out.output.lower()
    assert 1 <= out.metadata["count"] <= 2

    empty = await tool.execute(SearchArgs(query="zxqvbnm_nonexistent_topic", top_k=3), ctx)
    assert empty.metadata["count"] == 0
    assert "broader" in empty.output.lower()

    with pytest.raises(ToolExecutionError) as blank_exc:
        await tool.execute(SearchArgs(query="   "), ctx)
    assert blank_exc.value.code == "INVALID_ARGUMENTS"


async def test_list_docs_skips_ignored_dirs_and_blocks_traversal(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("# Hello\n", encoding="utf-8")
    (tmp_path / "docs" / "design").mkdir(parents=True)
    (tmp_path / "docs" / "design" / "tools.md").write_text("# Tools\n", encoding="utf-8")
    for ignored in (".git", ".venv", ".smallest-agent", "__pycache__", ".pytest_cache"):
        d = tmp_path / ignored
        d.mkdir()
        (d / "secret.txt").write_text("hidden", encoding="utf-8")

    tool = ListDocsTool()
    ctx = ToolContext(session_id="s1", cwd=tmp_path)

    root_out = await tool.execute(ListDocsArgs(subdir="."), ctx)
    listed = root_out.output.splitlines()
    assert listed == ["README.md", "docs/design/tools.md"]
    assert root_out.metadata == {
        "subdir": ".",
        "count": 2,
        "total": 2,
        "truncated": False,
        "next_cursor": None,
    }

    sub_out = await tool.execute(ListDocsArgs(subdir="docs"), ctx)
    assert sub_out.output == "docs/design/tools.md"

    with pytest.raises(ToolExecutionError) as trav_exc:
        await tool.execute(ListDocsArgs(subdir="../"), ctx)
    assert trav_exc.value.code == "ACCESS_DENIED"
    assert "relative" in (trav_exc.value.hint or "").lower()

    outside = tmp_path.parent / "outside_dir"
    outside.mkdir(exist_ok=True)
    with pytest.raises(ToolExecutionError) as abs_exc:
        await tool.execute(ListDocsArgs(subdir=str(outside)), ctx)
    assert abs_exc.value.code == "ACCESS_DENIED"

    with pytest.raises(ToolExecutionError) as missing_exc:
        await tool.execute(ListDocsArgs(subdir="nonexistent"), ctx)
    assert missing_exc.value.code == "NOT_FOUND"


async def test_read_docs_pagination_metadata_traversal_and_missing_hints(tmp_path: Path) -> None:
    outside_file = tmp_path.parent / "outside_secret.txt"
    outside_file.write_text("top secret", encoding="utf-8")

    (tmp_path / "docs").mkdir()
    sample_lines = [f"Line {i}" for i in range(1, 11)]
    doc_file = tmp_path / "docs" / "guide.md"
    doc_file.write_text("\n".join(sample_lines) + "\n", encoding="utf-8")

    tool = ReadDocsTool()
    ctx = ToolContext(session_id="s1", cwd=tmp_path)

    page1 = await tool.execute(ReadDocsArgs(path="docs/guide.md", start_line=1, max_lines=4), ctx)
    assert "1: Line 1" in page1.output
    assert "4: Line 4" in page1.output
    assert "5: Line 5" not in page1.output
    assert "cursor='5:0'" in page1.output
    assert page1.metadata["doc_path"] == "docs/guide.md"
    assert page1.metadata["start_line"] == 1
    assert page1.metadata["end_line"] == 4
    assert page1.metadata["total_lines"] == 10
    assert page1.metadata["truncated"] is True
    assert page1.metadata["next_cursor"] == "5:0"
    assert page1.metadata["cursor"] == "1:0"
    assert page1.metadata["returned_chars"] > 0
    assert page1.metadata["remaining_chars"] > 0

    page2 = await tool.execute(ReadDocsArgs(path="docs/guide.md", start_line=5, max_lines=10), ctx)
    assert "5: Line 5" in page2.output
    assert "10: Line 10" in page2.output
    assert page2.metadata["doc_path"] == "docs/guide.md"
    assert page2.metadata["start_line"] == 5
    assert page2.metadata["end_line"] == 10
    assert page2.metadata["total_lines"] == 10
    assert page2.metadata["truncated"] is False
    assert page2.metadata["next_cursor"] is None
    assert page2.metadata["cursor"] == "5:0"
    assert page2.metadata["returned_chars"] > 0
    assert page2.metadata["remaining_chars"] == 0

    # Traversal via '..'
    with pytest.raises(ToolExecutionError) as rel_exc:
        await tool.execute(ReadDocsArgs(path=f"../{outside_file.name}"), ctx)
    assert rel_exc.value.code == "ACCESS_DENIED"

    # Outside absolute path
    with pytest.raises(ToolExecutionError) as abs_exc:
        await tool.execute(ReadDocsArgs(path=str(outside_file)), ctx)
    assert abs_exc.value.code == "ACCESS_DENIED"

    # Escaping symlink (tested via real symlink when OS permits, otherwise resolved target check)
    escape_link = tmp_path / "escape_link.txt"
    try:
        escape_link.symlink_to(outside_file)
    except OSError:
        # Unprivileged Windows may disallow creating symlinks without Developer Mode.
        pass
    else:
        with pytest.raises(ToolExecutionError) as sym_exc:
            await tool.execute(ReadDocsArgs(path="escape_link.txt"), ctx)
        assert sym_exc.value.code == "ACCESS_DENIED"

    # Missing file gives self-healing hint pointing to list_docs and top-level refs
    with pytest.raises(ToolExecutionError) as missing_exc:
        await tool.execute(ReadDocsArgs(path="missing.md"), ctx)
    assert missing_exc.value.code == "NOT_FOUND"
    hint = missing_exc.value.hint or ""
    assert "list_docs" in hint
    assert "README.md" in hint
    assert "ASSIGNMENT.md" in hint
    assert "docs/" in hint


async def test_read_docs_reads_real_repo_readme_as_utf8() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    readme_bytes = (repo_root / "README.md").read_bytes()
    assert not readme_bytes.startswith((b"\xff\xfe", b"\xfe\xff", b"\xef\xbb\xbf"))

    tool = ReadDocsTool()
    ctx = ToolContext(session_id="s1", cwd=repo_root)
    result = await tool.execute(ReadDocsArgs(path="README.md", start_line=1, max_lines=20), ctx)
    assert result.metadata["doc_path"] == "README.md"
    assert "a-smallest-agent" in result.output


async def test_read_docs_blocks_sensitive_env_and_ignored_dirs_but_allows_env_example(
    tmp_path: Path,
) -> None:
    (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-secret\n", encoding="utf-8")
    (tmp_path / ".env.local").write_text("OPENAI_API_KEY=sk-local\n", encoding="utf-8")
    (tmp_path / ".env.example").write_text("OPENAI_API_KEY=sk-placeholder\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    (tmp_path / ".smallest-agent" / "sessions" / "s1").mkdir(parents=True)
    (tmp_path / ".smallest-agent" / "sessions" / "s1" / "todos.json").write_text(
        "{}", encoding="utf-8"
    )

    tool = ReadDocsTool()
    ctx = ToolContext(session_id="s1", cwd=tmp_path)

    for blocked in (
        ".env",
        ".env.local",
        ".git/HEAD",
        ".venv/pyvenv.cfg",
        ".smallest-agent/sessions/s1/todos.json",
    ):
        with pytest.raises(ToolExecutionError) as exc_info:
            await tool.execute(ReadDocsArgs(path=blocked), ctx)
        assert exc_info.value.code == "ACCESS_DENIED", f"Expected ACCESS_DENIED for {blocked}"

    allowed = await tool.execute(ReadDocsArgs(path=".env.example"), ctx)
    assert allowed.metadata["doc_path"] == ".env.example"
    assert "sk-placeholder" in allowed.output


async def test_todo_crud_lifecycle_and_session_isolation(tmp_path: Path) -> None:
    add_tool = TodoAddTool()
    list_tool = TodoListTool()
    complete_tool = TodoCompleteTool()
    delete_tool = TodoDeleteTool()

    ctx1 = ToolContext(session_id="window-1", cwd=tmp_path)
    ctx2 = ToolContext(session_id="window-2", cwd=tmp_path)

    # Empty list initially (and does not leak across windows)
    empty1 = await list_tool.execute(TodoListArgs(status="all"), ctx1)
    assert empty1.metadata["count"] == 0

    added1 = await add_tool.execute(TodoAddArgs(title="Write tests"), ctx1)
    added2 = await add_tool.execute(TodoAddArgs(title="Run pytest"), ctx1)
    id1 = added1.metadata["todo_id"]
    id2 = added2.metadata["todo_id"]
    assert id1 != id2

    # Window 2 remains isolated
    w2_added = await add_tool.execute(TodoAddArgs(title="Window 2 task"), ctx2)
    w2_list = await list_tool.execute(TodoListArgs(status="all"), ctx2)
    assert w2_list.metadata["todo_ids"] == [w2_added.metadata["todo_id"]]
    assert "Write tests" not in w2_list.output

    # Complete first todo in window 1 and verify status filtering
    done1 = await complete_tool.execute(TodoCompleteArgs(todo_id=id1), ctx1)
    assert done1.metadata["todo_id"] == id1
    assert done1.metadata["status"] == "done"

    open_list = await list_tool.execute(TodoListArgs(status="open"), ctx1)
    assert open_list.metadata["todo_ids"] == [id2]
    done_list = await list_tool.execute(TodoListArgs(status="done"), ctx1)
    assert done_list.metadata["todo_ids"] == [id1]

    # Delete second todo
    deleted2 = await delete_tool.execute(TodoDeleteArgs(todo_id=id2), ctx1)
    assert deleted2.metadata == {"todo_id": id2, "deleted": True}

    final_list = await list_tool.execute(TodoListArgs(status="all"), ctx1)
    assert final_list.metadata["todo_ids"] == [id1]

    # Missing todo_id hints todo_list
    with pytest.raises(ToolExecutionError) as comp_missing:
        await complete_tool.execute(TodoCompleteArgs(todo_id="todo_999"), ctx1)
    assert comp_missing.value.code == "NOT_FOUND"
    assert "todo_list" in (comp_missing.value.hint or "")

    with pytest.raises(ToolExecutionError) as del_missing:
        await delete_tool.execute(TodoDeleteArgs(todo_id="todo_999"), ctx1)
    assert del_missing.value.code == "NOT_FOUND"
    assert "todo_list" in (del_missing.value.hint or "")

    # Verify disk isolation paths
    p1 = tmp_path / ".smallest-agent" / "sessions" / "window-1" / "todos.json"
    p2 = tmp_path / ".smallest-agent" / "sessions" / "window-2" / "todos.json"
    assert p1.exists() and p2.exists()
    assert len(json.loads(p1.read_text(encoding="utf-8"))["items"]) == 1
    assert len(json.loads(p2.read_text(encoding="utf-8"))["items"]) == 1


async def test_todo_concurrent_adds_are_serialized_without_lost_updates(tmp_path: Path) -> None:
    add_tool = TodoAddTool()
    list_tool = TodoListTool()
    ctx = ToolContext(session_id="concurrent-win", cwd=tmp_path)

    total = 25
    results = await asyncio.gather(
        *(add_tool.execute(TodoAddArgs(title=f"Task {i}"), ctx) for i in range(total))
    )
    created_ids = [res.metadata["todo_id"] for res in results]
    assert len(set(created_ids)) == total

    listed = await list_tool.execute(TodoListArgs(status="all"), ctx)
    assert listed.metadata["count"] == total
    assert set(listed.metadata["todo_ids"]) == set(created_ids)


@pytest.mark.parametrize("bad_session_id", ["", "   ", ".", "..", "a/b", "a\\b", "a\x00b", " s1 "])
async def test_todo_add_rejects_invalid_session_ids(
    tmp_path: Path, bad_session_id: str
) -> None:
    add_tool = TodoAddTool()
    ctx = ToolContext(session_id=bad_session_id, cwd=tmp_path)
    with pytest.raises(ToolExecutionError) as exc_info:
        await add_tool.execute(TodoAddArgs(title="Invalid session test"), ctx)
    assert exc_info.value.code == "INVALID_ARGUMENTS"


def test_slice3_tool_modules_respect_one_way_dependencies() -> None:
    import smallest_agent.tools as tools_pkg
    import smallest_agent.tools.read_docs as read_docs_mod
    import smallest_agent.tools.search as search_mod
    import smallest_agent.tools.todo as todo_mod
    import smallest_agent.tools.weather as weather_mod

    forbidden_prefixes = (
        "smallest_agent.llm",
        "smallest_agent.runtime",
        "smallest_agent.session",
        "smallest_agent.harness",
        "smallest_agent.ui",
        "openai",
    )
    for mod in (tools_pkg, weather_mod, search_mod, read_docs_mod, todo_mod):
        assert mod.__file__ is not None
        tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                assert not name.startswith(forbidden_prefixes), (
                    f"{mod.__name__} has forbidden dependency on {name}"
                )
