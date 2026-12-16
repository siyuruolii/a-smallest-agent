"""Offline tests for Slice 9: read_docs / list_docs budget truncation and cursor pagination."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from smallest_agent.tools import ListDocsTool, ReadDocsTool, build_default_registry
from smallest_agent.tools.base import ToolExecutionError
from smallest_agent.tools.read_docs import ListDocsArgs, ReadDocsArgs
from smallest_agent.types import ToolCall, ToolContext

_WHOLE_LINE_RE = re.compile(r"^(\d+): (.*)$")
_PART_LINE_RE = re.compile(r"^(\d+) \(part @offset=(\d+)\): (.*)$")


def _extract_body_lines(output: str, truncated: bool) -> list[str]:
    """Strip header (first line) and optional truncation footer (last line)."""
    raw_lines = output.split("\n")
    assert raw_lines[0].startswith("File: ")
    if truncated:
        assert raw_lines[-1].startswith("[TRUNCATED: ")
        return raw_lines[1:-1]
    return raw_lines[1:]


def _collect_page_segments(
    output: str,
    truncated: bool,
    reconstructed: dict[int, list[tuple[int, str]]],
) -> None:
    """Parse rendered body lines and verify no overlap across pages."""
    for rendered in _extract_body_lines(output, truncated):
        part_match = _PART_LINE_RE.match(rendered)
        if part_match:
            line_no = int(part_match.group(1))
            offset = int(part_match.group(2))
            text = part_match.group(3)
            reconstructed.setdefault(line_no, []).append((offset, text))
            continue
        whole_match = _WHOLE_LINE_RE.match(rendered)
        assert whole_match is not None, f"Unexpected rendered line format: {rendered!r}"
        line_no = int(whole_match.group(1))
        text = whole_match.group(2)
        assert line_no not in reconstructed, f"Line {line_no} duplicated across pages!"
        reconstructed[line_no] = [(0, text)]


def _assemble_reconstructed_lines(reconstructed: dict[int, list[tuple[int, str]]]) -> list[str]:
    """Assemble parsed segments per line and verify contiguous zero-overlap slices."""
    result: list[str] = []
    for line_no in sorted(reconstructed):
        segments = reconstructed[line_no]
        cursor = 0
        chunks: list[str] = []
        for offset, text in segments:
            assert offset == cursor, (
                f"Overlap or gap on line {line_no}: expected offset {cursor}, got {offset}"
            )
            chunks.append(text)
            cursor += len(text)
        result.append("".join(chunks))
    return result


async def test_read_docs_multiline_max_chars_pagination_reconstructs_exact_text(
    tmp_path: Path,
) -> None:
    lines = [f"Line-{i:03d}-" + ("x" * 70) for i in range(1, 61)]
    target = tmp_path / "docs" / "long_multiline.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")

    tool = ReadDocsTool()
    ctx = ToolContext(session_id="s-multi", cwd=tmp_path)

    reconstructed: dict[int, list[tuple[int, str]]] = {}
    cursor: str | None = None
    pages = 0

    while True:
        pages += 1
        out = await tool.execute(
            ReadDocsArgs(path="docs/long_multiline.txt", max_lines=300, max_chars=800, cursor=cursor),
            ctx,
        )
        assert len(out.output) < 8000
        assert out.metadata["doc_path"] == "docs/long_multiline.txt"
        assert out.metadata["total_lines"] == 60
        assert out.metadata["cursor"] == (cursor or "1:0")
        assert out.metadata["returned_chars"] <= 800

        truncated = bool(out.metadata["truncated"])
        _collect_page_segments(out.output, truncated, reconstructed)

        if truncated:
            next_cursor = out.metadata["next_cursor"]
            assert isinstance(next_cursor, str)
            assert out.metadata["remaining_chars"] > 0
            start_l = out.metadata["start_line"]
            end_l = out.metadata["end_line"]
            ret_c = out.metadata["returned_chars"]
            rem_c = out.metadata["remaining_chars"]
            expected_footer = (
                f"[TRUNCATED: returned lines {start_l}..{end_l} of 60 "
                f"({ret_c} chars; ~{rem_c} chars remaining). "
                f"To continue reading, call read_docs(path='docs/long_multiline.txt', cursor='{next_cursor}').]"
            )
            assert out.output.endswith(expected_footer)
            assert next_cursor == f"{end_l + 1}:0"
            cursor = next_cursor
        else:
            assert out.metadata["next_cursor"] is None
            assert out.metadata["remaining_chars"] == 0
            break

    assert pages > 3
    assert _assemble_reconstructed_lines(reconstructed) == lines


async def test_read_docs_default_max_chars_keeps_output_strictly_under_8000(tmp_path: Path) -> None:
    lines = [f"Row-{i:04d}-" + ("a" * 180) for i in range(1, 100)]
    doc = tmp_path / "wide_file.log"
    doc.write_text("\n".join(lines), encoding="utf-8")

    tool = ReadDocsTool()
    ctx = ToolContext(session_id="s-budget", cwd=tmp_path)

    out = await tool.execute(ReadDocsArgs(path="wide_file.log"), ctx)
    assert out.metadata["truncated"] is True
    assert out.metadata["returned_chars"] <= 6000
    assert len(out.output) < 8000


async def test_read_docs_ultra_long_single_line_and_mixed_lines_cursor_pagination(
    tmp_path: Path,
) -> None:
    # Mix short lines, an ultra-long 14,500-char line with varied characters, an empty line, and a trailing line.
    ultra_line = "".join(f"{i % 10}" for i in range(14500))
    lines = [
        "Header line",
        ultra_line,
        "Third-" + ("y" * 2500),
        "",
        "Footer line",
    ]
    doc = tmp_path / "minified.json"
    doc.write_text("\n".join(lines), encoding="utf-8")

    tool = ReadDocsTool()
    ctx = ToolContext(session_id="s-single", cwd=tmp_path)

    reconstructed: dict[int, list[tuple[int, str]]] = {}
    cursor: str | None = None
    observed_cursors: list[str] = []

    while True:
        out = await tool.execute(
            ReadDocsArgs(path="minified.json", cursor=cursor, max_chars=2500),
            ctx,
        )
        assert len(out.output) < 8000
        observed_cursors.append(out.metadata["cursor"])
        truncated = bool(out.metadata["truncated"])
        _collect_page_segments(out.output, truncated, reconstructed)

        if not truncated:
            assert out.metadata["next_cursor"] is None
            assert out.metadata["remaining_chars"] == 0
            break

        next_cursor = out.metadata["next_cursor"]
        assert isinstance(next_cursor, str)
        assert f"cursor='{next_cursor}'" in out.output
        assert out.metadata["remaining_chars"] > 0
        cursor = next_cursor

    # Line 2 was sliced mid-line across multiple pages before transitioning to line 3 ("3:0").
    assert any(c.startswith("2:") and c != "2:0" for c in observed_cursors)
    assert "3:0" in observed_cursors
    assert _assemble_reconstructed_lines(reconstructed) == lines


async def test_read_docs_ultra_long_single_line_exact_boundary_transitions_to_next_line(
    tmp_path: Path,
) -> None:
    # Craft line 1 so that `1 (part @offset=0): ` + chunk fits exactly to the end of line 1
    # when a single line overflows default prefix, or check mid-line -> next line transition.
    prefix_len = len("1 (part @offset=0): ")
    exact_chunk_len = 300 - prefix_len
    lines = ["X" * exact_chunk_len, "Second line"]
    # Make line 1 exceed 200 chars with max_chars=200 first, then finish line 1 cleanly.
    doc = tmp_path / "exact.txt"
    doc.write_text("\n".join(lines), encoding="utf-8")

    tool = ReadDocsTool()
    ctx = ToolContext(session_id="s-exact", cwd=tmp_path)

    page1 = await tool.execute(ReadDocsArgs(path="exact.txt", max_chars=200), ctx)
    assert page1.metadata["truncated"] is True
    assert "(part @offset=0):" in page1.output
    c1 = page1.metadata["next_cursor"]
    assert isinstance(c1, str) and c1.startswith("1:")

    # Finish line 1 with max_chars=200 (100 chars remain on line 1 + 11 chars on line 2 fits in 200!).
    page2 = await tool.execute(ReadDocsArgs(path="exact.txt", cursor=c1, max_chars=200), ctx)
    assert page2.metadata["truncated"] is False
    assert page2.metadata["next_cursor"] is None
    assert "Second line" in page2.output

    # Now test when line 1 ends right at budget and line 2 doesn't fit: next_cursor must be "2:0".
    lines_two_long = ["A" * 180, "B" * 180]
    doc2 = tmp_path / "two_long.txt"
    doc2.write_text("\n".join(lines_two_long), encoding="utf-8")
    p1 = await tool.execute(ReadDocsArgs(path="two_long.txt", max_chars=200), ctx)
    assert p1.metadata["truncated"] is True
    assert p1.metadata["next_cursor"] == "2:0"
    p2 = await tool.execute(ReadDocsArgs(path="two_long.txt", cursor="2:0", max_chars=200), ctx)
    assert p2.metadata["truncated"] is False
    assert "2: " + ("B" * 180) in p2.output


async def test_read_docs_cursor_precedence_over_start_line_and_empty_file_handling(
    tmp_path: Path,
) -> None:
    doc = tmp_path / "notes.md"
    doc.write_text("one\ntwo\nthree\nfour\n", encoding="utf-8")

    tool = ReadDocsTool()
    ctx = ToolContext(session_id="s-prec", cwd=tmp_path)

    out = await tool.execute(
        ReadDocsArgs(path="notes.md", start_line=1, cursor="3:0", max_lines=10),
        ctx,
    )
    assert out.metadata["start_line"] == 3
    assert out.metadata["end_line"] == 4
    assert out.metadata["cursor"] == "3:0"
    assert "1: one" not in out.output
    assert "3: three" in out.output
    assert "4: four" in out.output

    empty_doc = tmp_path / "empty.md"
    empty_doc.write_text("", encoding="utf-8")
    empty_out = await tool.execute(ReadDocsArgs(path="empty.md", cursor="1:0"), ctx)
    assert empty_out.metadata == {
        "doc_path": "empty.md",
        "start_line": 1,
        "end_line": 0,
        "total_lines": 0,
        "truncated": False,
        "returned_chars": 0,
        "remaining_chars": 0,
        "next_cursor": None,
        "cursor": "1:0",
    }

    with pytest.raises(ToolExecutionError) as exc_empty:
        await tool.execute(ReadDocsArgs(path="empty.md", cursor="2:0"), ctx)
    assert exc_empty.value.code == "INVALID_ARGUMENTS"
    assert exc_empty.value.hint


@pytest.mark.parametrize(
    "bad_cursor",
    ["", "   ", "abc", "1", "1:2:3", "0:0", "-1:0", "1:-1", "1:", ":0", "1:abc"],
)
async def test_read_docs_rejects_invalid_cursor_formats_with_hint(
    tmp_path: Path,
    bad_cursor: str,
) -> None:
    doc = tmp_path / "sample.txt"
    doc.write_text("hello\nworld\n", encoding="utf-8")

    tool = ReadDocsTool()
    ctx = ToolContext(session_id="s-err", cwd=tmp_path)

    with pytest.raises(ToolExecutionError) as exc_info:
        await tool.execute(ReadDocsArgs(path="sample.txt", cursor=bad_cursor), ctx)
    assert exc_info.value.code == "INVALID_ARGUMENTS"
    assert exc_info.value.hint


async def test_read_docs_rejects_out_of_range_cursor_line_and_offset(tmp_path: Path) -> None:
    doc = tmp_path / "sample.txt"
    doc.write_text("hello\n\nworld\n", encoding="utf-8")

    tool = ReadDocsTool()
    ctx = ToolContext(session_id="s-oor", cwd=tmp_path)

    # Line > total_lines
    with pytest.raises(ToolExecutionError) as line_exc:
        await tool.execute(ReadDocsArgs(path="sample.txt", cursor="4:0"), ctx)
    assert line_exc.value.code == "INVALID_ARGUMENTS"
    assert "3" in (line_exc.value.hint or "")

    # Offset >= line length on non-empty line ("hello" has length 5, valid 0..4)
    with pytest.raises(ToolExecutionError) as off_exc:
        await tool.execute(ReadDocsArgs(path="sample.txt", cursor="1:5"), ctx)
    assert off_exc.value.code == "INVALID_ARGUMENTS"
    assert "0" in (off_exc.value.hint or "")

    # Empty line 2 allows 2:0, rejects 2:1
    ok_blank = await tool.execute(ReadDocsArgs(path="sample.txt", cursor="2:0"), ctx)
    assert ok_blank.metadata["start_line"] == 2
    with pytest.raises(ToolExecutionError) as blank_off_exc:
        await tool.execute(ReadDocsArgs(path="sample.txt", cursor="2:1"), ctx)
    assert blank_off_exc.value.code == "INVALID_ARGUMENTS"
    assert blank_off_exc.value.hint


async def test_list_docs_cursor_and_limit_pagination(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    expected_root: list[str] = []
    for idx in range(250):
        rel = f"docs/file_{idx:03d}.txt"
        (tmp_path / rel).write_text(f"doc {idx}", encoding="utf-8")
        expected_root.append(rel)
    expected_root.sort()

    tool = ListDocsTool()
    ctx = ToolContext(session_id="s-list", cwd=tmp_path)

    # Default limit=200 truncates 250 files
    page1 = await tool.execute(ListDocsArgs(subdir="."), ctx)
    assert len(page1.output) < 8000
    assert page1.metadata == {
        "subdir": ".",
        "count": 200,
        "total": 250,
        "truncated": True,
        "next_cursor": 200,
    }
    assert (
        "[TRUNCATED: showing 200 of 250 files. Call list_docs(subdir='.', cursor=200) to continue.]"
        in page1.output
    )

    page2 = await tool.execute(ListDocsArgs(subdir=".", cursor=200), ctx)
    assert page2.metadata == {
        "subdir": ".",
        "count": 50,
        "total": 250,
        "truncated": False,
        "next_cursor": None,
    }
    assert "[TRUNCATED:" not in page2.output

    combined = page1.output.splitlines()[:-1] + page2.output.splitlines()
    assert combined == expected_root

    # Custom limit with subdir preserves subdir in footer
    sub_page = await tool.execute(ListDocsArgs(subdir="docs", cursor=10, limit=5), ctx)
    assert sub_page.metadata["count"] == 5
    assert sub_page.metadata["next_cursor"] == 15
    assert (
        "[TRUNCATED: showing 5 of 250 files. Call list_docs(subdir='docs', cursor=15) to continue.]"
        in sub_page.output
    )

    # Out-of-range cursor returns INVALID_ARGUMENTS + hint
    with pytest.raises(ToolExecutionError) as exc_oor:
        await tool.execute(ListDocsArgs(subdir=".", cursor=250), ctx)
    assert exc_oor.value.code == "INVALID_ARGUMENTS"
    assert exc_oor.value.hint


def test_registry_validates_read_docs_and_list_docs_flat_schemas_and_bounds() -> None:
    registry = build_default_registry()

    read_tool = registry.get("read_docs")
    assert read_tool is not None
    read_def = read_tool.definition()
    assert "cursor" in read_def.input_schema["properties"]
    assert "max_chars" in read_def.input_schema["properties"]
    assert "cursor" in read_def.description
    assert "max_chars" in read_def.description

    _, err_low = registry.validate_call(
        read_tool,
        ToolCall(id="c1", name="read_docs", arguments={"path": "README.md", "max_chars": 100}),
    )
    assert err_low is not None
    assert err_low.error_code == "INVALID_ARGUMENTS"
    assert "ge=200" in (err_low.hint or "")

    _, err_high = registry.validate_call(
        read_tool,
        ToolCall(id="c2", name="read_docs", arguments={"path": "README.md", "max_chars": 9000}),
    )
    assert err_high is not None
    assert err_high.error_code == "INVALID_ARGUMENTS"
    assert "le=6000" in (err_high.hint or "")

    list_tool = registry.get("list_docs")
    assert list_tool is not None
    list_def = list_tool.definition()
    assert "cursor" in list_def.input_schema["properties"]
    assert "limit" in list_def.input_schema["properties"]
    _, err_limit = registry.validate_call(
        list_tool,
        ToolCall(id="c3", name="list_docs", arguments={"subdir": ".", "limit": 501}),
    )
    assert err_limit is not None
    assert err_limit.error_code == "INVALID_ARGUMENTS"
    assert "le=500" in (err_limit.hint or "")


async def test_list_docs_blocks_ignored_subdirs_case_insensitively_and_blocked_symlinks(
    tmp_path: Path,
) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("secret", encoding="utf-8")
    (tmp_path / ".smallest-agent" / "sessions" / "s1").mkdir(parents=True)
    (tmp_path / ".smallest-agent" / "sessions" / "s1" / "session.jsonl").write_text(
        "{}\n", encoding="utf-8"
    )
    (tmp_path / ".GIT_UPPER_CHECK").mkdir()  # normal dir allowed
    (tmp_path / "GIT").mkdir()
    (tmp_path / "GIT" / "ok.txt").write_text("ok", encoding="utf-8")
    (tmp_path / ".env").write_text("OPENAI_API_KEY=secret\n", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "guide.md").write_text("guide", encoding="utf-8")

    # On case-sensitive filesystems, create an uppercase ".GIT" dir to test case-insensitive pruning.
    upper_git = tmp_path / ".GIT"
    if not upper_git.exists():
        upper_git.mkdir()
        (upper_git / "HEAD").write_text("ref: main\n", encoding="utf-8")

    symlink_created = False
    try:
        (tmp_path / "leak_link.txt").symlink_to(tmp_path / ".env")
        symlink_created = True
    except (OSError, NotImplementedError):
        pass

    tool = ListDocsTool()
    ctx = ToolContext(session_id="s_sec", cwd=tmp_path)

    for blocked in (".git", ".smallest-agent", ".smallest-agent/sessions"):
        with pytest.raises(ToolExecutionError) as exc_info:
            await tool.execute(ListDocsArgs(subdir=blocked), ctx)
        assert exc_info.value.code == "ACCESS_DENIED"

    root_res = await tool.execute(ListDocsArgs(subdir="."), ctx)
    listed = root_res.output.splitlines()
    assert "docs/guide.md" in listed
    assert "GIT/ok.txt" in listed
    assert not any(p.lower().startswith(".git/") for p in listed)
    assert not any(p.lower().startswith(".smallest-agent/") for p in listed)
    assert ".env" not in listed
    if symlink_created:
        assert "leak_link.txt" not in listed
