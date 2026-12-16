"""Deterministic mock local search index tool."""

from __future__ import annotations

import re
from dataclasses import dataclass

from pydantic import Field

from smallest_agent.tools.base import (
    AgentTool,
    ToolArgs,
    ToolExecutionError,
    ToolExecutionOutput,
    ToolPromptSpec,
)
from smallest_agent.types import ToolContext


@dataclass(frozen=True)
class _SearchDocument:
    doc_id: str
    title: str
    source: str
    tags: tuple[str, ...]
    snippet: str


_SEARCH_INDEX: tuple[_SearchDocument, ...] = (
    _SearchDocument(
        doc_id="py-asyncio",
        title="Python asyncio Cooperative Cancellation",
        source="kb/python-asyncio",
        tags=("python", "asyncio", "cancel", "task", "async", "await"),
        snippet=(
            "Async generators and tasks support cooperative cancellation via asyncio.Event "
            "and task.cancel(). Always await cleanup and avoid swallowing unexpected CancelledError."
        ),
    ),
    _SearchDocument(
        doc_id="pydantic-v2",
        title="Pydantic v2 Schema Validation & ConfigDict",
        source="kb/pydantic-v2",
        tags=("pydantic", "schema", "validation", "json", "model", "configdict"),
        snippet=(
            "Pydantic v2 uses ConfigDict(extra='forbid') to reject unknown keys and "
            "model_json_schema() to export JSON Schema for tool definitions."
        ),
    ),
    _SearchDocument(
        doc_id="tool-calling",
        title="OpenAI-Compatible Streaming Tool Calls",
        source="kb/llm-tool-calling",
        tags=("openai", "streaming", "tool", "calls", "json", "arguments"),
        snippet=(
            "Streaming chat completions emit incremental tool_call argument fragments indexed "
            "by position; assemble raw JSON per index and pair every tool_call_id with a tool message."
        ),
    ),
    _SearchDocument(
        doc_id="agent-loop",
        title="Stateless ReAct Agent Runtime Loop",
        source="kb/agent-runtime",
        tags=("agent", "loop", "react", "runtime", "steps", "events"),
        snippet=(
            "A minimal agent loop alternates LLM streaming inference and deterministic tool execution "
            "until the model emits a final stop answer or reaches max_steps."
        ),
    ),
    _SearchDocument(
        doc_id="jsonl-session",
        title="Append-Only JSONL Session Persistence",
        source="kb/session-jsonl",
        tags=("session", "jsonl", "persistence", "compaction", "memory", "storage"),
        snippet=(
            "Append-only JSONL logs record durable SessionEntry items (headers, messages, compactions, "
            "memories) so conversations reconstruct cleanly across process restarts."
        ),
    ),
    _SearchDocument(
        doc_id="atomic-write",
        title="Atomic File Writes with os.replace",
        source="kb/filesystem-safety",
        tags=("atomic", "file", "json", "os.replace", "lock", "concurrency"),
        snippet=(
            "Write updates to a sibling temporary file, flush to disk, and invoke os.replace() under "
            "an asyncio.Lock to prevent partial reads or lost updates under concurrency."
        ),
    ),
    _SearchDocument(
        doc_id="path-traversal",
        title="Workspace Path Confinement Guardrails",
        source="kb/security-paths",
        tags=("security", "path", "traversal", "symlink", "cwd", "sandbox"),
        snippet=(
            "Resolve candidate paths with Path.resolve() and verify resolved.is_relative_to(root) "
            "to block '..' traversal, outside absolute paths, and escaping symlinks."
        ),
    ),
    _SearchDocument(
        doc_id="textual-tui",
        title="Textual Async Workers for Terminal UIs",
        source="kb/textual-tui",
        tags=("textual", "tui", "ui", "async", "worker", "terminal"),
        snippet=(
            "Textual apps run async workers directly on the main asyncio loop, consuming streaming "
            "AgentEvent objects without thread bridging."
        ),
    ),
    _SearchDocument(
        doc_id="ast-eval",
        title="Safe Arithmetic Evaluation via Python AST",
        source="kb/safe-ast",
        tags=("calculator", "ast", "math", "eval", "security", "expression"),
        snippet=(
            "Parsing expressions with ast.parse(..., mode='eval') and whitelisting specific AST nodes "
            "and operators avoids arbitrary code execution associated with eval()."
        ),
    ),
    _SearchDocument(
        doc_id="uv-pytest",
        title="Managing Python 3.13 Projects with uv and pytest",
        source="kb/uv-pytest",
        tags=("uv", "pytest", "python", "testing", "pyproject"),
        snippet=(
            "Use uv run pytest with pytest-asyncio (asyncio_mode='auto') to execute fast, "
            "offline unit and integration tests."
        ),
    ),
)

_TOKEN_RE = re.compile(r"[a-z0-9_.-]+|[\u4e00-\u9fff]+")


def _tokenize(text: str) -> list[str]:
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok]


def _score_document(doc: _SearchDocument, query_lower: str, tokens: list[str]) -> int:
    title_l = doc.title.lower()
    snippet_l = doc.snippet.lower()
    tags_l = " ".join(doc.tags).lower()

    score = 0
    if query_lower in title_l:
        score += 10
    elif query_lower in snippet_l:
        score += 6

    for tok in tokens:
        if tok in doc.tags:
            score += 4
        if tok in title_l:
            score += 3
        if tok in snippet_l or tok in tags_l:
            score += 1
    return score


class SearchArgs(ToolArgs):
    query: str = Field(
        ...,
        min_length=1,
        description="Search keywords or phrase to look up in the local knowledge index.",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Maximum number of matching search results to return (1 to 5).",
    )


class SearchTool(AgentTool[SearchArgs]):
    """Deterministic mock knowledge search tool."""

    name = "search"
    read_only = True
    args_model = SearchArgs
    prompt_spec = ToolPromptSpec(
        summary="Search a local mock knowledge index for concise technical reference summaries.",
        when_to_use=[
            "Looking up general technical concepts (Python asyncio, Pydantic v2, JSONL, Textual, AST safety).",
        ],
        when_not_to_use=[
            "Reading files in the current workspace (use list_docs and read_docs instead).",
            "Checking city weather (use weather) or doing arithmetic (use calculator).",
        ],
        boundaries=[
            "Searches a small deterministic offline index; top_k must be between 1 and 5.",
            "Empty matches succeed with a suggestion to broaden keywords rather than raising an error.",
        ],
        examples=[
            ("Search asyncio cancellation guidance", {"query": "asyncio cancel", "top_k": 2}),
            ("Search Pydantic validation details", {"query": "pydantic schema", "top_k": 3}),
        ],
    )

    async def execute(self, args: SearchArgs, ctx: ToolContext) -> ToolExecutionOutput:
        cleaned = " ".join(args.query.strip().split())
        if not cleaned:
            raise ToolExecutionError(
                "INVALID_ARGUMENTS",
                "Search query must not be empty.",
                hint="Provide keywords such as 'python asyncio', 'pydantic', or 'atomic file'.",
            )

        tokens = _tokenize(cleaned)
        query_lower = cleaned.lower()

        scored: list[tuple[int, int, _SearchDocument]] = []
        for idx, doc in enumerate(_SEARCH_INDEX):
            score = _score_document(doc, query_lower, tokens)
            if score > 0:
                scored.append((score, -idx, doc))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        hits = [item[2] for item in scored[: args.top_k]]

        if not hits:
            return ToolExecutionOutput(
                output=(
                    f"No results matched '{cleaned}'. Try broader or simpler keywords "
                    "(for example: 'python', 'asyncio', 'pydantic', 'agent', 'session', 'security')."
                ),
                metadata={"query": cleaned, "top_k": args.top_k, "count": 0, "doc_ids": []},
            )

        lines: list[str] = []
        for rank, doc in enumerate(hits, start=1):
            lines.append(f"[{rank}] {doc.title} ({doc.source})\n    {doc.snippet}")

        return ToolExecutionOutput(
            output="\n".join(lines),
            metadata={
                "query": cleaned,
                "top_k": args.top_k,
                "count": len(hits),
                "doc_ids": [doc.doc_id for doc in hits],
            },
        )
