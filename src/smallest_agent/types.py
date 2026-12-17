"""Shared Pydantic v2 data contracts, events, session entries, and protocol validators."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def new_id() -> str:
    """Return a unique hex identifier."""
    return uuid4().hex


class ProtocolValidationError(ValueError):
    """Raised when a message sequence violates Assistant tool_call <-> ToolMessage pairing."""


ToolErrorCode = Literal[
    "UNKNOWN_TOOL",
    "INVALID_JSON",
    "INVALID_ARGUMENTS",
    "PERMISSION_DENIED",
    "USER_REJECTED",
    "NOT_FOUND",
    "ACCESS_DENIED",
    "TIMEOUT",
    "EXECUTION_ERROR",
    "INTERRUPTED",
]


class ToolCall(BaseModel, frozen=True):
    """A tool invocation emitted by the LLM."""

    id: str
    name: str
    arguments: dict[str, Any] | None = None
    raw_arguments: str = ""
    parse_error: str | None = None


class ToolResult(BaseModel, frozen=True):
    """Unified tool execution outcome with self-healing hints and truncation anchors."""

    tool_call_id: str
    tool_name: str
    ok: bool
    output: str = ""
    error_code: ToolErrorCode | None = None
    error: str | None = None
    hint: str | None = None
    interrupted: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)
    duration_ms: int = 0

    @model_validator(mode="after")
    def _enforce_empty_output_on_failure(self) -> ToolResult:
        if (not self.ok or self.interrupted) and self.output != "":
            object.__setattr__(self, "output", "")
        return self

    def to_llm_content(self, max_chars: int | None = None) -> str:
        """Serialize as role='tool' wire content for the LLM."""
        if self.interrupted:
            return json.dumps(
                {
                    "ok": False,
                    "output": "",
                    "error": self.error or "用户中断",
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
        if self.ok:
            if max_chars is not None and len(self.output) > max_chars:
                omitted = len(self.output) - max_chars
                next_cursor = self.metadata.get("next_cursor")
                if next_cursor is not None and str(next_cursor) != "":
                    return (
                        f"{self.output[:max_chars]}\n"
                        f"... [TRUNCATED: omitted {omitted} chars; continue with cursor={next_cursor!r}]"
                    )
                return (
                    f"{self.output[:max_chars]}\n"
                    f"... [TRUNCATED: omitted {omitted} chars; narrow query parameters if needed]"
                )
            return self.output
        payload: dict[str, Any] = {
            "ok": False,
            "error_code": self.error_code or "EXECUTION_ERROR",
            "error": self.error or "Tool execution failed",
            "hint": self.hint,
        }
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


class UserMessage(BaseModel, frozen=True):
    role: Literal["user"] = "user"
    content: str
    reminders: list[str] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=utc_now)

    def to_llm_content(self, compaction_block: str = "") -> str:
        """Assemble deterministic wire user content with optional compaction block and reminders."""
        parts: list[str] = []
        if compaction_block.strip():
            parts.append(compaction_block.strip())
        parts.append(self.content)
        clean_reminders = [r for r in self.reminders if r.strip()]
        if clean_reminders:
            reminder_body = "\n".join(f"- {r}" for r in clean_reminders)
            parts.append(f"<system-reminder>\n{reminder_body}\n</system-reminder>")
        return "\n\n".join(parts)


class AssistantMessage(BaseModel, frozen=True):
    """Assistant message persisted in conversation history.

    Intentionally excludes any `thought` field so reasoning never leaks into future prompts.
    """

    role: Literal["assistant"] = "assistant"
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    interrupted: bool = False
    timestamp: datetime = Field(default_factory=utc_now)


class ToolMessage(BaseModel, frozen=True):
    role: Literal["tool"] = "tool"
    tool_call_id: str
    tool_name: str
    output: str = ""
    ok: bool = True
    error_code: ToolErrorCode | None = None
    error: str | None = None
    hint: str | None = None
    interrupted: bool = False
    pruned: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=utc_now)

    @classmethod
    def from_result(cls, result: ToolResult) -> ToolMessage:
        """Build a ToolMessage paired with a ToolResult."""
        return cls(
            tool_call_id=result.tool_call_id,
            tool_name=result.tool_name,
            output=result.output,
            ok=result.ok,
            error_code=result.error_code,
            error=result.error,
            hint=result.hint,
            interrupted=result.interrupted,
            metadata=dict(result.metadata),
        )

    def to_llm_content(self, max_chars: int | None = None) -> str:
        """Serialize this tool message for LLM consumption using ToolResult rules."""
        return ToolResult(
            tool_call_id=self.tool_call_id,
            tool_name=self.tool_name,
            ok=self.ok,
            output=self.output,
            error_code=self.error_code,
            error=self.error,
            hint=self.hint,
            interrupted=self.interrupted,
            metadata=dict(self.metadata),
        ).to_llm_content(max_chars=max_chars)


Message = Annotated[
    UserMessage | AssistantMessage | ToolMessage,
    Field(discriminator="role"),
]


def validate_protocol_sequence(messages: Sequence[Message]) -> None:
    """Validate 1:1 ordered pairing between AssistantMessage.tool_calls and ToolMessage entries."""
    idx = 0
    total = len(messages)
    while idx < total:
        msg = messages[idx]
        if isinstance(msg, ToolMessage):
            raise ProtocolValidationError(
                f"Orphan ToolMessage at index {idx} for tool_call_id={msg.tool_call_id!r}."
            )
        if isinstance(msg, AssistantMessage) and msg.tool_calls:
            expected = len(msg.tool_calls)
            if idx + expected >= total:
                raise ProtocolValidationError(
                    f"AssistantMessage at index {idx} has {expected} tool_calls, "
                    f"but only {total - idx - 1} following messages exist."
                )
            for offset, tc in enumerate(msg.tool_calls, start=1):
                follow = messages[idx + offset]
                if not isinstance(follow, ToolMessage):
                    raise ProtocolValidationError(
                        f"Expected ToolMessage at index {idx + offset} for tool_call_id={tc.id!r}, "
                        f"got role={follow.role!r}."
                    )
                if follow.tool_call_id != tc.id:
                    raise ProtocolValidationError(
                        f"Mismatched tool_call_id at index {idx + offset}: "
                        f"expected {tc.id!r}, got {follow.tool_call_id!r}."
                    )
            idx += expected + 1
        else:
            idx += 1


class TokenUsage(BaseModel, frozen=True):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )


class ErrorInfo(BaseModel, frozen=True):
    code: str
    message: str
    retryable: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


class ToolContext(BaseModel, frozen=True):
    session_id: str
    cwd: Path


class ToolDefinition(BaseModel, frozen=True):
    name: str
    description: str
    input_schema: dict[str, Any]
    read_only: bool = True
    timeout_s: float | None = None


class LLMRequest(BaseModel, frozen=True):
    system_prompt: str = ""
    messages: list[Message] = Field(default_factory=list)
    tools: list[ToolDefinition] = Field(default_factory=list)
    model: str | None = None
    temperature: float | None = None
    timeout_s: float = 60.0


class ThinkingDelta(BaseModel, frozen=True):
    type: Literal["thinking_delta"] = "thinking_delta"
    delta: str


class TextDelta(BaseModel, frozen=True):
    type: Literal["text_delta"] = "text_delta"
    delta: str


class ToolCallDelta(BaseModel, frozen=True):
    type: Literal["tool_call_delta"] = "tool_call_delta"
    index: int
    call_id: str | None = None
    name: str | None = None
    arguments_delta: str = ""


class AssistantDone(BaseModel, frozen=True):
    type: Literal["assistant_done"] = "assistant_done"
    text: str = ""
    thought: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: Literal["stop", "tool_calls", "length"] = "stop"
    usage: TokenUsage | None = None


AssistantEvent = Annotated[
    ThinkingDelta | TextDelta | ToolCallDelta | AssistantDone,
    Field(discriminator="type"),
]


class AgentContext(BaseModel, frozen=True):
    """Read-only runtime snapshot passed into stateless runtime/loop.py."""

    turn_id: str = Field(default_factory=new_id)
    system_prompt: str = ""
    history: list[Message] = Field(default_factory=list)
    user_input: str
    user_reminders: list[str] = Field(default_factory=list)
    user_compaction_block: str = ""
    tool_context: ToolContext
    max_steps: int = Field(default=8, ge=1)
    model: str | None = None
    temperature: float | None = None
    request_timeout_s: float = Field(default=60.0, gt=0)
    tool_timeout_s: float = Field(default=30.0, gt=0)


TurnStatus = Literal["completed", "max_steps", "interrupted", "error"]
StepOutcome = Literal["continue", "completed", "max_steps", "interrupted", "error"]


class TurnResult(BaseModel, frozen=True):
    turn_id: str
    session_id: str
    status: TurnStatus
    final_answer: str = ""
    steps_executed: int = 0
    new_messages: list[Message] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    error: ErrorInfo | None = None


class CancelToken:
    """Cooperative cancellation token backed by asyncio.Event."""

    def __init__(self) -> None:
        self._event = asyncio.Event()
        self._reason: str = "用户中断"

    def cancel(self, reason: str = "用户中断") -> None:
        self._reason = reason
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str:
        return self._reason

    async def wait(self) -> None:
        await self._event.wait()


class _BaseAgentEvent(BaseModel, frozen=True):
    event_id: str = Field(default_factory=new_id)
    timestamp: datetime = Field(default_factory=utc_now)
    turn_id: str
    step: int = 0


class TurnStartEvent(_BaseAgentEvent):
    type: Literal["turn_start"] = "turn_start"
    session_id: str
    user_message: UserMessage
    recalled_memories: list[str] = Field(default_factory=list)


class TurnEndEvent(_BaseAgentEvent):
    type: Literal["turn_end"] = "turn_end"
    result: TurnResult
    error: ErrorInfo | None = None


class StepStartEvent(_BaseAgentEvent):
    type: Literal["step_start"] = "step_start"


class StepEndEvent(_BaseAgentEvent):
    type: Literal["step_end"] = "step_end"
    outcome: StepOutcome
    duration_ms: int = 0


class AssistantStartEvent(_BaseAgentEvent):
    type: Literal["assistant_start"] = "assistant_start"


class ThinkingDeltaEvent(_BaseAgentEvent):
    type: Literal["thinking_delta"] = "thinking_delta"
    delta: str


class TextDeltaEvent(_BaseAgentEvent):
    type: Literal["text_delta"] = "text_delta"
    delta: str


class ToolCallDeltaEvent(_BaseAgentEvent):
    type: Literal["tool_call_delta"] = "tool_call_delta"
    index: int
    call_id: str | None = None
    name: str | None = None
    arguments_delta: str = ""


class AssistantEndEvent(_BaseAgentEvent):
    type: Literal["assistant_end"] = "assistant_end"
    message: AssistantMessage
    thought: str = ""
    finish_reason: Literal["stop", "tool_calls", "length", "interrupted", "error"] = "stop"
    usage: TokenUsage | None = None
    duration_ms: int = 0


class ToolStartEvent(_BaseAgentEvent):
    type: Literal["tool_start"] = "tool_start"
    call: ToolCall


class ToolApprovalRequestedEvent(_BaseAgentEvent):
    type: Literal["tool_approval_requested"] = "tool_approval_requested"
    call_id: str
    tool_name: str
    arguments: dict[str, Any] | None = None
    raw_arguments: str = ""


class ToolApprovalResolvedEvent(_BaseAgentEvent):
    type: Literal["tool_approval_resolved"] = "tool_approval_resolved"
    call_id: str
    tool_name: str
    approved: bool
    reason: str | None = None


class ToolEndEvent(_BaseAgentEvent):
    type: Literal["tool_end"] = "tool_end"
    call: ToolCall
    result: ToolResult
    duration_ms: int = 0
    skipped: bool = False


class ContextCompactedEvent(_BaseAgentEvent):
    type: Literal["context_compacted"] = "context_compacted"
    mode: Literal["structured", "sliding_window"]
    trigger: Literal["threshold", "context_overflow"] = "threshold"
    revision: int
    tokens_before: int
    tokens_after: int
    compacted_turns: int
    fallback_reason: str | None = None


AgentEvent = Annotated[
    TurnStartEvent
    | TurnEndEvent
    | StepStartEvent
    | StepEndEvent
    | AssistantStartEvent
    | ThinkingDeltaEvent
    | TextDeltaEvent
    | ToolCallDeltaEvent
    | AssistantEndEvent
    | ToolStartEvent
    | ToolApprovalRequestedEvent
    | ToolApprovalResolvedEvent
    | ToolEndEvent
    | ContextCompactedEvent,
    Field(discriminator="type"),
]


class _BaseSessionEntry(BaseModel, frozen=True):
    entry_id: str = Field(default_factory=new_id)
    timestamp: datetime = Field(default_factory=utc_now)


class SessionHeaderEntry(_BaseSessionEntry):
    type: Literal["session_header"] = "session_header"
    session_id: str
    title: str = ""
    system_prompt: str = ""
    context_window_tokens: int | None = None
    created_at: datetime = Field(default_factory=utc_now)


class MessageEntry(_BaseSessionEntry):
    type: Literal["message"] = "message"
    message: Message


class DeterministicFacts(BaseModel, frozen=True):
    """Programmatically extracted deterministic tail preventing summary drift."""

    files_read: list[str] = Field(default_factory=list)
    dirs_listed: list[str] = Field(default_factory=list)
    todo_refs: list[str] = Field(default_factory=list)
    tool_facts: list[str] = Field(default_factory=list)
    referenced_paths: list[str] = Field(default_factory=list)

    def render(self) -> str:
        """Render `<deterministic_facts>...</deterministic_facts>` block, or `''` if empty."""
        sections: list[str] = []
        if self.files_read:
            sections.append("files_read:\n" + "\n".join(f"- {item}" for item in self.files_read))
        if self.dirs_listed:
            sections.append("dirs_listed:\n" + "\n".join(f"- {item}" for item in self.dirs_listed))
        if self.todo_refs:
            sections.append("todo_refs:\n" + "\n".join(f"- {item}" for item in self.todo_refs))
        if self.tool_facts:
            sections.append("tool_facts:\n" + "\n".join(f"- {item}" for item in self.tool_facts))
        if self.referenced_paths:
            sections.append(
                "referenced_paths:\n" + "\n".join(f"- {item}" for item in self.referenced_paths)
            )
        if not sections:
            return ""
        body = "\n".join(sections)
        return f"<deterministic_facts>\n{body}\n</deterministic_facts>"


class CompactionEntry(_BaseSessionEntry):
    type: Literal["compaction"] = "compaction"
    mode: Literal["structured", "sliding_window"] = "structured"
    trigger: Literal["threshold", "context_overflow"] = "threshold"
    summary: str = ""
    deterministic_facts: DeterministicFacts = Field(default_factory=DeterministicFacts)
    first_kept_entry_id: str = ""
    compacted_count: int = 0
    compacted_turns: int = 0
    revision: int = 1
    tokens_before: int = 0
    tokens_after: int = 0
    fallback_reason: str | None = None

    def render_block(self) -> str:
        """Combine `<compaction_summary>...</compaction_summary>` with `deterministic_facts.render()`."""
        parts: list[str] = []
        cleaned_summary = self.summary.strip()
        if cleaned_summary:
            parts.append(f"<compaction_summary>\n{cleaned_summary}\n</compaction_summary>")
        facts_block = self.deterministic_facts.render()
        if facts_block:
            parts.append(facts_block)
        return "\n\n".join(parts)


class MemoryItem(BaseModel, frozen=True):
    """Human-editable memory entry stored per-session in `memory.md`."""

    content: str
    source: str = "user"
    timestamp: datetime | None = None


SessionEntry = Annotated[
    SessionHeaderEntry | MessageEntry | CompactionEntry,
    Field(discriminator="type"),
]


class ContextSnapshot(BaseModel, frozen=True):
    """Assembled prompt/history inputs produced by a `ContextBuilder` for one turn."""

    system_prompt: str
    history: list[Message] = Field(default_factory=list)
    recalled_memories: list[str] = Field(default_factory=list)
    pending_entries: list[SessionEntry] = Field(default_factory=list)
    user_reminders: list[str] = Field(default_factory=list)
    compaction_block: str = ""
    estimated_tokens: int = 0
    context_window_tokens: int = 128000
    usage_ratio: float = 0.0
    active_compaction: CompactionEntry | None = None
    compaction_event: ContextCompactedEvent | None = None


class SessionStateSummary(BaseModel, frozen=True):
    """Read-only aggregated session state view for UI panes and CLI inspection."""

    session_id: str
    title: str = ""
    estimated_tokens: int = 0
    context_window_tokens: int = 128000
    usage_ratio: float = 0.0
    compaction_count: int = 0
    active_compaction: CompactionEntry | None = None
    todos: list[dict[str, Any]] = Field(default_factory=list)
    memories: list[MemoryItem] = Field(default_factory=list)
    traces_count: int = 0
