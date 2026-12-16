"""Deterministic token estimation and provider-usage calibration helpers."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence

from smallest_agent.types import (
    AssistantMessage,
    Message,
    TokenUsage,
    ToolDefinition,
    UserMessage,
)


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3000 <= code <= 0x303F
        or 0xFF00 <= code <= 0xFFEF
    )


def estimate_text_tokens(text: str) -> int:
    """Estimate tokens deterministically with distinct CJK (~0.8/char) vs ASCII (~0.25/char) weights."""
    if not text:
        return 0
    cjk_count = sum(1 for ch in text if _is_cjk_char(ch))
    non_cjk_count = len(text) - cjk_count
    return max(1, math.ceil(cjk_count * 0.8 + non_cjk_count * 0.25))


def estimate_message_tokens(msg: Message, *, max_tool_output_chars: int = 8000) -> int:
    """Estimate wire token cost of a single domain `Message` including framing overhead."""
    tokens = 4
    if isinstance(msg, UserMessage):
        tokens += estimate_text_tokens(msg.to_llm_content())
    elif isinstance(msg, AssistantMessage):
        tokens += estimate_text_tokens(msg.content)
        for tc in msg.tool_calls:
            raw_args = (
                tc.raw_arguments
                if tc.raw_arguments
                else json.dumps(tc.arguments or {}, ensure_ascii=False, separators=(",", ":"))
            )
            tokens += 6 + estimate_text_tokens(tc.name) + estimate_text_tokens(raw_args)
    else:
        tokens += 4 + estimate_text_tokens(msg.tool_call_id)
        tokens += estimate_text_tokens(msg.to_llm_content(max_chars=max_tool_output_chars))
    return tokens


def estimate_tool_tokens(tools: Sequence[ToolDefinition]) -> int:
    """Estimate wire token cost of registered `ToolDefinition` schemas."""
    total = 0
    for tool in tools:
        schema_str = json.dumps(tool.input_schema, ensure_ascii=False, separators=(",", ":"))
        total += (
            12
            + estimate_text_tokens(tool.name)
            + estimate_text_tokens(tool.description)
            + estimate_text_tokens(schema_str)
        )
    return total


def estimate_context_tokens(
    system_prompt: str,
    tools: Sequence[ToolDefinition],
    messages: Sequence[Message],
    *,
    max_tool_output_chars: int = 8000,
) -> int:
    """Deterministically estimate full request tokens across system prompt, tools, and messages."""
    total = 3
    if system_prompt:
        total += 4 + estimate_text_tokens(system_prompt)
    total += estimate_tool_tokens(tools)
    total += sum(
        estimate_message_tokens(m, max_tool_output_chars=max_tool_output_chars) for m in messages
    )
    return total


def estimate_calibrated_tokens(
    system_prompt: str,
    tools: Sequence[ToolDefinition],
    messages: Sequence[Message],
    *,
    latest_usage: TokenUsage | None = None,
    subsequent_messages: Sequence[Message] = (),
    max_tool_output_chars: int = 8000,
) -> int:
    """Calibrate token estimate from latest provider `usage` plus incremental messages when available."""
    if latest_usage is not None:
        observed = latest_usage.prompt_tokens + latest_usage.completion_tokens
        if observed > 0:
            delta = sum(
                estimate_message_tokens(m, max_tool_output_chars=max_tool_output_chars)
                for m in subsequent_messages
            )
            return observed + delta
    return estimate_context_tokens(
        system_prompt,
        tools,
        messages,
        max_tool_output_chars=max_tool_output_chars,
    )


def _scale_post_compaction_tokens(
    raw_after: int,
    *,
    estimated_before: int,
    tokens_before: int,
) -> int:
    """Project `raw_after` onto the provider-calibrated `tokens_before` scale when applicable."""
    if estimated_before > 0 and 0 < tokens_before < estimated_before:
        return max(1, round(raw_after * (tokens_before / estimated_before)))
    return raw_after
