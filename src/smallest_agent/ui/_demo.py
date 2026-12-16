"""Offline scripted ProviderAdapter for `--demo` mode without importing `llm/`."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

from smallest_agent.types import (
    AssistantDone,
    AssistantEvent,
    LLMRequest,
    TextDelta,
    ThinkingDelta,
    TokenUsage,
    ToolCall,
    ToolCallDelta,
    ToolMessage,
    UserMessage,
)


class _DemoAdapter:
    """Minimal scripted adapter conforming to `ProviderAdapter` for offline demos."""

    async def stream(self, req: LLMRequest) -> AsyncIterator[AssistantEvent]:
        last_user = ""
        trailing_tools: list[ToolMessage] = []
        for msg in reversed(req.messages):
            if isinstance(msg, ToolMessage):
                trailing_tools.append(msg)
            elif isinstance(msg, UserMessage):
                last_user = msg.content
                break

        if trailing_tools:
            latest = list(reversed(trailing_tools))
            summary_parts = [
                f"{tm.tool_name}: {tm.output or tm.error or 'ok'}" for tm in latest
            ]
            thought = "Tool results received; formatting concise demo reply."
            answer = f"[demo] Completed tool step(s): {'; '.join(summary_parts)}"
            yield ThinkingDelta(delta=thought)
            await asyncio.sleep(0)
            for chunk in (answer[:24], answer[24:]):
                if chunk:
                    yield TextDelta(delta=chunk)
                    await asyncio.sleep(0)
            yield AssistantDone(
                text=answer,
                thought=thought,
                tool_calls=[],
                finish_reason="stop",
                usage=TokenUsage(prompt_tokens=20, completion_tokens=16, total_tokens=36),
            )
            return

        lowered = last_user.lower()
        if "weather" in lowered or "天气" in lowered:
            city = "Shanghai" if "shanghai" in lowered or "上海" in lowered else "Beijing"
            args = {"city": city}
            raw_args = json.dumps(args)
            call = ToolCall(id="demo_call_1", name="weather", arguments=args, raw_arguments=raw_args)
            thought = f"Checking weather tool for {city}."
            yield ThinkingDelta(delta=thought)
            await asyncio.sleep(0)
            yield ToolCallDelta(index=0, call_id=call.id, name=call.name, arguments_delta=raw_args)
            await asyncio.sleep(0)
            yield AssistantDone(
                text="",
                thought=thought,
                tool_calls=[call],
                finish_reason="tool_calls",
                usage=TokenUsage(prompt_tokens=18, completion_tokens=12, total_tokens=30),
            )
            return

        if "calc" in lowered or "计算" in lowered or "+" in lowered or "*" in lowered:
            expr = "6 * 7"
            args = {"expression": expr}
            raw_args = json.dumps(args)
            call = ToolCall(
                id="demo_call_1",
                name="calculator",
                arguments=args,
                raw_arguments=raw_args,
            )
            thought = f"Evaluating arithmetic expression {expr} via calculator."
            yield ThinkingDelta(delta=thought)
            await asyncio.sleep(0)
            yield ToolCallDelta(index=0, call_id=call.id, name=call.name, arguments_delta=raw_args)
            await asyncio.sleep(0)
            yield AssistantDone(
                text="",
                thought=thought,
                tool_calls=[call],
                finish_reason="tool_calls",
                usage=TokenUsage(prompt_tokens=18, completion_tokens=12, total_tokens=30),
            )
            return

        thought = "Preparing direct offline demo response."
        answer = f"[demo] Echoing your prompt: {last_user}"
        yield ThinkingDelta(delta=thought)
        await asyncio.sleep(0)
        for idx in range(0, len(answer), 16):
            yield TextDelta(delta=answer[idx : idx + 16])
            await asyncio.sleep(0)
        yield AssistantDone(
            text=answer,
            thought=thought,
            tool_calls=[],
            finish_reason="stop",
            usage=TokenUsage(prompt_tokens=14, completion_tokens=12, total_tokens=26),
        )


def create_demo_adapter() -> _DemoAdapter:
    """Construct the offline scripted demo adapter."""
    return _DemoAdapter()
