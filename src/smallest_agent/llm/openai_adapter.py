"""Thin AsyncOpenAI streaming transport adapter implementing ProviderAdapter."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, Literal

import openai

from smallest_agent.config import Settings, load_config
from smallest_agent.llm.base import ProviderError
from smallest_agent.llm.think_parser import ThinkStreamParser
from smallest_agent.types import (
    AssistantDone,
    AssistantEvent,
    AssistantMessage,
    LLMRequest,
    TextDelta,
    ThinkingDelta,
    TokenUsage,
    ToolCall,
    ToolCallDelta,
    ToolDefinition,
    ToolMessage,
    UserMessage,
)

FinishReason = Literal["stop", "tool_calls", "length"]


@dataclass
class _ToolCallAccumulator:
    index: int
    call_id: str = ""
    name: str = ""
    arg_parts: list[str] = field(default_factory=list)


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _extract_reasoning_delta(delta: Any) -> str | None:
    """Extract native reasoning_content / reasoning from delta or Pydantic model_extra."""
    for key in ("reasoning_content", "reasoning"):
        val = _get_field(delta, key)
        if val:
            return str(val)
    if not isinstance(delta, Mapping):
        model_extra = getattr(delta, "model_extra", None)
        if isinstance(model_extra, Mapping):
            for key in ("reasoning_content", "reasoning"):
                val = model_extra.get(key)
                if val:
                    return str(val)
    return None


def _extract_usage(raw_usage: Any) -> TokenUsage | None:
    if raw_usage is None:
        return None
    return TokenUsage(
        prompt_tokens=int(_get_field(raw_usage, "prompt_tokens", 0) or 0),
        completion_tokens=int(_get_field(raw_usage, "completion_tokens", 0) or 0),
        total_tokens=int(_get_field(raw_usage, "total_tokens", 0) or 0),
    )


def _normalize_finish_reason(raw: str | None, *, has_tool_calls: bool) -> FinishReason:
    if raw in ("stop", "tool_calls", "length"):
        return raw
    if raw in ("function_call", "tool_use"):
        return "tool_calls"
    return "tool_calls" if has_tool_calls else "stop"


def _finalize_tool_calls(accumulators: dict[int, _ToolCallAccumulator]) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for idx in sorted(accumulators):
        acc = accumulators[idx]
        raw_args = "".join(acc.arg_parts)
        call_id = acc.call_id or f"call_{idx}"
        if not raw_args.strip():
            calls.append(
                ToolCall(
                    id=call_id,
                    name=acc.name,
                    arguments={},
                    raw_arguments=raw_args,
                    parse_error=None,
                )
            )
            continue
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError as exc:
            calls.append(
                ToolCall(
                    id=call_id,
                    name=acc.name,
                    arguments=None,
                    raw_arguments=raw_args,
                    parse_error=f"Invalid JSON at pos {exc.pos}: {exc.msg}",
                )
            )
            continue
        if not isinstance(parsed, dict):
            calls.append(
                ToolCall(
                    id=call_id,
                    name=acc.name,
                    arguments=None,
                    raw_arguments=raw_args,
                    parse_error=(
                        f"Expected JSON object for tool arguments, got {type(parsed).__name__}."
                    ),
                )
            )
            continue
        calls.append(
            ToolCall(
                id=call_id,
                name=acc.name,
                arguments=parsed,
                raw_arguments=raw_args,
                parse_error=None,
            )
        )
    return calls


_CONTEXT_OVERFLOW_RE = re.compile(
    r"context_length_exceeded"
    r"|maximum context length"
    r"|prompt is too long"
    r"|too many tokens"
    r"|exceeds the context window"
    r"|exceed(?:s)?\s+(?:the\s+)?(?:context\s+limit|maximum\s+number\s+of\s+tokens)"
    r"|longer than the maximum model length"
    r"|input\s+(?:is\s+|length\b[^\n.]{0,40}too long|tokens?\b[^\n.]{0,40}too long)",
    re.IGNORECASE,
)

_NON_OVERFLOW_PROVIDER_CODES: frozenset[str] = frozenset(
    {
        "RATE_LIMIT",
        "AUTHENTICATION_ERROR",
        "PERMISSION_DENIED",
        "TIMEOUT",
        "CONNECTION_ERROR",
        "SERVER_ERROR",
    }
)


def _iter_exception_signals(exc: Exception) -> tuple[list[str], list[str]]:
    """Collect candidate error codes and message strings from `exc` and its `body`."""
    codes: list[str] = []
    texts: list[str] = []

    raw_code = getattr(exc, "code", None)
    if isinstance(raw_code, str) and raw_code.strip():
        codes.append(raw_code.strip())

    raw_msg = getattr(exc, "message", None)
    if isinstance(raw_msg, str) and raw_msg.strip():
        texts.append(raw_msg.strip())

    str_exc = str(exc).strip()
    if str_exc:
        texts.append(str_exc)

    body = getattr(exc, "body", None)
    if isinstance(body, Mapping):
        body_code = body.get("code")
        if isinstance(body_code, str) and body_code.strip():
            codes.append(body_code.strip())
        for key in ("message", "detail", "error_description"):
            val = body.get(key)
            if isinstance(val, str) and val.strip():
                texts.append(val.strip())
        nested_err = body.get("error")
        if isinstance(nested_err, Mapping):
            err_code = nested_err.get("code")
            if isinstance(err_code, str) and err_code.strip():
                codes.append(err_code.strip())
            for key in ("message", "detail", "type"):
                val = nested_err.get(key)
                if isinstance(val, str) and val.strip():
                    texts.append(val.strip())
        elif isinstance(nested_err, str) and nested_err.strip():
            texts.append(nested_err.strip())
    elif isinstance(body, str) and body.strip():
        texts.append(body.strip())

    return codes, texts


def _is_context_overflow_exception(exc: Exception) -> bool:
    """Return True if an exception represents a model context-window overflow error."""
    codes, texts = _iter_exception_signals(exc)
    if any(code.lower() == "context_length_exceeded" for code in codes):
        return True
    return any(_CONTEXT_OVERFLOW_RE.search(text) for text in texts)


def _classify_exception(exc: Exception) -> tuple[str, str, bool]:
    """Return `(error_code, message, retryable_pre_stream)` for transport exceptions."""
    if isinstance(exc, ProviderError):
        if exc.code.upper() not in _NON_OVERFLOW_PROVIDER_CODES and _is_context_overflow_exception(
            exc
        ):
            return "CONTEXT_LENGTH_EXCEEDED", exc.message, False
        return exc.code, exc.message, exc.retryable
    if isinstance(exc, (openai.APITimeoutError, TimeoutError)):
        msg = str(exc) or "LLM request timed out."
        return "TIMEOUT", msg, True
    if isinstance(exc, openai.RateLimitError):
        return "RATE_LIMIT", str(exc) or "Rate limit exceeded (429).", True
    if isinstance(exc, openai.InternalServerError):
        return "SERVER_ERROR", str(exc) or "Upstream server error (5xx).", True
    if isinstance(exc, openai.APIConnectionError):
        return "CONNECTION_ERROR", str(exc) or "Failed to connect to LLM provider.", True
    if isinstance(exc, openai.AuthenticationError):
        return "AUTHENTICATION_ERROR", str(exc) or "Authentication failed.", False
    if isinstance(exc, openai.PermissionDeniedError):
        return "PERMISSION_DENIED", str(exc) or "Permission denied.", False
    if isinstance(exc, openai.BadRequestError):
        msg = str(exc) or "Invalid request."
        if _is_context_overflow_exception(exc):
            return "CONTEXT_LENGTH_EXCEEDED", msg, False
        return "BAD_REQUEST", msg, False
    if isinstance(exc, openai.NotFoundError):
        return "NOT_FOUND", str(exc) or "Model or endpoint not found.", False
    if isinstance(exc, openai.UnprocessableEntityError):
        msg = str(exc) or "Unprocessable entity."
        if _is_context_overflow_exception(exc):
            return "CONTEXT_LENGTH_EXCEEDED", msg, False
        return "UNPROCESSABLE_ENTITY", msg, False
    if isinstance(exc, openai.APIStatusError):
        status = getattr(exc, "status_code", 0) or 0
        msg = str(exc) or f"Provider returned HTTP {status}."
        if status in (400, 413, 422) and _is_context_overflow_exception(exc):
            return "CONTEXT_LENGTH_EXCEEDED", msg, False
        if status == 429:
            return "RATE_LIMIT", str(exc) or "Rate limit exceeded (429).", True
        if status >= 500:
            return "SERVER_ERROR", str(exc) or f"Upstream server error ({status}).", True
        return f"HTTP_{status}", msg, False
    if isinstance(exc, (ConnectionError, OSError)):
        return "CONNECTION_ERROR", str(exc) or "Network connection error.", True
    if isinstance(exc, openai.OpenAIError):
        return "OPENAI_ERROR", str(exc) or "OpenAI client error.", False
    return "PROVIDER_ERROR", str(exc) or type(exc).__name__, False


async def _close_stream(stream: Any) -> None:
    if stream is None:
        return
    for method_name in ("aclose", "close"):
        fn = getattr(stream, method_name, None)
        if callable(fn):
            with suppress(Exception):
                result = fn()
                if inspect.isawaitable(result):
                    await result
            return


class OpenAIAdapter:
    """ProviderAdapter backed by OpenAI-compatible streaming Chat Completions."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: Any | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        max_retries: int | None = None,
        request_timeout_s: float | None = None,
        max_tool_output_chars: int | None = None,
        retry_base_delay_s: float = 0.5,
    ) -> None:
        cfg = settings if settings is not None else load_config()
        self._client = client
        self._api_key = api_key if api_key is not None else cfg.openai_api_key
        self._base_url = base_url if base_url is not None else cfg.openai_base_url
        self._model = model if model is not None else cfg.openai_model
        self._max_retries = max_retries if max_retries is not None else cfg.max_retries
        self._request_timeout_s = (
            request_timeout_s if request_timeout_s is not None else cfg.request_timeout_s
        )
        self._max_tool_output_chars = (
            max_tool_output_chars
            if max_tool_output_chars is not None
            else cfg.max_tool_output_chars
        )
        self._retry_base_delay_s = retry_base_delay_s

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise ProviderError(
                code="MISSING_API_KEY",
                message="OPENAI_API_KEY is not configured.",
                retryable=False,
                partial=False,
            )
        # Disable SDK-level retries so pre-first-event vs mid-stream retry boundaries remain exact.
        self._client = openai.AsyncOpenAI(
            api_key=self._api_key,
            base_url=self._base_url,
            timeout=self._request_timeout_s,
            max_retries=0,
        )
        return self._client

    def build_messages(self, req: LLMRequest) -> list[dict[str, Any]]:
        """Map `LLMRequest.system_prompt` and domain `Message`s to OpenAI wire messages."""
        wire: list[dict[str, Any]] = []
        if req.system_prompt:
            wire.append({"role": "system", "content": req.system_prompt})

        for msg in req.messages:
            if isinstance(msg, UserMessage):
                wire.append({"role": "user", "content": msg.to_llm_content()})
            elif isinstance(msg, AssistantMessage):
                entry: dict[str, Any] = {
                    "role": "assistant",
                    "content": msg.content,
                }
                if msg.tool_calls:
                    entry["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": (
                                    tc.raw_arguments
                                    if tc.raw_arguments
                                    else json.dumps(tc.arguments or {}, ensure_ascii=False)
                                ),
                            },
                        }
                        for tc in msg.tool_calls
                    ]
                wire.append(entry)
            elif isinstance(msg, ToolMessage):
                wire.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id,
                        "content": msg.to_llm_content(max_chars=self._max_tool_output_chars),
                    }
                )
        return wire

    def build_tools(self, tools: Sequence[ToolDefinition]) -> list[dict[str, Any]]:
        """Map `ToolDefinition`s to OpenAI function tool schemas (without `strict`)."""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                },
            }
            for tool in tools
        ]

    def build_payload(self, req: LLMRequest) -> dict[str, Any]:
        """Build kwargs passed to `client.chat.completions.create(...)`."""
        timeout_s = (
            req.timeout_s if "timeout_s" in req.model_fields_set else self._request_timeout_s
        )
        payload: dict[str, Any] = {
            "model": req.model or self._model,
            "messages": self.build_messages(req),
            "stream": True,
            "stream_options": {"include_usage": True},
            "timeout": timeout_s,
        }
        if req.tools:
            payload["tools"] = self.build_tools(req.tools)
        if req.temperature is not None:
            payload["temperature"] = req.temperature
        return payload

    async def stream(self, req: LLMRequest) -> AsyncIterator[AssistantEvent]:
        """Stream normalized `AssistantEvent`s with pre-stream retry and mid-stream isolation."""
        client = self._get_client()
        payload = self.build_payload(req)
        timeout_s = float(payload["timeout"])

        attempt = 0
        while True:
            yielded_any = False
            parser = ThinkStreamParser()
            text_parts: list[str] = []
            thought_parts: list[str] = []
            tool_accumulators: dict[int, _ToolCallAccumulator] = {}
            raw_finish_reason: str | None = None
            usage: TokenUsage | None = None
            raw_stream: Any = None

            try:
                raw_stream = await asyncio.wait_for(
                    client.chat.completions.create(**payload),
                    timeout=timeout_s,
                )
                chunk_iter = raw_stream.__aiter__()
                while True:
                    try:
                        chunk = await asyncio.wait_for(chunk_iter.__anext__(), timeout=timeout_s)
                    except StopAsyncIteration:
                        break

                    chunk_usage = _extract_usage(_get_field(chunk, "usage"))
                    if chunk_usage is not None:
                        usage = chunk_usage

                    choices = _get_field(chunk, "choices") or []
                    if not choices:
                        continue

                    choice = choices[0]
                    finish_reason = _get_field(choice, "finish_reason")
                    if finish_reason is not None:
                        raw_finish_reason = str(finish_reason)

                    delta = _get_field(choice, "delta")
                    if delta is None:
                        continue

                    reasoning_delta = _extract_reasoning_delta(delta)
                    if reasoning_delta:
                        thought_parts.append(reasoning_delta)
                        yielded_any = True
                        yield ThinkingDelta(delta=reasoning_delta)

                    content_delta = _get_field(delta, "content")
                    if content_delta:
                        for ev in parser.feed(str(content_delta)):
                            if isinstance(ev, ThinkingDelta):
                                thought_parts.append(ev.delta)
                            else:
                                text_parts.append(ev.delta)
                            yielded_any = True
                            yield ev

                    raw_tool_calls = _get_field(delta, "tool_calls") or []
                    for tc_delta in raw_tool_calls:
                        raw_idx = _get_field(tc_delta, "index")
                        idx = int(raw_idx) if raw_idx is not None else 0
                        acc = tool_accumulators.get(idx)
                        if acc is None:
                            acc = _ToolCallAccumulator(index=idx)
                            tool_accumulators[idx] = acc

                        tc_id = _get_field(tc_delta, "id")
                        if tc_id:
                            acc.call_id = str(tc_id)

                        fn = _get_field(tc_delta, "function")
                        fn_name = _get_field(fn, "name") if fn is not None else None
                        fn_args = _get_field(fn, "arguments") if fn is not None else None

                        if fn_name and not acc.name:
                            acc.name = str(fn_name)
                        args_piece = str(fn_args) if fn_args is not None else ""
                        if args_piece:
                            acc.arg_parts.append(args_piece)

                        if tc_id or fn_name or args_piece:
                            yielded_any = True
                            yield ToolCallDelta(
                                index=idx,
                                call_id=str(tc_id) if tc_id else None,
                                name=str(fn_name) if fn_name else None,
                                arguments_delta=args_piece,
                            )

                for ev in parser.flush():
                    if isinstance(ev, ThinkingDelta):
                        thought_parts.append(ev.delta)
                    else:
                        text_parts.append(ev.delta)
                    yielded_any = True
                    yield ev

                tool_calls = _finalize_tool_calls(tool_accumulators)
                yield AssistantDone(
                    text="".join(text_parts),
                    thought="".join(thought_parts),
                    tool_calls=tool_calls,
                    finish_reason=_normalize_finish_reason(
                        raw_finish_reason, has_tool_calls=bool(tool_calls)
                    ),
                    usage=usage,
                )
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                code, message, retryable = _classify_exception(exc)
                if yielded_any:
                    raise ProviderError(
                        code=code,
                        message=message,
                        retryable=False,
                        partial=True,
                    ) from exc

                if retryable and attempt < self._max_retries:
                    delay_s = self._retry_base_delay_s * (2**attempt)
                    attempt += 1
                    await asyncio.sleep(delay_s)
                    continue

                raise ProviderError(
                    code=code,
                    message=message,
                    retryable=retryable,
                    partial=False,
                ) from exc
            finally:
                await _close_stream(raw_stream)
