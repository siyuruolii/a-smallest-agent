"""Offline unit tests for OpenAIAdapter using mocked AsyncOpenAI streams."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import openai
import pytest

try:
    import httpx2 as httpx_mod
except ImportError:  # pragma: no cover - fallback for older openai SDKs
    import httpx as httpx_mod
from openai.types.chat.chat_completion_chunk import (
    ChatCompletionChunk,
    Choice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
)

from smallest_agent.config import AgentConfig
from smallest_agent.llm.base import ProviderAdapter, ProviderError
from smallest_agent.llm.openai_adapter import OpenAIAdapter
from smallest_agent.runtime.loop import run_loop
from smallest_agent.tools import CalculatorTool, ToolRegistry
from smallest_agent.types import (
    AgentContext,
    AssistantDone,
    AssistantMessage,
    LLMRequest,
    TextDelta,
    ThinkingDelta,
    TokenUsage,
    ToolCall,
    ToolCallDelta,
    ToolContext,
    ToolDefinition,
    ToolMessage,
    TurnEndEvent,
    UserMessage,
)


def _chunk(
    *,
    content: str | None = None,
    reasoning_content: str | None = None,
    model_extra: dict[str, Any] | None = None,
    tool_calls: list[ChoiceDeltaToolCall] | None = None,
    finish_reason: str | None = None,
    usage: dict[str, int] | None = None,
    empty_choices: bool = False,
) -> ChatCompletionChunk:
    if empty_choices:
        return ChatCompletionChunk(
            id="chatcmpl-test",
            created=0,
            model="gpt-test",
            object="chat.completion.chunk",
            choices=[],
            usage=usage,
        )

    delta_kwargs: dict[str, Any] = {
        "content": content,
        "tool_calls": tool_calls,
    }
    if model_extra:
        delta_kwargs.update(model_extra)
    delta = ChoiceDelta(**delta_kwargs)
    if reasoning_content is not None:
        # Simulate providers/gateways setting reasoning_content directly or via model_extra.
        object.__setattr__(delta, "reasoning_content", reasoning_content)

    return ChatCompletionChunk(
        id="chatcmpl-test",
        created=0,
        model="gpt-test",
        object="chat.completion.chunk",
        choices=[Choice(index=0, delta=delta, finish_reason=finish_reason)],
        usage=usage,
    )


class _ScriptedStream:
    def __init__(self, items: list[Any], *, delay_s: float = 0.0) -> None:
        self._items = list(items)
        self._idx = 0
        self._delay_s = delay_s
        self.closed = False

    def __aiter__(self) -> _ScriptedStream:
        return self

    async def __anext__(self) -> Any:
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        if self._idx >= len(self._items):
            raise StopAsyncIteration
        item = self._items[self._idx]
        self._idx += 1
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            res = item()
            if isinstance(res, BaseException):
                raise res
            return res
        return item

    async def aclose(self) -> None:
        self.closed = True


class _FakeCompletions:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        if callable(outcome):
            return await outcome(kwargs)
        return outcome


class _FakeAsyncOpenAI:
    def __init__(self, outcomes: list[Any]) -> None:
        self.completions = _FakeCompletions(outcomes)
        self.chat = SimpleNamespace(completions=self.completions)


def _rate_limit_error(message: str = "429 rate limited") -> openai.RateLimitError:
    req = httpx_mod.Request("POST", "https://api.example.com/v1/chat/completions")
    resp = httpx_mod.Response(429, request=req)
    return openai.RateLimitError(message, response=resp, body={"error": {"message": message}})


def _auth_error() -> openai.AuthenticationError:
    req = httpx_mod.Request("POST", "https://api.example.com/v1/chat/completions")
    resp = httpx_mod.Response(401, request=req)
    return openai.AuthenticationError("Invalid API key", response=resp, body=None)


def _bad_request_error(message: str, *, body: Any = None, status_code: int = 400) -> openai.APIStatusError:
    req = httpx_mod.Request("POST", "https://api.example.com/v1/chat/completions")
    resp = httpx_mod.Response(status_code, request=req)
    if status_code == 400:
        return openai.BadRequestError(message, response=resp, body=body)
    if status_code == 422:
        return openai.UnprocessableEntityError(message, response=resp, body=body)
    return openai.APIStatusError(message, response=resp, body=body)


def test_wire_payload_mapping_and_protocol_satisfaction() -> None:
    cfg = AgentConfig(_env_file=None, openai_model="gpt-4o-mini", max_tool_output_chars=50)
    adapter = OpenAIAdapter(settings=cfg, client=_FakeAsyncOpenAI([]))
    assert isinstance(adapter, ProviderAdapter)

    req = LLMRequest(
        system_prompt="System rules.\n\n## Memory\n- Prefers metric.",
        messages=[
            UserMessage(content="Calculate 1+1 and check weather."),
            AssistantMessage(
                content="",
                tool_calls=[
                    ToolCall(
                        id="tc_ok",
                        name="calculator",
                        arguments={"expression": "1+1"},
                    ),
                    ToolCall(
                        id="tc_err",
                        name="calculator",
                        raw_arguments="{bad",
                        parse_error="Expecting property name",
                    ),
                    ToolCall(
                        id="tc_int",
                        name="weather",
                        arguments={"city": "Tokyo"},
                    ),
                ],
            ),
            ToolMessage(tool_call_id="tc_ok", tool_name="calculator", ok=True, output="2"),
            ToolMessage(
                tool_call_id="tc_err",
                tool_name="calculator",
                ok=False,
                error_code="INVALID_JSON",
                error="Malformed JSON",
                hint="Pass valid JSON.",
            ),
            ToolMessage(
                tool_call_id="tc_int",
                tool_name="weather",
                ok=False,
                error="用户中断",
                interrupted=True,
            ),
        ],
        tools=[
            ToolDefinition(
                name="calculator",
                description="Evaluate math",
                input_schema={
                    "type": "object",
                    "properties": {"expression": {"type": "string"}},
                    "required": ["expression"],
                    "additionalProperties": False,
                },
            )
        ],
        temperature=0.2,
    )

    payload = adapter.build_payload(req)
    assert payload["model"] == "gpt-4o-mini"
    assert payload["stream"] is True
    assert payload["stream_options"] == {"include_usage": True}
    assert payload["temperature"] == 0.2

    # Tools schema must omit `strict` for broad gateway compatibility.
    assert len(payload["tools"]) == 1
    assert payload["tools"][0] == {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate math",
            "parameters": req.tools[0].input_schema,
        },
    }
    assert "strict" not in payload["tools"][0]["function"]

    msgs = payload["messages"]
    assert msgs[0] == {
        "role": "system",
        "content": "System rules.\n\n## Memory\n- Prefers metric.",
    }
    assert msgs[1] == {"role": "user", "content": "Calculate 1+1 and check weather."}

    # Assistant message carries tool_calls and never leaks `thought`.
    assert msgs[2]["role"] == "assistant"
    assert "thought" not in msgs[2]
    assert msgs[2]["tool_calls"][0] == {
        "id": "tc_ok",
        "type": "function",
        "function": {"name": "calculator", "arguments": '{"expression": "1+1"}'},
    }
    assert msgs[2]["tool_calls"][1]["function"]["arguments"] == "{bad"

    # ToolMessage wire serialization matches ToolResult.to_llm_content() rules.
    assert msgs[3] == {"role": "tool", "tool_call_id": "tc_ok", "content": "2"}
    assert json.loads(msgs[4]["content"]) == {
        "ok": False,
        "error_code": "INVALID_JSON",
        "error": "Malformed JSON",
        "hint": "Pass valid JSON.",
    }
    assert json.loads(msgs[5]["content"]) == {
        "ok": False,
        "output": "",
        "error": "用户中断",
    }


async def test_mixed_reasoning_think_tags_parallel_tool_calls_and_usage() -> None:
    stream = _ScriptedStream(
        [
            _chunk(reasoning_content="Native think 1. "),
            _chunk(model_extra={"reasoning_content": "Extra rc. "}),
            _chunk(model_extra={"reasoning": "Native think 2. "}),
            _chunk(content="<thi"),
            _chunk(content="nk>Tag think</think>\n\nLet me "),
            _chunk(content="check both."),
            _chunk(
                tool_calls=[
                    ChoiceDeltaToolCall(
                        index=0,
                        id="call_0",
                        type="function",
                        function=ChoiceDeltaToolCallFunction(name="calculator", arguments='{"expr'),
                    ),
                    ChoiceDeltaToolCall(
                        index=1,
                        id="call_1",
                        type="function",
                        function=ChoiceDeltaToolCallFunction(name="weather", arguments='{"city":'),
                    ),
                ]
            ),
            _chunk(
                tool_calls=[
                    ChoiceDeltaToolCall(
                        index=0,
                        function=ChoiceDeltaToolCallFunction(arguments='ession": "2+2"}'),
                    ),
                    ChoiceDeltaToolCall(
                        index=1,
                        function=ChoiceDeltaToolCallFunction(arguments=' "Tokyo"}'),
                    ),
                ],
                finish_reason="tool_calls",
            ),
            _chunk(
                empty_choices=True,
                usage={"prompt_tokens": 120, "completion_tokens": 35, "total_tokens": 155},
            ),
        ]
    )
    client = _FakeAsyncOpenAI([stream])
    adapter = OpenAIAdapter(settings=AgentConfig(_env_file=None), client=client)

    events = [
        ev
        async for ev in adapter.stream(
            LLMRequest(messages=[UserMessage(content="Compute 2+2 and Tokyo weather")])
        )
    ]

    assert stream.closed is True
    assert client.completions.calls[0]["stream_options"] == {"include_usage": True}
    assert "tools" not in client.completions.calls[0]

    thinking = "".join(ev.delta for ev in events if isinstance(ev, ThinkingDelta))
    text = "".join(ev.delta for ev in events if isinstance(ev, TextDelta))
    tc_deltas = [ev for ev in events if isinstance(ev, ToolCallDelta)]
    done = events[-1]

    assert thinking == "Native think 1. Extra rc. Native think 2. Tag think"
    assert text == "Let me check both."
    assert len(tc_deltas) == 4
    assert isinstance(done, AssistantDone)
    assert done.thought == thinking
    assert done.text == text
    assert done.finish_reason == "tool_calls"
    assert done.usage == TokenUsage(prompt_tokens=120, completion_tokens=35, total_tokens=155)
    assert done.tool_calls == [
        ToolCall(
            id="call_0",
            name="calculator",
            arguments={"expression": "2+2"},
            raw_arguments='{"expression": "2+2"}',
            parse_error=None,
        ),
        ToolCall(
            id="call_1",
            name="weather",
            arguments={"city": "Tokyo"},
            raw_arguments='{"city": "Tokyo"}',
            parse_error=None,
        ),
    ]


async def test_malformed_tool_call_json_produces_parse_error_without_crashing() -> None:
    stream = _ScriptedStream(
        [
            _chunk(
                tool_calls=[
                    ChoiceDeltaToolCall(
                        index=0,
                        id="call_bad_syntax",
                        type="function",
                        function=ChoiceDeltaToolCallFunction(name="calculator", arguments="{bad json"),
                    ),
                    ChoiceDeltaToolCall(
                        index=1,
                        id="call_non_dict",
                        type="function",
                        function=ChoiceDeltaToolCallFunction(name="calculator", arguments="[1, 2]"),
                    ),
                ],
                finish_reason="tool_calls",
            )
        ]
    )
    adapter = OpenAIAdapter(settings=AgentConfig(_env_file=None), client=_FakeAsyncOpenAI([stream]))
    events = [ev async for ev in adapter.stream(LLMRequest(messages=[UserMessage(content="test")]))]

    done = events[-1]
    assert isinstance(done, AssistantDone)
    assert len(done.tool_calls) == 2

    tc0, tc1 = done.tool_calls
    assert tc0.id == "call_bad_syntax"
    assert tc0.arguments is None
    assert tc0.raw_arguments == "{bad json"
    assert tc0.parse_error is not None

    assert tc1.id == "call_non_dict"
    assert tc1.arguments is None
    assert tc1.raw_arguments == "[1, 2]"
    assert tc1.parse_error is not None and "Expected JSON object" in tc1.parse_error


async def test_pre_stream_429_retry_with_exponential_backoff_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleep_calls: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    success_stream = _ScriptedStream(
        [
            _chunk(content="Recovered answer"),
            _chunk(finish_reason="stop"),
        ]
    )
    client = _FakeAsyncOpenAI(
        [
            _rate_limit_error("429 #1"),
            # Also verify a stream failing BEFORE yielding any AssistantEvent retries cleanly.
            _ScriptedStream([_chunk(content=None), _rate_limit_error("429 #2")]),
            success_stream,
        ]
    )
    cfg = AgentConfig(_env_file=None, max_retries=2)
    adapter = OpenAIAdapter(settings=cfg, client=client, retry_base_delay_s=0.25)

    events = [ev async for ev in adapter.stream(LLMRequest(messages=[UserMessage(content="hi")]))]

    assert len(client.completions.calls) == 3
    assert sleep_calls == [0.25, 0.5]
    assert isinstance(events[0], TextDelta) and events[0].delta == "Recovered answer"
    assert isinstance(events[-1], AssistantDone) and events[-1].text == "Recovered answer"


async def test_pre_stream_non_retryable_401_and_exhausted_retries() -> None:
    # Non-retryable 401 fails immediately without retrying.
    auth_client = _FakeAsyncOpenAI([_auth_error()])
    adapter_auth = OpenAIAdapter(
        settings=AgentConfig(_env_file=None, max_retries=2),
        client=auth_client,
        retry_base_delay_s=0.0,
    )
    with pytest.raises(ProviderError) as exc_info:
        async for _ in adapter_auth.stream(LLMRequest(messages=[UserMessage(content="hi")])):
            pass
    assert len(auth_client.completions.calls) == 1
    assert exc_info.value.code == "AUTHENTICATION_ERROR"
    assert exc_info.value.retryable is False
    assert exc_info.value.partial is False

    # Retryable 429 exhausting max_retries raises ProviderError(retryable=True, partial=False).
    rl_client = _FakeAsyncOpenAI([_rate_limit_error(), _rate_limit_error()])
    adapter_rl = OpenAIAdapter(
        settings=AgentConfig(_env_file=None, max_retries=1),
        client=rl_client,
        retry_base_delay_s=0.0,
    )
    with pytest.raises(ProviderError) as exc_rl:
        async for _ in adapter_rl.stream(LLMRequest(messages=[UserMessage(content="hi")])):
            pass
    assert len(rl_client.completions.calls) == 2
    assert exc_rl.value.code == "RATE_LIMIT"
    assert exc_rl.value.retryable is True
    assert exc_rl.value.partial is False


async def test_mid_stream_error_and_idle_timeout_never_retry() -> None:
    # 1. Mid-stream exception after yielding TextDelta -> never retry, partial=True.
    mid_err_stream = _ScriptedStream(
        [
            _chunk(content="Partial "),
            _rate_limit_error("mid-stream 429"),
        ]
    )
    client_err = _FakeAsyncOpenAI([mid_err_stream, _ScriptedStream([_chunk(content="should not run")])])
    adapter_err = OpenAIAdapter(
        settings=AgentConfig(_env_file=None, max_retries=3),
        client=client_err,
        retry_base_delay_s=0.0,
    )
    collected: list[Any] = []
    with pytest.raises(ProviderError) as exc_mid:
        async for ev in adapter_err.stream(LLMRequest(messages=[UserMessage(content="hi")])):
            collected.append(ev)

    assert len(client_err.completions.calls) == 1
    assert mid_err_stream.closed is True
    assert collected == [TextDelta(delta="Partial ")]
    assert exc_mid.value.retryable is False
    assert exc_mid.value.partial is True

    # 2. Per-chunk idle timeout after yielding >= 1 event -> never retry, partial=True.
    class _SlowSecondChunkStream(_ScriptedStream):
        async def __anext__(self) -> Any:
            if self._idx == 0:
                self._idx += 1
                return _chunk(content="First chunk")
            await asyncio.sleep(0.2)
            raise StopAsyncIteration

    slow_stream = _SlowSecondChunkStream([])
    client_timeout = _FakeAsyncOpenAI([slow_stream])
    adapter_timeout = OpenAIAdapter(
        settings=AgentConfig(_env_file=None, max_retries=2, request_timeout_s=0.03),
        client=client_timeout,
        retry_base_delay_s=0.0,
    )
    collected_to: list[Any] = []
    with pytest.raises(ProviderError) as exc_to:
        async for ev in adapter_timeout.stream(LLMRequest(messages=[UserMessage(content="hi")])):
            collected_to.append(ev)

    assert len(client_timeout.completions.calls) == 1
    assert slow_stream.closed is True
    assert collected_to == [TextDelta(delta="First chunk")]
    assert exc_to.value.code == "TIMEOUT"
    assert exc_to.value.retryable is False
    assert exc_to.value.partial is True


async def test_openai_adapter_integrates_with_run_loop(tmp_path: Any) -> None:
    registry = ToolRegistry()
    registry.register(CalculatorTool())

    step1 = _ScriptedStream(
        [
            _chunk(content="<think>need calc</think>\n"),
            _chunk(
                tool_calls=[
                    ChoiceDeltaToolCall(
                        index=0,
                        id="call_calc",
                        type="function",
                        function=ChoiceDeltaToolCallFunction(
                            name="calculator",
                            arguments='{"expression": "6 * 7"}',
                        ),
                    )
                ],
                finish_reason="tool_calls",
            ),
        ]
    )
    step2 = _ScriptedStream(
        [
            _chunk(content="The answer is 42.", finish_reason="stop"),
            _chunk(
                empty_choices=True,
                usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            ),
        ]
    )
    client = _FakeAsyncOpenAI([step1, step2])
    adapter = OpenAIAdapter(settings=AgentConfig(_env_file=None), client=client)

    ctx = AgentContext(
        turn_id="turn-oa-1",
        system_prompt="Be concise.",
        history=[],
        user_input="What is 6 * 7?",
        tool_context=ToolContext(session_id="sess-oa", cwd=tmp_path),
    )
    events = [ev async for ev in run_loop(ctx, adapter, registry)]
    turn_end = events[-1]
    assert isinstance(turn_end, TurnEndEvent)
    assert turn_end.result.status == "completed"
    assert turn_end.result.final_answer == "The answer is 42."
    assert turn_end.result.usage.total_tokens == 15


def test_build_messages_renders_user_reminders_deterministically() -> None:
    cfg = AgentConfig(_env_file=None, openai_model="gpt-4o-mini")
    adapter = OpenAIAdapter(settings=cfg, client=_FakeAsyncOpenAI([]))
    u_plain = UserMessage(content="Plain input")
    u_rem = UserMessage(
        content="Follow up",
        reminders=["[Memory] [user_input | 2026-12-16T00:00:00+00:00] Prefer terse answers"],
    )
    req = LLMRequest(
        system_prompt="Frozen sys",
        messages=[
            u_plain,
            AssistantMessage(content="Ok"),
            u_rem,
        ],
    )
    wire = adapter.build_messages(req)
    assert wire == [
        {"role": "system", "content": "Frozen sys"},
        {"role": "user", "content": "Plain input"},
        {"role": "assistant", "content": "Ok"},
        {"role": "user", "content": u_rem.to_llm_content()},
    ]
    assert "<system-reminder>" in wire[3]["content"]
    assert u_rem.content == "Follow up"


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: _bad_request_error(
            "Model rejected request",
            body={"error": {"code": "context_length_exceeded", "message": "limit hit"}},
            status_code=400,
        ),
        lambda: _bad_request_error(
            "This model's maximum context length is 8192 tokens.",
            body={"code": "invalid_request_error"},
            status_code=400,
        ),
        lambda: _bad_request_error(
            "Prompt is too long: 150000 tokens > 128000 maximum",
            body=None,
            status_code=422,
        ),
        lambda: _bad_request_error(
            "Payload has TOO MANY TOKENS for this endpoint.",
            body={"detail": "too many tokens"},
            status_code=413,
        ),
        lambda: _bad_request_error(
            "Input length 99999 is too long for context window.",
            body=None,
            status_code=400,
        ),
        lambda: _bad_request_error(
            "Request exceeds the context window of gpt-test.",
            body=None,
            status_code=400,
        ),
        lambda: ProviderError("context_length_exceeded", "upstream overflow", retryable=True),
    ],
)
async def test_context_length_exceeded_classification_and_zero_auto_retry(
    exc_factory: Any,
) -> None:
    client = _FakeAsyncOpenAI([exc_factory()])
    adapter = OpenAIAdapter(
        settings=AgentConfig(_env_file=None, max_retries=3),
        client=client,
        retry_base_delay_s=0.0,
    )

    with pytest.raises(ProviderError) as exc_info:
        async for _ in adapter.stream(LLMRequest(messages=[UserMessage(content="huge")])):
            pass

    assert len(client.completions.calls) == 1
    assert exc_info.value.code == "CONTEXT_LENGTH_EXCEEDED"
    assert exc_info.value.retryable is False
    assert exc_info.value.partial is False


async def test_non_overflow_bad_request_stays_bad_request() -> None:
    client = _FakeAsyncOpenAI(
        [_bad_request_error("Unknown parameter 'foo'", body={"code": "invalid_param"}, status_code=400)]
    )
    adapter = OpenAIAdapter(
        settings=AgentConfig(_env_file=None, max_retries=2),
        client=client,
        retry_base_delay_s=0.0,
    )
    with pytest.raises(ProviderError) as exc_info:
        async for _ in adapter.stream(LLMRequest(messages=[UserMessage(content="hi")])):
            pass
    assert len(client.completions.calls) == 1
    assert exc_info.value.code == "BAD_REQUEST"
    assert exc_info.value.retryable is False


@pytest.mark.parametrize(
    "msg",
    [
        "input length and max_tokens exceed context limit: 210000 > 200000",
        "The input token count (150000) exceeds the maximum number of tokens allowed (128000).",
        "This model's maximum context length is 32768 tokens. However, decoder prompt (length 40000) is longer than the maximum model length of 32768.",
    ],
)
async def test_provider_specific_overflow_messages_classify_as_context_length_exceeded(
    msg: str,
) -> None:
    client = _FakeAsyncOpenAI([_bad_request_error(msg, body=None, status_code=400)])
    adapter = OpenAIAdapter(
        settings=AgentConfig(_env_file=None, max_retries=2),
        client=client,
        retry_base_delay_s=0.0,
    )
    with pytest.raises(ProviderError) as exc_info:
        async for _ in adapter.stream(LLMRequest(messages=[UserMessage(content="huge")])):
            pass
    assert len(client.completions.calls) == 1
    assert exc_info.value.code == "CONTEXT_LENGTH_EXCEEDED"
    assert exc_info.value.retryable is False


async def test_rate_limit_and_multiline_bad_request_are_not_misclassified_as_overflow() -> None:
    # ProviderError(RATE_LIMIT) mentioning "too many tokens" must remain RATE_LIMIT and retry.
    rate_client = _FakeAsyncOpenAI(
        [
            ProviderError("RATE_LIMIT", "Rate limit exceeded: too many tokens per minute", retryable=True),
            _ScriptedStream(
                [
                    _chunk(content="Recovered after rate limit", finish_reason="stop"),
                ]
            ),
        ]
    )
    rate_adapter = OpenAIAdapter(
        settings=AgentConfig(_env_file=None, max_retries=1),
        client=rate_client,
        retry_base_delay_s=0.0,
    )
    events = [
        ev async for ev in rate_adapter.stream(LLMRequest(messages=[UserMessage(content="hi")]))
    ]
    assert len(rate_client.completions.calls) == 2
    assert any(isinstance(ev, TextDelta) and "Recovered" in ev.delta for ev in events)

    # Unrelated multiline or "input is ..." BadRequests must remain BAD_REQUEST,
    # while "Input is too long..." classifies as CONTEXT_LENGTH_EXCEEDED.
    for non_overflow_msg in (
        "Invalid input:\nparameter 'user' is too long (max 64 chars)",
        "Invalid request: input is empty",
    ):
        bad_client = _FakeAsyncOpenAI(
            [_bad_request_error(non_overflow_msg, body=None, status_code=400)]
        )
        bad_adapter = OpenAIAdapter(
            settings=AgentConfig(_env_file=None, max_retries=1),
            client=bad_client,
            retry_base_delay_s=0.0,
        )
        with pytest.raises(ProviderError) as exc_info:
            async for _ in bad_adapter.stream(LLMRequest(messages=[UserMessage(content="hi")])):
                pass
        assert exc_info.value.code == "BAD_REQUEST"

    ok_ov_client = _FakeAsyncOpenAI(
        [_bad_request_error("Input is too long for this model", body=None, status_code=400)]
    )
    ok_ov_adapter = OpenAIAdapter(
        settings=AgentConfig(_env_file=None, max_retries=1),
        client=ok_ov_client,
        retry_base_delay_s=0.0,
    )
    with pytest.raises(ProviderError) as ov_exc:
        async for _ in ok_ov_adapter.stream(LLMRequest(messages=[UserMessage(content="huge")])):
            pass
    assert ov_exc.value.code == "CONTEXT_LENGTH_EXCEEDED"
