"""Top-level streaming execution entry points (`chat`, `run_chat`, `TurnStream`)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import suppress
from typing import Any

from smallest_agent.harness import (
    AgentHarness,
    ToolApprovalGate,
    ToolPermissionPolicy,
)
from smallest_agent.types import (
    AgentEvent,
    CancelToken,
    TurnEndEvent,
    TurnResult,
    new_id,
)

__all__ = ["TurnStream", "chat", "run_chat"]


async def _close_async_iter(aiter: AsyncIterator[Any]) -> None:
    aclose = getattr(aiter, "aclose", None)
    if callable(aclose):
        with suppress(Exception):
            await aclose()


class TurnStream:
    """Thin streaming handle over `AgentHarness.execute_turn` with cooperative cancellation."""

    def __init__(
        self,
        harness: AgentHarness,
        session_id: str,
        user_input: str,
        *,
        turn_id: str | None = None,
        permission_policy: ToolPermissionPolicy | None = None,
        approval_gate: ToolApprovalGate | None = None,
        max_steps: int | None = None,
        model: str | None = None,
        temperature: float | None = None,
        session_title: str = "",
    ) -> None:
        self.turn_id = turn_id or new_id()
        self.session_id = session_id
        self._harness = harness
        self._user_input = user_input
        self._permission_policy = permission_policy
        self._approval_gate = approval_gate
        self._max_steps = max_steps
        self._model = model
        self._temperature = temperature
        self._session_title = session_title

        self._cancel_token = CancelToken()
        self._result: TurnResult | None = None
        self._aiter: AsyncIterator[AgentEvent] | None = None

    @property
    def result(self) -> TurnResult | None:
        """Final `TurnResult`, populated as soon as `TurnEndEvent` is yielded."""
        return self._result

    def cancel(self, reason: str = "用户中断") -> None:
        """Request cooperative cancellation of this turn at the next safe checkpoint."""
        self._cancel_token.cancel(reason)

    def __aiter__(self) -> TurnStream:
        return self

    async def __anext__(self) -> AgentEvent:
        if self._aiter is None:
            self._aiter = self._drive()
        return await self._aiter.__anext__()

    async def aclose(self) -> None:
        """Close the underlying stream generator and release the session lock."""
        if self._aiter is not None:
            await _close_async_iter(self._aiter)

    async def __aenter__(self) -> TurnStream:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    async def _drive(self) -> AsyncIterator[AgentEvent]:
        inner = self._harness.execute_turn(
            self.session_id,
            self._user_input,
            turn_id=self.turn_id,
            cancel=self._cancel_token,
            permission_policy=self._permission_policy,
            approval_gate=self._approval_gate,
            max_steps=self._max_steps,
            model=self._model,
            temperature=self._temperature,
            session_title=self._session_title,
        )
        try:
            async for event in inner:
                if isinstance(event, TurnEndEvent):
                    self._result = event.result
                yield event
        finally:
            await _close_async_iter(inner)


def chat(
    harness: AgentHarness,
    session_id: str,
    user_input: str,
    *,
    permission_policy: ToolPermissionPolicy | None = None,
    approval_gate: ToolApprovalGate | None = None,
    max_steps: int | None = None,
    model: str | None = None,
    temperature: float | None = None,
    session_title: str = "",
) -> TurnStream:
    """Start a streaming turn for `session_id` and return a cancellable `TurnStream` handle."""
    return TurnStream(
        harness,
        session_id,
        user_input,
        permission_policy=permission_policy,
        approval_gate=approval_gate,
        max_steps=max_steps,
        model=model,
        temperature=temperature,
        session_title=session_title,
    )


async def run_chat(
    harness: AgentHarness,
    session_id: str,
    user_input: str,
    *,
    permission_policy: ToolPermissionPolicy | None = None,
    approval_gate: ToolApprovalGate | None = None,
    max_steps: int | None = None,
    model: str | None = None,
    temperature: float | None = None,
    session_title: str = "",
) -> tuple[TurnResult, list[AgentEvent]]:
    """Run a single turn to completion and return `(TurnResult, collected_events)`."""
    events: list[AgentEvent] = []
    async with chat(
        harness,
        session_id,
        user_input,
        permission_policy=permission_policy,
        approval_gate=approval_gate,
        max_steps=max_steps,
        model=model,
        temperature=temperature,
        session_title=session_title,
    ) as stream:
        async for event in stream:
            events.append(event)
        if stream.result is None:
            raise RuntimeError("TurnStream finished without producing a TurnEndEvent result.")
        return stream.result, events
