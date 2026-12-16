"""Deterministic scripted ProviderAdapter for offline tests and demos."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence

from smallest_agent.types import AssistantDone, AssistantEvent, LLMRequest

ScriptStep = (
    Sequence[AssistantEvent | Exception]
    | AssistantDone
    | Exception
    | Callable[[LLMRequest], Sequence[AssistantEvent | Exception] | AssistantDone | Exception]
)


class FakeAdapter:
    """Deterministic scripted ProviderAdapter that records all incoming LLMRequests."""

    def __init__(
        self,
        steps: Sequence[ScriptStep],
        *,
        yield_delay_s: float = 0.0,
    ) -> None:
        self._steps = list(steps)
        self._cursor = 0
        self._yield_delay_s = yield_delay_s
        self.requests: list[LLMRequest] = []

    async def stream(self, req: LLMRequest) -> AsyncIterator[AssistantEvent]:
        self.requests.append(req)
        if self._cursor >= len(self._steps):
            raise RuntimeError(
                f"FakeAdapter exhausted after {self._cursor} step(s); received unexpected request."
            )
        raw_step = self._steps[self._cursor]
        self._cursor += 1

        resolved = raw_step(req) if callable(raw_step) else raw_step
        if isinstance(resolved, Exception):
            raise resolved
        if isinstance(resolved, AssistantDone):
            events: Sequence[AssistantEvent | Exception] = [resolved]
        else:
            events = resolved

        for item in events:
            if self._yield_delay_s > 0:
                await asyncio.sleep(self._yield_delay_s)
            else:
                await asyncio.sleep(0)
            if isinstance(item, Exception):
                raise item
            yield item
