"""Narrow-waist ProviderAdapter protocol and transport error contract."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from smallest_agent.types import AssistantEvent, ErrorInfo, LLMRequest


class ProviderError(Exception):
    """Normalized LLM transport/provider error raised by ProviderAdapter."""

    def __init__(
        self,
        code: str,
        message: str,
        retryable: bool = False,
        partial: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.partial = partial

    def to_error_info(self) -> ErrorInfo:
        """Convert into serializable ErrorInfo."""
        return ErrorInfo(
            code=self.code,
            message=self.message,
            retryable=self.retryable,
            details={"partial": self.partial},
        )


@runtime_checkable
class ProviderAdapter(Protocol):
    """Single narrow interface hiding provider-specific streaming protocols."""

    def stream(self, req: LLMRequest) -> AsyncIterator[AssistantEvent]: ...
