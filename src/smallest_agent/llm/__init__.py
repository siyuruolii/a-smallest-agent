"""LLM provider adapter abstractions and test doubles."""

from smallest_agent.llm.base import ProviderAdapter, ProviderError
from smallest_agent.llm.fake_adapter import FakeAdapter

__all__ = ["FakeAdapter", "ProviderAdapter", "ProviderError"]
