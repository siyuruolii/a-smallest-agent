"""LLM provider adapter abstractions and test doubles."""

from smallest_agent.llm.base import ProviderAdapter, ProviderError
from smallest_agent.llm.fake_adapter import FakeAdapter
from smallest_agent.llm.openai_adapter import OpenAIAdapter
from smallest_agent.llm.think_parser import ThinkStreamParser

__all__ = [
    "FakeAdapter",
    "OpenAIAdapter",
    "ProviderAdapter",
    "ProviderError",
    "ThinkStreamParser",
]
