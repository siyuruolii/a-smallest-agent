"""Runtime and environment configuration for smallest_agent."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentConfig(BaseSettings):
    """Pydantic settings loaded from `.env` and environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    openai_api_key: str | None = Field(default=None)
    openai_base_url: str | None = Field(default=None)
    openai_model: str = Field(default="gpt-4o-mini")
    max_steps: int = Field(default=8, ge=1)
    request_timeout_s: float = Field(default=60.0, gt=0)
    tool_timeout_s: float = Field(default=30.0, gt=0)
    max_retries: int = Field(default=2, ge=0)
    max_tool_output_chars: int = Field(default=8000, ge=1)


Settings = AgentConfig


def load_config(**overrides: object) -> AgentConfig:
    """Load runtime settings from environment / `.env`, with optional overrides."""
    return AgentConfig(**overrides)
