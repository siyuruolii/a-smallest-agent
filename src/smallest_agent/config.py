"""Runtime and environment configuration for smallest_agent."""

from __future__ import annotations

from pydantic import Field, model_validator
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
    context_window_tokens: int = Field(default=128000, ge=256)
    compaction_trigger_ratio: float = Field(default=0.75, gt=0.0, lt=1.0)
    compaction_low_watermark_ratio: float = Field(default=0.50, gt=0.0, lt=1.0)
    compaction_protected_turns: int = Field(default=2, ge=1)
    compaction_timeout_s: float = Field(default=45.0, gt=0)
    memory_recall_top_k: int = Field(default=5, ge=0)
    memory_recall_min_score: float = Field(default=0.25, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_compaction_watermarks(self) -> AgentConfig:
        if self.compaction_low_watermark_ratio >= self.compaction_trigger_ratio:
            raise ValueError(
                "compaction_low_watermark_ratio must be strictly less than compaction_trigger_ratio."
            )
        return self


Settings = AgentConfig


def load_config(**overrides: object) -> AgentConfig:
    """Load runtime settings from environment / `.env`, with optional overrides."""
    return AgentConfig(**overrides)
