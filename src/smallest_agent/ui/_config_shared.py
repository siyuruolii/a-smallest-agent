"""Shared config form defaults, override notices, and validation helpers for UI adapters."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from smallest_agent.config import (
    ConfigFieldSource,
    ConfigSourceKind,
    get_global_config_path,
    inspect_config_sources,
    mask_secret,
    overridden_global_keys,
    read_env_file_values,
    save_global_config,
)

_SOURCE_LABELS: dict[ConfigSourceKind, str] = {
    "env": "环境变量",
    "local_env": "当前目录 .env",
    "global_env": "全局配置",
    "default": "默认值",
}


@dataclass(frozen=True, slots=True)
class ConfigFormDefaults:
    """Initial form values and override metadata for CLI/TUI configuration UIs."""

    global_path: Path
    sources: dict[str, ConfigFieldSource]
    overrides: list[tuple[str, ConfigSourceKind]]
    has_existing_key: bool
    masked_existing_key: str
    base_url: str
    model: str
    context_window_tokens: str


def source_display_label(source: ConfigSourceKind) -> str:
    """Return a concise Chinese label for a `ConfigSourceKind`."""
    return _SOURCE_LABELS[source]


def load_config_form_defaults(
    *,
    cwd: Path | None = None,
    config_path: Path | None = None,
) -> ConfigFormDefaults:
    """Load current effective/global values for pre-populating config UIs."""
    global_path = (
        config_path.expanduser() if config_path is not None else get_global_config_path()
    )
    global_values = read_env_file_values(global_path)
    sources = inspect_config_sources(cwd=cwd, config_path=config_path)
    overrides = overridden_global_keys(cwd=cwd, config_path=config_path)

    effective_key = sources["OPENAI_API_KEY"].value
    global_base_url = global_values.get("OPENAI_BASE_URL", "").strip()
    effective_base_url = global_base_url or (sources["OPENAI_BASE_URL"].value or "")
    global_model = global_values.get("OPENAI_MODEL", "").strip()
    effective_model = global_model or (sources["OPENAI_MODEL"].value or "gpt-4o-mini")
    global_ctx = global_values.get("CONTEXT_WINDOW_TOKENS", "").strip()
    effective_ctx = global_ctx or (sources["CONTEXT_WINDOW_TOKENS"].value or "128000")

    return ConfigFormDefaults(
        global_path=global_path,
        sources=sources,
        overrides=overrides,
        has_existing_key=bool(effective_key),
        masked_existing_key=mask_secret(effective_key),
        base_url=effective_base_url,
        model=effective_model,
        context_window_tokens=effective_ctx,
    )


def format_override_notice(overrides: Sequence[tuple[str, ConfigSourceKind]]) -> str:
    """Format a user-facing warning when env or local `.env` overrides global config."""
    if not overrides:
        return ""
    parts = [f"{key}（{source_display_label(source)}）" for key, source in overrides]
    return (
        f"提示：{'、'.join(parts)} 当前由更高优先级来源提供，"
        "修改全局配置不会覆盖它们。"
    )


def parse_context_window_tokens(raw_value: str) -> int:
    """Parse and validate `CONTEXT_WINDOW_TOKENS` user input."""
    cleaned = raw_value.strip()
    if not cleaned:
        raise ValueError("CONTEXT_WINDOW_TOKENS 不能为空。")
    try:
        parsed = int(cleaned)
    except ValueError as exc:
        raise ValueError("CONTEXT_WINDOW_TOKENS 必须是 >= 256 的整数。") from exc
    if parsed < 256:
        raise ValueError("CONTEXT_WINDOW_TOKENS 必须是 >= 256 的整数。")
    return parsed


def submit_config_form(
    *,
    raw_api_key: str,
    raw_base_url: str,
    raw_model: str,
    raw_context_window: str,
    has_existing_key: bool,
    config_path: Path | None = None,
) -> Path:
    """Validate form strings and persist global config atomically."""
    cleaned_key = raw_api_key.strip()
    if not cleaned_key and not has_existing_key:
        raise ValueError("首次配置必须填写 OPENAI_API_KEY。")

    cleaned_model = raw_model.strip()
    if not cleaned_model:
        raise ValueError("OPENAI_MODEL 不能为空。")

    cleaned_url = raw_base_url.strip() or None
    parsed_tokens = parse_context_window_tokens(raw_context_window)

    kwargs: dict[str, object] = {
        "openai_base_url": cleaned_url,
        "openai_model": cleaned_model,
        "context_window_tokens": parsed_tokens,
        "config_path": config_path,
    }
    if cleaned_key:
        kwargs["openai_api_key"] = cleaned_key
    return save_global_config(**kwargs)  # type: ignore[arg-type]
