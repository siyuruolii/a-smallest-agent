"""Shared config form defaults, profile formatting, and submission helpers for UIs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from smallest_agent.config import (
    ConfigFieldSource,
    ConfigSourceKind,
    ModelProfile,
    get_global_config_path,
    get_models_store_path,
    inspect_config_sources,
    load_model_profiles,
    mask_secret,
    overridden_global_keys,
    read_env_file_values,
    save_global_config,
    upsert_model_profile,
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


def format_profile_line(profile: ModelProfile, *, active: bool) -> str:
    """Format a single masked summary line for a saved `ModelProfile`."""
    marker = "*" if active else " "
    url_text = profile.base_url or "default"
    return (
        f"{marker} {profile.name} | model={profile.model} | "
        f"url={url_text} | ctx={profile.context_window_tokens} | "
        f"key={mask_secret(profile.api_key)}"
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
    profile_name: str | None = None,
    original_profile_name: str | None = None,
    activate: bool = True,
    existing_api_key: str | None = None,
) -> Path:
    """Validate form strings and persist global config or a named `ModelProfile`."""
    cleaned_key = raw_api_key.strip()
    if not cleaned_key and not has_existing_key:
        raise ValueError("首次配置必须填写 OPENAI_API_KEY。")

    cleaned_model = raw_model.strip()
    if not cleaned_model:
        raise ValueError("OPENAI_MODEL 不能为空。")

    cleaned_url = raw_base_url.strip() or None
    parsed_tokens = parse_context_window_tokens(raw_context_window)

    if profile_name is not None:
        cleaned_profile = profile_name.strip()
        if not cleaned_profile:
            raise ValueError("配置档名称不能为空。")
        resolved_key = cleaned_key or (existing_api_key or "").strip()
        if not resolved_key:
            raise ValueError("模型配置必须提供 OPENAI_API_KEY。")
        profile = ModelProfile(
            name=cleaned_profile,
            api_key=resolved_key,
            base_url=cleaned_url,
            model=cleaned_model,
            context_window_tokens=parsed_tokens,
        )
        upsert_model_profile(
            profile,
            activate=activate,
            original_name=original_profile_name,
            config_path=config_path,
        )
        return get_models_store_path(config_path)

    kwargs: dict[str, object] = {
        "openai_base_url": cleaned_url,
        "openai_model": cleaned_model,
        "context_window_tokens": parsed_tokens,
        "config_path": config_path,
    }
    if cleaned_key:
        kwargs["openai_api_key"] = cleaned_key
    saved_path = save_global_config(**kwargs)  # type: ignore[arg-type]

    global_values = read_env_file_values(saved_path)
    effective_saved_key = (global_values.get("OPENAI_API_KEY") or "").strip()
    if effective_saved_key:
        store = load_model_profiles(config_path=config_path)
        target_name = store.active_profile or cleaned_model
        profile = ModelProfile(
            name=target_name,
            api_key=effective_saved_key,
            base_url=cleaned_url,
            model=cleaned_model,
            context_window_tokens=parsed_tokens,
        )
        upsert_model_profile(profile, activate=True, config_path=config_path)

    return saved_path
