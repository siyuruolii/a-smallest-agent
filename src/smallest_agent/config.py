"""Runtime, global user config persistence, and environment loading for smallest_agent."""

from __future__ import annotations

import os
import re
import tempfile
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from dotenv import dotenv_values
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

GLOBAL_CONFIG_ENV_VAR: Final[str] = "SMALLEST_AGENT_CONFIG_PATH"
MANAGED_CONFIG_KEYS: Final[tuple[str, ...]] = (
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_MODEL",
    "CONTEXT_WINDOW_TOKENS",
)

ConfigSourceKind = Literal["env", "local_env", "global_env", "default"]

_ENV_ASSIGNMENT_RE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")
_NEEDS_QUOTES_RE = re.compile(r"""[\s#"'\$\=`\\]""")


class _UnsetType:
    """Sentinel type distinguishing omitted update parameters from explicit `None`."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "_UNSET"


_UNSET: Final[_UnsetType] = _UnsetType()


@dataclass(frozen=True, slots=True)
class ProviderPreset:
    """Quick-fill provider defaults for onboarding and configuration screens."""

    id: str
    label: str
    base_url: str | None
    default_model: str
    context_window_tokens: int


PROVIDER_PRESETS: Final[tuple[ProviderPreset, ...]] = (
    ProviderPreset(
        id="openai",
        label="OpenAI",
        base_url="https://api.openai.com/v1",
        default_model="gpt-4o-mini",
        context_window_tokens=128000,
    ),
    ProviderPreset(
        id="deepseek",
        label="DeepSeek",
        base_url="https://api.deepseek.com",
        default_model="deepseek-chat",
        context_window_tokens=128000,
    ),
    ProviderPreset(
        id="custom",
        label="Custom",
        base_url=None,
        default_model="gpt-4o-mini",
        context_window_tokens=128000,
    ),
)

_PRESETS_BY_ID: Final[dict[str, ProviderPreset]] = {
    preset.id: preset for preset in PROVIDER_PRESETS
}


def get_provider_preset(preset_id: str) -> ProviderPreset | None:
    """Return a built-in provider preset by identifier, or `None` if unknown."""
    return _PRESETS_BY_ID.get(preset_id.strip().lower())


@dataclass(frozen=True, slots=True)
class ConfigFieldSource:
    """Effective source metadata for one managed configuration key."""

    key: str
    source: ConfigSourceKind
    value: str | None


@dataclass(frozen=True, slots=True)
class GlobalConfigUpdate:
    """Structured update payload for persisted global configuration fields."""

    openai_api_key: str | None = None
    update_api_key: bool = False
    openai_base_url: str | None = None
    update_base_url: bool = False
    openai_model: str | None = None
    context_window_tokens: int | None = None


class AgentConfig(BaseSettings):
    """Pydantic settings loaded from environment variables, `.env`, and global config."""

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

    @field_validator("openai_api_key", "openai_base_url", mode="before")
    @classmethod
    def _normalize_optional_blank_str(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @model_validator(mode="after")
    def _validate_compaction_watermarks(self) -> AgentConfig:
        if self.compaction_low_watermark_ratio >= self.compaction_trigger_ratio:
            raise ValueError(
                "compaction_low_watermark_ratio must be strictly less than compaction_trigger_ratio."
            )
        return self


Settings = AgentConfig


def get_global_config_path() -> Path:
    """Resolve global user config path, respecting `SMALLEST_AGENT_CONFIG_PATH`."""
    override = os.environ.get(GLOBAL_CONFIG_ENV_VAR, "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".smallest-agent" / "config.env"


def _resolve_config_paths(
    *,
    cwd: Path | None = None,
    config_path: Path | None = None,
) -> tuple[Path, Path]:
    global_env = config_path.expanduser() if config_path is not None else get_global_config_path()
    base_dir = Path.cwd() if cwd is None else Path(cwd)
    local_env = base_dir / ".env"
    return global_env, local_env


def load_config(
    *,
    cwd: Path | None = None,
    config_path: Path | None = None,
    **overrides: object,
) -> AgentConfig:
    """Load settings with precedence: `env > <cwd>/.env > global config.env > defaults`."""
    if "_env_file" not in overrides:
        global_env, local_env = _resolve_config_paths(cwd=cwd, config_path=config_path)
        overrides["_env_file"] = (global_env, local_env)
    return AgentConfig(**overrides)


def has_api_key(config: AgentConfig) -> bool:
    """Return True if the effective configuration provides a non-empty API key."""
    return bool((config.openai_api_key or "").strip())


def needs_initial_setup(config: AgentConfig) -> bool:
    """Return True when live execution requires first-run configuration."""
    return not has_api_key(config)


def mask_secret(secret: str | None) -> str:
    """Return a masked display string for an API key without leaking raw credentials."""
    cleaned = (secret or "").strip()
    if not cleaned:
        return "(未配置)"
    if len(cleaned) <= 8:
        return "****"
    return f"{cleaned[:4]}...{cleaned[-4:]}"


def read_env_file_values(path: Path) -> dict[str, str]:
    """Read key/value pairs from a dotenv file with uppercase keys."""
    if not path.is_file():
        return {}
    raw = dotenv_values(path, encoding="utf-8")
    values: dict[str, str] = {}
    for key, val in raw.items():
        if key is None or val is None:
            continue
        values[str(key).upper()] = str(val)
    return values


def _lookup_env_case_insensitive(key: str) -> str | None:
    if key in os.environ:
        return os.environ[key]
    target = key.lower()
    for env_key, env_val in os.environ.items():
        if env_key.lower() == target:
            return env_val
    return None


def _normalized_managed_value(key: str, raw_value: str | None) -> str | None:
    if raw_value is None:
        return None
    stripped = raw_value.strip()
    if key in ("OPENAI_API_KEY", "OPENAI_BASE_URL"):
        return stripped or None
    if not stripped:
        return None
    return stripped


def inspect_config_sources(
    *,
    cwd: Path | None = None,
    config_path: Path | None = None,
) -> dict[str, ConfigFieldSource]:
    """Inspect where each managed configuration field's effective value originates."""
    global_env, local_env = _resolve_config_paths(cwd=cwd, config_path=config_path)
    global_values = read_env_file_values(global_env)
    local_values = read_env_file_values(local_env)
    defaults = AgentConfig(_env_file=None)
    default_map: dict[str, str | None] = {
        "OPENAI_API_KEY": defaults.openai_api_key,
        "OPENAI_BASE_URL": defaults.openai_base_url,
        "OPENAI_MODEL": defaults.openai_model,
        "CONTEXT_WINDOW_TOKENS": str(defaults.context_window_tokens),
    }

    result: dict[str, ConfigFieldSource] = {}
    for key in MANAGED_CONFIG_KEYS:
        raw_env = _lookup_env_case_insensitive(key)
        if raw_env is not None:
            env_val = _normalized_managed_value(key, raw_env)
            if env_val is not None or key in ("OPENAI_API_KEY", "OPENAI_BASE_URL"):
                result[key] = ConfigFieldSource(key=key, source="env", value=env_val)
                continue
        if key in local_values:
            local_val = _normalized_managed_value(key, local_values.get(key))
            if local_val is not None or key in ("OPENAI_API_KEY", "OPENAI_BASE_URL"):
                result[key] = ConfigFieldSource(key=key, source="local_env", value=local_val)
                continue
        if key in global_values:
            global_val = _normalized_managed_value(key, global_values.get(key))
            if global_val is not None or key in ("OPENAI_API_KEY", "OPENAI_BASE_URL"):
                result[key] = ConfigFieldSource(key=key, source="global_env", value=global_val)
                continue
        result[key] = ConfigFieldSource(key=key, source="default", value=default_map[key])
    return result


def overridden_global_keys(
    *,
    cwd: Path | None = None,
    config_path: Path | None = None,
) -> list[tuple[str, ConfigSourceKind]]:
    """Return managed keys currently overridden by process env or `<cwd>/.env`."""
    sources = inspect_config_sources(cwd=cwd, config_path=config_path)
    return [
        (key, info.source)
        for key, info in sources.items()
        if info.source in ("env", "local_env")
    ]


def _validate_no_newlines(field_label: str, value: str) -> None:
    if "\n" in value or "\r" in value:
        raise ValueError(f"{field_label} 不能包含换行符。")


def _format_env_value(value: str) -> str:
    if value == "":
        return '""'
    if not _NEEDS_QUOTES_RE.search(value):
        return value
    if "'" not in value and "\\" not in value:
        return f"'{value}'"
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def save_global_config(
    *,
    openai_api_key: str | None | _UnsetType = _UNSET,
    openai_base_url: str | None | _UnsetType = _UNSET,
    openai_model: str | None | _UnsetType = _UNSET,
    context_window_tokens: int | None | _UnsetType = _UNSET,
    update: GlobalConfigUpdate | None = None,
    config_path: Path | None = None,
) -> Path:
    """Validate and atomically persist managed fields into global `config.env`."""
    if update is not None:
        if openai_api_key is _UNSET and update.update_api_key:
            openai_api_key = update.openai_api_key
        if openai_base_url is _UNSET and update.update_base_url:
            openai_base_url = update.openai_base_url
        if openai_model is _UNSET and update.openai_model is not None:
            openai_model = update.openai_model
        if context_window_tokens is _UNSET and update.context_window_tokens is not None:
            context_window_tokens = update.context_window_tokens

    updates: dict[str, str | None] = {}

    if not isinstance(openai_api_key, _UnsetType):
        if openai_api_key is None:
            updates["OPENAI_API_KEY"] = None
        else:
            _validate_no_newlines("OPENAI_API_KEY", openai_api_key)
            cleaned_key = openai_api_key.strip()
            updates["OPENAI_API_KEY"] = cleaned_key or None

    if not isinstance(openai_base_url, _UnsetType):
        if openai_base_url is None:
            updates["OPENAI_BASE_URL"] = None
        else:
            _validate_no_newlines("OPENAI_BASE_URL", openai_base_url)
            cleaned_url = openai_base_url.strip()
            if not cleaned_url:
                updates["OPENAI_BASE_URL"] = None
            else:
                if not cleaned_url.startswith(("http://", "https://")):
                    raise ValueError("OPENAI_BASE_URL 必须以 http:// 或 https:// 开头。")
                updates["OPENAI_BASE_URL"] = cleaned_url

    if not isinstance(openai_model, _UnsetType):
        if openai_model is None:
            raise ValueError("OPENAI_MODEL 不能为空。")
        _validate_no_newlines("OPENAI_MODEL", openai_model)
        cleaned_model = openai_model.strip()
        if not cleaned_model:
            raise ValueError("OPENAI_MODEL 不能为空。")
        updates["OPENAI_MODEL"] = cleaned_model

    if not isinstance(context_window_tokens, _UnsetType):
        if (
            context_window_tokens is None
            or isinstance(context_window_tokens, bool)
            or not isinstance(context_window_tokens, int)
            or context_window_tokens < 256
        ):
            raise ValueError("CONTEXT_WINDOW_TOKENS 必须是 >= 256 的整数。")
        updates["CONTEXT_WINDOW_TOKENS"] = str(context_window_tokens)

    target = config_path.expanduser() if config_path is not None else get_global_config_path()
    existing_lines = (
        target.read_text(encoding="utf-8").splitlines() if target.is_file() else []
    )

    seen_keys: set[str] = set()
    output_lines: list[str] = []
    for line in existing_lines:
        match = _ENV_ASSIGNMENT_RE.match(line)
        if not match:
            output_lines.append(line)
            continue
        key_upper = match.group(1).upper()
        if key_upper not in updates:
            output_lines.append(line)
            continue
        seen_keys.add(key_upper)
        new_val = updates[key_upper]
        if new_val is not None:
            output_lines.append(f"{key_upper}={_format_env_value(new_val)}")

    for key in MANAGED_CONFIG_KEYS:
        if key in updates and key not in seen_keys and updates[key] is not None:
            output_lines.append(f"{key}={_format_env_value(updates[key] or '')}")

    payload = "\n".join(output_lines) + ("\n" if output_lines else "")

    target.parent.mkdir(parents=True, exist_ok=True)
    with suppress(OSError):
        os.chmod(target.parent, 0o700)

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=target.parent,
            prefix=".config.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        with suppress(OSError):
            os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None:
            with suppress(OSError):
                tmp_path.unlink(missing_ok=True)
        raise

    return target


__all__ = [
    "AgentConfig",
    "ConfigFieldSource",
    "ConfigSourceKind",
    "GLOBAL_CONFIG_ENV_VAR",
    "GlobalConfigUpdate",
    "MANAGED_CONFIG_KEYS",
    "PROVIDER_PRESETS",
    "ProviderPreset",
    "Settings",
    "get_global_config_path",
    "get_provider_preset",
    "has_api_key",
    "inspect_config_sources",
    "load_config",
    "mask_secret",
    "needs_initial_setup",
    "overridden_global_keys",
    "read_env_file_values",
    "save_global_config",
]
