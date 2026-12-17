"""Interactive CLI configuration wizard, multi-model helpers, and summary formatter."""

from __future__ import annotations

import asyncio
import getpass
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path

from smallest_agent.config import (
    MANAGED_CONFIG_KEYS,
    PROVIDER_PRESETS,
    ModelProfile,
    get_global_config_path,
    inspect_config_sources,
    load_config,
    load_model_profiles,
    mask_secret,
)
from smallest_agent.ui._config_shared import (
    format_override_notice,
    format_profile_line,
    load_config_form_defaults,
    parse_context_window_tokens,
    source_display_label,
    submit_config_form,
)

InputReader = Callable[[str], Awaitable[str]]
OutputWriter = Callable[[str], None]


async def _default_input_reader(prompt: str) -> str:
    return await asyncio.to_thread(input, prompt)


async def _default_secret_reader(prompt: str) -> str:
    if sys.stdin.isatty():
        return await asyncio.to_thread(getpass.getpass, prompt)
    return await asyncio.to_thread(input, prompt)


def format_config_summary(
    *,
    cwd: Path | None = None,
    config_path: Path | None = None,
) -> str:
    """Format effective configuration values and source precedence with masked secrets."""
    global_path = (
        config_path.expanduser() if config_path is not None else get_global_config_path()
    )
    local_env = (Path.cwd() if cwd is None else Path(cwd)) / ".env"
    sources = inspect_config_sources(cwd=cwd, config_path=config_path)
    store = load_model_profiles(config_path=config_path)

    lines = [
        f"Global config:  {global_path} ({'exists' if global_path.is_file() else 'not created'})",
        f"Local .env:     {local_env} ({'exists' if local_env.is_file() else 'not found'})",
        f"Active profile: {store.active_profile or '(none)'} ({len(store.profiles)} saved)",
        "Precedence:     --profile > env > local .env > global config > default",
        "Effective settings:",
    ]
    for key in MANAGED_CONFIG_KEYS:
        info = sources[key]
        if key == "OPENAI_API_KEY":
            display_val = mask_secret(info.value)
        else:
            display_val = info.value if info.value is not None else "(unset)"
        lines.append(
            f"  {key:<22} = {display_val}  [{info.source}: {source_display_label(info.source)}]"
        )
    return "\n".join(lines)


def format_models_list(
    *,
    config_path: Path | None = None,
    current_profile_name: str | None = None,
) -> str:
    """Format all saved `ModelProfile` entries with masked API keys."""
    store = load_model_profiles(config_path=config_path)
    if not store.profiles:
        return "尚未保存任何模型配置。请运行 'asa models add' 或 'asa config' 添加。"
    active_name = current_profile_name or store.active_profile
    lines = ["Saved model profiles (* = active):"]
    for item in store.profiles:
        is_active = bool(active_name and item.name.lower() == active_name.lower())
        lines.append(f"  {format_profile_line(item, active=is_active)}")
    return "\n".join(lines)


async def _prompt_model_fields(
    *,
    cur_base_url: str,
    cur_model: str,
    cur_ctx: str,
    has_existing_key: bool,
    masked_existing_key: str,
    read_line: InputReader,
    read_secret: InputReader,
    write: OutputWriter,
) -> tuple[str, str, str, str]:
    preset_options = " / ".join(
        f"{idx}={preset.label}" for idx, preset in enumerate(PROVIDER_PRESETS, start=1)
    )
    preset_by_choice: dict[str, int] = {}
    for idx, preset in enumerate(PROVIDER_PRESETS, start=1):
        preset_by_choice[str(idx)] = idx - 1
        preset_by_choice[preset.id] = idx - 1

    while True:
        raw_preset = (
            await read_line(f"选择 Provider 预设 ({preset_options}，直接回车保持当前): ")
        ).strip().lower()
        if not raw_preset:
            break
        if raw_preset in preset_by_choice:
            selected = PROVIDER_PRESETS[preset_by_choice[raw_preset]]
            cur_base_url = selected.base_url or ""
            cur_model = selected.default_model
            cur_ctx = str(selected.context_window_tokens)
            write(
                f"已套用 {selected.label} 预设："
                f"Base URL={cur_base_url or '默认'}, Model={cur_model}\n"
            )
            break
        write("无效选择，请输入 1 / 2 / 3 或直接回车。\n")

    while True:
        if has_existing_key:
            key_prompt = f"API Key (当前: {masked_existing_key}，直接回车保持不变): "
        else:
            key_prompt = "API Key (必填，输入将隐藏): "
        entered_key = (await read_secret(key_prompt)).strip()
        if "\n" in entered_key or "\r" in entered_key:
            write("[error] API Key 不能包含换行符，请重新输入。\n")
            continue
        if not entered_key and not has_existing_key:
            write("[error] 首次配置必须提供 OPENAI_API_KEY。\n")
            continue
        raw_api_key = entered_key
        break

    while True:
        url_hint = cur_base_url or "默认 OpenAI 端点"
        entered_url = (
            await read_line(f"Base URL [{url_hint}] (直接回车保留，输入 '-' 清空): ")
        ).strip()
        if not entered_url:
            raw_base_url = cur_base_url
            break
        if entered_url == "-":
            raw_base_url = ""
            break
        if not entered_url.startswith(("http://", "https://")):
            write("[error] Base URL 必须以 http:// 或 https:// 开头。\n")
            continue
        raw_base_url = entered_url
        break

    while True:
        entered_model = (await read_line(f"Model [{cur_model}]: ")).strip()
        candidate_model = entered_model or cur_model
        if not candidate_model:
            write("[error] Model 不能为空。\n")
            continue
        raw_model = candidate_model
        break

    while True:
        entered_ctx = (await read_line(f"Context Window Tokens [{cur_ctx}]: ")).strip()
        candidate_ctx = entered_ctx or cur_ctx
        try:
            parse_context_window_tokens(candidate_ctx)
        except ValueError as exc:
            write(f"[error] {exc}\n")
            continue
        raw_context_window = candidate_ctx
        break

    return raw_api_key, raw_base_url, raw_model, raw_context_window


async def run_config_wizard(
    *,
    cwd: Path | None = None,
    config_path: Path | None = None,
    onboarding: bool = False,
    input_reader: InputReader | None = None,
    secret_reader: InputReader | None = None,
    output_writer: OutputWriter | None = None,
) -> bool:
    """Run an interactive terminal configuration wizard. Returns True when saved."""
    write = output_writer if output_writer is not None else sys.stdout.write
    read_line = input_reader if input_reader is not None else _default_input_reader
    read_secret = (
        secret_reader
        if secret_reader is not None
        else (input_reader if input_reader is not None else _default_secret_reader)
    )

    defaults = load_config_form_defaults(cwd=cwd, config_path=config_path)
    title = "=== 首次使用初始化配置 ===" if onboarding else "=== Agent 配置向导 ==="
    write(f"{title}\n")
    write(f"全局配置文件: {defaults.global_path}\n")
    if onboarding:
        write("未检测到有效的 OPENAI_API_KEY，请先完成基础配置后开始对话（按 Ctrl+C 取消）。\n")

    notice = format_override_notice(defaults.overrides)
    if notice:
        write(f"{notice}\n")

    try:
        raw_api_key, raw_base_url, raw_model, raw_context_window = await _prompt_model_fields(
            cur_base_url=defaults.base_url,
            cur_model=defaults.model,
            cur_ctx=defaults.context_window_tokens,
            has_existing_key=defaults.has_existing_key,
            masked_existing_key=defaults.masked_existing_key,
            read_line=read_line,
            read_secret=read_secret,
            write=write,
        )
        saved_path = submit_config_form(
            raw_api_key=raw_api_key,
            raw_base_url=raw_base_url,
            raw_model=raw_model,
            raw_context_window=raw_context_window,
            has_existing_key=defaults.has_existing_key,
            config_path=config_path,
        )
    except (EOFError, KeyboardInterrupt):
        write("\n已取消配置。\n")
        return False
    except ValueError as exc:
        write(f"[error] {exc}\n")
        return False

    refreshed = load_config(cwd=cwd, config_path=config_path)
    write(
        f"配置已保存到 {saved_path} "
        f"(Key: {mask_secret(refreshed.openai_api_key)}, Model: {refreshed.openai_model})。\n"
    )
    return True


async def run_add_profile_wizard(
    *,
    cwd: Path | None = None,
    config_path: Path | None = None,
    activate: bool = True,
    input_reader: InputReader | None = None,
    secret_reader: InputReader | None = None,
    output_writer: OutputWriter | None = None,
) -> ModelProfile | None:
    """Interactively add or update a named `ModelProfile`. Returns saved profile or None."""
    write = output_writer if output_writer is not None else sys.stdout.write
    read_line = input_reader if input_reader is not None else _default_input_reader
    read_secret = (
        secret_reader
        if secret_reader is not None
        else (input_reader if input_reader is not None else _default_secret_reader)
    )

    defaults = load_config_form_defaults(cwd=cwd, config_path=config_path)
    write("=== 新增模型配置档 ===\n")
    try:
        while True:
            profile_name = (
                await read_line("配置档名称 (例如 deepseek / reasoner / openai): ")
            ).strip()
            if not profile_name:
                write("[error] 配置档名称不能为空。\n")
                continue
            if "\n" in profile_name or "\r" in profile_name:
                write("[error] 配置档名称不能包含换行符。\n")
                continue
            break

        raw_api_key, raw_base_url, raw_model, raw_context_window = await _prompt_model_fields(
            cur_base_url=defaults.base_url,
            cur_model=defaults.model,
            cur_ctx=defaults.context_window_tokens,
            has_existing_key=False,
            masked_existing_key="(未配置)",
            read_line=read_line,
            read_secret=read_secret,
            write=write,
        )
        submit_config_form(
            raw_api_key=raw_api_key,
            raw_base_url=raw_base_url,
            raw_model=raw_model,
            raw_context_window=raw_context_window,
            has_existing_key=False,
            config_path=config_path,
            profile_name=profile_name,
            activate=activate,
        )
    except (EOFError, KeyboardInterrupt):
        write("\n已取消新增模型配置。\n")
        return None
    except ValueError as exc:
        write(f"[error] {exc}\n")
        return None

    saved = load_model_profiles(config_path=config_path).find(profile_name)
    if saved is not None:
        write(
            f"已保存模型配置 {saved.name} "
            f"(Model: {saved.model}, Key: {mask_secret(saved.api_key)})。\n"
        )
    return saved
