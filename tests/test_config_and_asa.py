"""Offline tests for global config persistence, `asa` launcher, and CLI/TUI config UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from textual.widgets import Input, Static

from smallest_agent.config import (
    GLOBAL_CONFIG_ENV_VAR,
    MANAGED_CONFIG_KEYS,
    MODELS_STORE_ENV_VAR,
    AgentConfig,
    ModelProfile,
    delete_model_profile,
    get_global_config_path,
    get_models_store_path,
    inspect_config_sources,
    load_config,
    load_model_profiles,
    mask_secret,
    needs_initial_setup,
    overridden_global_keys,
    read_env_file_values,
    save_global_config,
    set_active_model_profile,
    upsert_model_profile,
)
from smallest_agent.harness import DEFAULT_SYSTEM_PROMPT, AgentHarness
from smallest_agent.llm.fake_adapter import FakeAdapter
from smallest_agent.types import AssistantDone, LLMRequest, TextDelta
from smallest_agent.ui.asa import main as asa_main, parse_asa_args
from smallest_agent.ui.cli import run_cli
from smallest_agent.ui.config_cli import (
    format_config_summary,
    format_models_list,
    run_config_wizard,
)
from smallest_agent.ui.config_tui import ConfigApp, ConfigModalScreen
from smallest_agent.ui.models_tui import ModelsModalScreen
from smallest_agent.ui.tui import SmallestAgentApp


def _clear_managed_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (*MANAGED_CONFIG_KEYS, GLOBAL_CONFIG_ENV_VAR, MODELS_STORE_ENV_VAR):
        monkeypatch.delenv(key, raising=False)
        monkeypatch.delenv(key.lower(), raising=False)


def test_config_precedence_and_empty_normalization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_managed_env(monkeypatch)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    global_cfg = tmp_path / "global" / "config.env"
    global_cfg.parent.mkdir(parents=True)
    global_cfg.write_text(
        "OPENAI_API_KEY=sk-global-123456\n"
        "OPENAI_BASE_URL=https://global.example/v1\n"
        "OPENAI_MODEL=global-model\n"
        "CONTEXT_WINDOW_TOKENS=64000\n",
        encoding="utf-8",
    )
    local_env = workspace / ".env"
    local_env.write_text(
        "OPENAI_MODEL=local-model\n",
        encoding="utf-8",
    )
    monkeypatch.setenv(GLOBAL_CONFIG_ENV_VAR, str(global_cfg))
    monkeypatch.setenv("OPENAI_MODEL", "env-model")

    assert get_global_config_path() == global_cfg
    cfg = load_config(cwd=workspace)
    assert cfg.openai_api_key == "sk-global-123456"
    assert cfg.openai_model == "env-model"
    assert cfg.openai_base_url == "https://global.example/v1"
    assert cfg.context_window_tokens == 64000

    # Empty string in local .env overrides global config to None and is flagged as override
    local_env.write_text(
        "OPENAI_MODEL=local-model\n"
        'OPENAI_BASE_URL=""\n',
        encoding="utf-8",
    )
    cleared_cfg = load_config(cwd=workspace)
    assert cleared_cfg.openai_base_url is None

    blank_cfg = AgentConfig(_env_file=None, openai_api_key="   ", openai_base_url="")
    assert blank_cfg.openai_api_key is None
    assert blank_cfg.openai_base_url is None
    assert needs_initial_setup(blank_cfg) is True

    sources = inspect_config_sources(cwd=workspace)
    assert sources["OPENAI_API_KEY"].source == "global_env"
    assert sources["OPENAI_MODEL"].source == "env"
    assert sources["OPENAI_BASE_URL"].source == "local_env"
    assert sources["OPENAI_BASE_URL"].value is None
    assert sources["CONTEXT_WINDOW_TOKENS"].source == "global_env"
    assert overridden_global_keys(cwd=workspace) == [
        ("OPENAI_BASE_URL", "local_env"),
        ("OPENAI_MODEL", "env"),
    ]


def test_save_global_config_preserves_unmanaged_quotes_and_rejects_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_managed_env(monkeypatch)
    cfg_path = tmp_path / "home" / ".smallest-agent" / "config.env"
    cfg_path.parent.mkdir(parents=True)
    cfg_path.write_text(
        "# User comment\n"
        "MAX_STEPS=16\n"
        "OPENAI_API_KEY=sk-old-11112222\n"
        "OPENAI_BASE_URL=https://old.example/v1\n",
        encoding="utf-8",
    )

    saved = save_global_config(
        openai_api_key="sk-new#val 9999",
        openai_base_url=None,
        openai_model="deepseek-chat",
        context_window_tokens=32768,
        config_path=cfg_path,
    )
    assert saved == cfg_path
    content = cfg_path.read_text(encoding="utf-8")
    assert "# User comment" in content
    assert "MAX_STEPS=16" in content
    assert "OPENAI_BASE_URL=" not in content

    parsed = read_env_file_values(cfg_path)
    assert parsed["OPENAI_API_KEY"] == "sk-new#val 9999"
    assert parsed["OPENAI_MODEL"] == "deepseek-chat"
    assert parsed["CONTEXT_WINDOW_TOKENS"] == "32768"

    loaded = load_config(cwd=tmp_path, config_path=cfg_path)
    assert loaded.openai_api_key == "sk-new#val 9999"
    assert loaded.openai_base_url is None
    assert loaded.max_steps == 16

    # Omitting openai_api_key keeps existing key intact
    save_global_config(openai_model="gpt-4o-mini", config_path=cfg_path)
    assert read_env_file_values(cfg_path)["OPENAI_API_KEY"] == "sk-new#val 9999"

    # Literal '$' with single quote round-trips identically through dotenv & AgentConfig
    save_global_config(openai_api_key="sk-$foo'bar", config_path=cfg_path)
    assert read_env_file_values(cfg_path)["OPENAI_API_KEY"] == "sk-$foo'bar"
    assert load_config(cwd=tmp_path, config_path=cfg_path).openai_api_key == "sk-$foo'bar"

    with pytest.raises(ValueError, match="换行符"):
        save_global_config(openai_api_key="sk-bad\nEVIL=1", config_path=cfg_path)
    with pytest.raises(ValueError, match="http"):
        save_global_config(openai_base_url="ftp://invalid", config_path=cfg_path)
    with pytest.raises(ValueError, match="256"):
        save_global_config(context_window_tokens=100, config_path=cfg_path)


async def test_harness_reload_config_updates_next_turn_and_preserves_sessions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_managed_env(monkeypatch)
    seen_models: list[str] = []

    def adapter_step(req: LLMRequest) -> list[Any]:
        seen_models.append(req.model)
        return [
            TextDelta(delta=f"model={req.model}"),
            AssistantDone(text=f"model={req.model}", finish_reason="stop"),
        ]

    cfg1 = load_config(
        cwd=tmp_path,
        openai_api_key="sk-first-1234",
        openai_model="model-one",
        context_window_tokens=16000,
    )
    harness = AgentHarness(
        tmp_path,
        FakeAdapter([adapter_step]),
        config=cfg1,
    )
    harness.create_session(title="Reload Test", session_id="s_reload")
    res1, _ = await harness.run_turn("s_reload", "hello")
    assert res1.status == "completed"
    assert seen_models == ["model-one"]

    cfg2 = load_config(
        cwd=tmp_path,
        openai_api_key="sk-second-5678",
        openai_model="model-two",
        context_window_tokens=32000,
    )
    harness.reload_config(cfg2, adapter=FakeAdapter([adapter_step]))
    res2, _ = await harness.run_turn("s_reload", "world")
    assert res2.status == "completed"
    assert seen_models == ["model-one", "model-two"]
    assert harness.get_session_state("s_reload").context_window_tokens == 32000


def test_parse_asa_args_and_config_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _clear_managed_env(monkeypatch)
    default_args = parse_asa_args([])
    assert default_args.command == "tui"
    assert default_args.demo is False

    demo_args = parse_asa_args(["--demo", "--session", "s1", "--cwd", str(tmp_path)])
    assert demo_args.command == "tui"
    assert demo_args.demo is True
    assert demo_args.session == "s1"
    assert demo_args.cwd == tmp_path

    cli_args = parse_asa_args(["cli", "--title", "Work", "--demo"])
    assert cli_args.command == "cli"
    assert cli_args.title == "Work"
    assert cli_args.demo is True

    cfg_args = parse_asa_args(["config", "--cli", "--show"])
    assert cfg_args.command == "config"
    assert cfg_args.cli is True
    assert cfg_args.show is True

    with pytest.raises(SystemExit) as exc_info:
        parse_asa_args(["unknown-subcommand"])
    assert exc_info.value.code == 2

    cfg_file = tmp_path / "global.env"
    save_global_config(
        openai_api_key="sk-secret-abcd1234",
        openai_base_url="https://api.deepseek.com",
        openai_model="deepseek-chat",
        config_path=cfg_file,
    )
    monkeypatch.setenv(GLOBAL_CONFIG_ENV_VAR, str(cfg_file))

    summary = format_config_summary(cwd=tmp_path)
    assert "sk-secret-abcd1234" not in summary
    assert mask_secret("sk-secret-abcd1234") in summary
    assert "deepseek-chat" in summary

    code = asa_main(["config", "--show", "--cwd", str(tmp_path)])
    assert code == 0
    captured = capsys.readouterr()
    assert "sk-secret-abcd1234" not in captured.out
    assert "deepseek-chat" in captured.out


async def test_cli_wizard_and_cli_onboarding_plus_reconfigure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_managed_env(monkeypatch)
    cfg_file = tmp_path / "config.env"
    monkeypatch.setenv(GLOBAL_CONFIG_ENV_VAR, str(cfg_file))

    # Cancel during wizard returns False and creates no config file
    async def cancelled_reader(_prompt: str) -> str:
        raise EOFError

    cancelled_outputs: list[str] = []
    assert (
        await run_config_wizard(
            cwd=tmp_path,
            config_path=cfg_file,
            onboarding=True,
            input_reader=cancelled_reader,
            output_writer=cancelled_outputs.append,
        )
        is False
    )
    assert not cfg_file.exists()

    # Run CLI as new user -> onboarding wizard runs, saves key, then enters REPL and /config reloads
    # Wizard 1 (onboarding): preset=2 (DeepSeek), blank key rejected, then real key, keep URL/model/ctx
    # REPL: /config -> preset=1 (OpenAI), blank key keeps existing, keep URL/model/ctx -> /exit
    wizard_inputs = iter(
        [
            "2",          # preset DeepSeek
            "",           # rejected empty API key
            "sk-cli-onboarding-9999",
            "",           # keep DeepSeek base url
            "",           # keep deepseek-chat
            "",           # keep 128000
            "/config",    # reopen wizard inside REPL
            "1",          # switch to OpenAI preset
            "",           # keep existing key
            "",           # keep OpenAI base url
            "gpt-4o",     # custom model
            "64000",      # custom context window
            "/exit",
        ]
    )
    cli_outputs: list[str] = []

    async def scripted_reader(_prompt: str) -> str:
        return next(wizard_inputs)

    exit_code = await run_cli(
        cwd=tmp_path,
        config_path=cfg_file,
        session_id="cli-onboard",
        input_reader=scripted_reader,
        secret_reader=scripted_reader,
        output_writer=cli_outputs.append,
    )
    assert exit_code == 0
    rendered = "".join(cli_outputs)
    assert "首次配置必须提供 OPENAI_API_KEY" in rendered
    assert "smallest-agent CLI | model=deepseek-chat" in rendered
    assert "session=cli-onboard" in rendered
    assert "配置已热重载并生效（model=gpt-4o）" in rendered

    reloaded = load_config(cwd=tmp_path, config_path=cfg_file)
    assert reloaded.openai_api_key == "sk-cli-onboarding-9999"
    assert reloaded.openai_base_url == "https://api.openai.com/v1"
    assert reloaded.openai_model == "gpt-4o"
    assert reloaded.context_window_tokens == 64000

    # New user who cancels onboarding in run_cli exits with code 1 cleanly
    empty_cfg_file = tmp_path / "fresh" / "empty_config.env"
    cancel_outputs: list[str] = []
    cancel_code = await run_cli(
        cwd=tmp_path,
        config_path=empty_cfg_file,
        input_reader=cancelled_reader,
        output_writer=cancel_outputs.append,
    )
    assert cancel_code == 1
    assert "未完成初始化配置" in "".join(cancel_outputs)


async def test_tui_onboarding_save_cancel_and_settings_hot_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_managed_env(monkeypatch)
    cfg_file = tmp_path / "tui_config.env"
    monkeypatch.setenv(GLOBAL_CONFIG_ENV_VAR, str(cfg_file))

    # 1. New user cancels onboarding -> exits with return_code 1 and creates no session files on disk
    app_cancel = SmallestAgentApp(cwd=tmp_path, config_path=cfg_file, session_id="s_cancel")
    async with app_cancel.run_test() as pilot:
        await pilot.pause()
        assert isinstance(app_cancel.screen, ConfigModalScreen)
        # Pressing Ctrl+, while onboarding modal is open does not stack another modal
        await pilot.press("ctrl+comma")
        await pilot.pause()
        assert len(app_cancel.screen_stack) == 2
        await pilot.click("#cfg-cancel-btn")
        await pilot.pause()
    assert app_cancel._setup_cancelled is True
    assert app_cancel.return_code == 1
    assert not cfg_file.exists()
    assert not (tmp_path / ".smallest-agent").exists()

    # 2. New user completes onboarding with DeepSeek preset -> saves config and hot-reloads
    app_onboard = SmallestAgentApp(cwd=tmp_path, config_path=cfg_file, session_id="s_ok")
    async with app_onboard.run_test() as pilot:
        await pilot.pause()
        modal = app_onboard.screen
        assert isinstance(modal, ConfigModalScreen)

        await pilot.click("#preset-deepseek")
        await pilot.pause()
        assert modal.query_one("#cfg-base-url", Input).value == "https://api.deepseek.com"
        assert modal.query_one("#cfg-model", Input).value == "deepseek-chat"

        # Empty key fails inline validation without closing modal
        await pilot.click("#cfg-save-btn")
        await pilot.pause()
        assert "校验失败" in str(modal.query_one("#config-error", Static).content)
        assert isinstance(app_onboard.screen, ConfigModalScreen)

        await pilot.click("#cfg-api-key")
        modal.query_one("#cfg-api-key", Input).value = "sk-tui-first-8888"
        await pilot.pause(0.3)
        await pilot.click("#cfg-save-btn")
        await pilot.pause()

        assert not isinstance(app_onboard.screen, ConfigModalScreen)
        assert app_onboard.harness.config.openai_api_key == "sk-tui-first-8888"
        assert app_onboard.harness.config.openai_model == "deepseek-chat"
        assert "Model: deepseek-chat" in str(app_onboard.sub_title)

        # 3. Existing user reopens Settings via Ctrl+, leaving API key blank preserves key and refreshes context window
        await pilot.press("ctrl+comma")
        await pilot.pause()
        assert len(app_onboard.screen_stack) == 2
        reconfig_modal = app_onboard.screen
        assert isinstance(reconfig_modal, ConfigModalScreen)
        reconfig_modal.query_one("#cfg-model", Input).value = "deepseek-reasoner"
        reconfig_modal.query_one("#cfg-context-window", Input).value = "32768"
        await pilot.click("#cfg-save-btn")
        await pilot.pause()

        assert not isinstance(app_onboard.screen, ConfigModalScreen)
        assert app_onboard.harness.config.openai_api_key == "sk-tui-first-8888"
        assert app_onboard.harness.config.openai_model == "deepseek-reasoner"
        assert app_onboard.harness.config.context_window_tokens == 32768
        assert "Model: deepseek-reasoner" in str(app_onboard.sub_title)
        assert "/32768)" in str(app_onboard.query_one("#status-bar", Static).content)
        assert "Ctx:" in str(app_onboard.query_one("#inspector-summary", Static).content)

        # 4. Active turn blocks opening Settings modal
        app_onboard._active_streams["s_ok"] = object()  # type: ignore[assignment]
        await pilot.click("#settings-btn")
        await pilot.pause()
        assert not isinstance(app_onboard.screen, ConfigModalScreen)
        assert "回复进行中" in str(app_onboard.query_one("#status-bar", Static).content)
        app_onboard._active_streams.clear()

    # 5. Standalone ConfigApp saves updates and exits 0
    standalone = ConfigApp(cwd=tmp_path, config_path=cfg_file)
    async with standalone.run_test() as pilot:
        await pilot.pause()
        modal = standalone.screen
        assert isinstance(modal, ConfigModalScreen)
        modal.query_one("#cfg-context-window", Input).value = "65536"
        await pilot.click("#cfg-save-btn")
        await pilot.pause()
    assert standalone.return_code == 0
    assert load_config(cwd=tmp_path, config_path=cfg_file).context_window_tokens == 65536


def test_default_system_prompt_and_model_profiles_crud_and_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_managed_env(monkeypatch)

    # Upgraded general-purpose prompt guards against model identity hallucination and tool fabrication
    assert "Never claim to be a specific vendor model" in DEFAULT_SYSTEM_PROMPT
    assert "list_docs" in DEFAULT_SYSTEM_PROMPT
    assert "read_docs" in DEFAULT_SYSTEM_PROMPT
    assert "<system-reminder>" in DEFAULT_SYSTEM_PROMPT

    cfg_file = tmp_path / "home" / "config.env"
    save_global_config(
        openai_api_key="sk-legacy-11112222",
        openai_base_url="https://api.deepseek.com",
        openai_model="deepseek-chat",
        context_window_tokens=64000,
        config_path=cfg_file,
    )
    # Seeds default profile when models.json is absent
    seeded = load_model_profiles(config_path=cfg_file)
    assert seeded.active_profile == "default"
    assert len(seeded.profiles) == 1
    assert seeded.profiles[0].model == "deepseek-chat"

    # Upsert second profile without activating, then rename, activate, and verify precedence over env
    p_openai = ModelProfile(
        name="openai-mini",
        api_key="sk-openai-aaaa3333",
        base_url="https://api.openai.com/v1",
        model="gpt-4o-mini",
        context_window_tokens=128000,
    )
    upsert_model_profile(p_openai, activate=False, config_path=cfg_file)
    assert get_models_store_path(cfg_file).is_file()

    # Rename active "default" -> "ds-chat"
    p_ds = ModelProfile(
        name="ds-chat",
        api_key="sk-ds-bbbb4444",
        base_url="https://api.deepseek.com",
        model="deepseek-chat",
        context_window_tokens=65536,
    )
    store_after_rename = upsert_model_profile(
        p_ds,
        activate=False,
        original_name="default",
        config_path=cfg_file,
    )
    assert store_after_rename.active_profile == "ds-chat"
    assert store_after_rename.find("default") is None

    # --profile overrides process env and preserves non-model settings
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-override")
    monkeypatch.setenv("OPENAI_MODEL", "env-model-override")
    monkeypatch.setenv("MAX_STEPS", "14")
    pinned = load_config(cwd=tmp_path, config_path=cfg_file, profile="openai-mini")
    assert pinned.openai_api_key == "sk-openai-aaaa3333"
    assert pinned.openai_model == "gpt-4o-mini"
    assert pinned.max_steps == 14

    with pytest.raises(ValueError, match="未找到模型配置"):
        load_config(cwd=tmp_path, config_path=cfg_file, profile="nonexistent")

    # Deleting active profile promotes remaining profile; deleting last clears global key
    _store, activated = set_active_model_profile("openai-mini", config_path=cfg_file)
    assert activated.name == "openai-mini"
    after_del1 = delete_model_profile("openai-mini", config_path=cfg_file)
    assert after_del1.active_profile == "ds-chat"
    after_del2 = delete_model_profile("ds-chat", config_path=cfg_file)
    assert after_del2.active_profile is None
    assert read_env_file_values(cfg_file).get("OPENAI_API_KEY") is None

    # ValidationError and repr never leak raw API keys
    with pytest.raises(ValueError) as val_err:
        ModelProfile(name="leak-check", api_key="sk-SUPER-SECRET-9999\nINJECT=1")
    assert "sk-SUPER-SECRET-9999" not in str(val_err.value)
    assert "sk-openai-aaaa3333" not in repr(p_openai)
    assert "sk-openai-aaaa3333" not in repr(pinned)


async def test_asa_models_and_cli_slash_model_hot_switching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _clear_managed_env(monkeypatch)
    cfg_file = tmp_path / "global" / "config.env"
    monkeypatch.setenv(GLOBAL_CONFIG_ENV_VAR, str(cfg_file))

    p1 = ModelProfile(
        name="ds-chat",
        api_key="sk-ds-11112222",
        base_url="https://api.deepseek.com",
        model="deepseek-chat",
    )
    p2 = ModelProfile(
        name="ds-reasoner",
        api_key="sk-ds-33334444",
        base_url="https://api.deepseek.com",
        model="deepseek-reasoner",
        context_window_tokens=65536,
    )
    upsert_model_profile(p1, activate=True, config_path=cfg_file)
    upsert_model_profile(p2, activate=False, config_path=cfg_file)

    profile_tui = parse_asa_args(["--profile", "ds-reasoner", "--demo"])
    assert profile_tui.command == "tui"
    assert profile_tui.profile == "ds-reasoner"

    models_use = parse_asa_args(["models", "use", "ds-reasoner"])
    assert models_use.command == "models"
    assert models_use.models_action == "use"
    assert models_use.name == "ds-reasoner"

    # --cwd before models subcommand is preserved
    models_cwd = parse_asa_args(["models", "--cwd", str(tmp_path), "use", "ds-reasoner"])
    assert models_cwd.cwd == tmp_path
    assert models_cwd.models_action == "use"

    assert asa_main(["models", "list"]) == 0
    listed = capsys.readouterr().out
    assert "sk-ds-11112222" not in listed
    assert "* ds-chat" in listed
    assert "ds-reasoner" in listed

    assert asa_main(["models", "use", "ds-reasoner"]) == 0
    assert "已激活模型配置：ds-reasoner" in capsys.readouterr().out
    assert asa_main(["models", "use", "missing-prof"]) == 1
    _ = capsys.readouterr()

    # Even with ambient OPENAI_MODEL env var, CLI `/model` hot-switches immediately
    monkeypatch.setenv("OPENAI_API_KEY", "sk-ambient-9999")
    monkeypatch.setenv("OPENAI_MODEL", "ambient-env-model")
    cli_inputs = iter(
        [
            "/model",
            "/model ds-chat",
            "/model add",
            "oai-4o",     # new profile name
            "1",          # OpenAI preset
            "sk-oai-new-5555",
            "",           # keep OpenAI base URL
            "gpt-4o",     # model
            "128000",     # context window
            "/exit",
        ]
    )
    cli_outputs: list[str] = []

    async def scripted(_prompt: str) -> str:
        return next(cli_inputs)

    exit_code = await run_cli(
        cwd=tmp_path,
        config_path=cfg_file,
        session_id="cli-models",
        input_reader=scripted,
        secret_reader=scripted,
        output_writer=cli_outputs.append,
    )
    assert exit_code == 0
    out_text = "".join(cli_outputs)
    assert "Current model: ambient-env-model" in out_text
    assert "已切换并热重载模型：ds-chat (model=deepseek-chat)" in out_text
    assert "已切换并热重载模型：oai-4o (model=gpt-4o)" in out_text
    assert "sk-oai-new-5555" not in out_text
    assert load_model_profiles(config_path=cfg_file).active_profile == "oai-4o"
    assert "oai-4o" in format_models_list(config_path=cfg_file)

    # Corrupted models.json exits cleanly with code 1 instead of crashing
    bad_models = tmp_path / "corrupt" / "models.json"
    bad_models.parent.mkdir(parents=True)
    bad_models.write_text("{not-json", encoding="utf-8")
    monkeypatch.setenv(GLOBAL_CONFIG_ENV_VAR, str(tmp_path / "corrupt" / "config.env"))
    assert asa_main(["models", "list"]) == 1
    assert asa_main(["config", "--show", "--cwd", str(tmp_path)]) == 1
    _ = capsys.readouterr()


async def test_tui_models_modal_add_edit_switch_delete_and_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_managed_env(monkeypatch)
    cfg_file = tmp_path / "tui_models" / "config.env"
    monkeypatch.setenv(GLOBAL_CONFIG_ENV_VAR, str(cfg_file))

    upsert_model_profile(
        ModelProfile(
            name="ds-chat",
            api_key="sk-ds-first-1234",
            base_url="https://api.deepseek.com",
            model="deepseek-chat",
            context_window_tokens=128000,
        ),
        activate=True,
        config_path=cfg_file,
    )
    upsert_model_profile(
        ModelProfile(
            name="ds-reasoner",
            api_key="sk-ds-second-5678",
            base_url="https://api.deepseek.com",
            model="deepseek-reasoner",
            context_window_tokens=32768,
        ),
        activate=False,
        config_path=cfg_file,
    )

    # Even if ambient env vars exist, explicit switch in TUI Models modal takes effect immediately
    monkeypatch.setenv("OPENAI_API_KEY", "sk-ambient-0000")
    monkeypatch.setenv("OPENAI_MODEL", "ambient-model")

    app = SmallestAgentApp(cwd=tmp_path, config_path=cfg_file, session_id="s_models")
    async with app.run_test() as pilot:
        await pilot.pause()
        assert app.harness.config.openai_model == "ambient-model"

        # 1. Open ModelsModalScreen via F2; pressing F2 / Ctrl+, again does not stack modals
        await pilot.press("f2")
        await pilot.pause()
        models_modal = app.screen
        assert isinstance(models_modal, ModelsModalScreen)
        await pilot.press("f2")
        await pilot.press("ctrl+comma")
        await pilot.pause()
        assert len(app.screen_stack) == 2

        # 2. Switch to ds-reasoner via ListView index + Switch button
        list_view = models_modal.query_one("#models-list")
        list_view.index = 1
        await pilot.pause()
        await pilot.click("#model-switch-btn")
        await pilot.pause()

        assert not isinstance(app.screen, ModelsModalScreen)
        assert app.harness.config.openai_model == "deepseek-reasoner"
        assert app.harness.config.openai_api_key == "sk-ds-second-5678"
        assert app.harness.config.context_window_tokens == 32768
        assert "Model: deepseek-reasoner (ds-reasoner)" in str(app.sub_title)
        assert "/32768)" in str(app.query_one("#status-bar", Static).content)

        # 3. Reopen via #models-btn, add a 3rd profile via nested ConfigModalScreen, then delete it
        await pilot.click("#models-btn")
        await pilot.pause()
        models_modal = app.screen
        assert isinstance(models_modal, ModelsModalScreen)

        await pilot.click("#model-add-btn")
        await pilot.pause()
        add_modal = app.screen
        assert isinstance(add_modal, ConfigModalScreen)
        add_modal.query_one("#cfg-profile-name", Input).value = "custom-test"
        add_modal.query_one("#cfg-api-key", Input).value = "sk-custom-9999"
        add_modal.query_one("#cfg-model", Input).value = "gpt-4o"
        await pilot.click("#cfg-save-btn")
        await pilot.pause()

        assert isinstance(app.screen, ModelsModalScreen)
        assert load_model_profiles(config_path=cfg_file).find("custom-test") is not None

        # Edit ds-reasoner leaving API key empty preserves key and reloads on Close
        models_modal = app.screen
        list_view = models_modal.query_one("#models-list")
        list_view.index = 1
        await pilot.pause()
        await pilot.pause(0.3)
        await pilot.click("#model-edit-btn")
        await pilot.pause()
        edit_modal = app.screen
        assert isinstance(edit_modal, ConfigModalScreen)
        edit_modal.query_one("#cfg-context-window", Input).value = "65536"
        await pilot.click("#cfg-save-btn")
        await pilot.pause()

        edited = load_model_profiles(config_path=cfg_file).find("ds-reasoner")
        assert edited is not None
        assert edited.api_key == "sk-ds-second-5678"
        assert edited.context_window_tokens == 65536

        # Delete custom-test
        models_modal = app.screen
        list_view = models_modal.query_one("#models-list")
        list_view.index = 2
        await pilot.pause()
        await pilot.pause(0.3)
        await pilot.click("#model-delete-btn")
        await pilot.pause()
        assert load_model_profiles(config_path=cfg_file).find("custom-test") is None

        await pilot.click("#model-close-btn")
        await pilot.pause()
        assert not isinstance(app.screen, ModelsModalScreen)

        # 4. Active turn blocks opening Models modal
        app._active_streams["s_models"] = object()  # type: ignore[assignment]
        await pilot.press("f2")
        await pilot.pause()
        assert not isinstance(app.screen, ModelsModalScreen)
        assert "回复进行中" in str(app.query_one("#status-bar", Static).content)
        app._active_streams.clear()

    # 5. Closing ModelsModalScreen with Esc preserves explicit --profile selection
    _clear_managed_env(monkeypatch)
    monkeypatch.setenv(GLOBAL_CONFIG_ENV_VAR, str(cfg_file))
    set_active_model_profile("ds-chat", config_path=cfg_file)
    app_pinned = SmallestAgentApp(
        cwd=tmp_path,
        config_path=cfg_file,
        session_id="s_pinned",
        profile="ds-reasoner",
    )
    async with app_pinned.run_test() as pilot:
        await pilot.pause()
        assert app_pinned.harness.config.openai_model == "deepseek-reasoner"
        assert "Model: deepseek-reasoner (ds-reasoner)" in str(app_pinned.sub_title)
        await pilot.press("f2")
        await pilot.pause()
        assert isinstance(app_pinned.screen, ModelsModalScreen)
        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app_pinned.screen, ModelsModalScreen)
        assert app_pinned.harness.config.openai_model == "deepseek-reasoner"
        assert app_pinned._active_profile_name == "ds-reasoner"


async def test_tui_agent_input_restores_numpad_and_kitty_csiu_operators(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from textual._xterm_parser import XTermParser
    from textual.events import Key
    from smallest_agent.ui.tui_views import AgentInput

    _clear_managed_env(monkeypatch)
    cfg_file = tmp_path / "sym_test" / "config.env"
    save_global_config(openai_api_key="sk-sym-test-1234", config_path=cfg_file)
    monkeypatch.setenv(GLOBAL_CONFIG_ENV_VAR, str(cfg_file))

    parser = XTermParser()
    sequences = [
        "1",
        "\x1b[57413;129u",  # numpad add -> '+'
        "2",
        "\x1b[57412;129u",  # numpad subtract -> '-'
        "3",
        "\x1b[57411;129u",  # numpad multiply -> '*'
        "4",
        "\x1b[57410;129u",  # numpad divide -> '/'
        "5",
        "\x1b[57409;129u",  # numpad decimal -> '.'
        "6",
        "\x1b[57415;129u",  # numpad equal -> '='
        "\x1b[43;2u",       # Kitty CSI u shift+plus -> '+'
        "\x1b[42;2u",       # Kitty CSI u shift+asterisk -> '*'
        "\x1b[45;1u",       # Kitty CSI u minus -> '-'
        "\x1b[47;1u",       # Kitty CSI u slash -> '/'
        "+",                # standard printable '+' (must insert once, not twice)
    ]
    parsed_keys = [ev for seq in sequences for ev in parser.feed(seq) if isinstance(ev, Key)]

    app = SmallestAgentApp(cwd=tmp_path, config_path=cfg_file, session_id="s_sym")
    async with app.run_test() as pilot:
        await pilot.pause()
        chat_input = app.query_one("#chat-input", AgentInput)
        assert chat_input.has_focus
        for key_event in parsed_keys:
            chat_input.post_message(key_event)
        await pilot.pause()
        assert chat_input.value == "1+2-3*4/5.6=+*-/+"

        # ConfigModalScreen inputs (e.g. Base URL) also accept Kitty CSI u slashes and colons
        await pilot.press("ctrl+comma")
        await pilot.pause()
        modal = app.screen
        assert isinstance(modal, ConfigModalScreen)
        url_input = modal.query_one("#cfg-base-url", AgentInput)
        url_input.value = ""
        url_input.focus()
        await pilot.pause()
        for seq in ("https", "\x1b[58;2u", "\x1b[47;1u", "\x1b[47;1u", "example.com"):
            for ev in parser.feed(seq):
                if isinstance(ev, Key):
                    url_input.post_message(ev)
        await pilot.pause()
        assert url_input.value == "https://example.com"
