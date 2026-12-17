"""Offline tests for global config persistence, `asa` launcher, and CLI/TUI config UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from textual.widgets import Input, Static

from smallest_agent.config import (
    GLOBAL_CONFIG_ENV_VAR,
    MANAGED_CONFIG_KEYS,
    AgentConfig,
    get_global_config_path,
    inspect_config_sources,
    load_config,
    mask_secret,
    needs_initial_setup,
    overridden_global_keys,
    read_env_file_values,
    save_global_config,
)
from smallest_agent.harness import AgentHarness
from smallest_agent.llm.fake_adapter import FakeAdapter
from smallest_agent.types import AssistantDone, LLMRequest, TextDelta
from smallest_agent.ui.asa import main as asa_main, parse_asa_args
from smallest_agent.ui.cli import run_cli
from smallest_agent.ui.config_cli import format_config_summary, run_config_wizard
from smallest_agent.ui.config_tui import ConfigApp, ConfigModalScreen
from smallest_agent.ui.tui import SmallestAgentApp


def _clear_managed_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (*MANAGED_CONFIG_KEYS, GLOBAL_CONFIG_ENV_VAR):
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
    assert "smallest-agent CLI | session=cli-onboard" in rendered
    assert "配置已热重载并生效（model=gpt-4o）" in rendered

    reloaded = load_config(cwd=tmp_path, config_path=cfg_file)
    assert reloaded.openai_api_key == "sk-cli-onboarding-9999"
    assert reloaded.openai_base_url == "https://api.openai.com/v1"
    assert reloaded.openai_model == "gpt-4o"
    assert reloaded.context_window_tokens == 64000

    # New user who cancels onboarding in run_cli exits with code 1 cleanly
    empty_cfg_file = tmp_path / "empty_config.env"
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
