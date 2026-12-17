"""Native-async Textual modal screen and standalone app for agent configuration."""

from __future__ import annotations

from pathlib import Path

from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Footer, Header, Input, Static

from smallest_agent.config import (
    PROVIDER_PRESETS,
    ModelProfile,
    get_provider_preset,
    mask_secret,
)
from smallest_agent.ui._config_shared import (
    format_override_notice,
    load_config_form_defaults,
    submit_config_form,
)
from smallest_agent.ui.tui_views import AgentInput


class ConfigModalScreen(ModalScreen[bool]):
    """Centered modal dialog for onboarding, global settings, or named profile editing."""

    BINDINGS = [
        Binding("escape", "cancel", "Cancel", priority=True),
    ]
    CSS = """
    ConfigModalScreen {
        align: center middle;
        background: $background 70%;
    }
    #config-dialog {
        width: 78;
        max-width: 96%;
        height: auto;
        max-height: 96%;
        border: solid $primary;
        background: $surface;
        padding: 0 2;
        overflow-y: auto;
    }
    #config-dialog Button {
        height: 1;
        min-width: 10;
        border: none;
        padding: 0 2;
    }
    #config-title {
        text-style: bold;
    }
    #config-path {
        color: $text-muted;
    }
    #config-override-notice {
        color: $warning;
    }
    .cfg-label {
        height: auto;
    }
    #preset-row {
        height: 1;
    }
    #preset-label {
        width: auto;
        height: 1;
        padding-right: 1;
    }
    #preset-row Button {
        margin-right: 1;
    }
    #profile-url-row, #model-ctx-row {
        height: auto;
    }
    #profile-col {
        width: 1fr;
        height: auto;
        margin-right: 1;
    }
    #url-col {
        width: 2fr;
        height: auto;
    }
    #model-col {
        width: 2fr;
        height: auto;
        margin-right: 1;
    }
    #ctx-col {
        width: 1fr;
        height: auto;
    }
    #config-error {
        min-height: 1;
        height: auto;
        color: $error;
    }
    #config-actions {
        height: 1;
        align-horizontal: right;
    }
    #config-actions Button {
        margin-left: 1;
    }
    """

    def __init__(
        self,
        *,
        cwd: Path | None = None,
        config_path: Path | None = None,
        onboarding: bool = False,
        profile: ModelProfile | None = None,
        show_profile_name: bool = False,
        activate: bool = True,
    ) -> None:
        super().__init__()
        self._cwd = cwd
        self._config_path = config_path
        self._onboarding = onboarding
        self._profile = profile
        self._show_profile_name = show_profile_name or (profile is not None)
        self._activate = activate
        self.saved_profile_name: str | None = None
        self._defaults = load_config_form_defaults(cwd=cwd, config_path=config_path)

    def compose(self) -> ComposeResult:
        if self._onboarding:
            title = "首次使用初始化配置"
        elif self._profile is not None:
            title = f"编辑模型配置：{self._profile.name}"
        elif self._show_profile_name:
            title = "新增模型配置"
        else:
            title = "Agent 配置"

        if self._profile is not None:
            has_existing_key = True
            masked_key = mask_secret(self._profile.api_key)
            initial_base_url = self._profile.base_url or ""
            initial_model = self._profile.model
            initial_ctx = str(self._profile.context_window_tokens)
        elif self._show_profile_name:
            has_existing_key = False
            masked_key = "(未配置)"
            initial_base_url = ""
            initial_model = "gpt-4o-mini"
            initial_ctx = "128000"
        else:
            has_existing_key = self._defaults.has_existing_key
            masked_key = self._defaults.masked_existing_key
            initial_base_url = self._defaults.base_url
            initial_model = self._defaults.model
            initial_ctx = self._defaults.context_window_tokens

        if has_existing_key:
            key_label = "API Key（已配置，留空则保持不变）："
            key_placeholder = f"已配置 ({masked_key})，留空保持不变"
        else:
            key_label = "API Key（必填）："
            key_placeholder = "sk-..."

        save_label = "保存并继续" if self._onboarding else "保存配置"
        cancel_label = "退出" if self._onboarding else "取消"

        with Vertical(id="config-dialog"):
            yield Static(title, id="config-title", markup=False)
            yield Static(
                f"全局配置文件：{self._defaults.global_path}",
                id="config-path",
                markup=False,
            )
            notice = format_override_notice(self._defaults.overrides)
            if notice:
                yield Static(notice, id="config-override-notice", markup=False)

            with Horizontal(id="preset-row"):
                yield Static("Provider 预设：", id="preset-label", markup=False)
                for preset in PROVIDER_PRESETS:
                    yield Button(preset.label, id=f"preset-{preset.id}")

            yield Static(key_label, classes="cfg-label", markup=False)
            yield AgentInput(
                value="",
                placeholder=key_placeholder,
                password=True,
                id="cfg-api-key",
            )
            if self._show_profile_name:
                yield Static(
                    "配置档名称 / Base URL（可选）：",
                    classes="cfg-label",
                    markup=False,
                )
                with Horizontal(id="profile-url-row"):
                    with Vertical(id="profile-col"):
                        yield AgentInput(
                            value=self._profile.name if self._profile is not None else "",
                            placeholder="例如 deepseek",
                            id="cfg-profile-name",
                        )
                    with Vertical(id="url-col"):
                        yield AgentInput(
                            value=initial_base_url,
                            placeholder="https://api.openai.com/v1",
                            id="cfg-base-url",
                        )
            else:
                yield Static("Base URL（可选，留空使用默认端点）：", classes="cfg-label", markup=False)
                yield AgentInput(
                    value=initial_base_url,
                    placeholder="https://api.openai.com/v1",
                    id="cfg-base-url",
                )
            yield Static("Model / Context Window：", classes="cfg-label", markup=False)
            with Horizontal(id="model-ctx-row"):
                with Vertical(id="model-col"):
                    yield AgentInput(
                        value=initial_model,
                        placeholder="gpt-4o-mini",
                        id="cfg-model",
                    )
                with Vertical(id="ctx-col"):
                    yield AgentInput(
                        value=initial_ctx,
                        placeholder="128000",
                        id="cfg-context-window",
                    )
            yield Static("", id="config-error", markup=False)
            with Horizontal(id="config-actions"):
                yield Button(save_label, id="cfg-save-btn", variant="success")
                yield Button(cancel_label, id="cfg-cancel-btn")

    def on_mount(self) -> None:
        if self._show_profile_name and self._profile is None:
            self.query_one("#cfg-profile-name", Input).focus()
        else:
            self.query_one("#cfg-api-key", Input).focus()

    def action_cancel(self) -> None:
        self.dismiss(False)

    def _apply_preset(self, preset_id: str) -> None:
        preset = get_provider_preset(preset_id)
        if preset is None:
            return
        self.query_one("#cfg-base-url", Input).value = preset.base_url or ""
        self.query_one("#cfg-model", Input).value = preset.default_model
        self.query_one("#cfg-context-window", Input).value = str(preset.context_window_tokens)
        if self._show_profile_name and self._profile is None:
            profile_inp = self.query_one("#cfg-profile-name", Input)
            if not profile_inp.value.strip():
                profile_inp.value = preset.id
        self.query_one("#config-error", Static).update("")
        self.query_one("#cfg-api-key", Input).focus()

    def _save(self) -> None:
        error_view = self.query_one("#config-error", Static)
        has_existing = (
            True if self._profile is not None
            else (False if self._show_profile_name else self._defaults.has_existing_key)
        )
        profile_name = (
            self.query_one("#cfg-profile-name", Input).value
            if self._show_profile_name
            else None
        )
        try:
            submit_config_form(
                raw_api_key=self.query_one("#cfg-api-key", Input).value,
                raw_base_url=self.query_one("#cfg-base-url", Input).value,
                raw_model=self.query_one("#cfg-model", Input).value,
                raw_context_window=self.query_one("#cfg-context-window", Input).value,
                has_existing_key=has_existing,
                config_path=self._config_path,
                profile_name=profile_name,
                original_profile_name=self._profile.name if self._profile is not None else None,
                activate=self._activate,
                existing_api_key=self._profile.api_key if self._profile is not None else None,
            )
        except (ValueError, OSError) as exc:
            error_view.update(f"校验失败：{exc}")
            return
        self.saved_profile_name = profile_name.strip() if profile_name is not None else None
        self.dismiss(True)

    @on(Button.Pressed)
    def _on_button_pressed(self, event: Button.Pressed) -> None:
        btn_id = event.button.id or ""
        if btn_id.startswith("preset-"):
            self._apply_preset(btn_id.removeprefix("preset-"))
        elif btn_id == "cfg-save-btn":
            self._save()
        elif btn_id == "cfg-cancel-btn":
            self.action_cancel()

    @on(Input.Submitted)
    def _on_input_submitted(self, _event: Input.Submitted) -> None:
        self._save()


class ConfigApp(App[int]):
    """Standalone Textual configuration app launched by `asa config`."""

    TITLE = "smallest-agent config"
    BINDINGS = [
        Binding("ctrl+q", "quit_cancel", "Quit", priority=True),
    ]

    def __init__(
        self,
        *,
        cwd: Path | None = None,
        config_path: Path | None = None,
    ) -> None:
        super().__init__()
        self._cwd = cwd
        self._config_path = config_path

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        yield Static("", id="config-host-bg", markup=False)
        yield Footer()

    def on_mount(self) -> None:
        self.push_screen(
            ConfigModalScreen(
                cwd=self._cwd,
                config_path=self._config_path,
                onboarding=False,
            ),
            callback=self._on_modal_closed,
        )

    def action_quit_cancel(self) -> None:
        self.exit(1)

    def _on_modal_closed(self, saved: bool | None) -> None:
        self.exit(0 if saved else 1)
