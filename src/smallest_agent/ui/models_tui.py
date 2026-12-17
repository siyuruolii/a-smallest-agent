"""Native-async Textual modal screen for managing and switching saved model profiles."""

from __future__ import annotations

from pathlib import Path

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Label, ListItem, ListView, Static

from smallest_agent.config import (
    ModelProfile,
    delete_model_profile,
    load_model_profiles,
    overridden_global_keys,
    set_active_model_profile,
)
from smallest_agent.ui._config_shared import format_override_notice, format_profile_line
from smallest_agent.ui.config_tui import ConfigModalScreen


class ModelProfileItem(ListItem):
    """ListView item representing a saved `ModelProfile`."""

    def __init__(self, profile: ModelProfile, label_text: str) -> None:
        super().__init__(Label(label_text, markup=False))
        self.profile = profile


class ModelsModalScreen(ModalScreen[ModelProfile | None]):
    """Centered modal dialog for selecting, adding, editing, and deleting model profiles."""

    BINDINGS = [
        Binding("escape", "close", "Close", priority=True),
    ]
    CSS = """
    ModelsModalScreen {
        align: center middle;
        background: $background 70%;
    }
    #models-dialog {
        width: 78;
        max-width: 96%;
        height: auto;
        max-height: 96%;
        border: solid $primary;
        background: $surface;
        padding: 0 2;
    }
    #models-dialog Button {
        height: 1;
        min-width: 8;
        border: none;
        padding: 0 2;
    }
    #models-title {
        text-style: bold;
    }
    #models-override-notice {
        color: $warning;
    }
    #models-list {
        height: 8;
        border: solid $secondary;
        margin: 1 0;
    }
    #models-status {
        min-height: 1;
        height: auto;
        color: $warning;
    }
    #models-actions {
        height: 1;
        align-horizontal: right;
    }
    #models-actions Button {
        margin-left: 1;
    }
    """

    def __init__(
        self,
        *,
        cwd: Path | None = None,
        config_path: Path | None = None,
        current_profile_name: str | None = None,
    ) -> None:
        super().__init__()
        self._cwd = cwd
        self._config_path = config_path
        self._current_profile_name = current_profile_name
        self._active_child_form: ConfigModalScreen | None = None
        self._pending_edit_was_current = False

    @property
    def current_profile_name(self) -> str | None:
        return self._current_profile_name

    def compose(self) -> ComposeResult:
        with Vertical(id="models-dialog"):
            yield Static(
                "模型配置切换与管理（F2 打开，回车或点击“切换”生效）",
                id="models-title",
                markup=False,
            )
            overrides = overridden_global_keys(cwd=self._cwd, config_path=self._config_path)
            if overrides:
                yield Static(
                    f"{format_override_notice(overrides)} 当前弹窗切换会在本次会话立即生效。",
                    id="models-override-notice",
                    markup=False,
                )
            yield ListView(id="models-list")
            yield Static("", id="models-status", markup=False)
            with Horizontal(id="models-actions"):
                yield Button("切换", id="model-switch-btn", variant="success")
                yield Button("+ 新增", id="model-add-btn", variant="primary")
                yield Button("编辑", id="model-edit-btn")
                yield Button("删除", id="model-delete-btn", variant="error")
                yield Button("关闭", id="model-close-btn")

    async def on_mount(self) -> None:
        await self._reload_list()

    async def _reload_list(self, *, highlight_name: str | None = None) -> None:
        list_view = self.query_one("#models-list", ListView)
        status_view = self.query_one("#models-status", Static)
        await list_view.clear()

        try:
            store = load_model_profiles(config_path=self._config_path)
        except ValueError as exc:
            status_view.update(str(exc))
            self.query_one("#model-add-btn", Button).focus()
            return

        active_name = highlight_name or self._current_profile_name or store.active_profile
        selected_idx: int | None = None
        for idx, item in enumerate(store.profiles):
            is_active = bool(active_name and item.name.lower() == active_name.lower())
            await list_view.append(
                ModelProfileItem(item, format_profile_line(item, active=is_active))
            )
            if is_active:
                selected_idx = idx

        if store.profiles:
            status_view.update("")
            list_view.index = selected_idx if selected_idx is not None else 0
            list_view.focus()
        else:
            status_view.update("暂无已保存的模型配置，点击“+ 新增”添加。")
            self.query_one("#model-add-btn", Button).focus()

    def _selected_profile(self) -> ModelProfile | None:
        list_view = self.query_one("#models-list", ListView)
        highlighted = list_view.highlighted_child
        if isinstance(highlighted, ModelProfileItem):
            return highlighted.profile
        return None

    def _activate_selected(self) -> None:
        selected = self._selected_profile()
        status_view = self.query_one("#models-status", Static)
        if selected is None:
            status_view.update("请先选择或新增一个模型配置。")
            return
        try:
            _store, activated = set_active_model_profile(
                selected.name,
                config_path=self._config_path,
            )
        except (ValueError, OSError) as exc:
            status_view.update(f"切换失败：{exc}")
            return
        self._current_profile_name = activated.name
        self.dismiss(activated)

    async def _on_profile_form_closed(self, saved: bool | None) -> None:
        saved_name = (
            self._active_child_form.saved_profile_name
            if self._active_child_form is not None
            else None
        )
        self._active_child_form = None
        if saved:
            store = load_model_profiles(config_path=self._config_path)
            if self._pending_edit_was_current and saved_name:
                self._current_profile_name = saved_name
            elif store.active_profile and self._current_profile_name is None:
                self._current_profile_name = store.active_profile
            await self._reload_list(
                highlight_name=self._current_profile_name or store.active_profile
            )
            self.query_one("#models-status", Static).update("模型配置已保存。")
        self._pending_edit_was_current = False

    def _open_add(self) -> None:
        try:
            is_empty = not load_model_profiles(config_path=self._config_path).profiles
        except ValueError:
            is_empty = True
        self._pending_edit_was_current = False
        child = ConfigModalScreen(
            cwd=self._cwd,
            config_path=self._config_path,
            show_profile_name=True,
            activate=is_empty,
        )
        self._active_child_form = child
        self.app.push_screen(child, callback=self._on_profile_form_closed)

    def _open_edit(self) -> None:
        selected = self._selected_profile()
        if selected is None:
            self.query_one("#models-status", Static).update("请先选择要编辑的模型配置。")
            return
        try:
            store = load_model_profiles(config_path=self._config_path)
            is_active = bool(
                store.active_profile
                and store.active_profile.lower() == selected.name.lower()
            )
        except ValueError:
            is_active = False
        self._pending_edit_was_current = bool(
            self._current_profile_name
            and selected.name.lower() == self._current_profile_name.lower()
        )
        child = ConfigModalScreen(
            cwd=self._cwd,
            config_path=self._config_path,
            profile=selected,
            show_profile_name=True,
            activate=is_active,
        )
        self._active_child_form = child
        self.app.push_screen(child, callback=self._on_profile_form_closed)

    async def _delete_selected(self) -> None:
        selected = self._selected_profile()
        status_view = self.query_one("#models-status", Static)
        if selected is None:
            status_view.update("请先选择要删除的模型配置。")
            return
        try:
            store = delete_model_profile(selected.name, config_path=self._config_path)
        except (ValueError, OSError) as exc:
            status_view.update(f"删除失败：{exc}")
            return
        if self._current_profile_name is None or (
            selected.name.lower() == self._current_profile_name.lower()
        ):
            self._current_profile_name = store.active_profile
        await self._reload_list(
            highlight_name=self._current_profile_name or store.active_profile
        )
        if store.profiles:
            status_view.update(f"已删除 {selected.name}。")

    def action_close(self) -> None:
        self.dismiss(None)

    @on(ListView.Selected, "#models-list")
    def _on_list_selected(self, _event: ListView.Selected) -> None:
        self._activate_selected()

    @on(Button.Pressed)
    async def _on_button_pressed(self, event: Button.Pressed) -> None:
        btn_id = event.button.id or ""
        if btn_id == "model-switch-btn":
            self._activate_selected()
        elif btn_id == "model-add-btn":
            self._open_add()
        elif btn_id == "model-edit-btn":
            self._open_edit()
        elif btn_id == "model-delete-btn":
            await self._delete_selected()
        elif btn_id == "model-close-btn":
            self.action_close()
