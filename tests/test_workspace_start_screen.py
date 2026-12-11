"""Until a workspace is chosen (first launch), the Workspace tab shows a start screen instead of
an empty table, and it must not scan the fallback folder."""
from pathlib import Path

import pytest

pytest.importorskip("PyQt6")


_QAPP = None  # keep a reference: an unreferenced QApplication is collected at once


def _ensure_qt():
    global _QAPP
    from PyQt6.QtWidgets import QApplication
    if QApplication.instance() is None:
        try:
            _QAPP = QApplication([])
        except Exception:  # noqa: BLE001 - no Qt platform
            pytest.skip("No Qt platform available")


def test_start_screen_until_a_workspace_is_opened(tmp_path: Path):
    _ensure_qt()
    from PyQt6.QtWidgets import QApplication, QWidget
    from frontend.widgets.workspace_dialog import WorkspacePanel

    parent = QWidget()
    panel = WorkspacePanel(parent, tmp_path, autoload=False)
    assert not panel.is_start_screen_shown()  # default: the table

    opened = []
    panel.show_start_screen(lambda: opened.append(True))
    assert panel.is_start_screen_shown()

    panel._refresh()  # no workspace yet: must not schedule a scan of the fallback folder
    QApplication.processEvents()
    assert not panel._has_loaded and panel._infos == []

    panel.start_open_button.click()
    assert opened == [True]

    panel.hide_start_screen()
    assert not panel.is_start_screen_shown()
