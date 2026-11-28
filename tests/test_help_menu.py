"""The Help menu exposes a 'Report a problem' entry wired to the bundle handler."""
import pytest

_QAPP = None


def _ui():
    global _QAPP
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication, QMainWindow
    if QApplication.instance() is None:
        try:
            _QAPP = QApplication([])
        except Exception:  # noqa: BLE001 - no Qt platform available
            pytest.skip("No Qt platform available")
    from frontend.ui_mainwindow import Ui_MainWindow
    window = QMainWindow()
    ui = Ui_MainWindow()
    ui.setupUi(window)
    return ui, window


def test_report_problem_action_present_in_help_menu():
    ui, _window = _ui()
    assert hasattr(ui, "action_report_problem")
    labels = [a.text() for a in ui.menu_help.actions() if a.text()]
    assert any("Report a problem" in label for label in labels)


def test_image_viewer_exposes_handler():
    # The connect site references self.show_report_problem; it must exist.
    from frontend.image_viewer import ImageViewer
    assert callable(getattr(ImageViewer, "show_report_problem", None))
