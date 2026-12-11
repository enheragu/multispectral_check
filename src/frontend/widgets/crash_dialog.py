"""The dialogs that announce a diagnostic report: the crash one (common.crash_reporter writes the
report and calls it) and the one of Help > Report a problem."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt6.QtCore import QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import QApplication, QMessageBox, QWidget

from config import SUPPORT_EMAIL

_dialog_open = False


def show_report_saved(
    bundle: Path,
    *,
    icon: QMessageBox.Icon,
    title: str,
    text: str,
    details: str,
    parent: Optional[QWidget] = None,
) -> None:
    """Modal that tells where a report was saved, with a button that opens its folder."""
    box = QMessageBox(parent)
    box.setIcon(icon)
    box.setWindowTitle(title)
    box.setText(text)
    box.setInformativeText(details)
    open_btn = box.addButton("Open folder", QMessageBox.ButtonRole.ActionRole)
    box.addButton(QMessageBox.StandardButton.Close)
    box.exec()
    if box.clickedButton() is open_btn:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(bundle.parent.resolve())))


def show_crash_dialog(bundle: Path) -> None:
    """Best-effort modal telling the user which file was generated and to send it.

    GUI thread only (a widget built in a worker thread crashes the process): the crash handler
    calls it there. One at a time: an error raised again while the dialog is open (e.g. from a
    repaint) does not stack dialogs.
    """
    global _dialog_open
    if _dialog_open or QApplication.instance() is None:
        return
    _dialog_open = True
    try:
        show_report_saved(
            bundle,
            icon=QMessageBox.Icon.Critical,
            title="Unexpected error",
            text="The application hit an unexpected error.",
            details=(
                f"A diagnostic report was saved to:\n\n{bundle}\n\nPlease send it to {SUPPORT_EMAIL} so the "
                "issue can be fixed.\n\nYou can keep working, but restart the application if something does "
                "not look right."
            ),
        )
    except Exception:  # noqa: BLE001 - a crash report must never raise from the crash handler
        pass
    finally:
        _dialog_open = False
