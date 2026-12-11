"""The question about changes that could not be saved when a dataset closes.

Opening another dataset or workspace, an operation of the workspace that closes the open
dataset, and closing the app save it first (ImageViewer._save_before_closing). When that save
fails, also when tried again, the user chooses what happens to the changes: nothing is lost
without that choice, and there is always a way on.
"""
from __future__ import annotations

from typing import Sequence

from PyQt6.QtWidgets import QMessageBox, QWidget

from common.ui_messages import (BUTTON_DISCARD_CHANGES, BUTTON_SAVE_COPY, TITLE_NOT_SAVED,
                                unsaved_changes_message)

CHOICE_RETRY = "retry"
CHOICE_SAVE_COPY = "save_copy"
CHOICE_DISCARD = "discard"  # still to be confirmed by the caller
CHOICE_CANCEL = "cancel"


def ask_unsaved_changes(parent: QWidget, names: Sequence[str], *, allow_cancel: bool) -> str:
    """Ask what to do with the changes to the datasets ``names`` that could not be saved: one
    of the CHOICE_* values. Without ``allow_cancel`` (the app is closing and its background
    work already stopped) Cancel is not offered; the box then has no escape button, so it
    cannot be dismissed without a choice."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle(TITLE_NOT_SAVED)
    box.setText(unsaved_changes_message(names))
    buttons = (QMessageBox.StandardButton.Retry | QMessageBox.StandardButton.Save
               | QMessageBox.StandardButton.Discard)
    if allow_cancel:
        buttons |= QMessageBox.StandardButton.Cancel
    box.setStandardButtons(buttons)
    box.button(QMessageBox.StandardButton.Save).setText(BUTTON_SAVE_COPY)
    box.button(QMessageBox.StandardButton.Discard).setText(BUTTON_DISCARD_CHANGES)
    box.setDefaultButton(QMessageBox.StandardButton.Retry)
    answer = box.exec()
    choices = {
        QMessageBox.StandardButton.Retry: CHOICE_RETRY,
        QMessageBox.StandardButton.Save: CHOICE_SAVE_COPY,
        QMessageBox.StandardButton.Discard: CHOICE_DISCARD,
        QMessageBox.StandardButton.Cancel: CHOICE_CANCEL,
    }
    choice = choices.get(answer)
    if choice is None:  # no button: only possible when Cancel is offered (its escape button)
        return CHOICE_CANCEL if allow_cancel else CHOICE_RETRY
    return choice
