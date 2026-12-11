"""The one operation at a time that deletes, moves, restores or resets dataset files.

Every entry of the viewer, its menus and the workspace panel that deletes, moves, restores or
resets data asks the viewer's OperationGuard first: delete marked (selected pairs or by reason,
in a dataset or a collection), restore from trash, untag, the dataset and workspace resets,
"Clear empty dataset folders", the workspace sweeps (which may delete or restore) and the
workspace menu entries. While one runs, synchronously or in the background, any other is
refused with a message that names the one running.

Why a guard of its own: the dataset lock (dataset_lock) keeps other processes out, but it is
reentrant within this process (the viewer's session and the sessions of the workspace
operations take it again), so it cannot keep two operations of the viewer apart. Two of them
on the same dataset lose files: a reset clears the trash while "Delete by reason" moves pairs
into it, or a workspace delete moves pairs while a workspace reset restores and clears.

The guard lives on the GUI thread: every entry begins and ends there (a background operation
ends in its finished handler, delivered on the GUI thread).

It also refuses an operation that moves, restores, untags or resets pairs (``moves``: the
folders it changes) while the dataset open in the viewer that it covers cannot save its
cache file (the viewer's ``save_check``: a conflict, a file that could not be read, a last
save that failed): what such an operation does is recorded in that file (the archive of a
trashed pair, the state of a restored one), so it would be lost.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from PyQt6.QtWidgets import QMessageBox, QWidget

from common.ui_messages import (TITLE_CANNOT_SAVE_RECORD, TITLE_OPERATION_RUNNING,
                                operation_running_message)

# (operation name, folders it changes) -> why it is refused now, None when it may run.
SaveCheck = Callable[[str, Sequence[Path]], Optional[str]]


class _Running:
    """Token of the operation that runs: only its own end() releases the guard."""

    def __init__(self, name: str) -> None:
        self.name = name


class OperationGuard:
    """Admit one data operation at a time; refuse the others with a message (see module doc)."""

    def __init__(self, parent: Optional[QWidget] = None, *, save_check: Optional[SaveCheck] = None) -> None:
        self._parent = parent
        self._running: Optional[_Running] = None
        self._save_check = save_check

    @property
    def running(self) -> Optional[str]:
        """Name of the operation that runs, None when none does."""
        return self._running.name if self._running is not None else None

    def check_free(self, name: str = "", *, moves: Sequence[Path] = ()) -> bool:
        """True when no operation runs and operation ``name``, which moves pairs in ``moves``,
        may run (save_check); otherwise say why not and return False.

        For a flow that asks the user before it begins: it is refused before the questions.
        """
        if self._running is not None:
            QMessageBox.information(self._parent, TITLE_OPERATION_RUNNING,
                                    operation_running_message(self._running.name))
            return False
        refusal = self._save_check(name, moves) if moves and self._save_check is not None else None
        if refusal:
            QMessageBox.warning(self._parent, TITLE_CANNOT_SAVE_RECORD, refusal)
            return False
        return True

    def begin(self, name: str, *, moves: Sequence[Path] = ()) -> Optional[_Running]:
        """Start operation ``name``, which moves, restores, untags or resets pairs in the
        folders ``moves`` (none: it does not): its token, to pass to end(); None (refused, and
        said so) while another operation runs, or while the open dataset those folders cover
        cannot save the record of it (save_check)."""
        if not self.check_free(name, moves=moves):
            return None
        self._running = _Running(name)
        return self._running

    def end(self, token: Optional[_Running]) -> None:
        """End the operation of ``token``; any other token (already ended, or None) is ignored."""
        if token is not None and token is self._running:
            self._running = None

    def run(self, name: str, operation: Callable[..., Any], *args: Any,
            moves: Sequence[Path] = (), **kwargs: Any) -> Any:
        """Run a synchronous ``operation`` as operation ``name`` (moving pairs in ``moves``, see
        begin): its result, or None if refused."""
        token = self.begin(name, moves=moves)
        if token is None:
            return None
        try:
            return operation(*args, **kwargs)
        finally:
            self.end(token)
