"""High-level dataset operations wired to menu actions and context menus.

Handles import/export of calibration data, delete/restore flows, and dataset maintenance actions.
Each one that deletes, moves, restores or resets data runs as the viewer's one data operation
(OperationGuard): another one asked for meanwhile is refused with a message.
"""

from __future__ import annotations

import shutil
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

from PyQt6.QtCore import Qt, QRunnable, QThreadPool, pyqtSignal, QObject
from PyQt6.QtWidgets import QFileDialog, QMessageBox, QInputDialog

from backend.dataset_loader import DatasetLoader
from backend.services import dataset_lock
from backend.services.calibration.calibration_resolver import (IMPORT_EXTRINSIC_KEY, INTRINSIC_CHANNELS_KEY,
                                                               CalibrationReadError)
from backend.services.dataset_lock import DatasetLocks, LockState, LockUnavailableError
from backend.services.dataset_session import DatasetSession, same_folder, write_datasets
from backend.services.navigation_controller import index_after_change
from backend.services.workspace_inspector import find_removable_dataset_dirs, removable_dataset_contents
from common.log_utils import log_warning
from common.provenance import ORIGIN_MANUAL
from common.ui_messages import (
    MSG_DATASET_CHANGED_WHILE_ASKING,
    MSG_LOAD_DATASET_FIRST,
    MSG_PAIR_BEING_MOVED,
    MSG_RESET_IS_PER_DATASET,
    OP_CLEAR_EMPTY,
    OP_DATASET_DELETE,
    OP_DATASET_RESET,
    OP_DATASET_RESTORE,
    calibration_import_refused_message,
    calibration_removed_message,
    dataset_display_name,
    format_move_confirmation,
    format_move_failure,
    format_move_success,
    no_restore_items_message,
    reset_left_in_trash_message,
    reset_warning_message,
    restore_prompt_message,
    restored_pairs_message,
    with_skipped_datasets,
)
from config import get_config

if TYPE_CHECKING:  # pragma: no cover - import guard
    from image_viewer import ImageViewer
    from frontend.services.operation_guard import OperationGuard


class _DeleteByReasonSignals(QObject):
    finished = pyqtSignal(str, list, list)
    progress = pyqtSignal(int, int)


class _DeleteByReasonWorker(QRunnable):
    """Move the ``marks`` ({base: mark entry}) of the dataset at ``dataset_path`` to the trash,
    each recorded with its own mark.

    It moves them through a loader of its own: the session's loader and its image list belong
    to the GUI thread, which records the moved pairs in the session when the worker ends
    (DatasetActions._record_delete_job). ``moved`` and ``failed`` are complete once ``done``
    is set, for a viewer that closes and cannot wait for the finished signal.
    """

    def __init__(self, dataset_path: Path, marks: Dict[str, Dict[str, Any]], reason: str) -> None:
        super().__init__()
        self.dataset_path = Path(dataset_path)
        self.marks = marks
        self.reason = reason
        self.signals = _DeleteByReasonSignals()
        self.moved: List[str] = []
        self.failed: List[str] = []
        self.done = threading.Event()
        self._cancelled = False
        self._started = False
        self._state_lock = threading.Lock()  # cancel() and the start of run() see each other

    def cancel(self) -> bool:
        """Stop after the pair being moved (a pair is never left half moved). Returns whether
        it had started: one that had not never moves anything (run() then returns at once)."""
        with self._state_lock:
            self._cancelled = True
            return self._started

    def run(self) -> None:  # pragma: no cover - thread worker
        with self._state_lock:
            if self._cancelled:  # cancelled while queued: nothing to move, nobody waits for it
                self.done.set()
                return
            self._started = True
        try:
            loader = DatasetLoader(str(self.dataset_path))
            loader.load_dataset()  # its companion folders, moved with each pair
            total = len(self.marks)
            for idx, (base, mark) in enumerate(self.marks.items(), start=1):
                if self._cancelled:
                    break
                try:
                    moved = loader.delete_entry(base, mark)
                except Exception:  # noqa: BLE001 - one pair's error does not stop the others
                    moved = False
                (self.moved if moved else self.failed).append(base)
                self.signals.progress.emit(idx, total)
        except Exception as exc:  # noqa: BLE001 - the job still ends (finished below)
            log_warning(f"Delete by reason stopped: {exc}", "DELETE")
        finally:
            self.done.set()
            try:
                self.signals.finished.emit(self.reason, self.moved, self.failed)
            except RuntimeError:
                pass


class DatasetActions:
    def __init__(self, viewer: "ImageViewer", default_dataset_dir: str) -> None:
        self.viewer = viewer
        self.default_dataset_dir = default_dataset_dir
        self.thread_pool: QThreadPool = getattr(viewer, "thread_pool", QThreadPool.globalInstance())
        # "Delete by reason" in the background: the worker, the session loader it reports
        # to, the lock reference that keeps the dataset locked until its result is recorded,
        # and its turn as the running data operation.
        self._delete_job_active = False
        self._active_delete_worker: Optional[_DeleteByReasonWorker] = None
        self._active_delete_loader: Any = None
        self._delete_job_locks: Optional[DatasetLocks] = None
        self._delete_job_token: Any = None
        self._delete_job_targets: frozenset = frozenset()  # the pairs it moves (is_moving)
        self._teardown_cursor_reset = getattr(viewer, "unsetCursor", lambda: None)
        self._delete_task_id = "delete-by-reason"

    # ------------------------------------------------------------------
    # Public entry points wired from ImageViewer
    # ------------------------------------------------------------------
    @property
    def operation_guard(self) -> "OperationGuard":
        """The viewer's one data operation at a time (OperationGuard)."""
        return self.viewer.operation_guard

    @property
    def delete_job_active(self) -> bool:
        """True while "Delete by reason" moves the open dataset's files on a pool thread."""
        return self._delete_job_active

    def is_moving(self, base: str) -> bool:
        """Whether ``base`` is one of the pairs "Delete by reason" is moving to the trash now.

        Such a pair is busy until the job's result is recorded (_record_delete_job): its files
        may be gone already and the worker moves it with the mark it had when the job started,
        so it is neither shown nor tagged, marked or detected meanwhile.
        """
        return self._delete_job_active and base in self._delete_job_targets

    def refuse_if_moving(self, base: str) -> bool:
        """True, said in the status bar, when ``base`` cannot be changed now (is_moving)."""
        if not self.is_moving(base):
            return False
        self.viewer.statusBar().showMessage(MSG_PAIR_BEING_MOVED, 4000)
        return True

    def open_folders(self) -> List[Path]:
        """The open dataset or collection, as the folders a data operation on it changes
        (OperationGuard: refused while it cannot save); none when nothing is open."""
        path = self.viewer.session.dataset_path
        return [Path(path)] if path is not None else []

    def import_calibration_data(self) -> None:
        viewer = self.viewer
        session = viewer.session
        if session.image_source is None:
            QMessageBox.information(viewer, "Calibration data", MSG_LOAD_DATASET_FIRST)
            return
        file_path, _ = QFileDialog.getOpenFileName(
            viewer,
            "Select calibration YAML",
            str(Path.home()),
            "YAML files (*.yml *.yaml)",
        )
        if not file_path:
            return
        try:
            session.import_calibration(Path(file_path))
        except CalibrationReadError as exc:
            QMessageBox.warning(viewer, "Calibration data", calibration_import_refused_message(
                str(exc), INTRINSIC_CHANNELS_KEY, IMPORT_EXTRINSIC_KEY))
            return
        viewer._on_calibration_changed()
        viewer.statusBar().showMessage("Calibration parameters imported", 4000)
        viewer._mark_cache_dirty()

    def clear_empty_datasets(self) -> None:
        """Workspace › Clear empty dataset folders: delete, after a confirmation that lists
        them with what they hold, the dataset folders under a root that hold nothing to lose
        (find_removable_dataset_dirs): only empty folders, the app's cache files and the file
        browsers' .DS_Store and Thumbs.db."""
        self.operation_guard.run(OP_CLEAR_EMPTY, self._clear_empty_datasets)

    def _clear_empty_datasets(self) -> None:
        viewer = self.viewer
        root_dir = QFileDialog.getExistingDirectory(
            viewer,
            "Select datasets root",
            self.default_dataset_dir,
        )
        if not root_dir:
            return
        root_path = Path(root_dir)
        if not root_path.exists():
            QMessageBox.warning(viewer, "Cleanup", "Selected directory does not exist anymore.")
            return
        candidates = find_removable_dataset_dirs(root_path)
        if not candidates:
            QMessageBox.information(viewer, "Cleanup", "No empty dataset folders found.")
            return

        listed = [f"- {dataset_display_name(item.path, root_path)}: {', '.join(item.contents) or 'nothing'}"
                  for item in candidates]
        box = QMessageBox(viewer)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Cleanup")
        box.setText("\n".join([
            f"Found {len(candidates)} dataset folder(s) with no data, only empty folders, "
            "cache files of this app and the .DS_Store or Thumbs.db files of file browsers:",
            *listed[:10],
            *([f"... and {len(listed) - 10} more (Show Details)"] if len(listed) > 10 else []),
            "",
            "Delete these folders permanently, with what they hold?",
        ]))
        box.setDetailedText("\n".join(listed))
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        box.setDefaultButton(QMessageBox.StandardButton.No)
        if box.exec() != QMessageBox.StandardButton.Yes:
            return
        removed: List[Path] = []
        failures: List[str] = []
        in_use: List[str] = []
        foreign: List[str] = []
        open_here: List[str] = []
        for item in candidates:
            dataset_dir = item.path
            # A folder some process holds (this viewer included) is left alone.
            try:
                lock_state = dataset_lock.probe(dataset_dir)[0]
                skipped = {LockState.HELD_HERE: open_here, LockState.IN_USE: in_use,
                           LockState.FOREIGN: foreign}.get(lock_state)
                if skipped is not None:
                    skipped.append(dataset_display_name(dataset_dir, root_path))
                    continue
                # Checked again: something may have been written into it while asking.
                if removable_dataset_contents(dataset_dir) is None:
                    failures.append(f"{dataset_dir.name}: it holds data now, kept")
                    continue
                shutil.rmtree(dataset_dir)
                removed.append(dataset_dir)
            except (OSError, LockUnavailableError) as exc:
                failures.append(f"{dataset_dir.name}: {exc}")
        summary = with_skipped_datasets(f"Removed {len(removed)} empty dataset folder(s)", in_use,
                                        foreign=foreign, open_here=open_here) + "."
        if failures:
            summary += f" Failed to remove {len(failures)} folder(s)."
        show = QMessageBox.warning if failures or in_use or foreign or open_here else QMessageBox.information
        show(viewer, "Cleanup", "\n".join([summary, *failures[:5]]))
        viewer.statusBar().showMessage(summary, 6000)

    def _still_open(self, dataset_path: Optional[Path], title: str) -> bool:
        """After a confirmation: False (and say so) if another dataset was opened meanwhile.

        The "Open when it is free" poll already waits while a dialog is open
        (ImageViewer._busy_with_open_dataset); this check also covers any other load that
        runs while the question is asked, so a confirmed reset never acts on another dataset.
        """
        current = self.viewer.session.dataset_path
        if current is not None and dataset_path is not None and same_folder(current, dataset_path):
            return True
        QMessageBox.information(self.viewer, title,
                                MSG_DATASET_CHANGED_WHILE_ASKING)
        return False

    def reset_dataset(self) -> None:
        """Dataset › Reset dataset (DatasetSession.reset_dataset_pristine), after confirmations."""
        self.operation_guard.run(OP_DATASET_RESET, self._reset_dataset, moves=self.open_folders())

    def _reset_dataset(self) -> None:
        viewer = self.viewer
        session = viewer.session
        if session.collection is not None:
            # A dataset only: the reset clears one dataset folder (trash, cache, calibration files)
            # through its loader, so a collection's datasets are reset one by one, each opened on
            # its own or from the workspace dialog.
            QMessageBox.information(viewer, "Reset dataset", MSG_RESET_IS_PER_DATASET)
            return
        if not session.loader or not session.dataset_path:
            QMessageBox.information(viewer, "Reset dataset", MSG_LOAD_DATASET_FIRST)
            return
        dataset_path = Path(session.dataset_path)
        dataset_name = dataset_path.name
        reply = QMessageBox.question(
            viewer,
            "Reset dataset (dangerous)",
            f"{reset_warning_message()}\nRe-run sweeps after reset. Continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        text, ok = QInputDialog.getText(
            viewer,
            "Confirm reset",
            f"Type the dataset name to confirm reset:\n{dataset_name}",
        )
        if not ok or text.strip() != dataset_name:
            QMessageBox.information(viewer, "Reset dataset", "Confirmation text did not match. Reset cancelled.")
            return
        if not self._still_open(dataset_path, "Reset dataset"):
            return
        if not session.reset_dataset_pristine():
            QMessageBox.warning(viewer, "Reset dataset", "Could not reset dataset.")
            return
        left_in_trash = session.count_trash_pairs()
        viewer._load_dataset(dataset_path)
        if left_in_trash:
            QMessageBox.warning(viewer, "Reset dataset", reset_left_in_trash_message(left_in_trash))
        else:
            viewer.statusBar().showMessage("Dataset reset to pristine state.", 6000)

    def delete_marked_images(self) -> None:
        """Delete selected (N) / Dataset › Delete marked › Delete selected pairs: move every
        tagged pair to the trash, after a confirmation."""
        self.operation_guard.run(OP_DATASET_DELETE, self._delete_marked_images, moves=self.open_folders())

    def _delete_marked_images(self) -> None:
        viewer = self.viewer
        session = viewer.session
        state = viewer.state
        if session.collection is not None:
            self._delete_marked_in_collection(None)
            return
        if not session.loader or not state.cache_data["marks"]:
            return  # a dataset only (DatasetSession.delete_entries)
        dataset_path = session.dataset_path
        count = len(state.cache_data["marks"])
        reply = QMessageBox.question(
            viewer,
            "Move to to_delete",
            format_move_confirmation(count),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        if not self._still_open(dataset_path, "Move to to_delete"):
            return
        task_id = "delete-selected"
        total = len(state.cache_data["marks"])
        updater = viewer.progress_tracker.start_task(task_id, f"Deleting selected images ({total})", total)

        previous_bases, previous_base = session.get_all_bases(), viewer._current_base()
        outcome = session.delete_marked_entries(progress_cb=lambda done, overall: updater(done, overall))
        viewer.progress_tracker.finish(task_id)
        self._show_after_change(previous_bases, previous_base)
        if outcome.failed:
            QMessageBox.warning(
                viewer,
                "Move failed",
                format_move_failure(outcome.failed),
            )
        elif outcome.moved:
            destination = session.loader.to_delete_dir if session.loader else get_config().to_delete_dir
            QMessageBox.information(
                viewer,
                "Moved successfully",
                format_move_success(outcome.moved, str(destination)),
            )
        viewer._mark_cache_dirty()

    def _delete_marked_in_collection(self, reason: Optional[str]) -> None:
        """Delete marked with a collection open: the pairs tagged ``reason`` (every tagged pair
        when None), each child dataset moving its own in a session of its own
        (DatasetSession.delete_marked_entries through write_datasets), as its trash and
        archive are its own. As in _restore_collection, the collection is saved first and read
        again afterwards, at the same image or the nearest one."""
        viewer = self.viewer
        collection = viewer.session.collection
        count = len(viewer.state.marked_bases(reason))
        if not count:
            QMessageBox.information(viewer, "Delete", "No images marked with that reason." if reason
                                    else "No images marked.")
            return
        reply = QMessageBox.question(
            viewer,
            "Move to to_delete",
            format_move_confirmation(count),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes or not self._still_open(collection.path, "Move to to_delete"):
            return
        go_on, held = viewer._hold_open_dataset([collection.path])
        if not go_on:
            return  # kept open: its changes could not be saved
        # Each child moves the pairs tagged in its own file, which is what was confirmed only
        # if its changes were saved: a child closed without them (copied elsewhere or
        # discarded) is skipped and named (write_datasets' changes_not_saved).
        written: List[Path] = []
        try:
            outcome = write_datasets(collection.child_dirs.values(),
                                     lambda child: child.delete_marked_entries(reason=reason).moved,
                                     changes_not_saved=viewer._changes_not_saved(held))
            written = outcome.written + outcome.not_saved  # both changed: reload
        finally:
            viewer._finish_workspace_write(held, written)
        trash = get_config().to_delete_dir
        message = format_move_success(outcome.changed, f"the {trash} folder of each dataset")
        if outcome.changed < count:
            message += f"\n{count - outcome.changed} tagged pair(s) not moved."
        message = outcome.with_skipped(message, collection.path, separator="\n\n")
        if outcome.changed < count:
            QMessageBox.warning(viewer, "Move failed", message)
        else:
            QMessageBox.information(viewer, "Moved successfully", message)

    def delete_by_reason(self, reason: str) -> None:
        """Dataset › Delete marked › <reason>: move the pairs tagged ``reason`` to the trash.

        A dataset moves them in the background (_DeleteByReasonWorker), and stays the running
        data operation until the job's result is recorded (_record_delete_job). A collection
        moves them child by child, as Delete selected does.
        """
        token = self.operation_guard.begin(OP_DATASET_DELETE, moves=self.open_folders())
        if token is None:
            return
        try:
            if self.viewer.session.collection is not None:
                self._delete_marked_in_collection(reason)
            elif self._start_delete_job(reason, token):
                token = None  # the job ends the operation (_teardown_delete_job)
        finally:
            self.operation_guard.end(token)

    def _start_delete_job(self, reason: str, token: Any) -> bool:
        """Ask, then start moving the dataset's pairs tagged ``reason``; True once started.

        The job keeps its own reference to the dataset's lock (DatasetSession.hold_locks) until
        its result is recorded: its files never move without the lock, whatever the viewer does
        meanwhile. The viewer does not switch datasets under it either: an open waits for it
        (ImageViewer._defer_load_during_delete_job), and a close stops it and records what it
        moved (cancel_background_jobs).
        """
        viewer = self.viewer
        session = viewer.session
        state = viewer.state
        if not session.loader or not session.dataset_path:
            return False  # nothing open
        targets = state.marked_bases(reason)
        if not targets:
            QMessageBox.information(viewer, "Delete", "No images marked with that reason.")
            return False
        dataset_path = session.dataset_path
        reply = QMessageBox.question(
            viewer,
            "Move to to_delete",
            format_move_confirmation(len(targets)),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes or not self._still_open(dataset_path, "Move to to_delete"):
            return False
        total = len(targets)
        # Copies: the worker reads them off the GUI thread.
        target_marks = {base: dict(state.cache_data["marks"][base]) for base in targets}
        worker = _DeleteByReasonWorker(Path(dataset_path), target_marks, reason)
        # From here the job holds the lock and the turn as the data operation: anything that
        # fails before the worker is in the pool ends it again (_teardown_delete_job).
        self._delete_job_token = token
        self._delete_job_locks = session.hold_locks()
        self._active_delete_loader = session.loader
        self._delete_job_targets = frozenset(targets)
        self._delete_job_active = True
        try:
            viewer.setCursor(Qt.CursorShape.BusyCursor)
            viewer.statusBar().showMessage(f"Deleting {total} marked image(s)...", 0)
            updater = viewer.progress_tracker.start_task(self._delete_task_id,
                                                         f"Deleting {total} images ({reason})", total)

            def finished(reason: str, moved: list, failed: list) -> None:
                self._handle_delete_by_reason_finished(worker, reason, moved, failed)

            worker.signals.finished.connect(finished)
            worker.signals.progress.connect(lambda done, overall: updater(done, overall))
            self._active_delete_worker = worker
            self.thread_pool.start(worker)
        except BaseException:
            self._teardown_delete_job()
            raise
        if self.is_moving(viewer._current_base()):
            viewer.load_current()  # the image shown is one of the pairs it moves: shown as busy
        return True

    def _handle_delete_by_reason_finished(self, worker: _DeleteByReasonWorker, reason: str,
                                          moved: List[str], failed: List[str]) -> None:
        if worker is not self._active_delete_worker:
            return  # already recorded: the viewer closed meanwhile (cancel_background_jobs)
        viewer = self.viewer
        session = viewer.session
        previous_bases, previous_base = session.get_all_bases(), viewer._current_base()
        if not self._record_delete_job(moved):
            viewer.statusBar().showMessage("Dataset changed before deletion completed", 6000)
            viewer._open_after_delete_job()
            return
        for base in moved:
            viewer.invalidate_overlay_cache(base)
        self._show_after_change(previous_bases, previous_base)
        if failed:
            QMessageBox.warning(viewer, "Move failed", format_move_failure(failed))
            viewer.statusBar().showMessage(f"Moved {len(moved)}; failed {len(failed)}", 8000)
        elif moved:
            destination = session.loader.to_delete_dir if session.loader else get_config().to_delete_dir
            QMessageBox.information(viewer, "Moved successfully", format_move_success(len(moved), str(destination)))
            viewer.statusBar().showMessage(f"Moved {len(moved)} marked image(s) to {destination}", 5000)
        else:
            viewer.statusBar().showMessage("No images moved", 5000)
        viewer._mark_cache_dirty()
        viewer._open_after_delete_job()

    def _record_delete_job(self, moved: List[str]) -> bool:
        """Archive the pairs the job moved in the open session, as "Delete selected pairs" does
        (so a restore brings their tags back), then end the job: its lock reference and its
        turn as the data operation go only now. False when the session no longer holds the
        job's dataset (the viewer prevents it; nothing can be recorded then)."""
        session = self.viewer.session
        try:
            if session.loader is None or session.loader is not self._active_delete_loader:
                log_warning(f"Delete by reason: the dataset changed, {len(moved)} moved pair(s) not "
                            "recorded", "DELETE")
                return False
            session.record_deleted_entries(moved)
            return True
        finally:
            self._teardown_delete_job()

    def cancel_background_jobs(self) -> None:
        """When the viewer closes: stop "Delete by reason" after the pair it is moving and
        record what it moved in the open session, which the close saves next: the moved pairs
        keep their tags in the archive, and the dataset stays locked until then.

        Only a worker that started is waited for, and only for the pair it is moving (it
        checks the cancel before each pair). One still queued in the shared pool, behind
        other tasks, is taken off the queue, or never moves anything when its turn comes:
        nothing to wait for or record. The GUI thread never waits for the pool's queue."""
        worker = self._active_delete_worker
        if worker is None:
            return
        if not worker.cancel():
            self.thread_pool.tryTake(worker)
            self._teardown_delete_job()  # it moved nothing: nothing to record
            return
        worker.done.wait()
        self._record_delete_job(list(worker.moved))

    def _teardown_delete_job(self) -> None:
        self._delete_job_active = False
        self._delete_job_targets = frozenset()
        self._active_delete_loader = None
        self._active_delete_worker = None
        locks, self._delete_job_locks = self._delete_job_locks, None
        if locks is not None:
            locks.release()
        token, self._delete_job_token = self._delete_job_token, None
        self.operation_guard.end(token)
        try:
            self.viewer.progress_tracker.finish(self._delete_task_id)
        except Exception:
            pass
        self._teardown_cursor_reset()

    def _show_after_change(self, previous_bases: Sequence[str], previous_base: Optional[str]) -> None:
        """Show the dataset again after pairs left for the trash or came back from it.

        The viewer stays on the image it showed (``previous_base``, in ``previous_bases``), or
        moves to the nearest one left (index_after_change). The filter is reconciled, as the
        images it matched may be gone.
        """
        viewer = self.viewer
        viewer.invalidate_overlay_cache()
        viewer._bump_signature_epoch()
        viewer._update_delete_button()
        viewer._update_restore_menu()
        bases = viewer.session.get_all_bases()
        if bases:
            index = index_after_change(bases, previous_bases, previous_base)
            viewer.current_index = index if index is not None else min(viewer.current_index, len(bases) - 1)
            viewer.load_current()
        else:
            viewer.current_index = 0
            viewer._show_empty_state()
        viewer.filter_controller.reconcile_filter_state(show_warning=True)

    def restore_images(self, reason: Optional[str] = None, reason_label: str = "") -> None:
        """Restore the trashed pairs of the dataset, or only those deleted with ``reason``."""
        self.operation_guard.run(OP_DATASET_RESTORE, self._restore_images, reason, reason_label,
                                 moves=self.open_folders())

    def _restore_images(self, reason: Optional[str], reason_label: str) -> None:
        viewer = self.viewer
        session = viewer.session
        if session.collection is not None:
            self._restore_collection(reason, reason_label)
            return
        if not session.loader:
            QMessageBox.information(viewer, "Restore", restore_prompt_message())
            return
        previous_bases, previous_base = session.get_all_bases(), viewer._current_base()
        if reason is None:
            restored_pairs = session.restore_from_trash()
        else:
            restored_pairs = session.restore_from_trash_by_reason(reason)
        if restored_pairs == 0:
            QMessageBox.information(viewer, "Restore", no_restore_items_message(reason_label))
            viewer._update_restore_menu()
            return
        self._show_after_change(previous_bases, previous_base)
        QMessageBox.information(viewer, "Restore", restored_pairs_message(restored_pairs, reason_label))
        viewer._mark_cache_dirty()

    def _restore_collection(self, reason: Optional[str], reason_label: str) -> None:
        """Restore the trash of every child dataset of the open collection, each in its own session.

        The collection is saved first and read again afterwards, as around a workspace operation.
        """
        viewer = self.viewer
        collection = viewer.session.collection

        def restore(child: DatasetSession) -> int:
            if reason is None:
                return child.restore_from_trash()
            return child.restore_from_trash_by_reason(reason)

        go_on, held = viewer._hold_open_dataset([collection.path])
        if not go_on:
            return  # kept open: its changes could not be saved
        written: List[Path] = []
        try:
            outcome = write_datasets(collection.child_dirs.values(), restore,
                                     changes_not_saved=viewer._changes_not_saved(held))
            written = outcome.written + outcome.not_saved  # both changed: reload
        finally:
            viewer._finish_workspace_write(held, written)
        if outcome.changed == 0:
            message = no_restore_items_message(reason_label)
        else:
            message = restored_pairs_message(outcome.changed, reason_label)
        message = outcome.with_skipped(message, collection.path, separator="\n\n")
        QMessageBox.information(viewer, "Restore", message)

    def set_calibration_candidate(self, base: str, enabled: bool) -> bool:
        """Make ``base`` a manual calibration candidate (and schedule its detection), or stop
        it being one; return whether the state changed. The entry, its corner file and the
        unsaved changes change in one step (DatasetSession.set_calibration_candidate)."""
        viewer = self.viewer
        session = viewer.session
        if self.refuse_if_moving(base):
            return False
        if enabled:
            if not session.set_calibration_candidate(base, True, origin=ORIGIN_MANUAL):
                return False
            viewer.defer_calibration_analysis(base, force=True)
            viewer.invalidate_overlay_cache(base)
            return True
        if not session.state.is_calibration_marked(base):
            return False
        viewer.cancel_deferred_calibration(base)  # before: a detection must not bring it back
        session.set_calibration_candidate(base, False, origin=ORIGIN_MANUAL)
        viewer.statusBar().showMessage(calibration_removed_message(base), 3000)
        viewer.invalidate_overlay_cache(base)
        return True
