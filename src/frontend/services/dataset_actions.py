"""High-level dataset operations wired to menu actions and context menus.

Handles import/export of calibration data, delete/restore flows, and dataset maintenance actions.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set

from PyQt6.QtCore import Qt, QRunnable, QThreadPool, pyqtSignal, QObject
from PyQt6.QtWidgets import QFileDialog, QMessageBox, QInputDialog

from backend.dataset_layout import has_channel_dir, is_reserved_dir_name
from backend.dataset_loader import DatasetLoader
from backend.services import dataset_lock
from backend.services.calibration.calibration_resolver import (IMPORT_EXTRINSIC_KEY, INTRINSIC_CHANNELS_KEY,
                                                               CalibrationReadError)
from backend.services.dataset_lock import LockState, LockUnavailableError
from backend.services.dataset_session import DatasetSession, same_folder, write_datasets
from common.provenance import ORIGIN_MANUAL
from common.ui_messages import (
    MSG_DATASET_CHANGED_WHILE_ASKING,
    MSG_LOAD_DATASET_FIRST,
    MSG_RESET_IS_PER_DATASET,
    calibration_import_refused_message,
    calibration_removed_message,
    dataset_display_name,
    format_move_confirmation,
    format_move_failure,
    format_move_success,
    no_restore_items_message,
    reset_warning_message,
    restore_prompt_message,
    restored_pairs_message,
    with_skipped_datasets,
)
from common.reasons import reason_matches
from config import get_config

if TYPE_CHECKING:  # pragma: no cover - import guard
    from image_viewer import ImageViewer


class _DeleteByReasonSignals(QObject):
    finished = pyqtSignal(str, list, list)
    progress = pyqtSignal(int, int)


class _DeleteByReasonWorker(QRunnable):
    """Move the ``marks`` ({base: mark entry}) to the trash, each recorded with its own mark."""

    def __init__(self, loader: Any, marks: Dict[str, Dict[str, Any]], reason: str) -> None:
        super().__init__()
        self.loader = loader
        self.marks = marks
        self.reason = reason
        self.signals = _DeleteByReasonSignals()
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:  # pragma: no cover - thread worker
        moved: List[str] = []
        failed: List[str] = []
        total = len(self.marks)
        for idx, (base, mark) in enumerate(self.marks.items(), start=1):
            if self._cancelled:
                break
            try:
                if self.loader.delete_entry(base, mark):
                    moved.append(base)
                else:
                    failed.append(base)
            except Exception:  # noqa: BLE001
                failed.append(base)
            self.signals.progress.emit(idx, total)
        self.signals.finished.emit(self.reason, moved, failed)


class DatasetActions:
    def __init__(self, viewer: "ImageViewer", default_dataset_dir: str) -> None:
        self.viewer = viewer
        self.default_dataset_dir = default_dataset_dir
        self.thread_pool: QThreadPool = getattr(viewer, "thread_pool", QThreadPool.globalInstance())
        self._delete_job_active = False
        self._active_delete_worker: Optional[_DeleteByReasonWorker] = None
        self._active_delete_loader: Any = None
        self._ignore_delete_results = False
        self._teardown_cursor_reset = getattr(viewer, "unsetCursor", lambda: None)
        self._delete_task_id = "delete-by-reason"

    # ------------------------------------------------------------------
    # Public entry points wired from ImageViewer
    # ------------------------------------------------------------------
    @property
    def delete_job_active(self) -> bool:
        """True while "Delete by reason" moves the open dataset's files on a pool thread."""
        return self._delete_job_active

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
        empty_dirs = self._find_empty_dataset_dirs(root_path)
        if not empty_dirs:
            QMessageBox.information(viewer, "Cleanup", "No empty dataset folders found.")
            return

        preview_lines = [f"- {dataset_display_name(path, root_path)}" for path in empty_dirs[:10]]
        if len(empty_dirs) > 10:
            preview_lines.append(f"... and {len(empty_dirs) - 10} more")
        message = "\n".join(
            [
                f"Found {len(empty_dirs)} dataset folder(s) without images:",
                *preview_lines,
                "",
                "Delete these folders permanently?",
            ]
        )
        reply = QMessageBox.question(
            viewer,
            "Cleanup",
            message,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        removed: List[Path] = []
        failures: List[str] = []
        in_use: List[str] = []
        foreign: List[str] = []
        open_here: List[str] = []
        for dataset_dir in empty_dirs:
            # A folder some process holds (this viewer included) is left alone.
            try:
                lock_state = dataset_lock.probe(dataset_dir)[0]
                skipped = {LockState.HELD_HERE: open_here, LockState.IN_USE: in_use,
                           LockState.FOREIGN: foreign}.get(lock_state)
                if skipped is not None:
                    skipped.append(dataset_display_name(dataset_dir, root_path))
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
        viewer._load_dataset(dataset_path)
        viewer.statusBar().showMessage("Dataset reset to pristine state.", 6000)

    def delete_marked_images(self) -> None:
        viewer = self.viewer
        session = viewer.session
        state = viewer.state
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

        outcome = session.delete_marked_entries(progress_cb=lambda done, overall: updater(done, overall))
        viewer.progress_tracker.finish(task_id)
        viewer.invalidate_overlay_cache()
        viewer._bump_signature_epoch()
        viewer._update_delete_button()
        if outcome.dataset_available and session.loader:
            total = session.total_pairs()
            if total:
                viewer.current_index = min(viewer.current_index, total - 1)
                viewer.current_index = max(viewer.current_index, 0)
                viewer.load_current()
            else:
                viewer.current_index = 0
                viewer._show_empty_state()
        else:
            viewer.current_index = 0
            viewer._show_empty_state()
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
        viewer._update_restore_menu()
        viewer._mark_cache_dirty()

    def delete_by_reason(self, reason: str) -> None:
        viewer = self.viewer
        session = viewer.session
        state = viewer.state
        if self._delete_job_active:
            viewer.statusBar().showMessage("Deletion already in progress", 3000)
            return
        if not session.loader:
            return  # a dataset only: the worker moves files through the dataset's loader
        marks = state.cache_data["marks"]
        targets = []
        for base, entry in marks.items():
            if isinstance(entry, dict) and reason_matches(entry.get("reason"), reason):
                targets.append(base)
        if not targets:
            QMessageBox.information(viewer, "Delete", "No images marked with that reason.")
            return
        reply = QMessageBox.question(
            viewer,
            "Move to to_delete",
            format_move_confirmation(len(targets)),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        total = len(targets)
        # Copies: the worker reads them off the GUI thread.
        target_marks = {base: dict(marks[base]) for base in targets}
        self._ignore_delete_results = False
        self._delete_job_active = True
        viewer.setCursor(Qt.CursorShape.BusyCursor)
        viewer.statusBar().showMessage(f"Deleting {total} marked image(s)...", 0)
        updater = viewer.progress_tracker.start_task(self._delete_task_id, f"Deleting {total} images ({reason})", total)
        worker = _DeleteByReasonWorker(session.loader, target_marks, reason)
        worker.signals.finished.connect(self._handle_delete_by_reason_finished)
        worker.signals.progress.connect(lambda done, overall: updater(done, overall))
        self._active_delete_worker = worker
        self._active_delete_loader = session.loader
        self.thread_pool.start(worker)

    def _handle_delete_by_reason_finished(self, reason: str, moved: List[str], failed: List[str]) -> None:
        viewer = self.viewer
        session = viewer.session
        if getattr(viewer, "_is_closing", False) or self._ignore_delete_results:
            self._teardown_delete_job()
            return
        loader_ref = self._active_delete_loader
        self._teardown_delete_job()
        if not session.loader or loader_ref is not session.loader:
            viewer.statusBar().showMessage("Dataset changed before deletion completed", 6000)
            return
        # Archive and clear the moved pairs as "Delete selected pairs" does, so a restore
        # brings their tags back.
        session.record_deleted_entries(moved)
        for base in moved:
            viewer.invalidate_overlay_cache(base)
        viewer._bump_signature_epoch()
        viewer._update_delete_button()
        total = session.total_pairs()
        if total:
            viewer.current_index = min(viewer.current_index, total - 1)
            viewer.current_index = max(viewer.current_index, 0)
            viewer.load_current()
        else:
            viewer.current_index = 0
            viewer._show_empty_state()
        if failed:
            QMessageBox.warning(viewer, "Move failed", format_move_failure(failed))
            viewer.statusBar().showMessage(f"Moved {len(moved)}; failed {len(failed)}", 8000)
        elif moved:
            destination = session.loader.to_delete_dir if session.loader else get_config().to_delete_dir
            QMessageBox.information(viewer, "Moved successfully", format_move_success(len(moved), str(destination)))
            viewer.statusBar().showMessage(f"Moved {len(moved)} marked image(s) to {destination}", 5000)
        else:
            viewer.statusBar().showMessage("No images moved", 5000)
        viewer._update_restore_menu()
        viewer._mark_cache_dirty()

    def cancel_background_jobs(self) -> None:
        """Best-effort cancellation when the UI is closing."""
        self._ignore_delete_results = True
        if self._active_delete_worker:
            try:
                self._active_delete_worker.cancel()
            except Exception:
                pass
        self._teardown_delete_job()

    def _teardown_delete_job(self) -> None:
        self._delete_job_active = False
        self._active_delete_loader = None
        self._active_delete_worker = None
        try:
            self.viewer.progress_tracker.finish(self._delete_task_id)
        except Exception:
            pass
        self._teardown_cursor_reset()

    def restore_images(self, reason: Optional[str] = None, reason_label: str = "") -> None:
        """Restore the trashed pairs of the dataset, or only those deleted with ``reason``."""
        viewer = self.viewer
        session = viewer.session
        if session.collection is not None:
            self._restore_collection(reason, reason_label)
            return
        if not session.loader:
            QMessageBox.information(viewer, "Restore", restore_prompt_message())
            return
        if reason is None:
            restored_pairs = session.restore_from_trash()
        else:
            restored_pairs = session.restore_from_trash_by_reason(reason)
        if restored_pairs == 0:
            QMessageBox.information(viewer, "Restore", no_restore_items_message(reason_label))
            viewer._update_restore_menu()
            return
        viewer.invalidate_overlay_cache()
        viewer._bump_signature_epoch()
        total = session.total_pairs()
        if total:
            viewer.current_index = min(viewer.current_index, total - 1)
            viewer.current_index = max(viewer.current_index, 0)
            viewer.load_current()
        else:
            viewer.current_index = 0
            viewer._show_empty_state()
        viewer._update_delete_button()
        viewer._update_restore_menu()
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

        held = viewer._hold_open_dataset([collection.path])
        written: List[Path] = []
        try:
            outcome = write_datasets(collection.child_dirs.values(), restore)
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
        it being one (and delete its corner file); return whether the state changed."""
        viewer = self.viewer
        state = viewer.state
        if enabled:
            if not state.set_calibration_candidate(base, True, origin=ORIGIN_MANUAL):
                return False
            viewer.defer_calibration_analysis(base, force=True)
            viewer.invalidate_overlay_cache(base)
            return True
        if not state.is_calibration_marked(base):
            return False
        viewer.cancel_deferred_calibration(base)
        state.set_calibration_candidate(base, False, origin=ORIGIN_MANUAL)
        # Delete corner file from disk when unmarking
        viewer.session.delete_corners(base)
        viewer.statusBar().showMessage(calibration_removed_message(base), 3000)
        viewer.invalidate_overlay_cache(base)
        return True

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _find_empty_dataset_dirs(self, root: Path) -> List[Path]:
        empty_dirs: List[Path] = []
        stack: List[Path] = [root]
        visited: Set[Path] = set()
        while stack:
            current = stack.pop()
            if current in visited or not current.exists():
                continue
            visited.add(current)
            if has_channel_dir(current):
                loader = DatasetLoader(str(current))
                # The loader ignores to_delete/. A dataset whose pairs are all in the trash is not
                # empty: deleting it would also delete the trashed images, labels and calibration.
                if not loader.load_dataset() and not loader.has_trashed_images():
                    empty_dirs.append(current)
                continue
            try:
                for child in current.iterdir():
                    if child.is_dir() and not is_reserved_dir_name(child.name):
                        stack.append(child)
            except OSError:
                continue
        empty_dirs.sort()
        return empty_dirs
