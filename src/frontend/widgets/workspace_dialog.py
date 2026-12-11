"""Workspace dialog to review datasets and edit per-dataset notes."""
from __future__ import annotations

import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from threading import Lock
from typing import Callable, Dict, List, Optional, Set, Tuple

from PyQt6.QtCore import (QObject, QRunnable, Qt, QThreadPool, QTimer,
                          pyqtSignal, pyqtSlot)
from PyQt6.QtGui import QKeySequence, QPixmap, QShortcut
from PyQt6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox,
                             QDialog, QDialogButtonBox, QHBoxLayout,
                             QHeaderView, QInputDialog, QLabel, QMessageBox,
                             QPlainTextEdit, QPushButton, QSizePolicy,
                             QStackedWidget, QTableWidget, QTableWidgetItem,
                             QVBoxLayout, QWidget)

from backend.dataset_layout import discover_workspace, is_dataset_dir
from backend.services.cache_service import SAVE_UNREADABLE, SAVE_WRITTEN
from backend.services.dataset_handler import DatasetHandler
from backend.services.batch_operations import BatchSweepResult, SweepConfig, SweepResult
from backend.services.dataset_session import (SKIPPED, DatasetSession, DatasetsWriteOutcome,
                                              DatasetWriteOutcome, DatasetWriteStatus,
                                              write_dataset)
from backend.services.handler_registry import get_handler_registry
from backend.services.patterns.pattern_matcher import PatternMatcher
from backend.services.progress_reporter import NestedProgress
from backend.services.progress_tracker import ProgressTracker
from backend.services.thread_pool_manager import get_thread_pool_manager
from backend.services.workspace_cache_coordinator import get_cache_coordinator
from backend.services.workspace_inspector import (WorkspaceDatasetInfo,
                                                  fill_labels_totals,
                                                  invalidate_workspace_cache,
                                                  load_labels_total,
                                                  save_dataset_note,
                                                  scan_workspace)
from common.log_utils import (is_debug_enabled, log_debug, log_error, log_info, log_perf,
                              log_warning)
from common.ui_messages import (OP_WORKSPACE_RESET, OP_WORKSPACE_RESET_SELECTED, OP_WORKSPACE_SWEEP,
                                dataset_display_name, dataset_skipped_label, lock_unavailable_message,
                                no_pattern_templates_message,
                                note_kept_message, note_not_saved_message, note_unreadable_message,
                                reset_left_in_trash_message, reset_warning_message)
from config import REPO_URL, get_config
from frontend.resources import icon_path
from frontend.services.operation_guard import OperationGuard
from frontend.widgets import style

GETTING_STARTED_URL = f"{REPO_URL}/blob/main/docs/GETTING_STARTED.md"

# Terminal bars of the workspace sweep: a fixed 30-char bar and no rate/postfix, so long
# "collection/dataset" labels still leave room for the bar.
SWEEP_BAR_NCOLS = 120
SWEEP_BAR_FORMAT = "{desc} {percentage:3.0f}%|{bar:30}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]"
SWEEP_LABEL_MAX_WIDTH = 50  # labels are padded to the longest one, up to this width
SWEEP_LABEL_PADDING = 2
SWEEP_DATASET_BAR_MININTERVAL = 0.5  # seconds between redraws of a per-dataset bar
LABELS_COLUMN = 5  # index of the "Labels" column of the workspace table


class _LabelsTotalsSignals(QObject):
    finished = pyqtSignal(object)  # {dataset folder: label total}


class _LabelsTotalsWorker(QRunnable):
    """Derive the label totals the workspace table's scan left labels_pending.

    load_labels_total reads every label YAML of such a dataset (and writes its summary
    cache), too slow for the UI thread where the scan runs.
    """

    def __init__(self, dataset_dirs: List[Path]) -> None:
        super().__init__()
        self.dataset_dirs = list(dataset_dirs)
        self.signals = _LabelsTotalsSignals()
        self._cancelled = False

    def cancel(self) -> None:
        """Stop before the next dataset; a cancelled worker reports nothing."""
        self._cancelled = True

    def run(self) -> None:
        totals: Dict[Path, int] = {}
        for path in self.dataset_dirs:
            if self._cancelled:
                return
            totals[path] = load_labels_total(path)
        try:
            self.signals.finished.emit(totals)
        except RuntimeError:
            # Panel may be gone; ignore late emission
            pass


class _SweepSignals(QObject):
    progress = pyqtSignal(int, int, str)
    # The BatchSweepResult (counts, the datasets whose sweeps failed or were incomplete, notes
    # about the run) and the DatasetsWriteOutcome of the datasets written, skipped (locked)
    # or not saved
    finished = pyqtSignal(object, object)
    failed = pyqtSignal(str)


class _ResetSignals(QObject):
    progress = pyqtSignal(int, int, str)
    # success, failures, the DatasetsWriteOutcome of the datasets reset or skipped (locked),
    # and the pairs each dataset reset left in its trash {folder: pairs}
    finished = pyqtSignal(int, int, object, object)
    failed = pyqtSignal(str)


def _reset_pristine(left_in_trash: Dict[Path, int]) -> Callable[[DatasetSession], int]:
    """write_dataset operation of a reset: 1 when it was done (it leaves nothing to save). The
    pairs it could not bring back from the trash go into ``left_in_trash`` by dataset folder."""
    def operation(session: DatasetSession) -> int:
        if not session.reset_dataset_pristine():
            return 0
        left = session.count_trash_pairs()
        if left:
            left_in_trash[Path(session.dataset_path)] = left
        return 1
    return operation


class _WorkspaceSweepWorker(QRunnable):
    def __init__(
        self,
        workspace_dir: Path,
        *,
        run_missing: bool,
        delete_marked: bool,
        restore_all: bool,
        run_duplicates: bool,
        run_quality: bool,
        run_patterns: bool,
        changes_not_saved: Tuple[Path, ...] = (),
    ) -> None:
        super().__init__()
        self.workspace_dir = workspace_dir
        # Datasets the viewer closed without their changes: skipped (write_dataset)
        self.changes_not_saved = changes_not_saved
        self.run_missing = run_missing
        self.delete_marked = delete_marked
        self.restore_all = restore_all
        self.run_duplicates = run_duplicates
        self.run_quality = run_quality
        self.run_patterns = run_patterns
        self.signals = _SweepSignals()
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        # The panel and the viewer wait for "finished" to end the operation, so it is
        # emitted even when the sweep stops with an error.
        try:
            self._sweep()
        except Exception as exc:  # noqa: BLE001
            log_error(f"Workspace sweep failed:\n{traceback.format_exc()}", "WorkspaceSweep")
            try:
                self.signals.failed.emit(str(exc))
                self.signals.finished.emit(BatchSweepResult(), DatasetsWriteOutcome())
            except RuntimeError:
                pass

    def _sweep(self) -> None:
        """Execute sweep across workspace using batch_operations module."""
        from backend.services.batch_operations import run_sweeps_on_session

        sweep_start = time.perf_counter()
        layout = discover_workspace(self.workspace_dir)
        dataset_paths = layout.dataset_dirs()

        total_datasets = len(dataset_paths)
        if total_datasets == 0:
            try:
                self.signals.finished.emit(BatchSweepResult(), DatasetsWriteOutcome())
            except RuntimeError:
                pass
            return

        cfg = get_config()
        matcher = PatternMatcher(Path(cfg.patterns_dir), threshold=cfg.pattern_match_threshold)
        matcher.load()

        coordinator = get_cache_coordinator()
        coordinator.set_workspace(self.workspace_dir)

        # Build sweep config from worker options
        config = SweepConfig(
            run_missing=self.run_missing,
            run_duplicates=self.run_duplicates,
            run_quality=self.run_quality,
            run_patterns=self.run_patterns,
            restore_all=self.restore_all,
            delete_marked=self.delete_marked,
            matcher=matcher if self.run_patterns else None,
        )

        # Aggregate results
        batch_result = BatchSweepResult(total_datasets=total_datasets)
        if self.run_patterns and not matcher.has_patterns:
            batch_result.notes.append(f"Pattern sweep not run: {no_pattern_templates_message(Path(cfg.patterns_dir))}.")

        # Thread-safe progress tracking
        progress_lock = Lock()
        datasets_completed = 0
        writes = DatasetsWriteOutcome()  # written, skipped (locked) and not saved datasets

        def dataset_label(path: Path) -> str:
            """The dataset's place in the workspace ("collection/dataset"), as the skip reports name it."""
            return dataset_display_name(path, self.workspace_dir)

        max_workers = get_thread_pool_manager().limits.workspace_scan

        # Pad labels to the longest one so the bars line up
        max_label_len = min(
            max(len(dataset_label(p)) for p in dataset_paths) + SWEEP_LABEL_PADDING,
            SWEEP_LABEL_MAX_WIDTH,
        )

        def process_dataset(path: Path, progress: NestedProgress) -> None:
            """Process a single dataset with sweep config."""
            nonlocal datasets_completed

            if self._cancelled:
                return

            results: List[SweepResult] = []

            def sweep(session: DatasetSession) -> int:
                # Per-dataset bar on a free position, advanced per image by the sweeps
                with progress.child(session.total_pairs(), dataset_label(path).ljust(max_label_len)) as reporter:
                    results.append(run_sweeps_on_session(
                        session,
                        config,
                        cancel_check=lambda: self._cancelled,
                        reporter=reporter,
                        name=dataset_label(path),
                    ))
                # Saved whenever the sweep (or loading) changed the state, its sweep flags included
                return 1 if session.cache_dirty else 0

            try:
                outcome = write_dataset(path, sweep, changes_not_saved=self.changes_not_saved)
            except Exception as exc:  # noqa: BLE001 - one dataset's error does not stop the others
                # Its load raised (the sweeps catch their own errors), or its save after the
                # sweeps: named in the summary, with what the sweeps found
                log_warning(f"Workspace sweep: {path} failed: {exc}", "WorkspaceSweep")
                with progress_lock:
                    if results:
                        results[0].fail(f"not saved: {exc}")
                        batch_result.add(results[0])
                    else:
                        batch_result.add_not_opened(dataset_label(path), str(exc))
                    datasets_completed += 1
                progress.advance()
                try:
                    self.signals.progress.emit(datasets_completed, total_datasets,
                                               f"{dataset_label(path)}: failed")
                except RuntimeError:
                    pass
                return
            if outcome.status is DatasetWriteStatus.WRITTEN:
                coordinator.mark_dataset_dirty(path)
            with progress_lock:
                writes.add(outcome)
                if results:
                    batch_result.add(results[0])
                datasets_completed += 1
            progress.advance()

            # Report progress to UI
            if results:
                label = f"{dataset_label(path)}: " + (", ".join(results[0].summary_parts()) or "ok")
            else:
                label = dataset_skipped_label(dataset_label(path), outcome.status.value)
            try:
                self.signals.progress.emit(datasets_completed, total_datasets, label)
            except RuntimeError:
                pass

        # Process all datasets in parallel: outer bar at position 0, one bar per worker below it
        with NestedProgress(
            total_datasets,
            "Workspace".ljust(max_label_len),
            slots=max_workers,
            cancel_check=lambda: self._cancelled,
            ncols=SWEEP_BAR_NCOLS,
            bar_format=SWEEP_BAR_FORMAT,
            child_mininterval=SWEEP_DATASET_BAR_MININTERVAL,
            child_miniters=1,
        ) as progress:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {executor.submit(process_dataset, path, progress): path for path in dataset_paths}
                for future in as_completed(futures):
                    if self._cancelled:
                        for fut in futures:
                            fut.cancel()
                        break
                    try:
                        future.result()
                    except Exception as e:
                        log_debug(f"Error processing dataset: {e}", "WorkspaceDialog")

        # Ensure cursor is on a clean line after tqdm bars
        sys.stderr.flush()
        sys.stdout.flush()

        log_perf(
            f"sweep datasets={total_datasets} restored={batch_result.restored} deleted={batch_result.deleted} "
            f"dups={batch_result.duplicates} blur={batch_result.blurry} motion={batch_result.motion} "
            f"in {time.perf_counter()-sweep_start:.3f}s"
        )

        if writes.written:
            try:
                coordinator.flush_workspace()
            except Exception:
                pass

        # Save workspace table to logs after sweep completes
        try:
            from backend.utils.table_writer import (format_workspace_table,
                                                    write_table_to_log)

            # Re-scan workspace to get updated stats
            updated_infos = scan_workspace(self.workspace_dir)
            table_data, headers = format_workspace_table(updated_infos)
            write_table_to_log(table_data, headers, "workspace_sweep", overwrite=True)
        except Exception as e:
            log_warning(f"Failed to save workspace table: {e}", "WorkspaceSweep")

        try:
            self.signals.finished.emit(batch_result, writes)
        except RuntimeError:
            pass


class _WorkspaceResetWorker(QRunnable):
    def __init__(self, workspace_dir: Path, changes_not_saved: Tuple[Path, ...] = ()) -> None:
        super().__init__()
        self.workspace_dir = workspace_dir
        # Datasets the viewer closed without their changes: skipped (write_dataset)
        self.changes_not_saved = changes_not_saved
        self.signals = _ResetSignals()
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        # As for the sweep: "finished" is emitted even when the reset stops with an error.
        try:
            self._reset()
        except Exception as exc:  # noqa: BLE001
            log_error(f"Workspace reset failed:\n{traceback.format_exc()}", "WorkspaceReset")
            try:
                self.signals.failed.emit(str(exc))
                self.signals.finished.emit(0, 0, DatasetsWriteOutcome(), {})
            except RuntimeError:
                pass

    def _reset(self) -> None:
        reset_start = time.perf_counter()
        try:
            self.signals.progress.emit(0, 1, "Scanning workspace…")
        except RuntimeError:
            pass
        dataset_dirs = discover_workspace(self.workspace_dir).dataset_dirs()
        total = len(dataset_dirs)
        if total == 0:
            try:
                self.signals.finished.emit(0, 0, DatasetsWriteOutcome(), {})
            except RuntimeError:
                pass
            return

        writes = DatasetsWriteOutcome()  # reset (written) and skipped (locked) datasets
        left_in_trash: Dict[Path, int] = {}  # pairs a reset could not bring back, by dataset

        def _process(dataset_dir: Path) -> Optional[DatasetWriteOutcome]:
            """Reset one dataset; None when the reset was cancelled before it started."""
            if self._cancelled:
                return None
            return write_dataset(dataset_dir, _reset_pristine(left_in_trash),
                                 changes_not_saved=self.changes_not_saved)

        max_workers = get_thread_pool_manager().limits.workspace_scan
        try:
            self.signals.progress.emit(0, total, f"Reset queued: {total} dataset(s)")
        except RuntimeError:
            pass
        success = 0
        failures = 0
        completed = 0
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_map = {executor.submit(_process, dataset_dir): dataset_dir for dataset_dir in dataset_dirs}
            for future in as_completed(future_map):
                if self._cancelled:
                    for fut in future_map:
                        fut.cancel()
                    break
                dataset_dir = future_map[future]
                try:
                    outcome = future.result()
                except Exception as exc:  # noqa: BLE001 - one dataset's error does not stop the reset
                    log_warning(f"Reset of {dataset_dir} failed: {exc}", "WorkspaceReset")
                    outcome = None
                completed += 1
                if outcome is None:
                    failures += 1
                else:
                    writes.add(outcome)  # skipped (locked) datasets are reported, not failures
                    if outcome.status is DatasetWriteStatus.WRITTEN:
                        success += 1
                    elif outcome.status not in SKIPPED:
                        failures += 1  # not loaded, or the reset did not complete
                try:
                    self.signals.progress.emit(completed, total,
                                               f"Reset {dataset_display_name(dataset_dir, self.workspace_dir)}")
                except RuntimeError:
                    return
        log_perf(
            f"reset datasets={total} success={success} failures={failures} in {time.perf_counter()-reset_start:.3f}s"
        )
        try:
            self.signals.finished.emit(success, failures, writes, left_in_trash)
        except RuntimeError:
            pass


class _SweepConfirmDialog(QDialog):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Workspace sweep")
        layout = QVBoxLayout(self)
        description = QLabel(
            "Run maintenance across the entire workspace."
            "\nSelect the actions to apply to every dataset/collection."
            "\nThese operations can take time."
        )
        description.setWordWrap(True)
        layout.addWidget(description)

        self.chk_missing = QCheckBox("Re-scan missing pairs (non-destructive)")
        self.chk_missing.setChecked(False)
        self.chk_duplicates = QCheckBox("Re-run duplicate sweep")
        self.chk_quality = QCheckBox("Run blur/motion sweep")
        self.chk_patterns = QCheckBox("Run pattern sweep")
        self.chk_delete = QCheckBox("Delete all currently marked images (all reasons)")
        self.chk_restore = QCheckBox("Restore all trashed images")
        layout.addWidget(self.chk_missing)
        layout.addWidget(self.chk_duplicates)
        layout.addWidget(self.chk_quality)
        layout.addWidget(self.chk_patterns)
        layout.addWidget(self.chk_delete)
        layout.addWidget(self.chk_restore)

        self.chk_ack = QCheckBox("I understand this affects EVERY dataset in the workspace")
        layout.addWidget(self.chk_ack)

        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        ok_button = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_button is not None:
            ok_button.setText("Run sweep")
            ok_button.setEnabled(False)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

        self.chk_ack.stateChanged.connect(self._toggle_ok)

    def _toggle_ok(self) -> None:
        ok_button = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_button is not None:
            ok_button.setEnabled(self.chk_ack.isChecked())


class WorkspacePanel(QWidget):
    refreshed = pyqtSignal(int, int)  # datasets, collections
    # Ends each operation that writes dataset caches or moves files, once begin_write (the
    # constructor's hook) let it start: every begin_write that returned True is followed by
    # one writeFinished.
    writeFinished = pyqtSignal()
    noteSaved = pyqtSignal(object, str)  # dataset folder, note as saved
    def __init__(
        self,
        parent: QWidget,
        workspace_dir: Path,
        on_open: Optional[Callable[[WorkspaceDatasetInfo], None]] = None,
        progress_tracker: Optional[ProgressTracker] = None,
        cancel_controller=None,
        on_cancel_state: Optional[Callable[[], None]] = None,
        *,
        autoload: bool = True,
        operation_guard: Optional[OperationGuard] = None,
        begin_write: Optional[Callable[[List[Path]], Optional[Tuple[Path, ...]]]] = None,
    ) -> None:
        super().__init__(parent)
        # The viewer's one data operation at a time; a panel on its own has its own.
        self.operation_guard = operation_guard if operation_guard is not None else OperationGuard(self)
        # Called with the folders an operation may change (the workspace, or one dataset)
        # before it runs: the viewer saves and closes the open dataset it covers, and returns
        # the dataset folders it closed without their changes, which the operation skips.
        # None (the user kept that dataset open) cancels the operation; an error leaves
        # nothing begun. (ImageViewer._begin_workspace_write; a panel on its own runs without one.)
        self._begin_write_hook = begin_write
        # The guard's tokens of the sweep and the reset that run (ended when their worker ends).
        self._sweep_token = None
        self._reset_token = None
        self.workspace_dir = workspace_dir
        self._on_open = on_open
        self._progress_tracker = progress_tracker
        self._cancel_controller = cancel_controller
        self._on_cancel_state = on_cancel_state
        self.progress_placeholder: Optional[QWidget] = None
        self.setMinimumWidth(820)
        self._infos: List[WorkspaceDatasetInfo] = []
        # The dataset of the selected table row, as an index of _infos (None: no row, or the
        # workspace total). Every action of the table (note, reset, open) acts on it; only
        # _handle_selection_changed sets it, through _row_to_info_index.
        self._selected_index: Optional[int] = None
        self._row_to_info_index: Dict[int, Optional[int]] = {}
        self._reselect_path: Optional[Path] = None  # selected before a refresh: selected again after it
        self._labels_workers: List[_LabelsTotalsWorker] = []
        # The handlers whose save status refreshes the table (_do_scan, _on_handler_status)
        self._status_handlers: Set[DatasetHandler] = set()
        self._sweep_workers: List[_WorkspaceSweepWorker] = []
        self._sweep_updater = None
        self._sweep_task_id = "workspace-sweep"
        self._sweep_cancelled = False
        self._reset_workers: List[_WorkspaceResetWorker] = []
        self._reset_updater = None
        self._reset_task_id = "workspace-reset"
        self._reset_cancelled = False
        self._closing = False
        self._has_loaded = False
        self._sweep_in_progress = False  # CRITICAL: Prevent refresh during sweeps
        self._operation_error: Optional[str] = None  # set by a worker that failed
        # Notes typed here whose save failed (dataset folder -> text): shown again when their
        # row is selected, and saved by its next edit, so leaving the row loses nothing.
        self._unsaved_notes: Dict[Path, str] = {}
        self._note_timer = QTimer(self)
        self._note_timer.setSingleShot(True)
        self._note_timer.setInterval(get_config().workspace_note_save_debounce_ms)
        self._note_timer.timeout.connect(self._save_note)

        self._build_ui()
        self.thread_pool = QThreadPool.globalInstance()
        if autoload:
            self._refresh()

    @pyqtSlot(str)
    def _on_handler_status(self, status: str) -> None:
        """saveStatusChanged of a handler of the table's datasets (_do_scan connects them), on
        this GUI thread whatever thread saved: "pending" follows each write of the dataset's
        cache (HandlerRegistry.notify_cache_changed)."""
        handler = self.sender()
        if status == "pending" and isinstance(handler, DatasetHandler):
            self._on_dataset_changed(handler.dataset_path)

    def _on_dataset_changed(self, dataset_path: Path) -> None:
        """Called when a dataset in this workspace changes - refresh the table."""

        # CRITICAL: Don't refresh during sweep to avoid refresh loop
        if self._sweep_in_progress:
            log_debug(f"Dataset {dataset_path.name} changed but skipping refresh (sweep in progress)", "WorkspaceDialog")
            return

        log_info(f"Dataset {dataset_path.name} changed, refreshing table...", "WorkspaceDialog")
        # Debounce refreshes to avoid excessive updates
        if not hasattr(self, '_refresh_timer'):
            self._refresh_timer = QTimer(self)
            self._refresh_timer.setSingleShot(True)
            self._refresh_timer.setInterval(get_config().workspace_refresh_debounce_ms)
            self._refresh_timer.timeout.connect(self._refresh_if_shown)
        self._refresh_timer.start()

    def _refresh_if_shown(self) -> None:
        """The debounced refresh after a dataset changed. A hidden table is not rescanned (the
        scan runs on the GUI thread, after every background save): showing the workspace tab
        refreshes it (ImageViewer._handle_tab_changed)."""
        if not self._closing and self.isVisible():
            self._refresh()

    def closeEvent(self, event) -> None:
        # Stop queued workers to avoid callbacks after dialog destruction
        self.cancel_all()
        # Flush all handlers before closing
        get_handler_registry().flush_all()
        super().closeEvent(event)

    def resizeEvent(self, event) -> None:
        """Recalculate column widths when window is resized."""
        super().resizeEvent(event)
        self._adjust_column_widths()

    def _adjust_column_widths(self) -> None:
        """Calculate optimal column widths to fit window, wrapping long text columns if needed.

        Strategy:
        1. Calculate ideal width for each column based on content
        2. If total exceeds available width, shrink the "wrappable" columns proportionally
        3. Wrappable columns: Delete Reasons (3), Tagged to delete (4), Calibration (5)
        """
        header = self.table.horizontalHeader()
        if header is None or self.table.rowCount() == 0:
            return

        # Available width (table viewport minus scrollbar and margins)
        available = self.table.viewport().width() - 4

        # Columns that can wrap (indices)
        wrappable_cols = {3, 4, 6}  # Delete Reasons, Tagged to delete, Calibration
        min_col_width = 80  # Minimum width for any column

        # Calculate ideal widths based on content
        ideal_widths = []
        for col in range(self.table.columnCount()):
            # Get max content width for this column
            max_width = header.sectionSizeHint(col)
            for row in range(self.table.rowCount()):
                item = self.table.item(row, col)
                if item:
                    # Estimate width from text (rough approximation)
                    text_width = len(item.text()) * 7 + 20  # ~7px per char + padding
                    max_width = max(max_width, text_width)
            ideal_widths.append(max_width)

        total_ideal = sum(ideal_widths)

        if total_ideal <= available:
            # Everything fits - use ideal widths, distribute extra to last column
            for col, width in enumerate(ideal_widths):
                header.resizeSection(col, width)
            # Give extra space to last column
            extra = available - total_ideal
            if extra > 0:
                header.resizeSection(7, ideal_widths[7] + extra)
        else:
            # Need to shrink wrappable columns
            # First, calculate fixed columns total
            fixed_total = sum(w for i, w in enumerate(ideal_widths) if i not in wrappable_cols)
            wrappable_total = sum(w for i, w in enumerate(ideal_widths) if i in wrappable_cols)

            # Space available for wrappable columns
            space_for_wrappable = max(available - fixed_total, len(wrappable_cols) * min_col_width)

            # Distribute proportionally based on ideal widths
            for col in range(self.table.columnCount()):
                if col in wrappable_cols:
                    if wrappable_total > 0:
                        ratio = ideal_widths[col] / wrappable_total
                        new_width = max(int(space_for_wrappable * ratio), min_col_width)
                    else:
                        new_width = min_col_width
                    header.resizeSection(col, new_width)
                else:
                    header.resizeSection(col, ideal_widths[col])

        # Force row heights to recalculate after column width changes
        self.table.resizeRowsToContents()

    def set_workspace_dir(self, workspace_dir: Path, *, force_refresh: bool = False) -> None:
        same = self.workspace_dir == workspace_dir
        self.workspace_dir = workspace_dir
        self.path_label.setText(f"Workspace: {self.workspace_dir}")

        if same and not force_refresh:
            return
        self._has_loaded = False
        self._refresh()

    def ensure_loaded(self) -> None:
        if self._has_loaded:
            return
        self._refresh()

    def _make_reserved_banner(self) -> QWidget:
        """Build the dismissible banner that warns about reserved-name folders."""
        banner = QWidget(self)
        banner.setObjectName("reserved_banner")
        banner.setStyleSheet(
            "#reserved_banner { background: #fff3cd; border: 1px solid #ffc107; border-radius: 4px; }"
        )
        row = QHBoxLayout(banner)
        row.setContentsMargins(10, 6, 6, 6)
        row.setSpacing(8)

        self._reserved_banner_label = QLabel(banner)
        self._reserved_banner_label.setWordWrap(True)
        self._reserved_banner_label.setStyleSheet("color: #856404; background: transparent;")
        row.addWidget(self._reserved_banner_label, 1)

        close_btn = QPushButton("✕", banner)
        close_btn.setFlat(True)
        close_btn.setFixedSize(20, 20)
        close_btn.setToolTip("Dismiss")
        close_btn.setStyleSheet(
            "QPushButton { color: #856404; background: transparent; border: none; font-weight: bold; }"
            "QPushButton:hover { background: rgba(0,0,0,15); border-radius: 3px; }"
        )
        close_btn.clicked.connect(banner.hide)
        row.addWidget(close_btn)
        return banner

    def _update_reserved_banner(self, skipped: List[str]) -> None:
        """Show or hide the reserved-name banner based on skipped folders."""
        if not skipped:
            self._reserved_banner.setVisible(False)
            return
        names = ", ".join(f"'{n}'" for n in sorted(skipped))
        self._reserved_banner_label.setText(
            f"<b>Reserved folder names skipped:</b> {names}. "
            f"These names are reserved for internal use. Rename the folders to include them in the workspace."
        )
        self._reserved_banner.setVisible(True)

    def _build_ui(self) -> None:
        # Page 0 holds the workspace table and notes; page 1 is the start screen shown until a
        # workspace is chosen (first launch).
        self._stack = QStackedWidget(self)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self._stack)
        content = QWidget(self._stack)
        self._stack.addWidget(content)
        self._on_start_open: Optional[Callable[[], None]] = None
        self._start_screen = self._build_start_screen()
        self._stack.addWidget(self._start_screen)

        layout = QVBoxLayout(content)
        self.path_label = QLabel(f"Workspace: {self.workspace_dir}")
        font = self.path_label.font()
        font.setBold(True)
        self.path_label.setFont(font)
        header_row = QHBoxLayout()
        header_row.setSpacing(8)
        header_row.addWidget(self.path_label)
        header_row.addStretch(1)
        self.open_button = QPushButton("Open selected", self)
        self.open_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.open_button.clicked.connect(self._open_selected)
        self.open_button.setStyleSheet(style.scoped_button_style("open_button"))
        # Placeholder for progress panel mounted by parent if needed
        self.progress_placeholder = QWidget(self)
        self.progress_placeholder.setObjectName("workspace_progress_placeholder")
        self.progress_placeholder.setMinimumWidth(220)
        self.progress_placeholder.setMaximumHeight(24)
        self.progress_placeholder.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )
        self.progress_placeholder.setVisible(False)
        header_row.addWidget(self.progress_placeholder)
        header_row.addWidget(self.open_button)
        layout.addLayout(header_row)

        # Banner shown when folders are skipped because their name is reserved
        self._reserved_banner = self._make_reserved_banner()
        self._reserved_banner.setVisible(False)
        layout.addWidget(self._reserved_banner)

        self.table = QTableWidget(0, 8, self)  # 8 columns
        self.table.setHorizontalHeaderLabels([
            "Dataset",
            "Pairs",
            "Deleted",
            "Delete Reasons",
            "Tagged to delete",
            "Labels",
            "Calibration",
            "Sweeps",
        ])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setWordWrap(True)  # Enable text wrapping for long columns
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)  # Fit to window
        self.table.itemSelectionChanged.connect(self._handle_selection_changed)
        copy_shortcut = QShortcut(QKeySequence.StandardKey.Copy, self.table)
        copy_shortcut.activated.connect(self._copy_selected_row)
        header = self.table.horizontalHeader()
        if header is not None:
            # All columns interactive - we'll calculate widths manually
            header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
            header.setStretchLastSection(False)
        vert_header = self.table.verticalHeader()
        if vert_header is not None:
            vert_header.setVisible(False)
        layout.addWidget(self.table, 6)

        buttons = QHBoxLayout()
        layout.addLayout(buttons)

        note_label = QLabel("Dataset Notes:")
        note_label.setStyleSheet(style.heading_style())
        layout.addWidget(note_label)
        self.note_edit = QPlainTextEdit(self)
        self.note_edit.setMaximumHeight(120)
        self.note_edit.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.note_edit.textChanged.connect(self._handle_note_changed)
        layout.addWidget(self.note_edit, 2)
        self.note_status = QLabel("")
        self.note_status.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.note_status.setStyleSheet("color: #4b5563; font-size: 12px;")
        layout.addWidget(self.note_status)

    def _build_start_screen(self) -> QWidget:
        """Cover shown in place of the table until a workspace is chosen (first launch)."""
        screen = QWidget(self._stack)
        screen.setObjectName("workspace_start_screen")
        box = QVBoxLayout(screen)
        box.setSpacing(14)
        box.addStretch(2)

        banner = QPixmap(icon_path("banner.png"))
        if not banner.isNull():
            image = QLabel(screen)
            image.setPixmap(banner.scaledToWidth(560, Qt.TransformationMode.SmoothTransformation))
            image.setAlignment(Qt.AlignmentFlag.AlignCenter)
            box.addWidget(image)
            box.addSpacing(10)

        title = QLabel("Open a workspace to start", screen)
        title.setStyleSheet(style.heading_style(20))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        box.addWidget(title)

        hint = QLabel(
            "A workspace is a folder with your datasets, each with lwir/ and visible/ subfolders, "
            "optionally grouped into collections.",
            screen,
        )
        hint.setWordWrap(True)
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setStyleSheet(f"color: {style.TEXT_SECONDARY}; font-size: {style.BODY_FONT_SIZE};")
        box.addWidget(hint)

        button_row = QHBoxLayout()
        button_row.addStretch(1)
        self.start_open_button = QPushButton("Open workspace…", screen)
        self.start_open_button.setObjectName("start_open_button")
        self.start_open_button.setStyleSheet(style.scoped_button_style("start_open_button"))
        self.start_open_button.clicked.connect(self._handle_start_open)
        button_row.addWidget(self.start_open_button)
        button_row.addStretch(1)
        box.addLayout(button_row)

        guide = QLabel(f'New here? Read the <a href="{GETTING_STARTED_URL}">getting started guide</a>.', screen)
        guide.setOpenExternalLinks(True)
        guide.setAlignment(Qt.AlignmentFlag.AlignCenter)
        guide.setStyleSheet(f"color: {style.TEXT_CAPTION}; font-size: {style.BODY_FONT_SIZE};")
        box.addWidget(guide)

        box.addStretch(3)
        return screen

    def show_start_screen(self, on_open_workspace: Callable[[], None]) -> None:
        """Show the start screen instead of the table; its button calls `on_open_workspace`."""
        self._on_start_open = on_open_workspace
        self._stack.setCurrentWidget(self._start_screen)

    def hide_start_screen(self) -> None:
        self._stack.setCurrentIndex(0)

    def is_start_screen_shown(self) -> bool:
        return self._stack.currentWidget() is self._start_screen

    def _handle_start_open(self) -> None:
        if self._on_start_open is not None:
            self._on_start_open()

    def _refresh(self) -> None:
        if self.is_start_screen_shown():
            # No workspace chosen yet: nothing to scan (it would scan the current folder).
            return
        log_info("Refresh requested, scheduling scan...", "WORKSPACE")

        self._has_loaded = True
        # The rows go: save the note being typed, then drop the selection (its row no longer
        # shows its dataset) without taking the cleared editor for an edit of that dataset.
        self._save_pending_note()
        self._reselect_path = self._selected_path() or self._reselect_path
        self._selected_index = None
        self.table.setRowCount(1)
        self.table.setItem(0, 0, QTableWidgetItem("Scanning workspace..."))
        for col in range(1, self.table.columnCount()):
            self.table.setItem(0, col, QTableWidgetItem(""))
        self.note_edit.blockSignals(True)
        self.note_edit.clear()
        self.note_edit.blockSignals(False)
        self._note_status("Workspace saved")
        self.note_edit.setEnabled(False)
        if self.progress_placeholder:
            self.progress_placeholder.setVisible(True)

        # After the "Scanning workspace..." row is shown: the scan runs on this (the GUI) thread
        QTimer.singleShot(0, self._do_scan)

    def _do_scan(self) -> None:
        """Scan the workspace (workspace_inspector.scan_workspace, from disk, with the label
        totals of the label summary caches only) and show its rows. Each dataset and collection
        gets its handler (HandlerRegistry, one per folder, created on this GUI thread), which
        rebuilds its .summary_cache.yaml after each save and tells the table
        (_on_handler_status)."""
        log_info("Executing workspace scan...", "WORKSPACE")
        invalidate_workspace_cache(self.workspace_dir)  # read from disk, not the scan's memory
        try:
            layout = discover_workspace(self.workspace_dir) if self.workspace_dir.is_dir() else None
            infos = scan_workspace(self.workspace_dir, layout=layout, derive_labels=False)
        except OSError as exc:  # the workspace cannot be read (a disk unplugged): say so
            log_error(f"Workspace scan failed: {exc}", "WORKSPACE")
            self._infos, self._row_to_info_index = [], {}  # no row shows a dataset now
            self.open_button.setEnabled(False)
            self.table.setItem(0, 0, QTableWidgetItem(f"Could not read the workspace: {exc}"))
            if self.progress_placeholder:
                self.progress_placeholder.setVisible(bool(self._reset_workers))
            return
        # Only the handlers of these rows refresh the table: not those of another workspace
        # or of a dataset gone from this one.
        registry = get_handler_registry()
        handlers = {registry.get_or_create(info.path) for info in infos}
        for handler in self._status_handlers - handlers:
            handler.saveStatusChanged.disconnect(self._on_handler_status)
        for handler in handlers - self._status_handlers:
            handler.saveStatusChanged.connect(self._on_handler_status)
        self._status_handlers = handlers

        # Detect if workspace root is itself a dataset (common user mistake)
        if not infos and self.workspace_dir:
            ws = self.workspace_dir
            if is_dataset_dir(ws):
                log_warning(f"Workspace root {ws.name} is a dataset, not a workspace", "WORKSPACE")
                self._show_dataset_detected_dialog(ws.name)

        log_info(f"Scan complete, applying {len(infos)} results to table...", "WORKSPACE")
        self._update_reserved_banner(layout.skipped_reserved if layout is not None else [])
        self._apply_scan_results(infos)
        datasets = len([i for i in self._infos if not i.is_collection])
        collections = len([i for i in self._infos if i.is_collection])
        self.refreshed.emit(datasets, collections)
        if self.progress_placeholder:
            self.progress_placeholder.setVisible(bool(self._reset_workers))
        self._start_labels_totals()

    def _start_labels_totals(self) -> None:
        """Derive the label totals the scan found uncached in the background (they show 0 until then)."""
        pending = [info.path for info in self._infos if info.labels_pending]
        if not pending or self.thread_pool is None:
            return
        worker = _LabelsTotalsWorker(pending)
        worker.signals.finished.connect(self._apply_labels_totals)
        self._labels_workers.append(worker)
        self.thread_pool.start(worker)

    def _apply_labels_totals(self, totals: Dict[Path, int]) -> None:
        """Show the derived label totals in the Labels column, keeping the rest of the table."""
        signals = self.sender()
        self._labels_workers = [w for w in self._labels_workers if w.signals is not signals]
        if self._closing:
            return
        # A newer scan may have read caches written meanwhile: fill only what it still lacks.
        pending = {info.path for info in self._infos if info.labels_pending}
        totals = {path: total for path, total in totals.items() if path in pending}
        if not any(totals.values()):
            return  # no labels: the column already shows none
        fill_labels_totals(self._infos, totals)
        workspace_total = self._workspace_totals()
        for row, info_index in self._row_to_info_index.items():
            info = workspace_total if info_index is None else self._infos[info_index]
            item = self.table.item(row, LABELS_COLUMN)
            if item is not None:
                item.setText(self._child_prefix(info) + self._format_labels(info))

    def _show_dataset_detected_dialog(self, folder_name: str) -> None:
        """Show informational dialog when the workspace root is itself a dataset."""
        dlg = QDialog(self)
        dlg.setWindowTitle("Dataset detected")
        dlg.setSizeGripEnabled(False)
        layout = QVBoxLayout(dlg)

        header = QLabel(
            f"The selected folder <b>{folder_name}</b> appears to be a dataset "
            f"(it contains <code>lwir/</code> and <code>visible/</code> folders)."
        )
        header.setWordWrap(True)
        layout.addWidget(header)

        hint = QLabel("A workspace should contain datasets or collections of datasets:")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        tree_text = (
            "workspace/\n"
            "├── collection_1/\n"
            "│   ├── set_a/        (lwir/ + visible/)\n"
            "│   └── set_b/\n"
            "└── standalone_set/    (lwir/ + visible/)"
        )
        tree = QPlainTextEdit()
        tree.setReadOnly(True)
        tree.setPlainText(tree_text)
        tree.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        tree.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # Size to content: line height × number of lines + margins
        doc = tree.document()
        doc.adjustSize()
        margins = tree.contentsMargins()
        line_count = tree_text.count("\n") + 1
        line_h = tree.fontMetrics().lineSpacing()
        tree.setFixedHeight(line_count * line_h + margins.top() + margins.bottom() + 16)
        layout.addWidget(tree)

        footer = QLabel(
            "Please select the <b>parent folder</b> that contains your "
            "dataset(s) or create a workspace based on the expected structure."
        )
        footer.setWordWrap(True)
        layout.addWidget(footer)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
        buttons.accepted.connect(dlg.accept)
        layout.addWidget(buttons)

        dlg.adjustSize()
        dlg.setFixedSize(dlg.size())
        dlg.exec()

    def _open_sweep_dialog(self) -> None:
        if not self.operation_guard.check_free():
            return  # refused before asking (the sweep itself is refused too, _start_sweep)
        dialog = _SweepConfirmDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        run_missing = dialog.chk_missing.isChecked()
        run_duplicates = dialog.chk_duplicates.isChecked()
        run_quality = dialog.chk_quality.isChecked()
        run_patterns = dialog.chk_patterns.isChecked()
        delete_marked = dialog.chk_delete.isChecked()
        restore_all = dialog.chk_restore.isChecked()
        if not any([run_missing, run_duplicates, run_quality, run_patterns, delete_marked, restore_all]):
            return

        self._start_sweep(
            run_missing=run_missing,
            run_duplicates=run_duplicates,
            run_quality=run_quality,
            run_patterns=run_patterns,
            delete_marked=delete_marked,
            restore_all=restore_all,
        )

    def _start_sweep(
        self,
        *,
        run_missing: bool,
        run_duplicates: bool,
        run_quality: bool,
        run_patterns: bool,
        delete_marked: bool,
        restore_all: bool,
    ) -> None:
        """Start a workspace sweep in the background, as the one data operation (it may delete
        or restore): refused while another runs, a sweep included, even a cancelled one that
        has not ended yet. It ends in _handle_sweep_finished.

        Once begun, a start that does not reach the pool (the open dataset kept open, or an
        error) ends it at once: the guard's token is released, writeFinished balances
        begin_write, and the panel's state is undone."""
        if self.thread_pool is None:
            return  # nowhere to run it
        moves = [self.workspace_dir] if delete_marked or restore_all else []
        token = self.operation_guard.begin(OP_WORKSPACE_SWEEP, moves=moves)
        if token is None:
            return
        started = False
        try:
            changes_not_saved = self._begin_write([self.workspace_dir])
            if changes_not_saved is None:
                return
            try:
                worker = _WorkspaceSweepWorker(
                    self.workspace_dir,
                    run_missing=run_missing,
                    delete_marked=delete_marked,
                    restore_all=restore_all,
                    run_duplicates=run_duplicates,
                    run_quality=run_quality,
                    run_patterns=run_patterns,
                    changes_not_saved=changes_not_saved,
                )
                self._sweep_token = token
                self._sweep_in_progress = True  # no table refresh until it ends
                worker.signals.progress.connect(self._handle_sweep_progress)
                worker.signals.failed.connect(self._handle_operation_failed)
                worker.signals.finished.connect(self._handle_sweep_finished)
                self._sweep_workers.append(worker)
                self._sweep_cancelled = False
                if self._progress_tracker:
                    total = max(1, len([i for i in self._infos if not i.is_collection])) if self._infos else 1
                    self._sweep_updater = self._progress_tracker.start_task(
                        self._sweep_task_id, "Workspace sweep", total
                    )
                if self._cancel_controller:
                    self._cancel_controller.register(self._sweep_task_id, self._cancel_sweep)
                if self._on_cancel_state:
                    self._on_cancel_state()
                self.thread_pool.start(worker)
                started = True
            finally:
                if not started:
                    self._sweep_in_progress = False
                    self._sweep_token = None
                    self._cleanup_sweep_state()
                    self.writeFinished.emit()
        finally:
            if not started:
                self.operation_guard.end(token)

    def _start_reset(self) -> None:
        """Reset every dataset of the workspace in the background, as the one data operation
        (refused while another runs); it ends in _handle_reset_finished. A start that does not
        reach the pool ends it at once, as in _start_sweep."""
        if self.thread_pool is None:
            return  # nowhere to run it
        token = self.operation_guard.begin(OP_WORKSPACE_RESET, moves=[self.workspace_dir])
        if token is None:
            return
        started = False
        try:
            total = len(discover_workspace(self.workspace_dir).dataset_dirs())
            changes_not_saved = self._begin_write([self.workspace_dir])
            if changes_not_saved is None:
                return
            try:
                worker = _WorkspaceResetWorker(self.workspace_dir, changes_not_saved)
                self._reset_token = token
                worker.signals.progress.connect(self._handle_reset_progress)
                worker.signals.failed.connect(self._handle_operation_failed)
                worker.signals.finished.connect(self._handle_reset_finished)
                self._reset_workers.append(worker)
                self._reset_cancelled = False
                if self._progress_tracker:
                    self._reset_updater = self._progress_tracker.start_task(
                        self._reset_task_id, "Workspace reset", max(1, total)
                    )
                if self.progress_placeholder:
                    self.progress_placeholder.setVisible(True)
                if self._cancel_controller:
                    self._cancel_controller.register(self._reset_task_id, self._cancel_reset)
                if self._on_cancel_state:
                    self._on_cancel_state()
                self.thread_pool.start(worker)
                started = True
            finally:
                if not started:
                    self._reset_token = None
                    self._cleanup_reset_state()
                    self.writeFinished.emit()
        finally:
            if not started:
                self.operation_guard.end(token)

    def _begin_write(self, targets: List[Path]) -> Optional[Tuple[Path, ...]]:
        """Before an operation that changes ``targets`` (begin_write): None when it may not
        run; otherwise the dataset folders it must skip, closed in the viewer without their
        changes (write_dataset's changes_not_saved). A start is followed by one
        writeFinished; None and an error begin nothing."""
        if self._begin_write_hook is None:
            return ()
        return self._begin_write_hook(list(targets))

    def _handle_sweep_progress(self, idx: int, total: int, label: str) -> None:
        if self._sweep_updater:
            self._sweep_updater(idx, total)
        self.path_label.setText(f"Workspace: {self.workspace_dir}  ·  {label}")

    def _handle_sweep_finished(self, result: BatchSweepResult, writes: DatasetsWriteOutcome) -> None:
        # Mark sweep as finished
        self._sweep_in_progress = False

        log_info(f"Sweep finished: datasets={result.total_datasets}, processed={result.processed}, "
                 f"restored={result.restored}, deleted={result.deleted}, duplicates={result.duplicates}, "
                 f"blurry={result.blurry}, motion={result.motion}, patterns={result.patterns}", "WORKSPACE")

        self._cleanup_sweep_state()
        token, self._sweep_token = self._sweep_token, None
        self.operation_guard.end(token)
        self.writeFinished.emit()
        self.path_label.setText(f"Workspace: {self.workspace_dir}")
        if self._show_operation_error("Workspace sweep"):
            return
        if self._sweep_cancelled:
            self._sweep_cancelled = False
            log_info("Sweep was cancelled, refreshing table...", "WORKSPACE")
            self._refresh()
            return
        failure_lines = result.failure_lines()
        summary_lines = [
            f"Processed {result.processed} dataset(s).",
            f"Restored: {result.restored}",
            f"Deleted: {result.deleted}",
            f"Duplicates: {result.duplicates}",
        ]
        if result.blurry or result.motion:
            summary_lines.append(f"Blurry: {result.blurry}")
            summary_lines.append(f"Motion: {result.motion}")
        if result.patterns:
            summary_lines.append(f"Patterns: {result.patterns}")
        summary_lines.extend(result.notes)
        if failure_lines:
            summary_lines.append("")
            summary_lines.append(f"Failed or incomplete: {len(failure_lines)} dataset(s)")
            summary_lines.extend(failure_lines)
        summary = writes.with_skipped("\n".join(summary_lines), self.workspace_dir, separator="\n\n")
        show = (QMessageBox.warning if failure_lines or result.notes or writes.has_skipped()
                else QMessageBox.information)
        show(self, "Workspace sweep", summary)
        log_debug("Refreshing table after sweep...", "WORKSPACE")
        self._refresh()

    def _handle_reset_progress(self, idx: int, total: int, label: str) -> None:
        if self._reset_updater:
            self._reset_updater(idx, total)
        self.path_label.setText(f"Workspace: {self.workspace_dir}  ·  {label}")

    def _handle_reset_finished(self, success: int, failures: int, writes: DatasetsWriteOutcome,
                               left_in_trash: Dict[Path, int]) -> None:
        self._cleanup_reset_state()
        token, self._reset_token = self._reset_token, None
        self.operation_guard.end(token)
        self.writeFinished.emit()
        self.path_label.setText(f"Workspace: {self.workspace_dir}")
        if self._show_operation_error("Reset workspace"):
            return
        if self._reset_cancelled:
            self._reset_cancelled = False
            self._refresh()
            return
        summary = writes.with_skipped(f"Reset finished. Success: {success}; Failed: {failures}.",
                                      self.workspace_dir, separator="\n\n")
        if left_in_trash:
            left = {dataset_display_name(path, self.workspace_dir): pairs for path, pairs in left_in_trash.items()}
            summary += "\n\n" + reset_left_in_trash_message(sum(left.values()), left)
        show = (QMessageBox.warning if failures or writes.has_skipped() or left_in_trash
                else QMessageBox.information)
        show(self, "Reset workspace", summary)
        self._refresh()

    def _handle_operation_failed(self, message: str) -> None:
        # Delivered just before "finished" of the same worker.
        self._operation_error = message

    def _show_operation_error(self, title: str) -> bool:
        """Show the error of a sweep or reset that stopped. Returns True if there was one."""
        message, self._operation_error = self._operation_error, None
        if message is None:
            return False
        QMessageBox.warning(self, title, f"The operation stopped with an error:\n{message}")
        self._refresh()
        return True

    def _cleanup_sweep_state(self) -> None:
        if self._sweep_updater and self._progress_tracker:
            self._progress_tracker.finish(self._sweep_task_id)
        self._sweep_updater = None
        if self._cancel_controller:
            self._cancel_controller.unregister(self._sweep_task_id)
        if self._on_cancel_state:
            self._on_cancel_state()
        if self._sweep_workers:
            self._sweep_workers.clear()
        if self.progress_placeholder:
            self.progress_placeholder.setVisible(bool(self._sweep_workers))

    def _cancel_sweep(self) -> None:
        if not self._sweep_workers:
            return
        self._sweep_cancelled = True
        for worker in list(self._sweep_workers):
            try:
                worker.cancel()
            except Exception:
                pass
        self._cleanup_sweep_state()
        self._note_status("Sweep cancelled")

    def _cleanup_reset_state(self) -> None:
        if self._reset_updater and self._progress_tracker:
            self._progress_tracker.finish(self._reset_task_id)
        self._reset_updater = None
        if self._cancel_controller:
            self._cancel_controller.unregister(self._reset_task_id)
        if self._on_cancel_state:
            self._on_cancel_state()
        if self._reset_workers:
            self._reset_workers.clear()
        if self.progress_placeholder:
            self.progress_placeholder.setVisible(False)

    def _cancel_reset(self) -> None:
        if not self._reset_workers:
            return
        self._reset_cancelled = True
        for worker in list(self._reset_workers):
            try:
                worker.cancel()
            except Exception:
                pass
        self._cleanup_reset_state()
        self._note_status("Workspace reset cancelled")
        self.path_label.setText(f"Workspace: {self.workspace_dir}")

    def cancel_all(self) -> None:
        self._closing = True
        self._cancel_sweep()
        self._cancel_reset()
        for labels_worker in self._labels_workers:
            labels_worker.cancel()
        for worker in self._labels_workers:
            try:
                worker.signals.finished.disconnect()
            except Exception:
                pass
        self._labels_workers.clear()
        try:
            if self.thread_pool is not None:
                self.thread_pool.clear()
        except Exception:
            pass

    def _format_reasons(self, info: WorkspaceDatasetInfo) -> str:
        """Format breakdown of items already deleted (delegate to stats)."""
        return info.stats.format_removed_reasons(compact=True)

    def _format_removed(self, info: WorkspaceDatasetInfo) -> str:
        """Format removed/deleted count (delegate to stats)."""
        return info.stats.format_removed_count(compact=True)

    def _format_calibration(self, info: WorkspaceDatasetInfo) -> str:
        """Format calibration statistics (delegate to stats)."""
        return info.stats.format_calibration(compact=True)

    @staticmethod
    def _child_prefix(info: WorkspaceDatasetInfo) -> str:
        """Indent of every column of a collection's child row."""
        return "    " if (info.parent and not info.is_collection) else ""

    def _format_labels(self, info: WorkspaceDatasetInfo) -> str:
        """Format total annotation count for the Labels column."""
        total = info.labels_total
        if total == 0:
            return "–"
        return str(total)

    def _format_sweeps(self, info: WorkspaceDatasetInfo) -> str:
        """Format sweep status as compact single line with checkmarks."""
        parts = []
        # Duplicates
        dup_status = "✓" if info.stats.sweep_duplicates_done else "–"
        parts.append(f"Duplicates: {dup_status}  ")
        # Quality
        qual_status = "✓" if info.stats.sweep_quality_done else "–"
        parts.append(f"Quality: {qual_status}  ")
        # Patterns
        pat_status = "✓" if info.stats.sweep_patterns_done else "–"
        parts.append(f"Patterns: {pat_status}  ")
        return "  ".join(parts)

    def _format_tagged(self, info: WorkspaceDatasetInfo) -> str:
        """Format tagged (marked for deletion) summary (delegate to stats)."""
        return info.stats.format_tagged_summary(compact=True, multiline=True)

    def _copy_selected_row(self) -> None:
        sel_model = self.table.selectionModel()
        if sel_model is None:
            return
        selected = sel_model.selectedRows()
        if not selected:
            return
        row = selected[0].row()
        parts = []
        for col in range(self.table.columnCount()):
            item = self.table.item(row, col)
            parts.append(item.text() if item else "")
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText("\t".join(parts))

    def _handle_selection_changed(self) -> None:
        # A note typed for the row being left is saved to that row's dataset first; one that
        # cannot be saved is kept (_unsaved_notes), and the user is told.
        leaving = self._selected_path()
        if not self._save_pending_note() and leaving is not None:
            QMessageBox.warning(self, "Note", note_kept_message(leaving.name))
        sel_model = self.table.selectionModel()
        if sel_model is None:
            return
        selected = sel_model.selectedRows()
        if not selected:
            self._selected_index = None
            self.note_edit.clear()
            return
        table_row = selected[0].row()
        # The rows are not in _infos order (the workspace total, then lone datasets, then each
        # collection and its children): the one map from a row to its dataset.
        info_index = self._row_to_info_index.get(table_row)
        if info_index is None or not 0 <= info_index < len(self._infos):
            # Workspace total row selected - can't open
            self._selected_index = None
            self.note_edit.blockSignals(True)
            self.note_edit.clear()
            self.note_edit.blockSignals(False)
            self.open_button.setEnabled(False)
            self.note_edit.setEnabled(False)
            return
        self._selected_index = info_index
        log_debug(f"_handle_selection_changed: table_row={table_row}, _selected_index={self._selected_index}", "WORKSPACE")
        info = self._infos[self._selected_index]
        log_debug(f"Selected info: name={info.name}, is_collection={info.is_collection}, parent={info.parent}", "WORKSPACE")
        self.note_edit.blockSignals(True)
        self.note_edit.setPlainText(self._unsaved_notes.get(info.path, info.note or ""))
        self.note_edit.blockSignals(False)
        if info.path in self._unsaved_notes:
            self._note_status(note_not_saved_message())
        self.open_button.setEnabled(bool(self._on_open and self._infos))
        self.note_edit.setEnabled(True)

    def _handle_note_changed(self) -> None:
        if self._selected_index is None:
            return
        current_note = self._infos[self._selected_index].note or ""
        if self.note_edit.toPlainText() != current_note:
            self._note_status("Saving workspace…")
            self._note_timer.start()
        else:
            self._note_status("Workspace saved")

    def _selected_path(self) -> Optional[Path]:
        """The folder of the dataset or collection of the selected row (_selected_index)."""
        if self._selected_index is None or not 0 <= self._selected_index < len(self._infos):
            return None
        return self._infos[self._selected_index].path

    def _save_pending_note(self) -> bool:
        """Save the note being typed (its timer still running) before the selection or the
        rows change, while _selected_index is still the row it was typed for. False when it
        could not be saved (kept: _save_note)."""
        if self._note_timer.isActive():
            return self._save_note()
        return True

    def _save_note(self) -> bool:
        """Save the note in the editor to the selected row's dataset; whether it was saved.

        One that was not is kept (_unsaved_notes): in the editor while its row is selected,
        shown again when the row is selected again, and saved by its next edit
        (save_dataset_cache_file logged why)."""
        if self._selected_index is None:
            return True
        if self._note_timer.isActive():
            self._note_timer.stop()
        info = self._infos[self._selected_index]
        note = self.note_edit.toPlainText()
        status = save_dataset_note(info.path, note).status
        if status != SAVE_WRITTEN:
            self._unsaved_notes[info.path] = note
            self._note_status(note_unreadable_message() if status == SAVE_UNREADABLE else note_not_saved_message())
            return False
        self._unsaved_notes.pop(info.path, None)
        self.noteSaved.emit(info.path, note.strip())  # save_dataset_note stores it stripped
        # replace() preserves every other field (labels_total, stats, …); rebuilding the dataclass
        # by hand silently dropped fields like labels_total to their defaults.
        self._infos[self._selected_index] = replace(info, note=note)
        self._note_status("Workspace saved")
        return True

    def _note_status(self, text: str) -> None:
        if hasattr(self, "note_status"):
            self.note_status.setText(text)

    def _reset_selected_dataset(self) -> None:
        """Workspace › Reset selected dataset, as the one data operation (OperationGuard)."""
        path = self._selected_path()
        self.operation_guard.run(OP_WORKSPACE_RESET_SELECTED, self._reset_selected,
                                 moves=[path] if path is not None else [])

    def _reset_selected(self) -> None:
        if self._selected_index is None or self._selected_index >= len(self._infos):
            QMessageBox.information(self, "Reset dataset", "Select a dataset first.")
            return
        info = self._infos[self._selected_index]
        if info.is_collection:
            QMessageBox.information(self, "Reset dataset", "Reset is only available for individual datasets.")
            return
        dataset_name = info.name
        msg = QMessageBox(self)
        msg.setWindowTitle("Reset dataset (dangerous)")
        msg.setIcon(QMessageBox.Icon.Warning)
        msg.setText(f"{reset_warning_message()}\nRe-run sweeps after reset. Continue?")
        msg.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        msg.setDefaultButton(QMessageBox.StandardButton.No)
        if msg.exec() != QMessageBox.StandardButton.Yes:
            return
        text, ok = QInputDialog.getText(
            self,
            "Confirm reset",
            f"Type the dataset name to confirm reset:\n{dataset_name}",
        )
        if not ok or text.strip() != dataset_name:
            QMessageBox.information(self, "Reset dataset", "Confirmation text did not match. Reset cancelled.")
            return
        changes_not_saved = self._begin_write([info.path])
        if changes_not_saved is None:
            return  # the open dataset stays open: its changes could not be saved
        left_in_trash: Dict[Path, int] = {}
        try:
            outcome = write_dataset(info.path, _reset_pristine(left_in_trash), changes_not_saved=changes_not_saved)
        finally:
            self.writeFinished.emit()
        if outcome.status is DatasetWriteStatus.UNAVAILABLE:
            QMessageBox.warning(self, "Reset dataset",
                                lock_unavailable_message(dataset_name, outcome.detail, action="reset"))
            return
        if outcome.status in SKIPPED:
            skipped = DatasetsWriteOutcome()
            skipped.add(outcome)
            QMessageBox.warning(self, "Reset dataset", skipped.with_skipped("Dataset not reset", self.workspace_dir))
            return
        if outcome.status is DatasetWriteStatus.NOT_LOADED:
            QMessageBox.warning(self, "Reset dataset", "Could not load dataset.")
            return
        if outcome.status is not DatasetWriteStatus.WRITTEN:
            QMessageBox.warning(self, "Reset dataset", "Reset failed.")
            return
        left = sum(left_in_trash.values())
        if left:
            QMessageBox.warning(self, "Reset dataset", reset_left_in_trash_message(left))
        else:
            QMessageBox.information(self, "Reset dataset", "Dataset reset to pristine state. Re-run sweeps as needed.")
        self._refresh()

    def reset_selected(self) -> None:
        """Expose reset for external callers (workspace menu)."""
        self._reset_selected_dataset()

    def refresh_workspace(self) -> None:
        self._refresh()

    def reset_workspace(self) -> None:
        if not self.operation_guard.check_free(OP_WORKSPACE_RESET, moves=[self.workspace_dir]):
            return  # refused before asking (the reset itself is refused too, _start_reset)
        # From disk, as the reset worker finds them: the table may still be scanning.
        if not discover_workspace(self.workspace_dir).dataset_dirs():
            QMessageBox.information(self, "Reset workspace", "No datasets loaded from this workspace.")
            return
        msg = QMessageBox(self)
        msg.setWindowTitle("Reset entire workspace")
        msg.setIcon(QMessageBox.Icon.Warning)
        msg.setText(reset_warning_message(every_dataset=True))
        msg.setInformativeText("This cannot be undone. Continue?")
        msg.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        msg.setDefaultButton(QMessageBox.StandardButton.No)
        if msg.exec() != QMessageBox.StandardButton.Yes:
            return
        text, ok = QInputDialog.getText(
            self,
            "Confirm workspace reset",
            "Type RESET to confirm resetting ALL datasets:",
        )
        if not ok or text.strip().upper() != "RESET":
            QMessageBox.information(self, "Reset workspace", "Confirmation text did not match. Reset cancelled.")
            return
        self._start_reset()

    def _apply_scan_results(self, infos: List[WorkspaceDatasetInfo]) -> None:
        if self._closing:
            return
        self._save_pending_note()  # to the dataset it was typed for, before the rows change
        selected_path = self._selected_path() or self._reselect_path
        self._reselect_path = None
        self._infos = infos or []

        debug = is_debug_enabled("workspace")

        if debug:
            log_debug("\\n===== _apply_scan_results START =====", "WORKSPACE")
            log_debug(f"Received {len(self._infos)} infos:", "WORKSPACE")
            for info in self._infos:
                log_debug(f"  - {info.name}: is_collection={info.is_collection}, parent={info.parent}", "WORKSPACE")

        # Sort: single datasets (no children) first, then collections (with children)
        single_datasets = [info for info in self._infos if not info.is_collection and not info.parent]

        if debug:
            log_debug(f"Single datasets (no parent, not collection): {len(single_datasets)}", "WORKSPACE")
            for info in single_datasets:
                log_debug(f"  - {info.name}", "WORKSPACE")

        # Build collections with children
        collections_with_children = []
        processed_collections = set()

        for info in self._infos:
            if info.is_collection and info.name not in processed_collections:
                # Add collection
                collections_with_children.append(info)
                processed_collections.add(info.name)

                # Add its children
                children = [child for child in self._infos if child.parent == info.name]
                if debug:
                    log_debug(f"Collection '{info.name}' has {len(children)} children: {[child.name for child in children]}", "WORKSPACE")

                collections_with_children.extend(children)

        # Final order: workspace total, single datasets, collections+children
        workspace_total = self._workspace_totals() if self._infos else None
        sorted_infos = single_datasets + collections_with_children
        rows = ([workspace_total] if workspace_total else []) + sorted_infos

        # Build row_to_info_index mapping for _open_selected
        self._row_to_info_index = {}
        for row_idx, row_data in enumerate(rows):
            if row_data is workspace_total:
                # Workspace total has no info
                self._row_to_info_index[row_idx] = None
            else:
                # Find actual index in self._infos
                try:
                    info_idx = self._infos.index(row_data)
                    self._row_to_info_index[row_idx] = info_idx
                except ValueError:
                    self._row_to_info_index[row_idx] = None

        if debug:
            log_debug(f"Final table: {len(rows)} rows", "WORKSPACE")
            log_debug(f"  - Workspace total: {'Yes' if workspace_total else 'No'}", "WORKSPACE")
            log_debug(f"  - Single datasets: {len(single_datasets)}", "WORKSPACE")
            log_debug(f"  - Collections+children: {len(collections_with_children)}", "WORKSPACE")
            log_debug(f"Row to info index mapping: {self._row_to_info_index}", "WORKSPACE")
            log_debug("===== _apply_scan_results END =====\n", "WORKSPACE")

        self.table.setRowCount(len(rows))
        for row, info in enumerate(rows):
            if debug:
                log_debug(f"Row {row}: {info.name} - pairs={info.stats.total_pairs}, "
                      f"manual={info.stats.tagged_manual}, auto={info.stats.tagged_auto}, "
                      f"calib_marked={info.stats.calibration_marked}, calib_both={info.stats.calibration_both}", "WORKSPACE")

            # Determine display name
            if info.name == "Workspace total":
                display_name = info.name
            elif info.is_collection:
                display_name = info.name
            elif info.parent and not info.is_collection:
                display_name = f"  ↳ {info.name}"
            else:
                display_name = info.name
            # Indent all columns for child rows using a shared prefix
            # For multiline content, we need to indent each line
            def indent_text(text: str, prefix: str) -> str:
                """Indent all lines in text with prefix."""
                if not prefix:
                    return text
                lines = text.split('\n')
                return '\n'.join(prefix + line if line else line for line in lines)

            child_prefix = self._child_prefix(info)
            name_item = QTableWidgetItem(display_name)
            if info.name == "Workspace total" or info.is_collection:
                font = name_item.font()
                font.setBold(True)
                name_item.setFont(font)
            self.table.setItem(row, 0, name_item)
            self.table.setItem(row, 1, QTableWidgetItem(indent_text(str(info.stats.total_pairs), child_prefix)))
            self.table.setItem(row, 2, QTableWidgetItem(indent_text(self._format_removed(info), child_prefix)))
            self.table.setItem(row, 3, QTableWidgetItem(indent_text(self._format_reasons(info), child_prefix)))
            self.table.setItem(row, 4, QTableWidgetItem(indent_text(self._format_tagged(info), child_prefix)))
            self.table.setItem(row, LABELS_COLUMN, QTableWidgetItem(indent_text(self._format_labels(info), child_prefix)))
            self.table.setItem(row, 6, QTableWidgetItem(indent_text(self._format_calibration(info), child_prefix)))
            self.table.setItem(row, 7, QTableWidgetItem(indent_text(self._format_sweeps(info), child_prefix)))
            for col in range(8):
                item = self.table.item(row, col)
                if item:
                    if info.is_collection or info.name == "Workspace total":
                        font = item.font()
                        font.setBold(True)
                        item.setFont(font)
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    item.setToolTip(str(info.path))
        if self._infos:
            # The same dataset stays selected, else the first row; through the one row map.
            row = next((row for row, index in self._row_to_info_index.items()
                        if index is not None and selected_path is not None
                        and self._infos[index].path == selected_path), 0)
            self.table.blockSignals(True)
            self.table.selectRow(row)
            self.table.blockSignals(False)
            self._handle_selection_changed()
        else:
            self.note_edit.clear()
            self._selected_index = None
            self.note_edit.setEnabled(False)
        self.open_button.setEnabled(bool(self._on_open and self._infos))

        # Adjust column widths to fit content and window
        self._adjust_column_widths()

    def _open_selected(self) -> None:
        if not self._on_open or self._selected_index is None or self._selected_index >= len(self._infos):
            return
        info = self._infos[self._selected_index]
        log_debug(f"Opening: name={info.name}, path={info.path}, is_collection={info.is_collection}", "WORKSPACE")
        self._on_open(info)

    def _workspace_totals(self) -> WorkspaceDatasetInfo:
        """Aggregate all dataset stats into the workspace total (DatasetStats.combine)."""
        leaves = [info for info in self._infos if not info.is_collection]

        from backend.services.stats_manager import DatasetStats
        total_stats = DatasetStats.combine(info.stats for info in leaves)
        labels_total = sum(info.labels_total for info in leaves)

        return WorkspaceDatasetInfo(
            name="Workspace total",
            path=self.workspace_dir,
            note="",
            stats=total_stats,
            labels_total=labels_total,
        )