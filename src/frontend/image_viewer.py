"""Main Qt window for browsing multispectral datasets while orchestrating overlays, calibration,
label workflows, duplicate scans, and cache management.

Routes user actions into background services and keeps UI state, progress, and dataset sessions in sync.
"""

import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

from PyQt6.QtCore import QEventLoop, QRunnable, Qt, QTimer
from PyQt6.QtGui import (QAction, QActionGroup, QColor, QIcon, QKeySequence,
                         QPixmap, QShortcut)
from PyQt6.QtWidgets import (QApplication, QCheckBox, QDialog, QDialogButtonBox,
                             QFileDialog, QHBoxLayout, QInputDialog, QLabel,
                             QMainWindow, QMenu, QMessageBox, QStyle, QVBoxLayout)
from tqdm import tqdm

# Backend services
from backend.services.calibration.calibration_controller import CalibrationController
from backend.services.calibration.calibration_debugger import CalibrationDebugger
from backend.services.calibration.calibration_entries import OUTLIER_CHANNELS, chessboard_search_targets
from backend.services.calibration.calibration_extrinsic_solver import CalibrationExtrinsicSolver
from backend.services.calibration.calibration_queue import DeferredCalibrationQueue
from backend.services.calibration.calibration_resolver import (SQUARE_SIZE_FROM_APP, CalibrationReadError,
                                                               CalibrationSource, SolveSquareSize,
                                                               effective_square_size_mm, square_size_for_solve)
from backend.services.calibration.calibration_solver import CalibrationSolver
from backend.services.calibration.calibration_store import (RESULT_FILE_PATH, RESULT_LEFT_OUT, RESULT_SKIPPED,
                                                            apply_saved_solve)
from backend.services.calibration.calibration_views import (MIN_VIEWS, AdmittedViews, describe_left_out,
                                                            intrinsic_views, select_pairs, select_views,
                                                            shortfall, stereo_pairs)
from backend.services.calibration.outlier_rejection import channel_thresholds, row_errors
from backend.services.overlays import OverlayPrefetcher, OverlayWorkflow
from backend.services.signatures import SignatureController, SignatureScanManager
from backend.dataset_layout import (classify_path, discover_workspace, is_collection_dir, is_reserved_dataset_dir,
                                    reserved_name_reason)
from backend.services.cache_flush_coordinator import CacheFlushCoordinator
from backend.services.cache_service import SAVE_CONFLICT, CachePersistPayload, SaveOutcome, not_saving
from backend.services.cache_writer import (CacheFlushNotifier,
                                           CacheFlushRunnable,
                                           write_cache_payload)
from frontend.services.calibration_workflow import CalibrationWorkflow
from frontend.services.dataset_actions import DatasetActions
from frontend.services.labelling_workflow import LabellingWorkflow
from backend.services.dataset_handler import DatasetHandler
from backend.services import dataset_lock
from backend.services.dataset_lock import (DatasetInUseError, DatasetLocks,
                                           LockState, LockUnavailableError)
from backend.services.dataset_session import (DatasetSession, same_folder,
                                              write_datasets)
from frontend.services.filter_controller import FilterController
from backend.services.filter_modes import (FILTER_ACTION_NAMES, FILTER_ALL,
                                           FILTER_MESSAGE_LABELS,
                                           FILTER_STATUS_TITLES)
from backend.services.handler_registry import get_handler_registry
from backend.services.labels import LabelService
from frontend.services.marking_controller import (RERUN_DETECTION_SHORTCUT,
                                                  MarkingController)
from frontend.services.operation_guard import OperationGuard
from backend.services.navigation_controller import NavigationController, index_after_change
from backend.services.overlay_orchestrator import OverlayOrchestrator
from backend.services.pattern_sweep import PatternSweepRunnable
from backend.services.progress_tracker import ProgressTracker
from backend.services.quality.quality_controller import QualityController
from backend.services.quality.quality_scan_manager import QualityScanManager
from backend.services.stereo_alignment_export import (PARALLAX_SOURCE_AUTO, PARALLAX_SOURCE_GUI_FINETUNED,
                                                      export_stereo_alignment)
from backend.services.thread_pool_manager import get_thread_pool_manager
from backend.services.view_state_controller import ViewStateController
from backend.services.workspace_cache_coordinator import get_cache_coordinator
from backend.services.workspace_config import get_workspace_config_service
from backend.services.workspace_scan import WorkspaceScanRunnable
from backend.utils.duplicates import incomplete_sweep_message
from backend.utils.table_writer import (format_outliers_table,
                                        write_table_to_log)
from common.log_utils import (is_debug_enabled, log_debug, log_error, log_info, log_perf,
                              log_warning)
from common.provenance import ORIGIN_MANUAL, stamp, sweep_origin
from common.reasons import (REASON_BLURRY, REASON_DUPLICATE, REASON_KEY_MAP,
                            REASON_MISSING_PAIR, REASON_MOTION, REASON_PATTERN,
                            REASON_SHORTCUTS, REASON_SYNC)
from config import get_config
# Frontend services (Qt-dependent)
from frontend.services import (CancelController, ProgressQueueManager,
                               UiStateHelper)
from frontend.services.ui_event_handler import UIEventHandler
from frontend.ui_mainwindow import Ui_MainWindow
from frontend.utils.ui_guards import require_dataset, require_images
from common.ui_messages import (BUTTON_OPEN_WHEN_FREE, BUTTON_RELOAD_LATER,
                                BUTTON_RELOAD_NOW, BUTTON_TAKE_OVER,
                                HOLDER_STARTING_UP, TITLE_CACHE_UNREADABLE, TITLE_DATASET_INCOMPLETE,
                                TITLE_DATASET_CHANGED_ON_DISK, TITLE_NOT_SAVED,
                                TITLE_NOT_SAVING, TITLE_NOT_SAVING_UNREADABLE,
                                MSG_ALL_PAIRS_TRASHED, MSG_OPEN_AFTER_DELETE_JOB, MSG_PAIR_BEING_MOVED,
                                MSG_UNTAG_IS_RESET,
                                MSG_WORKSPACE_WRITE_DEFERRED,
                                MSG_WORKSPACE_WRITE_RUNNING, OP_DATASET_UNTAG, OP_WORKSPACE_DELETE,
                                OP_WORKSPACE_SWEEP,
                                OP_WORKSPACE_RESTORE, OP_WORKSPACE_UNTAG, STATUS_NO_IMAGES,
                                calibration_source_name, calibration_source_text,
                                dataset_display_name,
                                intrinsic_solve_inherited_warning,
                                dataset_in_use_message,
                                cache_unreadable_message, incomplete_dataset_message,
                                disk_conflict_message,
                                not_saved_on_close_message,
                                save_failed_message,
                                discard_changes_confirmation,
                                recovery_copies_message, recovery_copy_failed_message,
                                TITLE_SAVE_COPY,
                                foreign_lock_message,
                                lock_unavailable_message, moving_refused_message,
                                restored_pairs_message, take_over_confirmation,
                                waiting_for_dataset_message)
from frontend.widgets import style
from frontend.widgets.calibration_check_dialog import SQUARE_SIZE_ORIGIN, CalibrationCheckDialog
from frontend.widgets.calibration_outliers_dialog import \
    CalibrationOutliersDialog
from frontend.widgets.help_dialog import AboutDialog, HelpDialog
from frontend.widgets.progress_panel import ProgressPanel
from frontend.widgets.stats_panel import StatsPanel
from frontend.widgets import unsaved_changes_dialog
from frontend.widgets.workspace_dialog import WorkspacePanel
from frontend.widgets.zoom_pan import ZoomPanView

# Load centralized configuration
config = get_config()


class _HeldDataset(NamedTuple):
    """Dataset or collection to reopen after a workspace operation, at the same image.

    locks keeps the open dataset locked while the viewer has closed it for the operation
    (DatasetSession.hold_locks); None for a dataset that was not open. bases is its image list
    when held: an image the operation moved to the trash reopens at the nearest one left.
    """
    path: Path
    is_collection: bool
    base: Optional[str]
    locks: Optional[DatasetLocks] = None
    bases: Tuple[str, ...] = ()
    # dataset folders held without their changes (_CloseCheck.not_saved): their files on disk
    # are not what the user saw, so the operation skips them (write_datasets' changes_not_saved)
    not_saved: Tuple[Path, ...] = ()


class _CloseCheck(NamedTuple):
    """What ImageViewer._save_before_closing decided: whether the open dataset may close, and
    the cache files it closes without their changes (copied elsewhere or discarded)."""
    proceed: bool
    not_saved: Tuple[Path, ...] = ()


class _LockedOpen(NamedTuple):
    """A dataset or collection to open once the other processes holding it release it."""
    path: Path
    is_collection: bool
    held: List[Path]  # the folders that were in use


def _paths_overlap(first: Path, second: Path) -> bool:
    """True if one folder is the other or lies inside it."""
    first, second = Path(first).resolve(), Path(second).resolve()
    return first == second or first.is_relative_to(second) or second.is_relative_to(first)


# Jobs the user starts on the open dataset (progress tasks): the viewer does not switch
# datasets under them by itself (ImageViewer._busy_with_open_dataset). The duplicate sweep is
# not listed: it also starts by itself on load, so only a forced one counts (checked there).
_DATASET_JOB_TASKS = (
    config.progress_task_quality,
    config.progress_task_patterns,
    config.progress_task_solver,
    config.progress_task_extrinsic,
)


def _solve_notes(payload: Dict[str, Any]) -> str:
    """What a solve's status message adds after "saved": channels not solved, views left out."""
    notes = [f"{channel.upper()} not solved: {why} (its previous calibration is kept)"
             for channel, why in (payload.get(RESULT_SKIPPED) or {}).items()]
    notes += [f"{channel.upper()}: {text}" for channel, text in (payload.get(RESULT_LEFT_OUT) or {}).items()]
    return "".join(f". {note}" for note in notes)


def _left_out_lines(views: Dict[str, AdmittedViews], pattern_size: Tuple[int, int]) -> str:
    """The views each channel leaves out, one line per channel ('' when none)."""
    lines = []
    for channel, admitted in views.items():
        text = describe_left_out(admitted.left_out, pattern_size=pattern_size,
                                 image_size=admitted.image_sizes.get(channel))
        if text:
            lines.append(f"{channel.upper()}: {text}.")
    return "\n".join(lines)


def _release_held(held: Optional[_HeldDataset]) -> None:
    if held is not None and held.locks is not None:
        held.locks.release()


class ImageViewer(QMainWindow):
    def __init__(self) -> None:

        super().__init__()

        # The dataset locks this process takes name the viewer (also when a script drives it).
        dataset_lock.set_process_holder("gui", "viewer")

        # Initialize dialog references early to avoid AttributeError in callbacks
        self._outlier_dialog = None

        t0 = time.perf_counter()
        self._init_ui()
        log_perf(f"_init_ui {time.perf_counter() - t0:.3f}s")

        t0 = time.perf_counter()
        self._init_session_and_preferences()
        log_perf(f"_init_session_and_preferences {time.perf_counter() - t0:.3f}s")

        t0 = time.perf_counter()
        self._init_controllers()
        log_perf(f"_init_controllers {time.perf_counter() - t0:.3f}s")

        t0 = time.perf_counter()
        self._init_background_services()
        log_perf(f"_init_background_services {time.perf_counter() - t0:.3f}s")

        t0 = time.perf_counter()
        self._init_ui_components()
        log_perf(f"_init_ui_components {time.perf_counter() - t0:.3f}s")

        t0 = time.perf_counter()
        self._init_calibration_pipeline()
        log_perf(f"_init_calibration_pipeline {time.perf_counter() - t0:.3f}s")

        t0 = time.perf_counter()
        self._finalize_initialization()
        log_perf(f"_finalize_initialization {time.perf_counter() - t0:.3f}s")

    def _safe_status_message(self, msg: str, duration: int = 0) -> None:
        """Safely show a status message, handling None status bar."""
        status = self.statusBar()
        if status is not None:
            status.showMessage(msg, duration)
        else:
            log_warning(f"Status bar not available to show message: {msg}", "UI")

    def _safe_standard_icon(self, icon_type: QStyle.StandardPixmap) -> Optional[QIcon]:
        """Safely get standard icon, handling None style."""
        style = self.style()
        if style is not None:
            return style.standardIcon(icon_type)
        return None

    # ============================================================================
    # INITIALIZATION SECTIONS
    # ============================================================================

    def _init_ui(self) -> None:
        """Initialize UI and apply styling."""
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)

        for btn in (
            getattr(self.ui, "btn_prev", None),
            getattr(self.ui, "btn_next", None),
            getattr(self.ui, "btn_delete_marked", None),
        ):
            if btn:
                btn.setStyleSheet(style.scoped_button_style(btn.objectName()))

        self.progress_panel: Optional[ProgressPanel] = None
        self._setup_progress_panel()

        self._status_path_label = QLabel()
        self._status_path_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self._status_path_label.setStyleSheet("color: palette(mid); padding: 0 6px;")
        # Where the open dataset's calibration comes from, when it is not its own (or is broken).
        self._status_calibration_label = QLabel()
        self._status_calibration_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        status = self.statusBar()
        if status is not None:
            status.addPermanentWidget(self._status_calibration_label)
            status.addPermanentWidget(self._status_path_label)

    def _init_session_and_preferences(self) -> None:
        """Initialize session, state, and load user preferences."""

        t = time.perf_counter()
        self.session = DatasetSession(app_cache=True)
        self.state = self.session.state
        log_perf(f"DatasetSession init {time.perf_counter() - t:.3f}s")

        t = time.perf_counter()
        preferences = self.session.cache_service.get_preferences()
        log_perf(f"get_preferences {time.perf_counter() - t:.3f}s")

        # Get thread pool limits
        pool_manager = get_thread_pool_manager()
        self._worker_limits = pool_manager.limits

        self.workspace_dir = preferences.get("workspace_dir") or str(config.default_dataset_dir)
        # False on first launch (or if the saved workspace is gone): the Workspace tab then shows
        # the start screen, and workspace actions ask to open one instead of using a fallback folder.
        self._workspace_chosen = bool(preferences.get("workspace_dir")) and Path(self.workspace_dir).is_dir()
        self._workspace_counts: Tuple[int, int] = (0, 0)

        # Validate workspace exists - if not, just use home directory as fallback
        workspace_path = Path(self.workspace_dir)
        if not workspace_path.exists():
            log_warning(f"Configured workspace does not exist: {self.workspace_dir}", "VIEWER")
            # Use home directory as fallback
            fallback = Path.home()
            log_info(f"Using fallback workspace: {fallback}", "VIEWER")
            self.workspace_dir = str(fallback)
            workspace_path = fallback

        try:
            get_cache_coordinator().set_workspace(workspace_path)
        except Exception as exc:  # noqa: BLE001
            log_warning(f"Failed to set workspace on cache coordinator: {exc}", "VIEWER")

        # The session resolves calibration against the workspace and keeps it out of the recents
        self.session.set_workspace_root(Path(self.workspace_dir))

        # Initialize workspace config service
        get_workspace_config_service().set_workspace(Path(self.workspace_dir))

        t = time.perf_counter()
        self.dataset_actions = DatasetActions(self, str(config.default_dataset_dir))
        log_debug(f"DatasetActions init {time.perf_counter() - t:.3f}s", "PERF")

        t = time.perf_counter()
        self.recent_menu: Optional[QMenu] = None
        self._retitle_actions_for_collections()
        self._setup_recent_menu()
        self._update_workspace_label()
        log_debug(f"workspace setup {time.perf_counter() - t:.3f}s", "PERF")

        pref_mode = preferences.get("filter_mode")
        self._initial_filter_mode = FILTER_ALL
        if isinstance(pref_mode, str) and pref_mode in FILTER_ACTION_NAMES:
            self._initial_filter_mode = pref_mode

        self._view_prefs = {
            "show_labels": bool(preferences.get("show_labels", False)),
            "show_projected_labels": bool(preferences.get("show_projected_labels", True)),
            "show_overlays": bool(preferences.get("show_overlays", True)),  # Default: show info overlays
            "grid_mode": preferences.get("grid_mode") or "thirds",  # Default to thirds
            "view_rectified": bool(preferences.get("view_rectified", False)),
        }

        # Stereo alignment mode: "disabled", "full", "fov_focus", "max_overlap"
        saved_align_mode = preferences.get("align_mode", "")
        valid_align_modes = ("disabled", "full", "fov_focus", "max_overlap")
        self._align_mode = saved_align_mode if saved_align_mode in valid_align_modes else "disabled"

        # Parallax fine-tuning (Shift+WASD): visible pixels on top of the plane at the reference depth
        self._parallax_offset_h: float = float(preferences.get("parallax_offset_h", 0.0))
        self._parallax_offset_v: float = float(preferences.get("parallax_offset_v", 0.0))
        self._apply_parallax_correction: bool = bool(
            preferences.get("apply_parallax_correction", True)
        )

    def _init_controllers(self) -> None:
        """Initialize state management controllers (view, filter, navigation, calibration)."""
        self.view_state = ViewStateController(
            session=self.session,
            parent=self,
            invalidate_overlay_cache=self.invalidate_overlay_cache,
            load_current=self.load_current,
            has_calibration_data=self._has_calibration_data,
            persist_preferences=self._persist_preferences,
        )
        self.view_state.statusMessage.connect(self._safe_status_message)
        self.view_state.load_preferences(**self._view_prefs)

        self.filter_controller = FilterController(
            session=self.session,
            state=self.state,
            ui=self.ui,
            on_filter_changed=self._on_filter_changed,
            parent=self,
        )
        self.filter_controller.filter_mode = self._initial_filter_mode
        self.filter_controller.filterModeChanged.connect(self._on_filter_mode_changed)

        self.navigation = NavigationController(
            session=self.session,
            get_filter_mode=lambda: self.filter_controller.filter_mode,
            filter_accepts=lambda base: self.filter_controller.filter_accepts_base(base) if base else False,
            parent=self,
        )
        # Debounced navigation: rapid key-repeat only updates the index;
        # the expensive load_current runs once the user stops pressing.
        self._nav_debounce_timer = QTimer(self)
        self._nav_debounce_timer.setSingleShot(True)
        self._nav_debounce_timer.setInterval(80)  # ms
        self._nav_debounce_timer.timeout.connect(self.load_current)
        self.navigation.indexChanged.connect(self._schedule_deferred_load)
        self.navigation.navigationBlocked.connect(lambda msg: self._safe_status_message(msg, 3000))

        self.event_handler = UIEventHandler(self)
        self._filter_group: Optional[QActionGroup] = None

    def _init_background_services(self) -> None:
        """Initialize background services: thread pools, progress tracking, queues, and managers."""
        # The one data operation (delete, move, restore, reset) at a time, for the viewer, its
        # menus and the workspace panel alike (OperationGuard).
        self.operation_guard = OperationGuard(self, save_check=self._refuse_moving)
        # A dataset or collection asked for while "Delete by reason" runs: opened when it ends.
        self._open_after_delete: Optional[Tuple[Path, bool]] = None
        # The unreadable cache files already said when the open dataset was opened (file ->
        # why): reading it again says only what is new (_warn_unreadable_cache).
        self._unreadable_warned: Dict[Path, str] = {}
        # Datasets told to be incomplete when opened (_warn_incomplete_dataset) -> their problems
        self._incomplete_warned: Dict[Path, Tuple[str, ...]] = {}
        self.progress_tracker = ProgressTracker(self._handle_progress_snapshot)
        self.cancel_controller = CancelController()
        self.queue_manager = ProgressQueueManager(self.progress_tracker, self.cancel_controller)
        self._background_jobs: List[QRunnable] = []
        self._is_closing = False

        self.pool_manager = get_thread_pool_manager()
        self.thread_pool = self.pool_manager.global_pool()
        self.calibration_thread_pool = self.pool_manager.calibration_pool()

        self.signature_controller = SignatureController(
            self.thread_pool,
            max_concurrent=self._worker_limits.signature_scan_inflight,
        )
        self.signature_manager = SignatureScanManager(
            parent=self,
            session=self.session,
            controller=self.signature_controller,
            progress_tracker=self.progress_tracker,
            cancel_controller=self.cancel_controller,
            task_id=config.progress_task_signatures,
            max_inflight=self._worker_limits.signature_scan_inflight,
            timer_interval_ms=config.signature_scan_timer_interval_ms,
            on_cancel_state=self._update_cancel_button,
        )

        self.quality_controller = QualityController(self.thread_pool)
        self.quality_manager = QualityScanManager(
            parent=self,
            session=self.session,
            controller=self.quality_controller,
            progress_tracker=self.progress_tracker,
            cancel_controller=self.cancel_controller,
            task_id=config.progress_task_quality,
            max_inflight=self._worker_limits.quality_scan_inflight,
            timer_interval_ms=config.signature_scan_timer_interval_ms,
            on_cancel_state=self._update_cancel_button,
        )
        self.quality_manager.finished.connect(self._handle_quality_finished)
        self.quality_manager.sweepFailed.connect(self._handle_sweep_failed)
        self._reset_queue_progress_state()

        self.cache_timer = QTimer(self)
        self.cache_timer.setInterval(config.cache_flush_timer_interval_ms)
        self.cache_timer.setSingleShot(True)
        self.cache_timer.timeout.connect(self._flush_cache)
        # Background workspace operations in progress, the folders they change, and the
        # dataset or collection to open when the last one ends.
        self._workspace_write_count = 0
        self._workspace_write_targets: List[Path] = []
        self._workspace_reopen: Optional[_HeldDataset] = None
        # A dataset to open once other processes release it ("Open when it is free").
        self._locked_open: Optional[_LockedOpen] = None
        self._locked_open_timer = QTimer(self)
        self._locked_open_timer.setInterval(config.dataset_lock_poll_interval_ms)
        self._locked_open_timer.timeout.connect(self._retry_locked_open)
        self._save_status_handler: Optional[DatasetHandler] = None  # linked to the status bar
        self._cache_flush_coordinator = CacheFlushCoordinator()
        self._cache_flush_notifier = CacheFlushNotifier(self)
        # Conflicts reported in this event-loop turn -> one dialog (_ask_reload_after_conflicts).
        self._pending_conflicts: Dict[Path, Optional[Path]] = {}
        self._cache_flush_notifier.finished.connect(self._handle_cache_flush_finished)
        self._cache_flush_notifier.conflict.connect(self._handle_disk_conflict)

        self.overlay_workflow = OverlayWorkflow(config.overlay_cache_limit)
        self.overlay_prefetcher = OverlayPrefetcher(
            self,
            config.overlay_prefetch_radius,
            config.overlay_prefetch_delay_ms,
            self._ensure_overlay_cached,
            lambda base: self.overlay_workflow.is_cached(base),
        )
        self.overlay_orchestrator = OverlayOrchestrator(
            self.overlay_workflow,
            self.overlay_prefetcher,
            self.session,
            self.state,
            get_label_boxes=self._read_label_boxes,
            get_label_signature=lambda base, channel: self.label_service.overlay_signature(base, channel),
            get_label_notice=lambda base, channel: self.labelling_workflow.outdated_notice(base, channel),
            get_error_thresholds=self._calibration_error_thresholds,
            is_view_rectified=lambda: self.view_state.view_rectified,
            parent=self,
        )

        self.calibration_queue = DeferredCalibrationQueue(
            parent=self,
            interval_ms=config.calibration_queue_interval_ms,
            validator=lambda base: self.session.image_source is not None and self.state.is_calibration_marked(base),
            scheduler=lambda base, force: self.calibration_workflow.schedule_calibration_job(base, force=force, priority=True),
        )

    def _init_ui_components(self) -> None:
        """Initialize UI components: views, panels, and controllers."""
        self.lwir_view = ZoomPanView(self)
        self.vis_view = ZoomPanView(self)
        self.stats_panel = StatsPanel()
        self.ui_helper = UiStateHelper(self.ui, self.stats_panel, self.session, self.state)

        self.marking_controller = MarkingController(
            parent=self,
            state=self.state,
            dataset_actions=self.dataset_actions,
            get_current_base=self._current_base,
            has_images=self.session.has_images,
            prev_image=self.prev_image,
            next_image=self.next_image,
            invalidate_overlay_cache=self.invalidate_overlay_cache,
            load_image_pair=self.load_image_pair,
            update_stats=self._update_stats_panel,
            update_delete_button=self._update_delete_button,
            mark_cache_dirty=self._mark_cache_dirty,
            status_message=self._safe_status_message,
            schedule_calibration_job=lambda base, force=False: self.calibration_workflow.schedule_calibration_job(
                base,
                force=force,
                priority=True,
            ),
            reconcile_filter_state=lambda: self.filter_controller.reconcile_filter_state(show_warning=True),
            calibration_shortcut=config.calibration_toggle_shortcut,
            get_image_path=lambda base, channel: str(p) if (p := self.session.get_image_path(base, channel)) else None,
            enter_labelling_mode=lambda: self.labelling_workflow.toggle_manual_label_mode(True),
            enter_auto_labelling_mode=lambda: self.labelling_workflow.toggle_auto_label_mode(True),
        )

        self._setup_calibration_outlier_action()

        self.label_service = LabelService()  # one per session; open() on each dataset/collection load
        self.labelling_workflow = LabellingWorkflow(
            session=self.session,
            label_service=self.label_service,
            ui=self.ui,
            lwir_view=self.lwir_view,
            vis_view=self.vis_view,
            view_state=self.view_state,
            overlay_orchestrator=self.overlay_orchestrator,
            progress_tracker=self.progress_tracker,
            cancel_controller=self.cancel_controller,
            thread_pool=self.thread_pool,
            parent=self,
            invalidate_overlay_cache=self.invalidate_overlay_cache,
            load_current=self.load_current,
            load_image_pair=self.load_image_pair,
            get_current_base=self._current_base,
            get_workspace_dir=lambda: self.workspace_dir,
            get_workspace_root=self._workspace_root,
            persist_preferences=self._persist_preferences,
            sync_action_states=self._sync_action_states,
            on_cancel_state=self._update_cancel_button,
        )
        self.labelling_workflow.statusMessage.connect(self._safe_status_message)

    def _init_calibration_pipeline(self) -> None:
        """Initialize calibration pipeline: debugger, controllers, solvers, and workflow."""
        self.calibration_debugger = CalibrationDebugger(self.session, config.chessboard_size)

        self.calibration_controller = CalibrationController(
            self.session,
            config.chessboard_size,
            self.calibration_thread_pool,
            max_workers=self._worker_limits.calibration_detect,
        )

        self.calibration_workflow = CalibrationWorkflow(
            session=self.session,
            state=self.state,
            calibration_debugger=self.calibration_debugger,
            calibration_controller=self.calibration_controller,
            parent=self,
            invalidate_overlay_cache=self.invalidate_overlay_cache,
            load_image_pair=self.load_image_pair,
            get_current_base=self._current_base,
            update_stats_panel=self._update_stats_panel,
            mark_cache_dirty=self._mark_cache_dirty,
        )
        self.calibration_workflow.statusMessage.connect(self._safe_status_message)
        self.calibration_workflow.calibrationDetectionCompleted.connect(self._handle_calibration_detection_completed)
        self.calibration_workflow.calibrationDetectionError.connect(self._handle_calibration_detection_error)
        self.calibration_controller.calibrationReady.connect(self.calibration_workflow.handle_calibration_ready)
        self.calibration_controller.calibrationChannelErrors.connect(
            self.calibration_workflow.handle_calibration_channel_errors
        )
        self.calibration_controller.calibrationFailed.connect(self.calibration_workflow.handle_calibration_failed)
        self.calibration_controller.activityChanged.connect(self._handle_calibration_activity_changed)

        # Auto-search calibration progress tracking variables
        self._calib_search_task_id: Optional[str] = None
        self._calib_search_total: int = 0
        # The search's bases still to complete: each counts once, even when a base already
        # being detected when the search started completes again with its forced re-run.
        self._calib_search_pending: Set[str] = set()
        self._calib_search_found: int = 0
        self._calib_search_errors: Set[str] = set()
        self._calib_search_tqdm: Optional[tqdm] = None

        self.calibration_solver = CalibrationSolver(
            self.session,
            config.chessboard_size,
            self.thread_pool,
        )
        self._solve_progress: Dict[str, str] = {}
        self.calibration_solver.calibrationSolved.connect(self._handle_calibration_solved)
        self.calibration_solver.calibrationFailed.connect(self._handle_calibration_solver_failed)
        self.calibration_solver.calibrationProgress.connect(self._on_calibration_progress)

        self.calibration_extrinsic_solver = CalibrationExtrinsicSolver(
            self.session,
            config.chessboard_size,
            self.thread_pool,
        )
        self.calibration_extrinsic_solver.extrinsicSolved.connect(self._handle_extrinsic_solved)
        self.calibration_extrinsic_solver.extrinsicFailed.connect(self._handle_extrinsic_failed)
        self.calibration_extrinsic_solver.extrinsicProgress.connect(self._on_extrinsic_progress)

        self.signature_manager.signatureReady.connect(self._handle_signature_ready)
        self.signature_manager.signatureFailed.connect(self._handle_signature_failed)
        self.signature_manager.sweepCompleted.connect(self._handle_signature_sweep_completed)
        self.signature_manager.sweepFailed.connect(self._handle_sweep_failed)

    def _finalize_initialization(self) -> None:
        """Complete initialization: setup UI, connect signals, load initial state."""
        self._setup_image_views()
        self._setup_stats_panel()
        self.filter_controller.setup_filter_actions()
        self._sync_action_states()
        self._setup_workspace_menu()
        self._setup_fullscreen_toggle()
        self._mount_workspace_panel()
        self.connect_signals()
        self._register_shortcuts()
        self._show_empty_state()

        if hasattr(self.ui, "tab_widget") and self.ui.tab_widget.count() >= 1:
            self.ui.tab_widget.setCurrentIndex(0)
            self._update_workspace_title()

        try:
            self._auto_load_last_dataset()
        except Exception as e:
            log_warning(f"Failed to auto-load last dataset: {e}", "VIEWER")
            self._show_empty_state()
        self._update_cancel_button()

    # ============================================================================\n    # UI SETUP & CONFIGURATION\n    # ============================================================================

    def _sync_action_states(self) -> None:
        # Use flag to prevent recursion when syncing
        if getattr(self, "_syncing_actions", False):
            return
        self._syncing_actions = True

        try:
            # Sync boolean toggle actions
            toggles = [
                (getattr(self.ui, "action_toggle_rectified", None), self.view_state.view_rectified),
                (getattr(self.ui, "action_show_labels", None), self.view_state.show_labels),
                (getattr(self.ui, "action_show_projected_labels", None), self.view_state.show_projected_labels),
                (getattr(self.ui, "action_show_covered_suggestions", None), self.label_service.show_covered),
                (getattr(self.ui, "action_show_overlays", None), self.view_state.show_overlays),
                (getattr(self.ui, "action_apply_parallax", None), self._apply_parallax_correction),
                (getattr(self.ui, "action_label_manual_mode", None), self.labelling_workflow.manual_label_mode),
                (getattr(self.ui, "action_label_auto_mode", None), self.labelling_workflow.auto_label_active),
                (getattr(self.ui, "action_label_propagate_attrs", None),
                 self.labelling_workflow.attr_propagation_enabled),
            ]
            for action, state in toggles:
                if not action:
                    continue
                action.blockSignals(True)
                action.setChecked(state)
                action.blockSignals(False)

            # Sync grid action group - trigger the correct action without blocking
            grid_mode = self.view_state.grid_mode
            grid_actions = {
                "off": getattr(self.ui, "action_grid_off", None),
                "thirds": getattr(self.ui, "action_grid_thirds", None),
                "detailed": getattr(self.ui, "action_grid_detailed", None),
            }
            target_grid = grid_actions.get(grid_mode)
            if target_grid and not target_grid.isChecked():
                target_grid.setChecked(True)  # QActionGroup will uncheck others

            # Sync alignment action group
            align_actions = {
                "disabled": getattr(self.ui, "action_align_disabled", None),
                "full": getattr(self.ui, "action_align_full", None),
                "fov_focus": getattr(self.ui, "action_align_fov_focus", None),
                "max_overlap": getattr(self.ui, "action_align_max_overlap", None),
            }
            align_mode = getattr(self, "_align_mode", "disabled")
            target_align = align_actions.get(align_mode)
            if target_align and not target_align.isChecked():
                target_align.setChecked(True)  # QActionGroup will uncheck others

            self.filter_controller.update_filter_checks()
        finally:
            self._syncing_actions = False

    def _register_shortcuts(self) -> None:
        """Register keyboard shortcuts via UIEventHandler."""
        self.event_handler.register_navigation_shortcuts(
            prev_handler=self.prev_image,
            next_handler=self.next_image,
        )
        self.event_handler.register_marking_shortcuts(
            toggle_mark=self.toggle_mark_current,
            toggle_calibration=self.toggle_calibration_current,
            calibration_sequence=config.calibration_toggle_shortcut,
            reason_shortcuts=REASON_SHORTCUTS,
            reason_handler=self.marking_controller.handle_reason_shortcut,
            rerun_detection_sequence=RERUN_DETECTION_SHORTCUT,
            rerun_detection=self.marking_controller.rerun_calibration_detection_current,
        )

    def connect_signals(self) -> None:
        if hasattr(self.ui, "btn_prev_fast"):
            self.ui.btn_prev_fast.clicked.connect(lambda: self.prev_image(step=5))
        if hasattr(self.ui, "btn_prev"):
            self.ui.btn_prev.clicked.connect(lambda: self.prev_image())
        if hasattr(self.ui, "btn_goto"):
            self.ui.btn_goto.clicked.connect(self._handle_goto_image)
        if hasattr(self.ui, "btn_next"):
            self.ui.btn_next.clicked.connect(lambda: self.next_image())
        if hasattr(self.ui, "btn_next_fast"):
            self.ui.btn_next_fast.clicked.connect(lambda: self.next_image(step=5))

        # Window-level shortcuts (bypass QScrollArea key grab)
        QShortcut(QKeySequence("Shift+Left"), self).activated.connect(
            lambda: self.prev_image(step=5))
        QShortcut(QKeySequence("Shift+Right"), self).activated.connect(
            lambda: self.next_image(step=5))
        QShortcut(QKeySequence("Ctrl+G"), self).activated.connect(
            self._handle_goto_image)

        if hasattr(self.ui, "btn_delete_marked"):
            self.ui.btn_delete_marked.clicked.connect(self.delete_marked_images)
        if hasattr(self.ui, "action_load_dataset"):
            self.ui.action_load_dataset.triggered.connect(self._handle_check_datasets)
        if hasattr(self.ui, "action_set_workspace"):
            self.ui.action_set_workspace.triggered.connect(self._handle_set_workspace)
        if hasattr(self.ui, "action_check_datasets"):
            self.ui.action_check_datasets.triggered.connect(self._handle_check_datasets)
        if hasattr(self.ui, "action_save_status"):
            self.ui.action_save_status.triggered.connect(self._handle_save_status_action)
        if hasattr(self.ui, "action_run_duplicate_scan"):
            self.ui.action_run_duplicate_scan.triggered.connect(self._handle_run_duplicate_scan_action)
        if hasattr(self.ui, "action_delete_selected"):
            self.ui.action_delete_selected.triggered.connect(self.delete_marked_images)
        if hasattr(self.ui, "action_delete_blurry"):
            self.ui.action_delete_blurry.triggered.connect(lambda: self.dataset_actions.delete_by_reason(REASON_BLURRY))
        if hasattr(self.ui, "action_delete_motion"):
            self.ui.action_delete_motion.triggered.connect(lambda: self.dataset_actions.delete_by_reason(REASON_MOTION))
        if hasattr(self.ui, "action_delete_sync"):
            self.ui.action_delete_sync.triggered.connect(lambda: self.dataset_actions.delete_by_reason(REASON_SYNC))
        if hasattr(self.ui, "action_delete_duplicates"):
            self.ui.action_delete_duplicates.triggered.connect(lambda: self.dataset_actions.delete_by_reason(REASON_DUPLICATE))
        if hasattr(self.ui, "action_delete_missing_pair"):
            self.ui.action_delete_missing_pair.triggered.connect(lambda: self.dataset_actions.delete_by_reason(REASON_MISSING_PAIR))
        if hasattr(self.ui, "action_delete_pattern"):
            self.ui.action_delete_pattern.triggered.connect(lambda: self.dataset_actions.delete_by_reason(REASON_PATTERN))

        # Untag actions
        if hasattr(self.ui, "action_untag_all"):
            self.ui.action_untag_all.triggered.connect(lambda: self._untag_by_reason(None, "all"))
        if hasattr(self.ui, "action_untag_blurry"):
            self.ui.action_untag_blurry.triggered.connect(lambda: self._untag_by_reason(REASON_BLURRY, "blurry"))
        if hasattr(self.ui, "action_untag_motion"):
            self.ui.action_untag_motion.triggered.connect(lambda: self._untag_by_reason(REASON_MOTION, "motion"))
        if hasattr(self.ui, "action_untag_sync"):
            self.ui.action_untag_sync.triggered.connect(lambda: self._untag_by_reason(REASON_SYNC, "sync"))
        if hasattr(self.ui, "action_untag_missing"):
            self.ui.action_untag_missing.triggered.connect(lambda: self._untag_by_reason(REASON_MISSING_PAIR, "missing-pair"))
        if hasattr(self.ui, "action_untag_duplicates"):
            self.ui.action_untag_duplicates.triggered.connect(lambda: self._untag_by_reason(REASON_DUPLICATE, "duplicate"))
        if hasattr(self.ui, "action_untag_pattern"):
            self.ui.action_untag_pattern.triggered.connect(lambda: self._untag_by_reason(REASON_PATTERN, "pattern-match"))

        # Restore actions
        if hasattr(self.ui, "action_restore_all"):
            self.ui.action_restore_all.triggered.connect(self.restore_images)
        if hasattr(self.ui, "action_restore_blurry"):
            self.ui.action_restore_blurry.triggered.connect(lambda: self._restore_by_reason(REASON_BLURRY, "blurry"))
        if hasattr(self.ui, "action_restore_motion"):
            self.ui.action_restore_motion.triggered.connect(lambda: self._restore_by_reason(REASON_MOTION, "motion"))
        if hasattr(self.ui, "action_restore_sync"):
            self.ui.action_restore_sync.triggered.connect(lambda: self._restore_by_reason(REASON_SYNC, "sync"))
        if hasattr(self.ui, "action_restore_missing"):
            self.ui.action_restore_missing.triggered.connect(lambda: self._restore_by_reason(REASON_MISSING_PAIR, "missing-pair"))
        if hasattr(self.ui, "action_restore_duplicates"):
            self.ui.action_restore_duplicates.triggered.connect(lambda: self._restore_by_reason(REASON_DUPLICATE, "duplicate"))
        if hasattr(self.ui, "action_restore_pattern"):
            self.ui.action_restore_pattern.triggered.connect(lambda: self._restore_by_reason(REASON_PATTERN, "pattern-match"))

        if hasattr(self.ui, "action_run_quality_scan"):
            self.ui.action_run_quality_scan.triggered.connect(self._handle_run_quality_scan)
        if hasattr(self.ui, "action_run_pattern_scan"):
            self.ui.action_run_pattern_scan.triggered.connect(self._handle_run_pattern_scan_action)
        if hasattr(self.ui, "action_restore_images"):
            self.ui.action_restore_images.triggered.connect(self.restore_images)
        if hasattr(self.ui, "action_reset_dataset"):
            self.ui.action_reset_dataset.triggered.connect(self.dataset_actions.reset_dataset)
        if hasattr(self.ui, "action_import_calibration"):
            self.ui.action_import_calibration.triggered.connect(self.import_calibration_data)
        if hasattr(self.ui, "action_clear_empty_datasets"):
            self.ui.action_clear_empty_datasets.triggered.connect(self.clear_empty_datasets)
        if hasattr(self.ui, "action_toggle_rectified"):
            self.ui.action_toggle_rectified.toggled.connect(self._handle_rectified_toggle)

        # Grid submenu actions - use triggered (QActionGroup handles exclusivity)
        if hasattr(self.ui, "action_grid_off"):
            self.ui.action_grid_off.triggered.connect(lambda: self._set_grid_mode("off"))
        if hasattr(self.ui, "action_grid_thirds"):
            self.ui.action_grid_thirds.triggered.connect(lambda: self._set_grid_mode("thirds"))
        if hasattr(self.ui, "action_grid_detailed"):
            self.ui.action_grid_detailed.triggered.connect(lambda: self._set_grid_mode("detailed"))

        # Stereo alignment submenu actions - use triggered (QActionGroup handles exclusivity)
        if hasattr(self.ui, "action_align_disabled"):
            self.ui.action_align_disabled.triggered.connect(lambda: self._set_align_mode("disabled"))
        if hasattr(self.ui, "action_align_full"):
            self.ui.action_align_full.triggered.connect(lambda: self._set_align_mode("full"))
        if hasattr(self.ui, "action_align_fov_focus"):
            self.ui.action_align_fov_focus.triggered.connect(lambda: self._set_align_mode("fov_focus"))
        if hasattr(self.ui, "action_align_max_overlap"):
            self.ui.action_align_max_overlap.triggered.connect(lambda: self._set_align_mode("max_overlap"))
        if hasattr(self.ui, "action_apply_parallax"):
            self.ui.action_apply_parallax.toggled.connect(self._handle_apply_parallax_toggle)
        if hasattr(self.ui, "action_reset_parallax"):
            self.ui.action_reset_parallax.triggered.connect(self._reset_parallax)
        if hasattr(self.ui, "action_open_workspace_config"):
            self.ui.action_open_workspace_config.triggered.connect(self._open_workspace_config)
        if hasattr(self.ui, "action_export_dataset"):
            self.ui.action_export_dataset.triggered.connect(self._open_export_dialog)

        if hasattr(self.ui, "action_show_labels"):
            self.ui.action_show_labels.toggled.connect(self._handle_show_labels_toggle)
        if hasattr(self.ui, "action_show_projected_labels"):
            self.ui.action_show_projected_labels.toggled.connect(self._handle_show_projected_labels_toggle)
        if hasattr(self.ui, "action_show_overlays"):
            self.ui.action_show_overlays.toggled.connect(self._handle_show_overlays_toggle)
        if hasattr(self.ui, "action_calibration_debug"):
            self.ui.action_calibration_debug.triggered.connect(self.export_calibration_debug)
        if hasattr(self.ui, "action_run_calibration"):
            self.ui.action_run_calibration.triggered.connect(
                lambda: self.calibration_workflow.handle_run_calibration_action(self)
            )
        if hasattr(self.ui, "action_auto_calibration_search"):
            self.ui.action_auto_calibration_search.triggered.connect(self._handle_auto_calibration_search)
        if hasattr(self.ui, "action_calibration_compute"):
            self.ui.action_calibration_compute.triggered.connect(self._handle_compute_calibration_action)
        if hasattr(self.ui, "action_calibration_extrinsic"):
            self.ui.action_calibration_extrinsic.triggered.connect(self._handle_compute_extrinsic_action)
        if hasattr(self.ui, "action_calibration_check"):
            self.ui.action_calibration_check.triggered.connect(self._handle_show_calibration_dialog)
        if hasattr(self.ui, "action_calibration_outliers"):
            self.ui.action_calibration_outliers.triggered.connect(self._open_calibration_outlier_dialog)
        labelling = self.labelling_workflow
        if hasattr(self.ui, "action_label_config_model"):
            self.ui.action_label_config_model.triggered.connect(labelling.handle_configure_label_model)
        if hasattr(self.ui, "action_label_config_labels"):
            self.ui.action_label_config_labels.triggered.connect(labelling.handle_configure_label_yaml)
        if hasattr(self.ui, "action_label_reload_config"):
            self.ui.action_label_reload_config.triggered.connect(labelling.handle_reload_label_config)
        if hasattr(self.ui, "action_label_current"):
            self.ui.action_label_current.triggered.connect(labelling.handle_label_current)
        if hasattr(self.ui, "action_label_dataset"):
            self.ui.action_label_dataset.triggered.connect(labelling.handle_label_dataset)
        if hasattr(self.ui, "action_label_suggest_attributes"):
            self.ui.action_label_suggest_attributes.triggered.connect(labelling.handle_suggest_label_attributes)
        if hasattr(self.ui, "action_label_clear_current"):
            self.ui.action_label_clear_current.triggered.connect(labelling.handle_clear_labels_current)
        if hasattr(self.ui, "action_label_clear_suggestions"):
            self.ui.action_label_clear_suggestions.triggered.connect(labelling.handle_clear_suggestions)
        if hasattr(self.ui, "action_show_covered_suggestions"):
            self.ui.action_show_covered_suggestions.toggled.connect(labelling.handle_show_covered_toggle)
        if hasattr(self.ui, "action_label_labeller_name"):
            self.ui.action_label_labeller_name.triggered.connect(labelling.handle_set_labeller_name)
        if hasattr(self.ui, "action_label_manual_mode"):
            self.ui.action_label_manual_mode.toggled.connect(labelling.handle_manual_label_mode_toggle)
        if hasattr(self.ui, "action_label_auto_mode"):
            self.ui.action_label_auto_mode.toggled.connect(labelling.handle_auto_label_mode_toggle)
        if hasattr(self.ui, "action_label_detection_channel"):
            self.ui.action_label_detection_channel.triggered.connect(labelling.handle_toggle_detection_channel)
            labelling.sync_detection_channel_action()
        if hasattr(self.ui, "action_label_propagate_attrs"):
            self.ui.action_label_propagate_attrs.toggled.connect(labelling.handle_propagate_attrs_toggle)
        if hasattr(self.ui, "action_label_report"):
            self.ui.action_label_report.triggered.connect(labelling.handle_label_report)
        if hasattr(self.ui, "action_show_help"):
            self.ui.action_show_help.triggered.connect(self.show_help_dialog)
        if hasattr(self.ui, "action_about"):
            self.ui.action_about.triggered.connect(self.show_about_dialog)
        if hasattr(self.ui, "action_report_problem"):
            self.ui.action_report_problem.triggered.connect(self.show_report_problem)
        if hasattr(self.ui, "logo_button"):
            self.ui.logo_button.clicked.connect(self.show_about_dialog)
        if hasattr(self.ui, "action_exit"):
            self.ui.action_exit.triggered.connect(self.close)


    def _setup_image_views(self) -> None:
        old_lwir = getattr(self.ui, "label_lwir", None)
        old_vis = getattr(self.ui, "label_vis", None)
        layout = getattr(self.ui, "images_layout", None)
        if not all((old_lwir, old_vis, layout)):
            return

        # Store attributes safely
        if old_lwir is not None:
            self.lwir_view.setMinimumSize(old_lwir.minimumSize())
            self.lwir_view.setSizePolicy(old_lwir.sizePolicy())
        if old_vis is not None:
            self.vis_view.setMinimumSize(old_vis.minimumSize())
            self.vis_view.setSizePolicy(old_vis.sizePolicy())

        self.lwir_view.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.vis_view.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        # Replace widgets safely
        if layout is not None and old_lwir is not None:
            layout.replaceWidget(old_lwir, self.lwir_view)
            old_lwir.deleteLater()
        if layout is not None and old_vis is not None:
            layout.replaceWidget(old_vis, self.vis_view)
            old_vis.deleteLater()

        self.lwir_view.transformChanged.connect(self.vis_view.apply_external_transform)
        self.vis_view.transformChanged.connect(self.lwir_view.apply_external_transform)
        self.lwir_view.contextRequested.connect(self.marking_controller.show_context_menu)
        self.vis_view.contextRequested.connect(self.marking_controller.show_context_menu)
        labelling = self.labelling_workflow
        self.lwir_view.labelBoxDefined.connect(
            lambda l, t, r, b: labelling.handle_manual_box_defined("lwir", l, t, r, b)
        )
        self.vis_view.labelBoxDefined.connect(
            lambda l, t, r, b: labelling.handle_manual_box_defined("visible", l, t, r, b)
        )
        self.lwir_view.labelSelectionCanceled.connect(lambda: labelling.handle_manual_selection_canceled("lwir"))
        self.vis_view.labelSelectionCanceled.connect(lambda: labelling.handle_manual_selection_canceled("visible"))
        self.lwir_view.labelDeleteRequested.connect(
            lambda x, y, g: labelling.handle_manual_delete_request("lwir", x, y, g)
        )
        self.vis_view.labelDeleteRequested.connect(
            lambda x, y, g: labelling.handle_manual_delete_request("visible", x, y, g)
        )

    def _setup_progress_panel(self) -> None:
        placeholder = getattr(self.ui, "progress_placeholder", None)
        layout = getattr(self.ui, "btn_layout", None)
        panel = ProgressPanel(self)
        panel.cancelRequested.connect(self._handle_cancel_action)
        self.progress_panel = panel
        if layout is not None:
            if placeholder is not None:
                index = layout.indexOf(placeholder)
                if index >= 0:
                    layout.insertWidget(index, panel)
                    layout.removeWidget(placeholder)
                else:
                    layout.insertWidget(0, panel)
                placeholder.deleteLater()
            else:
                layout.insertWidget(0, panel)
        panel.hide()

    def _setup_stats_panel(self) -> None:
        placeholder = getattr(self.ui, "stats_placeholder", None)
        layout = getattr(self.ui, "verticalLayout", None)
        if placeholder and layout:
            layout.replaceWidget(placeholder, self.stats_panel)
            placeholder.deleteLater()
        elif layout:
            layout.addWidget(self.stats_panel)

    def _setup_calibration_outlier_action(self) -> None:
        action = getattr(self.ui, "action_calibration_outliers", None)
        if action is None:
            action = QAction("Check calibration outliers", self)
            setattr(self.ui, "action_calibration_outliers", action)
        menu = getattr(self.ui, "menu_calibration", None)
        if isinstance(menu, QMenu):
            if action in menu.actions():
                menu.removeAction(action)
            target = getattr(self.ui, "action_calibration_check", None)
            if target and target in menu.actions():
                menu.insertAction(target, action)
            else:
                menu.addAction(action)
        else:
            menu_bar = self.menuBar()
            if menu_bar is not None and action not in menu_bar.actions():
                menu_bar.addAction(action)

    def _setup_fullscreen_toggle(self) -> None:
        view_menu = getattr(self.ui, "menu_view", None)
        action = QAction("Toggle full screen", self)
        action.setShortcut(QKeySequence("F11"))
        action.setCheckable(True)
        action.triggered.connect(self._toggle_fullscreen)
        action.setChecked(self.isMaximized())
        if isinstance(view_menu, QMenu):
            view_menu.addSeparator()
            view_menu.addAction(action)
        self.action_toggle_fullscreen = action

    def _retitle_actions_for_collections(self) -> None:
        action = getattr(self.ui, "action_load_dataset", None)
        if action:
            action.setText("Load collection...")
        check_action = getattr(self.ui, "action_check_datasets", None)
        if check_action:
            check_action.setText("Open workspace summary")

    def _setup_recent_menu(self) -> None:
        # Use existing Load recent menu from ui_mainwindow if available
        recent = getattr(self.ui, "action_load_recent", None)
        if isinstance(recent, QMenu):
            recent.aboutToShow.connect(self._rebuild_recent_menu)
            self.recent_menu = recent
            return

        # Fallback: create menu dynamically
        menu = getattr(self.ui, "menu_dataset", None)
        if not isinstance(menu, QMenu):
            return
        recent = QMenu("Load recent", self)
        recent.aboutToShow.connect(self._rebuild_recent_menu)
        # Insert after load_dataset action
        load_action = getattr(self.ui, "action_load_dataset", None)
        if isinstance(load_action, QAction):
            actions = menu.actions()
            idx = actions.index(load_action) if load_action in actions else -1
            if idx >= 0 and idx + 1 < len(actions):
                menu.insertMenu(actions[idx + 1], recent)
            else:
                menu.addMenu(recent)
        else:
            menu.addMenu(recent)
        self.recent_menu = recent

    def _rebuild_recent_menu(self) -> None:
        if not self.recent_menu:
            return
        self.recent_menu.clear()
        entries = self.session.cache_service.recent_datasets()
        log_debug(f"[RECENT] Rebuilding menu with {len(entries)} entries: {entries}", "VIEWER")
        if not entries:
            empty_action = self.recent_menu.addAction("No recent datasets")
            if empty_action is not None:
                empty_action.setEnabled(False)
            return
        for path_str in entries:
            path = Path(path_str)
            label = self._format_recent_label(path)
            log_debug(f"[RECENT] Adding entry: {path} -> label: {label}", "VIEWER")
            action = self.recent_menu.addAction(label)
            if action is not None:
                action.triggered.connect(
                    lambda _=False, p=path: (self._load_path(p), self._show_dataset_tab_if_loaded())
                )

    def _mount_workspace_panel(self) -> None:
        container_layout = getattr(self.ui, "workspace_panel_layout", None)
        if not isinstance(container_layout, (QVBoxLayout,)):
            self.workspace_panel = None
            return
        workspace_path = Path(self._workspace_root())
        self.workspace_panel = WorkspacePanel(
            self,
            workspace_path,
            on_open=self._open_workspace_entry,
            progress_tracker=self.progress_tracker,
            autoload=False,
            cancel_controller=self.cancel_controller,
            on_cancel_state=self._update_cancel_button,
            operation_guard=self.operation_guard,
            begin_write=self._begin_workspace_write,
        )
        self.workspace_panel.writeFinished.connect(self._end_workspace_write)
        self.workspace_panel.noteSaved.connect(self._on_workspace_note_saved)
        container_layout.addWidget(self.workspace_panel)
        if not self._workspace_chosen:
            self.workspace_panel.show_start_screen(self._handle_set_workspace)
            # Shown once the startup messages have passed; it stays until the next message.
            QTimer.singleShot(
                1000,
                lambda: self._workspace_chosen
                or self._safe_status_message("Welcome! Open a workspace to start: Workspace › Open workspace…"),
            )
        try:
            if hasattr(self.ui, "tab_widget") and self.ui.tab_widget.currentWidget() == getattr(self.ui, "tab_workspace", None):
                if self.workspace_panel is not None:
                    self.workspace_panel.ensure_loaded()
        except Exception:
            pass
        try:
            self.ui.tab_widget.currentChanged.connect(self._handle_tab_changed)
        except Exception:
            pass
        try:
            self.workspace_panel.refreshed.connect(self._handle_workspace_refreshed)
        except Exception:
            pass

    def _format_recent_label(self, path: Path) -> str:
        kind = classify_path(path)
        if kind == "collection":
            return f"Collection: {path.name}"
        if kind == "dataset":
            return f"Dataset: {path.name}"
        return str(path)

    def _setup_workspace_menu(self) -> None:
        menubar = getattr(self.ui, "menubar", None)
        if not menubar:
            return
        view_menu = getattr(self.ui, "menu_view", None)
        anchor = view_menu.menuAction() if isinstance(view_menu, QMenu) else None
        existing = getattr(self, "menu_workspace", None)
        self.menu_workspace = existing or QMenu("Workspace", self)
        if self.menu_workspace.menuAction() in menubar.actions():
            menubar.removeAction(self.menu_workspace.menuAction())
        if anchor:
            menubar.insertMenu(anchor, self.menu_workspace)
        else:
            menubar.addMenu(self.menu_workspace)
        self.menu_workspace.clear()

        # Helper to add action with icon
        def add_action(text: str, icon_type: QStyle.StandardPixmap, handler, menu: Optional[QMenu] = None):
            target_menu = menu if menu else self.menu_workspace
            action = target_menu.addAction(text)
            if action is not None:
                icon = self._safe_standard_icon(icon_type)
                if icon is not None:
                    action.setIcon(icon)
                action.triggered.connect(handler)

        def add_submenu(text: str, icon_type: QStyle.StandardPixmap, parent: QMenu) -> QMenu:
            submenu = QMenu(text, parent)
            icon = self._safe_standard_icon(icon_type)
            if icon is not None:
                submenu.setIcon(icon)
            parent.addMenu(submenu)
            return submenu

        # Build menu - Open/Refresh workspace
        add_action("Open workspace…", QStyle.StandardPixmap.SP_DirOpenIcon, self._handle_set_workspace)
        add_action("Refresh workspace", QStyle.StandardPixmap.SP_BrowserReload, self._handle_workspace_refresh)
        self.menu_workspace.addSeparator()

        # Detect delete candidates submenu (sweeps)
        detect_menu = add_submenu("Detect delete candidates", QStyle.StandardPixmap.SP_MediaPlay, self.menu_workspace)
        add_action("Run Duplicates sweep", QStyle.StandardPixmap.SP_MediaPlay, self._handle_workspace_duplicate_sweep, detect_menu)
        add_action("⚠ Run Blur/motion sweep (experimental)", QStyle.StandardPixmap.SP_MediaPlay, self._handle_workspace_quality_sweep, detect_menu)
        add_action("Run Patterns sweep", QStyle.StandardPixmap.SP_MediaPlay, self._handle_workspace_pattern_sweep, detect_menu)
        detect_menu.addSeparator()
        add_action("Run Missing pairs sweep", QStyle.StandardPixmap.SP_MediaPlay, self._handle_workspace_missing_sweep, detect_menu)
        detect_menu.addSeparator()
        add_action("Run all sweeps…", QStyle.StandardPixmap.SP_MediaPlay, self._handle_workspace_all_sweeps, detect_menu)

        # Untag delete candidates submenu
        untag_menu = add_submenu("Untag delete candidates", QStyle.StandardPixmap.SP_DialogResetButton, self.menu_workspace)
        add_action("Untag all…", QStyle.StandardPixmap.SP_DialogResetButton, lambda: self._run_workspace_untag_by_reason(None, "all"), untag_menu)
        untag_menu.addSeparator()
        add_action("Untag blurry…", QStyle.StandardPixmap.SP_DialogResetButton, lambda: self._run_workspace_untag_by_reason(REASON_BLURRY, "blurry"), untag_menu)
        add_action("Untag motion-blur…", QStyle.StandardPixmap.SP_DialogResetButton, lambda: self._run_workspace_untag_by_reason(REASON_MOTION, "motion"), untag_menu)
        add_action("Untag sync-mismatch…", QStyle.StandardPixmap.SP_DialogResetButton, lambda: self._run_workspace_untag_by_reason(REASON_SYNC, "sync"), untag_menu)
        add_action("Untag missing-pair…", QStyle.StandardPixmap.SP_DialogResetButton, lambda: self._run_workspace_untag_by_reason(REASON_MISSING_PAIR, "missing-pair"), untag_menu)
        add_action("Untag duplicates…", QStyle.StandardPixmap.SP_DialogResetButton, lambda: self._run_workspace_untag_by_reason(REASON_DUPLICATE, "duplicate"), untag_menu)
        add_action("Untag pattern-match…", QStyle.StandardPixmap.SP_DialogResetButton, lambda: self._run_workspace_untag_by_reason(REASON_PATTERN, "pattern-match"), untag_menu)

        # Delete marked submenu
        delete_menu = add_submenu("Delete marked", QStyle.StandardPixmap.SP_TrashIcon, self.menu_workspace)
        add_action("Delete all marked…", QStyle.StandardPixmap.SP_TrashIcon, self._handle_workspace_delete_all, delete_menu)
        delete_menu.addSeparator()
        add_action("Delete blurry…", QStyle.StandardPixmap.SP_TrashIcon, lambda: self._run_workspace_delete_by_reason(REASON_BLURRY, "blurry"), delete_menu)
        add_action("Delete motion-blur…", QStyle.StandardPixmap.SP_TrashIcon, lambda: self._run_workspace_delete_by_reason(REASON_MOTION, "motion"), delete_menu)
        add_action("Delete sync-mismatch…", QStyle.StandardPixmap.SP_TrashIcon, lambda: self._run_workspace_delete_by_reason(REASON_SYNC, "sync"), delete_menu)
        add_action("Delete missing-pair…", QStyle.StandardPixmap.SP_TrashIcon, lambda: self._run_workspace_delete_by_reason(REASON_MISSING_PAIR, "missing-pair"), delete_menu)
        add_action("Delete duplicates…", QStyle.StandardPixmap.SP_TrashIcon, lambda: self._run_workspace_delete_by_reason(REASON_DUPLICATE, "duplicate"), delete_menu)
        add_action("Delete pattern-match…", QStyle.StandardPixmap.SP_TrashIcon, lambda: self._run_workspace_delete_by_reason(REASON_PATTERN, "pattern-match"), delete_menu)

        # Restore from trash submenu
        restore_menu = add_submenu("Restore from trash", QStyle.StandardPixmap.SP_BrowserReload, self.menu_workspace)
        add_action("Restore all…", QStyle.StandardPixmap.SP_BrowserReload, self._handle_workspace_restore_all, restore_menu)
        restore_menu.addSeparator()
        add_action("Restore blurry…", QStyle.StandardPixmap.SP_BrowserReload, lambda: self._run_workspace_restore_by_reason(REASON_BLURRY, "blurry"), restore_menu)
        add_action("Restore motion-blur…", QStyle.StandardPixmap.SP_BrowserReload, lambda: self._run_workspace_restore_by_reason(REASON_MOTION, "motion"), restore_menu)
        add_action("Restore sync-mismatch…", QStyle.StandardPixmap.SP_BrowserReload, lambda: self._run_workspace_restore_by_reason(REASON_SYNC, "sync"), restore_menu)
        add_action("Restore missing-pair…", QStyle.StandardPixmap.SP_BrowserReload, lambda: self._run_workspace_restore_by_reason(REASON_MISSING_PAIR, "missing-pair"), restore_menu)
        add_action("Restore duplicates…", QStyle.StandardPixmap.SP_BrowserReload, lambda: self._run_workspace_restore_by_reason(REASON_DUPLICATE, "duplicate"), restore_menu)
        add_action("Restore pattern-match…", QStyle.StandardPixmap.SP_BrowserReload, lambda: self._run_workspace_restore_by_reason(REASON_PATTERN, "pattern-match"), restore_menu)

        self.menu_workspace.addSeparator()
        add_action("Clear empty dataset folders", QStyle.StandardPixmap.SP_TrashIcon, self.clear_empty_datasets)

        # Calibration settings
        self.menu_workspace.addSeparator()
        calib_menu = add_submenu("Default Calibration", QStyle.StandardPixmap.SP_FileDialogDetailedView, self.menu_workspace)
        add_action("Set from current dataset…", QStyle.StandardPixmap.SP_DialogSaveButton, self._handle_set_workspace_calibration, calib_menu)
        add_action("Clear default calibration", QStyle.StandardPixmap.SP_DialogResetButton, self._handle_clear_workspace_calibration, calib_menu)
        add_action("Show calibration info…", QStyle.StandardPixmap.SP_FileDialogInfoView, self._handle_show_workspace_calibration_info, calib_menu)

        self.menu_workspace.addSeparator()
        add_action("Label report…", QStyle.StandardPixmap.SP_FileDialogDetailedView,
                   self.labelling_workflow.handle_workspace_label_report)

        self.menu_workspace.addSeparator()
        add_action("Reset selected dataset (dangerous)…", QStyle.StandardPixmap.SP_MessageBoxWarning, self._handle_workspace_reset_selected)
        add_action("Reset workspace (dangerous)…", QStyle.StandardPixmap.SP_MessageBoxWarning, self._handle_workspace_reset_all)

    def _auto_load_last_dataset(self) -> None:
        last_dataset = self.session.last_dataset()
        if not last_dataset:
            log_debug("No last dataset to auto-load", "VIEWER")
            return
        dataset_path = Path(last_dataset)

        # Don't auto-load workspace root as collection
        if self.workspace_dir and str(dataset_path) == self.workspace_dir:
            log_debug("Skipping auto-load of workspace root (not a dataset)", "VIEWER")
            return

        if not dataset_path.exists():
            log_warning(f"Last dataset path does not exist: {dataset_path}", "VIEWER")
            return

        # Check if this dataset is part of a collection - if so, load the collection instead
        collection_root = self._collection_root_for(dataset_path)
        if collection_root and collection_root != dataset_path:
            log_info(f"Auto-loading collection {collection_root.name} (contains last dataset {dataset_path.name})", "VIEWER")
            self._load_path(collection_root)
        else:
            log_info(f"Auto-loading last dataset: {dataset_path} ({dataset_path.name})", "VIEWER")
            self._load_path(dataset_path)

    def _load_path(self, path: Path) -> None:
        # PRIORITY ORDER:
        # 1. Collection (has child datasets inside) takes priority - loads multiple datasets together
        # 2. Dataset (has lwir/visible) - loads single dataset
        # 3. Neither - show error
        #
        # This ensures that when opening a collection, we load ALL child datasets,
        # not just the first one. A collection can have lwir/visible AND child datasets,
        # in which case it's treated as a collection (aggregate view).
        #
        # EXCEPTION: Workspace root is NEVER loaded as collection (even if it has collection structure)

        kind = classify_path(path)
        is_collection = kind == "collection"
        is_workspace_root = self.workspace_dir and str(path) == self.workspace_dir
        log_debug(f"classify_path={kind}, is_workspace_root={is_workspace_root}", "VIEWER")

        if is_collection and not is_workspace_root:
            log_debug("Loading as collection (detected)", "VIEWER")
            self._load_collection(path)
            return

        if is_workspace_root and is_collection:
            log_debug("Path is workspace root - NOT loading as collection", "VIEWER")
            QMessageBox.information(
                self,
                "Workspace",
                f"{path.name} is the workspace root.\n\n"
                "Use the Workspace panel to browse collections and datasets, "
                "or select a specific collection/dataset to open."
            )
            return

        if kind == "dataset":
            log_debug("Loading as dataset (detected)", "VIEWER")
            self._load_dataset(path)
            return

        # Not a dataset or collection
        if is_reserved_dataset_dir(path):
            QMessageBox.warning(
                self, "Open",
                f"{path} is not opened as a dataset: {reserved_name_reason(path.name)}",
            )
            return
        QMessageBox.warning(self, "Open", f"{path} is not a dataset or collection.")

    def _collection_root_for(self, path: Path) -> Optional[Path]:
        """Find collection root for path, stopping at workspace root."""
        cur = path
        while True:
            # Stop if we reached workspace root - workspace is NOT a collection
            if self.workspace_dir and str(cur) == self.workspace_dir:
                return None

            # Also stop if this IS the workspace dir (don't check if it's a collection)
            if cur.parent == cur:
                return None

            if is_collection_dir(cur):
                return cur
            cur = cur.parent


    @property
    def current_index(self) -> int:
        """Delegate current_index to NavigationController."""
        return self.navigation.current_index

    @current_index.setter
    def current_index(self, value: int) -> None:
        """Delegate current_index setter to NavigationController."""
        self.navigation.current_index = value

    def _workspace_root(self) -> str:
        return str(self.workspace_dir) if self.workspace_dir else str(config.default_dataset_dir)

    def _update_workspace_label(self) -> None:
        panel = getattr(self, "workspace_panel", None)
        if panel:
            panel.path_label.setText(f"Workspace: {self.workspace_dir}")

    def _update_dataset_window_title(self, force: bool = False) -> None:
        if not force and hasattr(self.ui, "tab_widget") and self.ui.tab_widget.currentWidget() == getattr(self.ui, "tab_workspace", None):
            return
        if not self.session.dataset_path:
            self.setWindowTitle("Image Viewer")
            return
        path = Path(self.session.dataset_path)
        total = self.session.total_pairs()
        kind = self.session.loaded_kind or classify_path(path)
        if kind == "collection":
            title = f"Image Viewer - {path.name} - {total} images (collection)"
        else:
            title = f"Image Viewer - {path.name} - {total} images"
        title += self._not_saving_title_suffix()
        log_debug(f"Window title set to: {title}", "VIEWER")
        self.setWindowTitle(title)

    def _update_workspace_title(self) -> None:
        datasets, collections = self._workspace_counts
        label = "Workspace Viewer"
        if datasets or collections:
            label = f"Workspace Viewer - {datasets} dataset(s), {collections} collection(s)"
        self.setWindowTitle(label + self._not_saving_title_suffix())

    def _handle_workspace_refreshed(self, datasets: int, collections: int) -> None:
        self._workspace_counts = (datasets, collections)
        if hasattr(self.ui, "tab_widget") and self.ui.tab_widget.currentWidget() == getattr(self.ui, "tab_workspace", None):
            self._update_workspace_title()

    def _handle_tab_changed(self, index: int) -> None:
        """Handle tab change to refresh workspace when switching to it."""
        try:
            current_widget = self.ui.tab_widget.widget(index)
            workspace_tab = getattr(self.ui, "tab_workspace", None)

            if current_widget == workspace_tab and workspace_tab is not None:
                log_debug("Switched to workspace tab, refreshing...", "VIEWER")
                if hasattr(self, 'workspace_panel') and self.workspace_panel is not None:
                    self.workspace_panel.refresh_workspace()
        except Exception as e:
            log_error(f"Failed to handle tab change: {e}", "VIEWER")
        widget = None
        try:
            widget = self.ui.tab_widget.widget(index)
        except Exception:
            pass
        if widget == getattr(self.ui, "tab_workspace", None):
            panel = getattr(self, "workspace_panel", None)
            if panel is not None:
                panel.ensure_loaded()
            self._update_workspace_title()
        else:
            self._update_dataset_window_title(force=True)

    def _toggle_fullscreen(self, checked: Optional[bool] = None) -> None:
        # Use maximized state instead of borderless full screen to keep the title bar visible.
        target_maximized = bool(checked) if checked is not None else not self.isMaximized()
        if target_maximized:
            self.showMaximized()
        else:
            self.showNormal()
        action = getattr(self, "action_toggle_fullscreen", None)
        if isinstance(action, QAction):
            action.blockSignals(True)
            action.setChecked(self.isMaximized())
            action.blockSignals(False)


    def keyPressEvent(self, event):
        """Keyboard shortcuts for navigation and tagging."""
        if event.key() == Qt.Key.Key_F11:
            self._toggle_fullscreen()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape and self.isFullScreen() and not self.session.has_images():
            self._toggle_fullscreen()
            event.accept()
            return

        if not self.session.has_images():
            super().keyPressEvent(event)
            return

        handled = False
        if event.key() == Qt.Key.Key_Left:
            self.prev_image()
            handled = True
        elif event.key() == Qt.Key.Key_Right or event.key() == Qt.Key.Key_Space:
            self.next_image()
            handled = True
        elif event.key() == Qt.Key.Key_Delete:
            self.marking_controller.toggle_mark_current()
            handled = True
        elif event.key() == Qt.Key.Key_C and event.modifiers() == Qt.KeyboardModifier.NoModifier:
            self.toggle_calibration_current()
            handled = True
        elif event.key() in REASON_KEY_MAP and event.modifiers() == Qt.KeyboardModifier.NoModifier:
            self.marking_controller.handle_reason_shortcut(REASON_KEY_MAP[event.key()])
            handled = True
        elif event.key() == Qt.Key.Key_Escape:
            handled = self._cancel_manual_selection()
            if not handled and self.isFullScreen():
                self._toggle_fullscreen()
                handled = True
        elif event.key() in (
            Qt.Key.Key_W, Qt.Key.Key_A, Qt.Key.Key_S, Qt.Key.Key_D,
        ) and event.modifiers() == Qt.KeyboardModifier.ShiftModifier:
            dh, dv = {
                Qt.Key.Key_A: (-1.0,  0.0),
                Qt.Key.Key_D: ( 1.0,  0.0),
                Qt.Key.Key_W: ( 0.0, -1.0),
                Qt.Key.Key_S: ( 0.0,  1.0),
            }[event.key()]
            self._adjust_parallax(dh, dv)
            handled = True

        if handled:
            event.accept()
            return

        super().keyPressEvent(event)

    def _update_cancel_button(self) -> None:
        """Sync cancel button state with CancelController."""
        panel = getattr(self, "progress_panel", None)
        if not panel:
            return
        try:
            task_id = self.cancel_controller.active_task()
            if not task_id:
                panel.set_cancel_state(False)
                return
            tooltip = config.cancel_action_labels.get(task_id, "Cancel current action")
            enabled = not self.cancel_controller.is_inflight(task_id)
            panel.set_cancel_state(enabled, tooltip)
        except Exception:
            # Never fail UI render on cancel state.
            pass

    def _handle_cancel_action(self) -> None:
        """Cancel currently active background task (duplicates/quality/workspace sweeps/etc.)."""
        task_id = self.cancel_controller.active_task()
        if not task_id:
            return
        if self.cancel_controller.is_inflight(task_id):
            self._safe_status_message("Cancellation already requested…", 2000)
            return
        handler = self.cancel_controller.handler_for(task_id)
        if not handler:
            return
        # Mark inflight to avoid re-entrant cancels.
        self.cancel_controller.mark_inflight(task_id)
        self._update_cancel_button()
        try:
            handler()
        finally:
            # Ensure progress UI is cleared even if handler raises.
            try:
                self.progress_tracker.finish(task_id)
            except Exception:
                pass
            self.cancel_controller.unregister(task_id)
            self._update_cancel_button()
            label = config.cancel_action_labels.get(task_id, "Cancelling action…")
            self._safe_status_message(label, 4000)

    def _cancel_manual_selection(self) -> bool:
        """Cancel the box being drawn in either view and return True if there was one."""
        return any([view.cancel_label_selection() for view in (self.lwir_view, self.vis_view)])

    def select_directory(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Select dataset directory", self._workspace_root())

        if dir_path:
            self._load_dataset(Path(dir_path))

    def _handle_set_workspace(self) -> None:
        start_dir = self._workspace_root()
        dir_path = QFileDialog.getExistingDirectory(self, "Select workspace directory", start_dir)
        if not dir_path:
            return
        # Close the dataset/collection from the previous workspace and show a clean screen.
        # Saved first, before the reset releases its lock (also waiting for a save in flight);
        # changes that cannot be saved are the user's choice, Cancel keeps this workspace.
        if not self._save_before_closing().proceed:
            return
        self._workspace_chosen = True
        if getattr(self, "workspace_panel", None) is not None:
            self.workspace_panel.hide_start_screen()
        self._reset_runtime_state()
        self._show_empty_state()
        self._replace_workspace_reopen(None)  # nothing from the previous workspace opens again
        self.workspace_dir = dir_path
        try:
            get_cache_coordinator().set_workspace(Path(dir_path))
        except Exception:
            pass
        # The session resolves calibration against the workspace and keeps it out of the recents
        self.session.set_workspace_root(Path(dir_path))
        # Update workspace config service
        get_workspace_config_service().set_workspace(Path(dir_path))
        self.dataset_actions.default_dataset_dir = dir_path
        self.session.cache_service.set_preference("workspace_dir", dir_path)
        self._safe_status_message(f"Workspace set to {dir_path}", 5000)
        self._background_workspace_scan(Path(dir_path))
        self._update_workspace_label()
        panel = getattr(self, "workspace_panel", None)
        if panel is not None:
            panel.set_workspace_dir(Path(dir_path), force_refresh=True)

    def _handle_check_datasets(self) -> None:
        workspace_path = self._workspace_path_or_warn()
        panel = getattr(self, "workspace_panel", None)
        if not workspace_path or panel is None:
            return
        panel.set_workspace_dir(workspace_path, force_refresh=True)
        if hasattr(self.ui, "tab_widget"):
            self.ui.tab_widget.setCurrentWidget(self.ui.tab_workspace)

    def _open_workspace_sweep(self) -> None:
        workspace_path = self._workspace_path_or_warn()
        panel = getattr(self, "workspace_panel", None)
        if not workspace_path or panel is None:
            return
        panel.set_workspace_dir(workspace_path, force_refresh=False)
        panel._open_sweep_dialog()
        if hasattr(self.ui, "tab_widget"):
            self.ui.tab_widget.setCurrentWidget(self.ui.tab_workspace)

    def _workspace_path_or_warn(self) -> Optional[Path]:
        if not self._workspace_chosen:
            QMessageBox.information(self, "Workspace", "Open a workspace first: Workspace › Open workspace…")
            return None
        workspace_path = Path(self._workspace_root())
        if not workspace_path.exists():
            QMessageBox.warning(self, "Workspace", "Set a workspace directory first.")
            return None
        return workspace_path

    def _run_workspace_sweep_with_flags(
        self,
        *,
        title: str,
        prompt: str,
        run_missing: bool = False,
        run_duplicates: bool = False,
        run_quality: bool = False,
        run_patterns: bool = False,
        delete_marked: bool = False,
        restore_all: bool = False,
    ) -> None:
        workspace_path = self._workspace_path_or_warn()
        if not workspace_path or not getattr(self, "workspace_panel", None):
            return
        moves = [workspace_path] if delete_marked or restore_all else []
        if not self.operation_guard.check_free(OP_WORKSPACE_SWEEP, moves=moves):
            return  # refused before asking (the sweep itself is refused too, _start_sweep)
        reply = QMessageBox.question(
            self,
            title,
            prompt,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        panel = self.workspace_panel
        if panel is None:
            return
        panel.set_workspace_dir(workspace_path, force_refresh=False)
        panel._start_sweep(
            run_missing=run_missing,
            run_duplicates=run_duplicates,
            run_quality=run_quality,
            run_patterns=run_patterns,
            delete_marked=delete_marked,
            restore_all=restore_all,
        )
        if hasattr(self.ui, "tab_widget"):
            self.ui.tab_widget.setCurrentWidget(self.ui.tab_workspace)

    def _handle_workspace_duplicate_sweep(self) -> None:
        self._run_workspace_sweep_with_flags(
            title="Workspace duplicate sweep",
            prompt="Run duplicate detection across every dataset? This recalculates signatures and auto-marks duplicates.",
            run_duplicates=True,
        )

    def _handle_workspace_missing_sweep(self) -> None:
        self._run_workspace_sweep_with_flags(
            title="Workspace missing-pair sweep",
            prompt="Re-scan missing pairs across every dataset? This only marks missing images.",
            run_missing=True,
        )

    def _handle_workspace_quality_sweep(self) -> None:
        self._run_workspace_sweep_with_flags(
            title="Workspace blur/motion sweep",
            prompt="Run blur/motion analysis across every dataset? This can take time.",
            run_quality=True,
        )

    def _handle_workspace_pattern_sweep(self) -> None:
        self._run_workspace_sweep_with_flags(
            title="Workspace pattern sweep",
            prompt="Run pattern matching across every dataset? This auto-marks pattern matches.",
            run_patterns=True,
        )

    def _handle_workspace_all_sweeps(self) -> None:
        self._run_workspace_sweep_with_flags(
            title="Workspace full sweep",
            prompt="Run missing-pair, duplicate, blur/motion, and pattern sweeps across every dataset?",
            run_missing=True,
            run_duplicates=True,
            run_quality=True,
            run_patterns=True,
        )

    def _handle_workspace_delete_all(self) -> None:
        self._run_workspace_sweep_with_flags(
            title="Delete marked across workspace",
            prompt="Delete all images marked for deletion in every dataset? This moves them to to_delete folders.",
            delete_marked=True,
        )


    def _run_workspace_delete_by_reason(self, reason: str, reason_label: str) -> None:
        """Delete images with specific reason across all datasets in workspace."""
        self.operation_guard.run(OP_WORKSPACE_DELETE, self._workspace_delete_by_reason, reason, reason_label,
                                 moves=self._workspace_folder())

    def _workspace_delete_by_reason(self, reason: str, reason_label: str) -> None:
        workspace_path = self._workspace_path_or_warn()
        if not workspace_path:
            return

        reply = QMessageBox.question(
            self,
            f"Delete {reason_label} across workspace",
            f"Delete all images marked as '{reason_label}' in every dataset?\n\n"
            "This will move them to to_delete folders.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        self._safe_status_message(f"Deleting {reason_label} images across workspace...", 5000)

        go_on, held = self._hold_open_dataset([workspace_path])
        if not go_on:
            return  # the open dataset stays open: its changes could not be saved
        written: List[Path] = []
        try:
            outcome = write_datasets(discover_workspace(workspace_path).dataset_dirs(),
                                     lambda session: session.delete_marked_entries(reason=reason).moved,
                                     changes_not_saved=self._changes_not_saved(held))
            written = outcome.written + outcome.not_saved  # both changed: reload
        finally:
            self._finish_workspace_write(held, written)

        self._safe_status_message(
            outcome.with_skipped(f"Deleted {outcome.changed} {reason_label} images across workspace", workspace_path),
            5000,
        )
        # Refresh workspace panel
        panel = getattr(self, "workspace_panel", None)
        if panel:
            panel.refresh_workspace()

    def _run_workspace_untag_by_reason(self, reason: Optional[str], reason_label: str) -> None:
        """Untag (remove marks for) images with specific reason across all datasets in workspace."""
        self.operation_guard.run(OP_WORKSPACE_UNTAG, self._workspace_untag_by_reason, reason, reason_label,
                                 moves=self._workspace_folder())

    def _workspace_untag_by_reason(self, reason: Optional[str], reason_label: str) -> None:
        workspace_path = self._workspace_path_or_warn()
        if not workspace_path:
            return

        what = f"'{reason_label}'" if reason else "all"
        reply = QMessageBox.question(
            self,
            f"Untag {reason_label} across workspace",
            f"Remove {what} delete tags from images in every dataset?\n\n"
            "This does NOT restore deleted images, only removes tags from non-deleted ones.\n"
            f"{MSG_UNTAG_IS_RESET}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        self._safe_status_message(f"Untagging {reason_label} images across workspace...", 5000)
        go_on, held = self._hold_open_dataset([workspace_path])
        if not go_on:
            return  # the open dataset stays open: its changes could not be saved
        written: List[Path] = []
        try:
            outcome = write_datasets(discover_workspace(workspace_path).dataset_dirs(),
                                     lambda session: len(session.untag_by_reason(reason)),
                                     changes_not_saved=self._changes_not_saved(held))
            written = outcome.written + outcome.not_saved  # both changed: reload
        finally:
            self._finish_workspace_write(held, written)

        self._safe_status_message(
            outcome.with_skipped(f"Untagged {outcome.changed} {reason_label} images across workspace", workspace_path),
            5000,
        )
        panel = getattr(self, "workspace_panel", None)
        if panel:
            panel.refresh_workspace()

    def _run_workspace_restore_by_reason(self, reason: str, reason_label: str) -> None:
        """Restore the trashed pairs deleted with one reason, in every dataset of the workspace."""
        self.operation_guard.run(OP_WORKSPACE_RESTORE, self._workspace_restore_by_reason, reason, reason_label,
                                 moves=self._workspace_folder())

    def _workspace_restore_by_reason(self, reason: str, reason_label: str) -> None:
        workspace_path = self._workspace_path_or_warn()
        if not workspace_path:
            return

        reply = QMessageBox.question(
            self,
            f"Restore {reason_label} across workspace",
            f"Restore all pairs deleted as '{reason_label}' in every dataset?\n\n"
            "This moves them back from the to_delete folders.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        self._safe_status_message(f"Restoring {reason_label} images across workspace...", 5000)
        go_on, held = self._hold_open_dataset([workspace_path])
        if not go_on:
            return  # the open dataset stays open: its changes could not be saved
        written: List[Path] = []
        try:
            outcome = write_datasets(discover_workspace(workspace_path).dataset_dirs(),
                                     lambda session: session.restore_from_trash_by_reason(reason),
                                     changes_not_saved=self._changes_not_saved(held))
            written = outcome.written + outcome.not_saved  # both changed: reload
        finally:
            self._finish_workspace_write(held, written)

        self._safe_status_message(
            outcome.with_skipped(restored_pairs_message(outcome.changed, reason_label), workspace_path),
            5000,
        )
        panel = getattr(self, "workspace_panel", None)
        if panel:
            panel.refresh_workspace()

    def _handle_workspace_restore_all(self) -> None:
        self._run_workspace_sweep_with_flags(
            title="Restore trashed across workspace",
            prompt="Restore all trashed images in every dataset and collection?",
            restore_all=True,
        )

    def _handle_workspace_reset_selected(self) -> None:
        panel = getattr(self, "workspace_panel", None)
        if panel is None:
            return
        if hasattr(self.ui, "tab_widget"):
            self.ui.tab_widget.setCurrentWidget(getattr(self.ui, "tab_workspace", None))
        panel.reset_selected()

    def _handle_workspace_reset_all(self) -> None:
        workspace_path = self._workspace_path_or_warn()
        panel = getattr(self, "workspace_panel", None)
        if not workspace_path or panel is None:
            return
        panel.set_workspace_dir(workspace_path, force_refresh=True)
        panel.reset_workspace()
        if hasattr(self.ui, "tab_widget"):
            self.ui.tab_widget.setCurrentWidget(getattr(self.ui, "tab_workspace", None))

    def _handle_set_workspace_calibration(self) -> None:
        """Set the current dataset's own calibration as workspace default."""
        if not self.session.dataset_path:
            self._safe_status_message("No dataset loaded. Load a dataset with calibration first.", 5000)
            return
        dataset_path = Path(self.session.dataset_path)
        resolution = self.session.loaded_calibration.resolution
        if resolution.source is CalibrationSource.NONE:
            self._safe_status_message("Current dataset has no calibration files. Run calibration first.", 5000)
            return
        if resolution.source is not CalibrationSource.OWN:
            where = calibration_source_text(resolution.source.value, resolution.source_dataset, resolution.problem,
                                            source_dir=resolution.source_dir)
            QMessageBox.information(
                self,
                "Set Workspace Default Calibration",
                f"'{dataset_path.name}' has no calibration of its own: it uses the calibration {where}.\n\n"
                "Open the dataset that holds the calibration files and set the default from it.",
            )
            return
        if resolution.broken:
            QMessageBox.warning(
                self,
                "Set Workspace Default Calibration",
                f"The calibration of '{dataset_path.name}' cannot be used:\n\n{resolution.problem}",
            )
            return

        files_info = [f"• {kind}: {ref.path.name}"
                      for kind, ref in (("Intrinsic", resolution.intrinsic), ("Extrinsic", resolution.extrinsic))
                      if ref is not None]
        reply = QMessageBox.question(
            self,
            "Set Workspace Default Calibration",
            f"Set calibration from '{dataset_path.name}' as workspace default?\n\n"
            f"Files:\n{chr(10).join(files_info)}\n\n"
            "This calibration will be used for datasets that don't have their own calibration.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )

        if reply != QMessageBox.StandardButton.Yes:
            return

        ws_config = get_workspace_config_service()
        success = ws_config.set_default_calibration(
            intrinsic_path=resolution.intrinsic.path if resolution.intrinsic else None,
            extrinsic_path=resolution.extrinsic.path if resolution.extrinsic else None,
            source_dataset=dataset_path,
        )

        if success:
            self._safe_status_message(f"Workspace default calibration set from '{dataset_path.name}'", 5000)
            self._reload_calibration_after_default_change()
        else:
            self._safe_status_message("Failed to save workspace configuration", 5000)

    def _handle_clear_workspace_calibration(self) -> None:
        """Clear the workspace default calibration, also when it is broken."""
        ws_config = get_workspace_config_service()
        default_calib, problem = ws_config.default_calibration_status()

        if default_calib is None:
            if problem:  # the settings file itself is malformed: it is never overwritten
                QMessageBox.warning(self, "Clear Workspace Calibration", problem)
            else:
                self._safe_status_message("No workspace default calibration is set", 3000)
            return

        reply = QMessageBox.question(
            self,
            "Clear Workspace Calibration",
            "Remove the workspace default calibration?\n\n"
            "Datasets without their own calibration will no longer inherit this.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )

        if reply != QMessageBox.StandardButton.Yes:
            return

        success = ws_config.clear_default_calibration()
        if success:
            self._safe_status_message("Workspace default calibration cleared", 5000)
            self._reload_calibration_after_default_change()
        else:
            self._safe_status_message("Failed to clear workspace configuration", 5000)

    def _reload_calibration_after_default_change(self) -> None:
        """The workspace default changed: the open dataset or collection may now inherit another
        calibration, or none. Its matrices, the status line, the overlays and the report follow
        without a reopen. An imported calibration replaces every other source for the session
        (DatasetSession.import_calibration), so it stays."""
        loaded = self.session.loaded_calibration
        if loaded is None or loaded.resolution.source is CalibrationSource.IMPORTED:
            return
        self.session.reload_calibration()
        self._on_calibration_changed()

    def _on_calibration_changed(self) -> None:
        """The calibration in memory changed (a solve, an import, another workspace default):
        refresh everything that shows or uses it. The one place for this sequence."""
        self._update_calibration_status()
        self._validate_rectified_after_load()
        self.invalidate_overlay_cache()
        self._refresh_calibration_report_if_open()
        self._sync_parallax_with_calibration()
        if self.session.has_images():
            self.load_current()

    def _handle_show_workspace_calibration_info(self) -> None:
        """Show information about the workspace default calibration, and its problem when broken."""
        ws_config = get_workspace_config_service()
        default_calib, problem = ws_config.default_calibration_status()

        if default_calib is None:
            QMessageBox.information(
                self,
                "Workspace Calibration",
                problem or "No workspace default calibration is set.\n\n"
                "Use 'Set from current dataset…' to set one.",
            )
            return

        source_name = calibration_source_name(default_calib.source_dataset, self.session.workspace_root)
        info_lines = [f"Source dataset: {source_name or 'unknown'}"]
        if default_calib.intrinsic_path:
            exists = "✓" if default_calib.intrinsic_path.is_file() else "✗ (missing)"
            info_lines.append(f"\nIntrinsic: {exists}\n  {default_calib.intrinsic_path}")
        if default_calib.extrinsic_path:
            exists = "✓" if default_calib.extrinsic_path.is_file() else "✗ (missing)"
            info_lines.append(f"\nExtrinsic: {exists}\n  {default_calib.extrinsic_path}")
        if problem:
            info_lines.append(f"\n✗ {problem}")

        QMessageBox.information(
            self,
            "Workspace Default Calibration",
            "\n".join(info_lines),
        )

    def _handle_workspace_refresh(self) -> None:
        workspace_path = self._workspace_path_or_warn()
        if not workspace_path or not getattr(self, "workspace_panel", None):
            return
        panel = self.workspace_panel
        if panel is not None:
            panel.set_workspace_dir(workspace_path, force_refresh=True)
            panel.refresh_workspace()
        if hasattr(self.ui, "tab_widget"):
            self.ui.tab_widget.setCurrentWidget(getattr(self.ui, "tab_workspace", None))

    def _open_workspace_entry(self, info) -> None:
        path = Path(info.path)
        is_coll = getattr(info, "is_collection", False)
        log_debug(f"_open_workspace_entry: name={info.name}, path={path}, is_collection={is_coll}", "VIEWER")
        if is_coll:
            self._load_collection(path)
        else:
            self._load_dataset(path)
        self._show_dataset_tab_if_loaded()

    def _show_dataset_tab_if_loaded(self) -> None:
        """After the user opens a dataset or collection, show it (the tab does not switch alone)."""
        if self.session.has_images() and hasattr(self.ui, "tab_widget"):
            self.ui.tab_widget.setCurrentWidget(self.ui.tab_dataset)

    # ------------------------------------------------------------------
    # Workspace operations and the open dataset
    # ------------------------------------------------------------------
    # Workspace operations write the dataset caches and move files through their own
    # sessions. The open dataset or collection is saved before them, so they start from
    # its pending changes, and read again after them, so the viewer never saves back a
    # state that predates the operation. Its locks stay held throughout (_HeldDataset.locks):
    # the operation's sessions take them again within this process, and no other process
    # can take the dataset while the viewer has it closed.

    def _workspace_folder(self) -> List[Path]:
        """The workspace, as the folder a workspace data operation changes (OperationGuard)."""
        return [Path(self.workspace_dir)] if self.workspace_dir else []

    def _refuse_moving(self, operation: str, targets: Sequence[Path]) -> Optional[str]:
        """OperationGuard's save check: why data operation ``operation`` on ``targets`` is
        refused now, None when it may run. Refused while the open dataset or collection it
        covers has cache files that cannot be saved (DatasetSession.unsavable_cache_files):
        what it moves, restores, untags or resets is recorded there. For a collection, any
        child that cannot save refuses it."""
        path = self.session.dataset_path
        if path is None or not any(_paths_overlap(path, target) for target in targets):
            return None
        unsavable = self.session.unsavable_cache_files()
        if not unsavable:
            return None
        return moving_refused_message(operation, sorted((cache.parent.name, why) for cache, why in unsavable.items()))

    def _hold_open_dataset(self, targets: Sequence[Path]) -> Tuple[bool, Optional[_HeldDataset]]:
        """Save the open dataset or collection if a workspace operation on ``targets`` covers it.

        Returns (go on, held): held is what is needed to reopen it, None when the operation
        does not touch it. go on is False when the user kept it open instead, its changes not
        saved (_save_before_closing: Cancel): the operation must not run then. The held locks
        are released by _finish_workspace_write or _end_workspace_write.
        """
        path = self.session.dataset_path
        if path is None or not any(_paths_overlap(path, target) for target in targets):
            return True, None
        # Held before the save, whose wait processes events: what is saved is what is held.
        held = _HeldDataset(Path(path), self.session.loaded_kind == "collection", self._current_base(),
                            self.session.hold_locks(), tuple(self.session.get_all_bases()))
        try:
            check = self._save_before_closing()
        except BaseException:
            _release_held(held)
            raise
        if not check.proceed:
            _release_held(held)
            return False, None
        return True, held._replace(not_saved=tuple(cache.parent for cache in check.not_saved))

    @staticmethod
    def _changes_not_saved(held: Optional[_HeldDataset]) -> Tuple[Path, ...]:
        """The dataset folders an operation run after _hold_open_dataset skips, closed without
        their changes (_HeldDataset.not_saved): every write it makes passes them on
        (write_datasets' changes_not_saved), which skips and names them."""
        return held.not_saved if held is not None else ()

    def _replace_workspace_reopen(self, held: Optional[_HeldDataset]) -> None:
        """Set the dataset to open when the workspace operations end, releasing the previous one."""
        previous, self._workspace_reopen = self._workspace_reopen, held
        if previous is not held:
            _release_held(previous)

    def _reload_held_dataset(self, held: _HeldDataset) -> None:
        """Read a dataset or collection again after a workspace operation, at the same image."""
        # The state in memory predates the operation: drop it unsaved (it was saved, or the user
        # chose what to do with it, when it was held: _hold_open_dataset).
        if self.cache_timer.isActive():
            self.cache_timer.stop()
        self.session.discard_unsaved_changes()
        waiting = self._locked_open  # reopening is not a new load: keep waiting for the other dataset
        if held.is_collection:
            self._load_collection(held.path, reload=True)
        else:
            self._load_dataset(held.path, reload=True)
        if waiting is not None and self._locked_open is None:
            self._wait_for_locked_open(waiting)
        index = index_after_change(self.session.get_all_bases(), held.bases, held.base)
        if index is not None and index != self.current_index:
            self.current_index = index
            self.load_current()

    def _finish_workspace_write(self, held: Optional[_HeldDataset], written: Sequence[Path]) -> None:
        """End of an operation run here: reload the held dataset if the operation wrote it, or
        if it was held without its changes (copied elsewhere or discarded): the session still
        holds them, and its next save would write what the user did not keep."""
        try:
            if held is not None and (held.not_saved
                                     or any(_paths_overlap(held.path, path) for path in written)):
                self._reload_held_dataset(held)
        finally:
            _release_held(held)

    def _begin_workspace_write(self, targets: List[Path]) -> Optional[Tuple[Path, ...]]:
        """Start of a workspace panel operation (WorkspacePanel's begin_write hook): None when
        it may not start; otherwise the dataset folders it must skip, closed without their
        changes (_changes_not_saved). Each start is followed by one _end_workspace_write
        (writeFinished).

        The viewer stays usable while it runs, so a dataset it changes is also closed until
        the operation ends: the viewer can then neither edit nor save a state that the
        operation is changing. None, with nothing changed, when the user keeps that dataset
        open instead (its changes could not be saved: _save_before_closing). An error leaves
        nothing changed either, and propagates to the panel, which does not start.
        """
        go_on, held = self._hold_open_dataset(targets)
        if not go_on:
            return None
        added = [Path(target) for target in targets]
        self._workspace_write_count += 1
        self._workspace_write_targets.extend(added)
        try:
            if held is not None:
                self._replace_workspace_reopen(held)
                self._reset_runtime_state()
                self._show_empty_state()
                self.lwir_view.set_placeholder(MSG_WORKSPACE_WRITE_RUNNING)
                self.vis_view.set_placeholder(MSG_WORKSPACE_WRITE_RUNNING)
        except BaseException:
            self._workspace_write_count -= 1
            for target in added:
                self._workspace_write_targets.remove(target)
            if held is not None and self._workspace_reopen is held:
                self._workspace_reopen = None
            _release_held(held)
            raise
        return self._changes_not_saved(held)

    def _end_workspace_write(self) -> None:
        """End of a workspace panel operation (WorkspacePanel.writeFinished)."""
        self._workspace_write_count = max(0, self._workspace_write_count - 1)
        if self._workspace_write_count:
            return  # another operation still runs: reopen when it ends
        self._workspace_write_targets.clear()
        held, self._workspace_reopen = self._workspace_reopen, None
        if held is None:
            return
        try:
            self._reload_held_dataset(held)
        finally:
            _release_held(held)

    def _defer_load_during_workspace_write(self, path: Path, *, is_collection: bool) -> bool:
        """Defer opening a dataset that a background workspace operation is changing.

        Returns True if deferred: the dataset then opens when the operation ends. If not, the
        caller drops the dataset to reopen once the new one is open (_locked_session_load), so a
        cancelled open keeps it.
        """
        if not any(_paths_overlap(path, target) for target in self._workspace_write_targets):
            return False
        previous = self._workspace_reopen
        if previous is not None and _paths_overlap(previous.path, path):
            # The held dataset (or one inside it, or around it) asked for again: its locks stay
            # held until the reopen, so no other process takes it in between.
            same = same_folder(previous.path, path)
            self._workspace_reopen = _HeldDataset(Path(path), is_collection, previous.base if same else None,
                                                  previous.locks, previous.bases if same else ())
        else:
            self._replace_workspace_reopen(_HeldDataset(Path(path), is_collection, None))
        QMessageBox.information(self, "Workspace operation", MSG_WORKSPACE_WRITE_DEFERRED)
        return True

    def _defer_load_during_delete_job(self, path: Path, *, is_collection: bool) -> bool:
        """Defer opening a dataset or collection while "Delete by reason" moves the open
        dataset's files: the job records the pairs it moved (their tags, in the archive) in the
        open session when it ends (DatasetActions._record_delete_job), so the session is not
        switched under it. Returns True if deferred: it opens when the job ends
        (_open_after_delete_job); the last one asked for wins.
        """
        if not self.dataset_actions.delete_job_active:
            return False
        self._open_after_delete = (Path(path), is_collection)
        QMessageBox.information(self, "Open dataset", MSG_OPEN_AFTER_DELETE_JOB)
        return True

    def _open_after_delete_job(self) -> None:
        """At the end of "Delete by reason": open what was asked for while it ran, if anything."""
        pending, self._open_after_delete = self._open_after_delete, None
        if pending is not None and not self._is_closing:
            self._open_locked(pending[0], pending[1], take_over_foreign=False)

    def _on_workspace_note_saved(self, path: Path, note: str) -> None:
        """A note saved from the workspace table: keep the open dataset's copy in step."""
        self.session.cache_service.set_dataset_note(Path(path), note)

    def _background_workspace_scan(self, workspace_path: Path) -> None:
        worker = WorkspaceScanRunnable(workspace_path)
        self._background_jobs.append(worker)

        def _on_finished(count: int) -> None:
            self._safe_status_message(f"Workspace scan finished: {count} dataset(s)", 4000)
            try:
                self._background_jobs.remove(worker)
            except ValueError:
                pass
            self.progress_tracker.finish(config.progress_task_workspace_scan)

        worker.signals.finished.connect(_on_finished)
        self.progress_tracker.set_busy(config.progress_task_workspace_scan, "Scanning workspace…")
        self.thread_pool.start(worker)

    def _reset_runtime_state(self) -> None:
        self.current_index = 0
        self.labelling_workflow.close()  # it writes the run registry: before the reset releases the lock
        self.session.reset_state()
        self.calibration_controller.cancel_all()
        self.signature_manager.cancel_all()
        self.quality_manager.cancel_all()
        self.calibration_solver.cancel()
        self.calibration_extrinsic_solver.cancel()
        self.signature_manager.reset_epoch()
        self._reset_calibration_jobs()
        self.signature_manager.reset_progress()
        self.quality_manager.reset()
        self._clear_pending_calibration_marks()
        self.labelling_workflow.leave_manual_mode()
        self._sync_action_states()
        self.overlay_prefetcher.clear()
        self.invalidate_overlay_cache()
        self.progress_tracker.clear()
        self._update_dataset_label()
        self._update_calibration_status()

    def _bump_signature_epoch(self) -> None:
        # Reset signature cache epoch so duplicate scan reschedules after mutations.
        self.signature_manager.reset_epoch()
        self.signature_manager.reset_progress()
        self._reset_queue_progress_state()
        self.cancel_controller.clear()
        self.labelling_workflow.register_batch_cancel()  # the labelling run keeps going
        self._update_cancel_button()

    def _update_dataset_label(self) -> None:
        label = getattr(self.ui, "label_dataset_path", None)
        if not label:
            return
        if not self.session.dataset_path:
            label.setText("No dataset loaded")
            return
        path = Path(self.session.dataset_path)
        kind = self.session.loaded_kind or classify_path(path)
        if kind == "collection":
            label.setText(f"Collection: {path.name}")
        elif kind == "dataset":
            label.setText(f"Dataset: {path.name}")
        else:
            label.setText(str(path))

    def _prime_signature_scan(self, *, force: bool = False) -> None:
        result = self.signature_manager.prime(force=force)
        if result.status == "no-dataset":
            QMessageBox.information(self, "Duplicates", "Load a dataset or collection before scanning for duplicates.")
            return
        if result.status == "no-images":
            self._safe_status_message("No images available for duplicate scanning.", 4000)
            return
        if result.status == "cached":
            if force:
                self._safe_status_message("Duplicate signatures already cached.", 4000)
            return
        if result.status == "queued":
            label = "Re-running duplicate sweep" if force else "Looking for duplicates"
            self._safe_status_message(
                f"{label} in {result.total} image(s)…",
                4000,
            )
        self._update_cancel_button()

    def _handle_run_duplicate_scan_action(self) -> None:
        self._prime_signature_scan(force=True)

    def _handle_run_quality_scan(self) -> None:
        result, queued = self.quality_manager.prime(force=True)
        if result == "no-dataset":
            QMessageBox.information(self, "Quality sweep", "Load a dataset or collection first.")
            return
        if result == "no-images":
            self._safe_status_message("No images available for quality sweep.", 4000)
            return
        if queued == 0:
            self._safe_status_message("Quality sweep cached.", 3000)
            return
        self._safe_status_message(f"Scanning blur/motion in {queued} images…", 4000)

    def _handle_run_pattern_scan_action(self) -> None:
        if not require_images(self, "Pattern sweep"):
            return
        if not self.session.has_images() or not self.session.dataset_path:
            return

        patterns_dir = Path(config.patterns_dir)
        threshold = config.pattern_match_threshold
        bases = self.session.get_all_bases()
        if not bases:
            self._safe_status_message("Pattern sweep: no images.", 3000)
            return

        source = self.session.image_source
        started_on = str(self.session.dataset_path)
        total = len(bases)
        task_id = config.progress_task_patterns
        sweep_stamp = stamp(sweep_origin("patterns"))  # one stamp for the marks of this run
        swept = set(bases)
        runnable = PatternSweepRunnable(source, bases, patterns_dir=patterns_dir, threshold=threshold)

        # Start progress bar; the cancel button stops the sweep before its next image
        self.progress_tracker.start(task_id, "Pattern sweep", total)
        self.cancel_controller.register(task_id, runnable.cancel)
        self._background_jobs.append(runnable)  # the close cancels it (cancel_controller may not hold it)
        self._update_cancel_button()

        def _owns_bar() -> bool:
            # The shared task id belongs to another run only when a different handler holds
            # it (a sweep started since). No handler means this run still owns its bar: a
            # user cancel already finished it (finishing again is a no-op), and
            # cancel_controller.clear() (e.g. after a delete or restore) drops the handler
            # while the sweep keeps running.
            owner = self.cancel_controller.handler_for(task_id)
            return owner is None or owner == runnable.cancel

        def _stop_progress() -> None:
            if runnable in self._background_jobs:
                self._background_jobs.remove(runnable)
            if _owns_bar():
                self.progress_tracker.finish(task_id)
            if self.cancel_controller.handler_for(task_id) == runnable.cancel:
                self.cancel_controller.unregister(task_id)
            self._update_cancel_button()

        def _on_progress(idx: int, total: int, base: str) -> None:
            if _owns_bar():
                self.progress_tracker.update(task_id, idx, total)

        def _on_failed(message: str) -> None:
            _stop_progress()
            outcome = "not run" if runnable.not_run else "failed"
            self._safe_status_message(f"Pattern sweep {outcome}: {message}", 6000)

        def _on_finished(matched: Dict[str, str], complete: bool) -> None:
            _stop_progress()
            if str(self.session.dataset_path) != started_on:
                return  # another dataset was opened, which cancelled the sweep
            # The dataset may have changed while the sweep ran: a pair moved to the trash is
            # not marked (apply_pattern_matches), and the sweep is recorded only when it
            # compared every pair open now (a restore brings back pairs it never saw).
            present = set(self.session.get_all_bases())
            found = {base: name for base, name in matched.items() if base in present}
            match_count = self.session.apply_pattern_matches(found, sweep_stamp)
            saw_every_pair = present <= swept
            failed = runnable.failed_bases
            if complete and saw_every_pair:  # a cancelled sweep keeps its marks but is not recorded
                self.session.mark_sweep_done('patterns', failed_bases=failed)
            if match_count:
                self.invalidate_overlay_cache()
                self._update_delete_button()
                self._update_stats_panel()
                self._mark_cache_dirty()
                self.load_current()

            # Every match found, marked or not, and per pattern
            pattern_counts: Dict[str, int] = {}
            for pattern_name in found.values():
                pattern_counts[pattern_name] = pattern_counts.get(pattern_name, 0) + 1
            pattern_summary = ", ".join(f"{name}: {cnt}" for name, cnt in sorted(pattern_counts.items()))
            if complete:
                msg = f"Pattern sweep: {len(found)} match(es) (scanned {total})"
            else:
                msg = f"Pattern sweep cancelled: {len(found)} match(es) found so far"
            if pattern_summary:
                msg += f"; {pattern_summary}"
            if complete and failed:
                msg += ". " + incomplete_sweep_message(failed, total, sweep="Pattern")
            elif complete and not saw_every_pair:
                msg += ". Pairs came back from the trash while it ran: run it again to cover them"
            self._safe_status_message(msg, 8000)

            if complete or match_count:
                # Refresh the workspace summary now (parity with the duplicate sweep)
                # instead of waiting for save/close; a cancelled sweep persists the marks
                # it kept (its sweep flag stays unset).
                self._persist_and_refresh_workspace()

        runnable.signals.progress.connect(_on_progress)
        runnable.signals.failed.connect(_on_failed)
        runnable.signals.finished.connect(_on_finished)
        self.thread_pool.start(runnable)

    def _persist_and_refresh_workspace(self) -> None:
        """Persist the session cache now and, for a regular dataset, flush its handler so
        the workspace summary reflects a just-completed sweep immediately instead of on
        the next save/close. Call after setting a sweep flag on the session.

        For a collection, the flush distributes the session state to every child cache
        (distribute_to_children), which also flushes the children's handlers.
        """
        # The one flush path: waits for an in-flight background flush, so an older snapshot
        # cannot overwrite this one.
        self._flush_cache(wait=True)
        if self.session.loaded_kind != "collection" and self.session.dataset_path:
            handler = get_handler_registry().get(self.session.dataset_path)
            if handler:
                handler.force_flush()

    def _handle_quality_finished(self, blurry: int, motion: int) -> None:
        if blurry or motion:
            self.invalidate_overlay_cache()
            self._update_delete_button()
            self._update_stats_panel()
            self._mark_cache_dirty()
            self._safe_status_message(
                f"Quality sweep: blurry {blurry}, motion {motion}.",
                5000,
            )
        else:
            self._safe_status_message("Quality sweep finished: no candidates found.", 4000)
        # QualityScanManager._sweep_ended already recorded completion on the session when
        # no image failed (else sweepFailed follows); refresh the workspace summary now,
        # mirroring the pattern/duplicate sweeps.
        self._persist_and_refresh_workspace()

    # ============================================================================
    # DATASET LOADING & NAVIGATION
    # ============================================================================

    def _load_dataset(self, dir_path: Path, *, take_over_foreign: bool = False, reload: bool = False) -> None:
        """Open a dataset (saving the open one first). ``reload``: read the same dataset again
        after an operation changed it, not a new open by the user (_warn_unreadable_cache)."""
        log_debug(f"_load_dataset called: {dir_path}", "VIEWER")
        self._cancel_locked_open(reopening=dir_path)
        if (self._defer_load_during_workspace_write(dir_path, is_collection=False)
                or self._defer_load_during_delete_job(dir_path, is_collection=False)):
            return

        # CRITICAL: Flush pending cache before switching datasets
        # This ensures outliers and other changes are saved before state.reset() clears them,
        # and that a save in flight ends before the switch releases this dataset's lock.
        if not self._save_before_closing().proceed:
            return  # the user keeps the open dataset, with its changes still to save

        loaded = self._locked_session_load(dir_path, is_collection=False, take_over_foreign=take_over_foreign)
        if loaded is None:
            return  # in use or not lockable: the open dataset stays (a failed save is retried)
        self._update_calibration_status()
        self.current_index = 0
        if not loaded:
            log_warning(f"_load_dataset failed for: {dir_path}", "VIEWER")
            self._reset_runtime_state()
            self._show_empty_state()
            self.lwir_view.set_placeholder("No images found in lwir/ or visible/")
            self.vis_view.set_placeholder("No images found in lwir/ or visible/")
            return

        # Show the save status of the open dataset. The registry keeps one handler per
        # dataset across loads: link it once, and unlink the previous dataset's handler.
        handler = get_handler_registry().get_or_create(dir_path)
        if handler is not self._save_status_handler:
            if self._save_status_handler is not None:
                try:
                    self._save_status_handler.saveStatusChanged.disconnect(self._on_save_status_changed)
                except (TypeError, RuntimeError):
                    pass  # already disconnected or deleted
            handler.saveStatusChanged.connect(self._on_save_status_changed)
            self._save_status_handler = handler

        # Sweep flags are NOT re-synced from handler.summary here. The session already
        # hydrated them from .image_labels.yaml (the authoritative source), and
        # cache_service backfills them from .summary_cache.yaml when .image_labels.yaml
        # is missing. handler.summary is a long-lived cached object that mark_dirty()
        # does not refresh, so overriding from it could regress correct flags to a stale
        # value (workspace table vs loaded session disagreeing). .image_labels.yaml is
        # the single source of truth — consistent with what the workspace table derives.

        self.labelling_workflow.open(dir_path, self.session.loader)

        self.signature_manager.reset_epoch()
        self._reset_calibration_jobs()
        self.progress_tracker.clear()
        self._reset_queue_progress_state()
        self.calibration_workflow.prime_calibration_jobs(limit=config.calibration_prefetch_limit)
        # Run duplicate sweep only on first load when we have no cached signatures
        # AND sweep hasn't been marked as done
        sweep_done = self.session.state.cache_data["sweep_flags"].get("duplicates", False)
        if self.session.unreadable_cache_files():
            # Its flag cannot be read, and the end of the sweep would save: every open would
            # make a new conflict copy. Opening alone writes nothing (DatasetSession.load).
            log_info("Skipping duplicate sweep (the dataset file cannot be read)", "VIEWER")
        elif not self.session.state.signatures and not sweep_done:
            log_info("Auto-starting duplicate sweep (no signatures and not done before)", "VIEWER")
            self._prime_signature_scan()
        elif sweep_done:
            log_info("Skipping duplicate sweep (already done)", "VIEWER")
        else:
            log_info("Skipping duplicate sweep (signatures already exist)", "VIEWER")
        self.invalidate_overlay_cache()
        self.ui.btn_prev.setEnabled(True)
        self.ui.btn_next.setEnabled(True)
        self.ui.btn_prev_fast.setEnabled(True)
        self.ui.btn_next_fast.setEnabled(True)
        self.ui.btn_goto.setEnabled(True)
        self._update_dataset_window_title(force=True)
        self._update_dataset_label()
        self._update_delete_button()
        self._update_restore_menu()
        self._update_stats_panel()
        # The cache was flushed before the switch: a dirty session now means that loading
        # changed the state (DatasetSession.load); otherwise nothing is rewritten.
        if self.session.cache_dirty:
            self._mark_cache_dirty()

        # Disable rectified view if no calibration available
        self._validate_rectified_after_load()

        # Apply saved filter mode - navigate to first matching image if needed
        if self.filter_controller.filter_mode != FILTER_ALL:
            first_match = self.filter_controller.reconcile_filter_state(show_warning=False)
            if first_match is not None:
                current_base = self.session.get_base(self.current_index)
                if not current_base or not self.filter_controller.filter_accepts_base(current_base):
                    self.current_index = first_match
        self._sync_parallax_with_calibration()
        self.load_current()
        self._show_placeholder_if_all_trashed()

        # Refresh the external stereo alignment export now that calibration is loaded.
        self._export_stereo_alignment_snapshot()
        self._warn_unreadable_cache(reload=reload)
        self._warn_incomplete_dataset(reload=reload)

    def _show_placeholder_if_all_trashed(self) -> None:
        """A dataset or collection with every pair in the trash opens with nothing to show."""
        if self.session.has_images():
            return
        self.lwir_view.set_placeholder(MSG_ALL_PAIRS_TRASHED)
        self.vis_view.set_placeholder(MSG_ALL_PAIRS_TRASHED)
        self.ui.text_metadata_lwir.clear()
        self.ui.text_metadata_vis.clear()

    def _update_calibration_status(self) -> None:
        """Persistent status line: where the calibration comes from when it is not the dataset's own,
        or why it cannot be used. Empty for an own calibration, no calibration or nothing loaded."""
        loaded = self.session.loaded_calibration  # None while nothing is loaded
        resolution = loaded.resolution if loaded is not None else None
        text, tooltip = "", ""
        if resolution is not None and (resolution.broken or resolution.inherited
                                       or resolution.source is CalibrationSource.IMPORTED):
            text = "Calibration: " + calibration_source_text(
                resolution.source.value, resolution.source_dataset, resolution.problem,
                source_dir=resolution.source_dir)
        if resolution is not None and resolution.broken:
            tooltip = text
        elif resolution is not None and resolution.inherited:
            tooltip = f"{text} ({resolution.source_dir})"
        elif resolution is not None and resolution.source is CalibrationSource.IMPORTED:
            tooltip = f"{text} (not saved): {resolution.source_dataset}"
        label = self._status_calibration_label
        label.setText(label.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, 600))
        label.setToolTip(tooltip)
        color = (style.TEXT_ERROR if resolution is not None and resolution.broken
                 else "palette(mid)")
        label.setStyleSheet(f"color: {color}; padding: 0 6px;")

    def _on_save_status_changed(self, status: str) -> None:
        """Show save status in status bar."""
        # Determine if we're showing dataset or collection
        entity_type = "Collection" if self.session.loaded_kind == "collection" else "Dataset"

        messages = {
            "pending": f"⏳ Pending {entity_type.lower()} save...",
            "saving": f"💾 Saving {entity_type.lower()}...",
            "saved": f"✓ {entity_type} saved",
            "error": f"{entity_type} summary not saved (the log says why)",
        }
        msg = messages.get(status, status)
        duration = 2000 if status == "saved" else 0  # Permanent for pending/saving
        self._safe_status_message(msg, duration)

    def _load_collection(self, dir_path: Path, *, take_over_foreign: bool = False, reload: bool = False) -> None:
        """Open a collection (see _load_dataset, ``reload`` included)."""
        log_debug(f"_load_collection called: {dir_path}", "VIEWER")
        self._cancel_locked_open(reopening=dir_path)
        if (self._defer_load_during_workspace_write(dir_path, is_collection=True)
                or self._defer_load_during_delete_job(dir_path, is_collection=True)):
            return

        # CRITICAL: Flush pending cache before switching to collection
        # This ensures outliers and other changes are saved before state.reset() clears them,
        # and that a save in flight ends before the switch releases this dataset's lock.
        if not self._save_before_closing().proceed:
            return  # the user keeps the open dataset, with its changes still to save

        loaded = self._locked_session_load(dir_path, is_collection=True, take_over_foreign=take_over_foreign)
        if loaded is None:
            return  # in use or not lockable: the open dataset stays (a failed save is retried)
        self._update_calibration_status()
        self.current_index = 0
        if not loaded:
            log_debug(f"_load_collection failed for: {dir_path}", "VIEWER")
            self._reset_runtime_state()
            self._show_empty_state()
            self.lwir_view.set_placeholder("No datasets found in collection")
            self.vis_view.set_placeholder("No datasets found in collection")
            return
        # Use a safe filter default for collections to avoid empty views if a prior filter was active.
        # NOTE: Collections don't show save status because they don't have a session.
        # Changes in collections are saved by their child datasets, not by the collection itself.

        self.filter_controller.filter_mode = FILTER_ALL
        self.filter_controller.reconcile_filter_state(show_warning=False)

        self.labelling_workflow.open(dir_path, self.session.collection)

        self.signature_manager.reset_epoch()
        self._reset_calibration_jobs()
        self.progress_tracker.clear()
        self._reset_queue_progress_state()
        self.calibration_workflow.prime_calibration_jobs(limit=config.calibration_prefetch_limit)
        # Collections: NO automatic sweeps - they are done via workspace sweep dialog
        log_debug("Collection loaded - sweeps must be done via workspace sweep dialog", "VIEWER")
        self.invalidate_overlay_cache()
        # Disable rectified view if no calibration available
        self._validate_rectified_after_load()
        self.load_current()
        self.ui.btn_prev.setEnabled(True)
        self.ui.btn_next.setEnabled(True)
        self.ui.btn_prev_fast.setEnabled(True)
        self.ui.btn_next_fast.setEnabled(True)
        self.ui.btn_goto.setEnabled(True)
        self._update_dataset_window_title(force=True)
        self._update_dataset_label()
        self._update_delete_button()
        self._update_restore_menu()
        self._update_stats_panel()
        # Loading imported the children's corner files and tagged the missing pairs
        # (DatasetSession.load_collection): save them.
        if self.session.cache_dirty:
            self._mark_cache_dirty()
        self._sync_parallax_with_calibration()
        if self.filter_controller.filter_mode != FILTER_ALL:
            self.filter_controller.reconcile_filter_state(show_warning=False)
        self._show_placeholder_if_all_trashed()
        self._warn_unreadable_cache(reload=reload)
        self._warn_incomplete_dataset(reload=reload)

    # ------------------------------------------------------------------
    # Datasets held by another process (dataset_lock)
    # ------------------------------------------------------------------
    def _locked_session_load(self, path: Path, *, is_collection: bool, take_over_foreign: bool) -> Optional[bool]:
        """session.load / load_collection; None, with the open dataset kept, when it cannot be locked.

        Labelling's runs of the open dataset end first, while it is still locked (the load
        releases its lock). Once locked, the dataset opened now replaces the one a workspace
        operation would reopen.
        """
        self.labelling_workflow.end_session_runs()
        try:
            if is_collection:
                loaded = self.session.load_collection(path, take_over_foreign=take_over_foreign)
            else:
                loaded = self.session.load(path, take_over_foreign=take_over_foreign)
            self._replace_workspace_reopen(None)
            # The pattern sweep of what was open stops (the duplicate and blur/motion sweeps
            # stop in _reset_queue_progress_state)
            self._cancel_background_jobs()
            return loaded
        except DatasetInUseError as err:
            log_info(f"Not opening {path}: {err}", "VIEWER")
            self._handle_dataset_in_use(path, is_collection, err)
        except LockUnavailableError as exc:
            log_warning(f"Not opening {path}: {exc}", "VIEWER")
            child = dataset_display_name(exc.path, Path(path).resolve()) if is_collection else None
            QMessageBox.warning(self, "Cannot open dataset",
                                lock_unavailable_message(path.name, str(exc), child=child))
        return None

    def _handle_dataset_in_use(self, path: Path, is_collection: bool, err: DatasetInUseError) -> None:
        """Ask what to do about a dataset (or collection children) another process holds.

        Held by a live process here: wait until it is free, or cancel. Held by another host
        (a copied lock file): take it over after a confirmation, or cancel.
        """
        holders = [f"{held.name}: {holder.describe() if holder else HOLDER_STARTING_UP}"
                   for held, holder in err.holders.items()]
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Dataset in use")
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(QMessageBox.StandardButton.Cancel)
        if err.foreign:
            box.setText(foreign_lock_message(path.name, holders))
            box.button(QMessageBox.StandardButton.Yes).setText(BUTTON_TAKE_OVER)
        else:
            box.setText(dataset_in_use_message(path.name, holders))
            box.button(QMessageBox.StandardButton.Yes).setText(BUTTON_OPEN_WHEN_FREE)
        if box.exec() != QMessageBox.StandardButton.Yes:
            return
        if err.foreign:
            confirm = QMessageBox.question(
                self,
                "Take over the lock",
                take_over_confirmation(path.name),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if confirm == QMessageBox.StandardButton.Yes:
                self._open_locked(path, is_collection, take_over_foreign=True)
            return
        self._wait_for_locked_open(_LockedOpen(Path(path), is_collection, list(err.holders)))

    def _wait_for_locked_open(self, pending: _LockedOpen) -> None:
        self._locked_open = pending
        self._locked_open_timer.start()
        self._safe_status_message(waiting_for_dataset_message(pending.path.name))

    def _busy_with_open_dataset(self) -> bool:
        """True while an action runs on the open dataset: switching datasets now would pull it
        from under the action. "Open when it is free" waits for this to end.

        - a dialog or menu (nested event loop): a flow that asks first (reset dataset, delete
          marked, ...) would act on the newly opened dataset;
        - a workspace operation: it reopens what it holds when it ends;
        - a detection (it processes events) or "Run labelling on dataset…" (in the background);
        - a data operation (OperationGuard: "Delete by reason" moving files in the background,
          or one that processes events), or a cache save in flight (its wait processes events);
        - a sweep, "Auto calibration search" or calibration solve the user started on the
          open dataset (a switch cancels it). The duplicate sweep counts only when the user
          ran it (Dataset > Run duplicate sweep): the one that starts by itself when a
          dataset opens does not hold the wait, it starts again when that dataset reopens.
        """
        return (QApplication.activeModalWidget() is not None
                or QApplication.activePopupWidget() is not None
                or self._workspace_write_count > 0
                or self.labelling_workflow.busy
                or self.operation_guard.running is not None
                or not self._cache_flush_coordinator.is_idle()
                or self._calib_search_task_id is not None
                or self.signature_manager.forced_sweep_running
                or any(self.progress_tracker.is_busy(task) for task in _DATASET_JOB_TASKS))

    def _retry_locked_open(self) -> None:
        """Poll of "Open when it is free": open the dataset once no other process here holds it.

        A lock left by another host does not block the retry: the load asks about it then.
        """
        pending = self._locked_open
        if pending is None or self._is_closing:
            self._locked_open_timer.stop()
            return
        if self._busy_with_open_dataset():
            return  # the timer keeps running: retry on a later tick
        try:
            busy = any(dataset_lock.probe(path)[0] is LockState.IN_USE for path in pending.held)
        except LockUnavailableError:
            busy = False  # the load reports it
        if busy:
            return
        self._cancel_locked_open()
        self._open_locked(pending.path, pending.is_collection, take_over_foreign=False)

    def _cancel_locked_open(self, reopening: Optional[Path] = None) -> None:
        """Stop waiting for a dataset in use (any other load replaces the wait).

        Reading the open dataset again (``reopening`` it, e.g. after a reset) keeps the wait.
        """
        current = self.session.dataset_path
        if reopening is not None and current is not None and same_folder(current, reopening):
            return
        self._locked_open_timer.stop()
        pending, self._locked_open = self._locked_open, None
        status = self.statusBar()
        if pending is not None and status is not None \
                and status.currentMessage() == waiting_for_dataset_message(pending.path.name):
            status.clearMessage()

    def _open_locked(self, path: Path, is_collection: bool, *, take_over_foreign: bool) -> None:
        if is_collection:
            self._load_collection(path, take_over_foreign=take_over_foreign)
        else:
            self._load_dataset(path, take_over_foreign=take_over_foreign)
        self._show_dataset_tab_if_loaded()

    def _current_base(self) -> Optional[str]:
        return self.session.get_base(self.current_index)

    def _on_filter_changed(self) -> None:
        """Called when filter state changes (checkbox toggled). Reloads current image."""
        self.load_current()

    def _on_filter_mode_changed(self) -> None:
        """Called when filter mode changes. Persists preferences."""
        self.session.cache_service.set_preference("filter_mode", self.filter_controller.filter_mode)

    def _schedule_deferred_load(self, _index: int = 0) -> None:
        """Restart the navigation debounce timer.

        Called on every ``indexChanged`` signal.  Instead of loading the
        image immediately (which includes expensive alignment/overlay
        rendering), we (re)start a short timer.  When the user stops
        pressing arrow keys the timer fires and ``load_current`` runs
        exactly once for the final index.
        """
        self._nav_debounce_timer.start()  # restart if already running

    def load_current(self):
        base = self._current_base()
        if not base:
            return
        self.update_status(base)
        if self.dataset_actions.is_moving(base):
            self.load_image_pair(base)  # shown as busy: nothing of it is read or detected
            return
        self.calibration_workflow.ensure_calibration_analysis(base)
        self.load_image_pair(base)
        self._update_stats_panel()
        self.signature_manager.schedule_index(self.current_index)
        if self.labelling_workflow.auto_label_active:
            self.labelling_workflow.run_auto_label_on_current()

    # ============================================================================
    # IMAGE DISPLAY & OVERLAYS
    # ============================================================================

    def update_status(self, base: str):
        total = self.session.total_pairs()
        if not total:
            self.setWindowTitle("Image Viewer")
            return
        dataset_name = Path(self.session.dataset_path).name if self.session.dataset_path else base
        if self.session.loaded_kind == "collection":
            title = f"Image Viewer - {dataset_name} ({self.current_index+1}/{total})"
        else:
            title = f"Image Viewer - {base} ({self.current_index+1}/{total})"
        filter_index, filter_total = self.navigation.filtered_position()
        if self.filter_controller.filter_mode != FILTER_ALL and filter_total:
            label = FILTER_STATUS_TITLES.get(self.filter_controller.filter_mode, "Filter")
            title += f" · {label} {filter_index}/{filter_total}"
        title += self._not_saving_title_suffix()
        self.setWindowTitle(title)
        self._status_path_label.setText(base)

    def load_image_pair(self, base: str):
        if self.dataset_actions.is_moving(base):
            # "Delete by reason" is moving it: its files may be gone already (is_moving).
            self.lwir_view.set_placeholder(MSG_PAIR_BEING_MOVED)
            self.vis_view.set_placeholder(MSG_PAIR_BEING_MOVED)
            self.ui.text_metadata_lwir.clear()
            self.ui.text_metadata_vis.clear()
            return
        display_lwir, display_vis = self._render_overlayed_pair(base)
        if display_lwir:
            self.lwir_view.set_pixmap(display_lwir)
        else:
            self.lwir_view.set_placeholder("Missing LWIR image")
        if display_vis:
            self.vis_view.set_pixmap(display_vis)
        else:
            self.vis_view.set_placeholder("Missing visible image")
        self._update_metadata_panel(base, "lwir", self.ui.text_metadata_lwir)
        self._update_metadata_panel(base, "visible", self.ui.text_metadata_vis)
        total = self.session.total_pairs()
        self.overlay_prefetcher.prepare(
            current_index=self.current_index,
            total_pairs=total,
            current_base=base,
            calibration_marked=self.state.calibration_marked,
            get_base=self.session.get_base,
        )

    def _render_overlayed_pair(self, base: str) -> Tuple[Optional[QPixmap], Optional[QPixmap]]:
        """Render overlayed image pair using OverlayOrchestrator."""
        # Sync view settings via setters (they handle cache invalidation if changed)
        self.overlay_orchestrator.set_align_mode(self._align_mode)
        self.overlay_orchestrator.set_apply_parallax_correction(self._apply_parallax_correction)
        self.overlay_orchestrator.set_parallax_offset(self._parallax_offset_h, self._parallax_offset_v)
        self.overlay_orchestrator.set_grid_mode(self.view_state.grid_mode)
        self.overlay_orchestrator.set_show_labels(self.view_state.show_labels)
        self.overlay_orchestrator.set_show_projected_labels(self.view_state.show_projected_labels)
        self.overlay_orchestrator.set_show_overlays(self.view_state.show_overlays)

        return self.overlay_orchestrator.render_pair(base)

    def prev_image(self, step: int = 1):
        log_debug(f"prev_image called (step={step}). has_images={self.session.has_images()}, current_index={self.navigation.current_index}", "NAV")
        message_label = FILTER_MESSAGE_LABELS.get(self.filter_controller.filter_mode, "filtered images")
        result = self.navigation.prev(message_label, step=step)
        log_debug(f"prev_image result={result}, new_index={self.navigation.current_index}", "NAV")

    def next_image(self, step: int = 1):
        log_debug(f"next_image called (step={step}). has_images={self.session.has_images()}, current_index={self.navigation.current_index}", "NAV")
        message_label = FILTER_MESSAGE_LABELS.get(self.filter_controller.filter_mode, "filtered images")
        result = self.navigation.next(message_label, step=step)
        log_debug(f"next_image result={result}, new_index={self.navigation.current_index}", "NAV")

    def _handle_goto_image(self):
        """Open a dialog to jump to a specific image number."""
        total = self.session.total_pairs()
        if total <= 0:
            return
        from PyQt6.QtWidgets import QInputDialog
        current_1based = self.navigation.current_index + 1
        number, ok = QInputDialog.getInt(
            self, "Go to image", f"Image number (1 – {total}):",
            value=current_1based, min=1, max=total, step=1,
        )
        if ok:
            self.navigation.jump_to(number - 1)

    def _ensure_overlay_cached(self, base: str) -> None:
        # Silent check - don't show popup, just return if no images
        if not self.session.has_images():
            return
        self._render_overlayed_pair(base)

    def _update_metadata_panel(self, base: str, type_dir: str, widget):
        self.ui_helper.update_metadata_panel(base, type_dir, widget)

    def _has_calibration_data(self) -> bool:
        loaded = self.session.loaded_calibration
        return loaded is not None and any(data for data in loaded.matrices.values() if data)

    def _validate_rectified_after_load(self) -> None:
        """Disable rectified view if no calibration is available for the loaded dataset."""
        if self.view_state.drop_rectified_without_calibration():
            # Sync UI toggle
            action = getattr(self.ui, "action_toggle_rectified", None)
            if action:
                action.blockSignals(True)
                action.setChecked(False)
                action.blockSignals(False)
            self._safe_status_message(
                "Undistort disabled: no calibration data available for this dataset", 4000
            )
            log_info("Disabled rectified view: no calibration data in loaded dataset", "VIEWER")

    def _calibration_error_thresholds(self) -> Dict[str, float]:
        """The outlier threshold of each channel on the errors of the outliers dialog's images,
        by the solvers' rule (outlier_rejection.channel_thresholds); 0.0 for a channel without
        errors. The overlays and the outliers log mark the errors above it, as the dialog does."""
        rows = self.session.build_outlier_rows(self._outlier_review_bases())
        return channel_thresholds(row_errors(rows))

    def _outlier_review_bases(self) -> List[str]:
        """The images of the outliers dialog: the calibration candidates and every outlier flag."""
        bases = set(self.state.calibration_marked)
        bases.update(self.state.calibration_outliers_extrinsic)
        bases.update(self.state.calibration_outliers_intrinsic.get("lwir", set()))
        bases.update(self.state.calibration_outliers_intrinsic.get("visible", set()))
        return sorted(bases)

    def _persist_preferences(self, **kwargs: Any) -> None:
        self.session.cache_service.set_preferences(**kwargs)

    def _handle_save_status_action(self) -> None:
        self.progress_tracker.set_busy(config.progress_task_save, "Saving dataset state…")
        try:
            # Flush session cache
            self._flush_cache(wait=True)

            # Flush handler if exists (for summary cache)
            if self.session.dataset_path:
                handler = get_handler_registry().get(self.session.dataset_path)
                if handler:
                    handler.force_flush()

            self._report_save_state("Dataset status saved.", 3000)
        finally:
            self.progress_tracker.finish(config.progress_task_save)

    def _mark_cache_dirty(self) -> None:

        self.session.mark_cache_dirty()

        # The dataset handler is marked dirty automatically when the session cache is
        # persisted: cache_writer calls HandlerRegistry.notify_cache_changed(), which
        # marks the matching handler dirty so it re-derives its summary and refreshes
        # the workspace on the next flush. (There is no viewer-held self.handler.)

        # Show brief notification that changes will be saved
        self._safe_status_message("Workspace changes pending save...", 1000)

        if not self.cache_timer.isActive():
            self.cache_timer.start()

    def _flush_cache(self, *, wait: bool = False) -> None:
        if self.cache_timer.isActive():
            self.cache_timer.stop()
        if wait:
            self._wait_for_cache_flush()
        if self.session.loaded_kind == "collection":
            # A collection writes its children here (Collection.distribute_to_children).
            for outcome in self.session.distribute_to_children():
                self._notify_if_conflict(outcome)
            self._report_save_state(None)
            return
        payload = self.session.snapshot_cache_payload()
        if not payload:
            return
        if wait:
            self._notify_if_conflict(write_cache_payload(payload))
            self._report_save_state(None)
        else:
            self._dispatch_cache_flush(payload)

    def _notify_if_conflict(self, outcome: SaveOutcome) -> None:
        """A save made on the UI thread that found its file changed on disk: ask about it
        (_handle_disk_conflict), as CacheFlushRunnable does for a background save."""
        if outcome.status == SAVE_CONFLICT:
            self._cache_flush_notifier.conflict.emit(str(outcome.cache_path), str(outcome.conflict_path or ""))

    def _open_cache_files(self) -> List[Path]:
        """The dataset cache files of what is open: the dataset's, or each collection child's."""
        name = config.dataset_cache_filename
        if self.session.loaded_kind == "collection" and self.session.collection is not None:
            return [child / name for child in self.session.collection.child_dirs.values()]
        if self.session.dataset_path:
            return [Path(self.session.dataset_path) / name]
        return []

    def _conflicted_cache_files(self) -> Dict[Path, Optional[Path]]:
        """Cache files of what is open whose saves are refused (after a conflict, or unreadable
        when opened) -> their conflict copy (None: not written). Never waits for a save in progress.

        The state belongs to what holds the entries here (cache_service.SaveBase): only
        reading the files again (a reload) clears it.
        """
        return not_saving(self.session.save_bases())

    def _not_saving_title_suffix(self) -> str:
        if self.session.unreadable_cache_files():
            return f" · {TITLE_NOT_SAVING_UNREADABLE}"
        return f" · {TITLE_NOT_SAVING}" if self._conflicted_cache_files() else ""

    def _report_save_state(self, saved_text: Optional[str], duration: int = 0) -> None:
        """Status bar after a save: ``saved_text`` (if any) only when what is open is saved. A
        save that could not be written says so (it is kept and retried by the next save); a
        refused save (after a conflict, or an unreadable file) says nothing here: the title says it."""
        failed = self.session.failed_cache_files()
        if failed:
            self._safe_status_message(save_failed_message([path.parent.name for path in failed]), 8000)
        elif saved_text is not None and not self._conflicted_cache_files():
            self._safe_status_message(saved_text, duration)

    def _warn_unreadable_cache(self, *, reload: bool = False) -> None:
        """What was just opened has cache files that cannot be read: name them, and say that
        they are kept and not saved (DatasetSession.unreadable_cache_files).

        Said when the user opens it; a ``reload`` (the dataset read again after an operation)
        says only the files not said yet, or unreadable for another reason: the window title
        keeps saying it meanwhile."""
        unreadable = self.session.unreadable_cache_files()
        new = {path: why for path, why in unreadable.items()
               if not reload or self._unreadable_warned.get(path) != why}
        self._unreadable_warned = dict(unreadable)
        if new:
            QMessageBox.warning(self, TITLE_CACHE_UNREADABLE,
                                cache_unreadable_message([(str(path), why) for path, why in new.items()]))

    def _warn_incomplete_dataset(self, *, reload: bool = False) -> None:
        """What was just opened holds a dataset whose missing pairs cannot be told (a channel
        folder missing, without images or unreadable: DatasetSession.incomplete_datasets):
        name it, and say that its pairs are not tagged. A ``reload`` says only what was not
        said yet, as _warn_unreadable_cache."""
        incomplete = {path: tuple(problems) for path, problems in self.session.incomplete_datasets().items()}
        new = {path: problems for path, problems in incomplete.items()
               if not reload or self._incomplete_warned.get(path) != problems}
        self._incomplete_warned = incomplete
        if new:
            root = Path(self.session.dataset_path) if self.session.loaded_kind == "collection" else None
            QMessageBox.warning(self, TITLE_DATASET_INCOMPLETE, incomplete_dataset_message(
                [(dataset_display_name(path, root), problems) for path, problems in new.items()]))

    def _save_before_closing(self, *, allow_cancel: bool = True) -> "_CloseCheck":
        """Save the open dataset or collection before it is closed: whether it may close now.

        The one step of every path that closes it: opening another dataset or workspace, an
        operation of the workspace that closes or reads it again, closing the app. Its changes
        are saved (waiting for a save in flight); when some cannot be (unsaved_cache_files:
        the save failed or raised, or a refused save could not write its conflict copy
        either), the save is tried again once, then the user chooses
        (unsaved_changes_dialog): Retry; Save a copy in another folder… (the changes go to a
        recovery file there, DatasetSession.save_recovery_copies); Discard changes and
        continue (after a confirmation); Cancel (only with ``allow_cancel``): nothing closes,
        the dataset stays open with its changes still to save. Nothing is lost without that
        choice, and the question always has a way on.

        The result's ``not_saved`` are the cache files closed without their changes (copied
        elsewhere or discarded): what is on disk there is not what the user saw. A file
        copied once is no longer asked about: a Retry after a copy that failed for others
        may fail for it again (a collection writes every child that differs from its file),
        and its changes are kept already. A copied file that a Retry does save is no longer
        among them.
        """
        unsaved = self._flush_before_closing()
        if unsaved:
            unsaved = self._flush_before_closing()  # tried again once before asking
        not_saved: List[Path] = []
        copied: List[Path] = []  # kept in a recovery copy: no longer pending here
        while unsaved:
            names = [path.parent.name for path in unsaved]
            choice = unsaved_changes_dialog.ask_unsaved_changes(self, names, allow_cancel=allow_cancel)
            if choice == unsaved_changes_dialog.CHOICE_CANCEL and allow_cancel:
                return _CloseCheck(False)
            if choice == unsaved_changes_dialog.CHOICE_SAVE_COPY:
                folder = QFileDialog.getExistingDirectory(self, TITLE_SAVE_COPY, str(Path.home()))
                if not folder:
                    continue
                copies, failed = self.session.save_recovery_copies(Path(folder), unsaved)
                if copies:
                    QMessageBox.information(self, TITLE_NOT_SAVED, recovery_copies_message(copies))
                if failed:
                    QMessageBox.warning(self, TITLE_NOT_SAVED, recovery_copy_failed_message(
                        Path(folder), [path.parent.name for path in failed]))
                    copied.extend(path for path in unsaved if path not in failed)
                    not_saved.extend(path for path in unsaved if path not in failed)
                    unsaved = failed
                    continue
            elif choice == unsaved_changes_dialog.CHOICE_DISCARD:
                if QMessageBox.question(self, TITLE_NOT_SAVED, discard_changes_confirmation(names),
                                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                        QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                    continue
            else:  # Retry
                flushed = self._flush_before_closing()
                # A copied file that this save wrote holds what the user saw again: not skipped
                copied = [path for path in copied if path in flushed]
                not_saved = [path for path in not_saved if path in flushed]
                unsaved = [path for path in flushed if path not in copied]
                if not unsaved and not_saved:
                    self.session.discard_unsaved_changes()  # what is left is kept in its copy
                continue
            # Copied or discarded: nothing of it is left to save here.
            not_saved.extend(unsaved)
            self.session.discard_unsaved_changes()
            break
        return _CloseCheck(True, tuple(not_saved))

    def _flush_before_closing(self) -> List[Path]:
        """Save what is open now (waiting for a save in flight); return its cache files whose
        changes are on disk nowhere (DatasetSession.unsaved_cache_files). A save that raises is
        logged and counts as not saved: a close must not lose the changes to an error."""
        try:
            self._flush_cache(wait=True)
        except Exception:  # noqa: BLE001 - reported, then the user decides (_save_before_closing)
            log_error(f"Saving before closing failed:\n{traceback.format_exc()}", "VIEWER")
            return self.session.unsaved_cache_files() or list(self.session.save_bases())
        return self.session.unsaved_cache_files()

    def _handle_disk_conflict(self, cache_path: str, conflict_path: str) -> None:
        """A save found a dataset cache file changed by another program (save_dataset_cache_file).

        conflict_path is "" when the conflict copy could not be written. The title says nothing
        is saved. The dialog waits for the event loop: a flush made while switching datasets
        must not ask to reload in the middle of the switch, and the conflicts of one flush (the
        children of a collection) are shown in one dialog. While closing, no dialog is shown:
        closeEvent warns once about every dataset not saved (_warn_not_saved_on_close).
        """
        self._refresh_window_title()
        if self._is_closing:
            return
        first = not self._pending_conflicts
        self._pending_conflicts[Path(cache_path)] = Path(conflict_path) if conflict_path else None
        if first:
            QTimer.singleShot(0, self._ask_reload_after_conflicts)

    def _ask_reload_after_conflicts(self) -> None:
        """Offer to read again the dataset (or collection) whose cache files had a conflict."""
        conflicts, self._pending_conflicts = self._pending_conflicts, {}
        if not conflicts or self._is_closing:
            return

        def _concerns_open() -> bool:
            open_dirs = [path.parent for path in self._open_cache_files()]
            return any(same_folder(cache.parent, folder) for cache in conflicts for folder in open_dirs)

        is_open = _concerns_open()
        all_kept = all(copy is not None for copy in conflicts.values())
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(TITLE_DATASET_CHANGED_ON_DISK)
        box.setText(disk_conflict_message(
            [(cache.parent.name, copy.name if copy is not None else None) for cache, copy in conflicts.items()],
            is_open=is_open))
        if not is_open:
            box.exec()
            return
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        # Reloading discards what could not be kept in a conflict copy: not the default then.
        box.setDefaultButton(QMessageBox.StandardButton.Yes if all_kept else QMessageBox.StandardButton.No)
        box.button(QMessageBox.StandardButton.Yes).setText(BUTTON_RELOAD_NOW)
        box.button(QMessageBox.StandardButton.No).setText(BUTTON_RELOAD_LATER)
        if box.exec() != QMessageBox.StandardButton.Yes:
            return
        if not _concerns_open():
            return  # another dataset was opened while asking
        # The reload drops unsaved state: save it first (a refused save rewrites the conflict
        # copy, so the copy holds everything done here), after the saves in flight.
        if not self._save_before_closing().proceed:
            return
        held = _HeldDataset(Path(self.session.dataset_path), self.session.loaded_kind == "collection",
                            self._current_base())
        self._reload_held_dataset(held)
        self._refresh_window_title()

    def _warn_not_saved_on_close(self) -> None:
        """Closing while datasets are not saved in their folder, once, without offering to
        reload: those refused after a conflict and those whose file could not be read when
        opened (where the changes made here are: the last save refreshed each conflict copy; an
        unreadable one that never saved anything is left out). Changes saved nowhere were asked
        about before (_save_before_closing)."""
        bases = self.session.save_bases()
        refused = [(cache.parent.name, base.conflict_path.name if base.conflict_path is not None else None,
                    base.unreadable is not None)
                   for cache, base in bases.items() if base.conflicted and base.copy_target is not None]
        conflicts = [(name, copy) for name, copy, unreadable in refused if not unreadable]
        unreadable = [(name, copy) for name, copy, unreadable in refused if unreadable]
        if not (conflicts or unreadable):
            return
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(TITLE_DATASET_CHANGED_ON_DISK if conflicts else TITLE_NOT_SAVED)
        box.setText(not_saved_on_close_message(conflicts, unreadable))
        box.exec()

    def _refresh_window_title(self) -> None:
        if hasattr(self.ui, "tab_widget") and self.ui.tab_widget.currentWidget() == getattr(self.ui, "tab_workspace", None):
            self._update_workspace_title()
            return
        base = self._current_base()
        if base is not None:
            self.update_status(base)
        else:
            self._update_dataset_window_title()

    def _dispatch_cache_flush(self, payload: CachePersistPayload) -> None:
        # Use coordinator for thread-safe handling of concurrent flush requests
        if not self._cache_flush_coordinator.request_flush(payload):
            # Flush is already running, payload queued as pending
            return
        runnable = CacheFlushRunnable(payload, self._cache_flush_notifier)
        self.thread_pool.start(runnable)

    def _handle_cache_flush_finished(self) -> None:
        # Centralized invalidation (workspace index + collection aggregation) after a cache write completes.
        coordinator = get_cache_coordinator()
        try:
            if self.workspace_dir:
                coordinator.set_workspace(Path(self.workspace_dir))
            if self.session.dataset_path:
                coordinator.mark_dataset_dirty(Path(self.session.dataset_path))
            coordinator.flush_workspace()
        except Exception as exc:  # noqa: BLE001
            log_warning(f"Workspace cache flush on save failed: {exc}", "VIEWER")

        # Show notification that workspace was saved, only if it was (_report_save_state)
        self._report_save_state("Workspace saved", 2000)
        # Check if there's pending work and start it
        pending = self._cache_flush_coordinator.mark_completed()
        if pending is not None:
            # mark_completed() kept inflight=True for this queued payload, so start its runnable
            # directly. Routing back through _dispatch_cache_flush() would call request_flush(),
            # see inflight=True, and re-queue it forever (never dispatched) -> lost on close.
            runnable = CacheFlushRunnable(pending, self._cache_flush_notifier)
            self.thread_pool.start(runnable)

    def _wait_for_cache_flush(self) -> None:
        if self._cache_flush_coordinator.is_idle():
            return
        loop = QEventLoop(self)

        def _check_state() -> None:
            if self._cache_flush_coordinator.is_idle():
                loop.quit()

        self._cache_flush_notifier.finished.connect(_check_state)
        _check_state()
        if self._cache_flush_coordinator.has_pending_work():
            loop.exec()
        self._cache_flush_notifier.finished.disconnect(_check_state)

    def invalidate_overlay_cache(self, base: Optional[str] = None) -> None:
        self.overlay_workflow.invalidate(base)

    def _read_label_boxes(self, base: str, channel: str) -> List[Tuple[str, float, float, float, float, QColor, bool]]:
        """Get direct labels for a channel (not projected).

        Note: Returns 7-tuple: (display, x, y, w, h, color, is_auto).
        The OverlayOrchestrator adds the is_projected flag.
        """
        overlay_boxes = self.label_service.overlay_boxes(base, channel)
        # Convert (r,g,b) tuple to QColor, keep is_auto
        return [(display, x, y, w, h, QColor(r, g, b), is_auto)
                for display, x, y, w, h, (r, g, b), is_auto in overlay_boxes]

    # ============================================================================
    # CACHE & STATE MANAGEMENT
    # ============================================================================

    def _reset_queue_progress_state(self) -> None:
        self.queue_manager.reset()
        self.signature_manager.reset_progress()
        self.quality_manager.stop()

    def _handle_progress_snapshot(self, snapshot) -> None:
        if self.progress_panel:
            self.progress_panel.set_snapshot(snapshot)
        # Also update outlier dialog if open
        if self._outlier_dialog and self._outlier_dialog.isVisible():
            self._outlier_dialog.set_progress(snapshot)

    def _handle_calibration_activity_changed(self, pending: int) -> None:
        # Suppress the queue-level tqdm bar while auto-search is running — auto-search
        # already has its own "Auto-search calibration" bar, showing both is confusing.
        suppress_tqdm = bool(getattr(self, "_calib_search_task_id", None))
        self.queue_manager.update(
            pending=pending,
            label="Detecting chessboards",
            task_id=config.progress_task_detection,
            cancel_handler=self.calibration_controller.cancel_all,
            suppress_tqdm=suppress_tqdm,
        )
        # When the queue goes idle, force-close the auto-search task if still open
        # (covers cancellations and detection failures that skip calibrationDetectionCompleted)
        if pending <= 0 and getattr(self, "_calib_search_task_id", None):
            self.progress_tracker.finish(self._calib_search_task_id)
            self._calib_search_task_id = None
        self._update_cancel_button()

    def _reset_calibration_jobs(self) -> None:
        self.calibration_controller.reset()

    def _clear_pending_calibration_marks(self) -> None:
        self.calibration_queue.clear()

    def defer_calibration_analysis(self, base: Optional[str], *, force: bool = False) -> None:
        self.calibration_queue.defer(base, force=force)

    def cancel_deferred_calibration(self, base: Optional[str]) -> None:
        """Stop the detection of ``base``, queued or running: a candidate the person unmarks
        stays unmarked, so a result that arrives later is dropped (CalibrationController.cancel)."""
        self.calibration_queue.cancel(base)
        if base:
            self.calibration_controller.cancel(base)

    def _handle_signature_ready(
        self,
        index: int,
        base: str,
        lwir_sig: Optional[bytes],
        vis_sig: Optional[bytes],
    ) -> None:
        if not self.session.has_images():  # dataset closed while the scan ran
            return
        total = self.session.total_pairs()
        if index >= total or index < 0:
            return
        changed, duplicates = self.session.apply_signatures(
            index, lwir_sig, vis_sig, self.signature_manager.mark_stamp())
        if not changed:
            return
        # Signatures alone are runtime state: only a new duplicate mark (apply_signatures
        # then marks the session dirty) needs a save, so browsing rewrites nothing.
        if self.session.cache_dirty:
            self._mark_cache_dirty()
        if not duplicates:
            return
        for duplicate in duplicates:
            self.invalidate_overlay_cache(duplicate)
        self._update_delete_button()
        current_base = self._current_base()
        if current_base in duplicates:
            self.load_image_pair(current_base)
            self._update_stats_panel()

    def _handle_signature_failed(self, base: str, message: str) -> None:
        self._safe_status_message(f"Duplicate analysis failed for {base}: {message}", 4000)

    def _handle_signature_sweep_completed(self) -> None:
        """Save the completed duplicate sweep (SignatureScanManager recorded it) and refresh the
        workspace summary.

        Only a sweep in which every image got its signatures arrives here (a cancelled or
        partly failed one reports sweepFailed). With a collection open, the flush
        distributes the flag to every child cache.
        """
        log_info("Duplicate sweep completed successfully", "VIEWER")
        # Its end may have taken back stale duplicate marks (settle_duplicate_marks)
        self.invalidate_overlay_cache()
        self._update_delete_button()
        self._update_stats_panel()
        self.load_current()
        self._persist_and_refresh_workspace()

    def _handle_sweep_failed(self, summary: str) -> None:
        """A cancelled or partly failed duplicate or quality sweep is not recorded as done; in
        a collection, the children it went through whole are (DatasetSession.mark_sweep_done),
        and are saved."""
        log_warning(summary, "VIEWER")
        self._safe_status_message(summary, 6000)
        if self.session.cache_dirty:
            self._mark_cache_dirty()

    def _handle_calibration_detection_error(self, base: str, message: str) -> None:
        """Count detection errors during an auto-search so the summary can report them."""
        if getattr(self, "_calib_search_task_id", None) and base in self._calib_search_pending:
            self._calib_search_errors.add(base)

    def _handle_calibration_detection_completed(self, base: str, has_detection: bool) -> None:
        """Handle calibration detection completed signal for auto-search progress tracking."""
        # Check if we have an active auto-search in progress
        if not hasattr(self, "_calib_search_task_id") or not self._calib_search_task_id:
            return
        if base not in self._calib_search_pending:
            return  # not a base of this search, or already counted
        self._calib_search_pending.discard(base)
        completed = self._calib_search_total - len(self._calib_search_pending)
        if has_detection:
            self._calib_search_found += 1

        # Update tqdm progress bar
        if hasattr(self, "_calib_search_tqdm") and self._calib_search_tqdm is not None:
            self._calib_search_tqdm.update(1)

        # Update GUI progress tracker (value only, label was set in start())
        self.progress_tracker.update(
            self._calib_search_task_id,
            completed,
        )

        # Check if search is complete
        if not self._calib_search_pending:
            # Close tqdm bar
            if hasattr(self, "_calib_search_tqdm") and self._calib_search_tqdm is not None:
                self._calib_search_tqdm.close()
                self._calib_search_tqdm = None

            # Finish GUI progress
            self.progress_tracker.finish(self._calib_search_task_id)
            self._calib_search_task_id = None

            # Show summary
            msg = f"Auto-search complete: found {self._calib_search_found} calibration candidates in {self._calib_search_total} images"
            if self._calib_search_errors:
                msg += f" ({len(self._calib_search_errors)} with detection errors, see log)"
                log_warning(msg, "AUTO_CALIB")
            else:
                log_info(msg, "AUTO_CALIB")
            self._safe_status_message(msg, 8000)

            # Update stats panel to reflect new calibration marks
            self._update_stats_panel()

            # Mark cache as dirty to save new auto-marked images
            self._mark_cache_dirty()

    def _on_calibration_progress(self, channel: str, message: str) -> None:
        """Live per-channel status during the intrinsic solve (channels run in parallel).

        Kept short so it fits the progress bar; the solver logs the full per-iteration
        detail (view count, etc.) to the terminal.
        """
        self._solve_progress[channel] = message
        short = {"lwir": "LWIR", "visible": "VIS"}
        label = " · ".join(
            f"{short.get(ch, ch.upper())} {msg}" for ch, msg in self._solve_progress.items()
        )
        self.progress_tracker.set_busy(config.progress_task_solver, label)

    def _handle_calibration_solved(self, payload: Dict[str, Any]) -> None:
        """The intrinsic solve saved its files: apply it (calibration_store.apply_saved_solve)."""
        self.progress_tracker.finish(config.progress_task_solver)
        self.cancel_controller.unregister(config.progress_task_solver)
        self._update_cancel_button()
        channels = payload.get("channels", {}) if isinstance(payload, dict) else {}
        if not channels:
            self._safe_status_message("Calibration solver returned no data.", 4000)
            return
        # Clears a collection's stale per-child calibration files, reloads the calibration from
        # the files the solver wrote (as after a reopen) and replaces the automatic outlier flags
        # of the channels solved by the views the solver rejected.
        applied = apply_saved_solve(self.session, payload, stereo=False)
        if not applied.applied:  # solved for a dataset that is no longer open
            self._safe_status_message(f"Calibration saved to {payload.get(RESULT_FILE_PATH)}", 8000)
            return
        if applied.children_cleared:
            self._safe_status_message(f"Cleared {applied.children_cleared} stale child calibration file(s).", 4000)
        rejected_total = sum(len(bases) for bases in applied.rejected.values())
        self._mark_cache_dirty()
        self._on_calibration_changed()
        file_path = payload.get(RESULT_FILE_PATH)
        message = f"Calibration saved to {Path(file_path).name}" if file_path else "Calibration matrices updated."
        if rejected_total:
            message += f" ({rejected_total} outlier view(s) auto-excluded)"
        message += _solve_notes(payload)
        self._safe_status_message(message, 8000)
        self._update_stats_panel()
        self._refresh_outlier_dialog_rows()
        self._warn_if_unreliable(
            "Intrinsic calibration",
            [(ch.upper(), data) for ch, data in channels.items() if isinstance(data, dict)],
        )

    def _open_calibration_outlier_dialog(self) -> None:
        if not require_dataset(self, "Calibration outliers"):
            return
        bases = self._outlier_review_bases()
        if not bases:
            QMessageBox.information(self, "Calibration outliers", "No calibration images to review.")
            return
        rows = self.session.build_outlier_rows(bases)

        # Save outliers table to logs
        try:

            # Convert rows format to outliers_data format
            outliers_data = {"lwir": [], "visible": [], "stereo": []}
            for row in rows:
                base = row.get("base", "")
                for channel in ["lwir", "visible", "stereo"]:
                    error = row.get(channel)
                    if isinstance(error, (int, float)) and error > 0:
                        # For now, use simple heuristic for threshold (can be enhanced)
                        # We'll compute a median-based threshold from all errors
                        outliers_data[channel].append({
                            "base": base,
                            "error": float(error),
                            "threshold": 0.0,  # Will be computed globally
                        })

            # The threshold of each channel, by the solvers' rule
            thresholds = self._calibration_error_thresholds()
            for channel, channel_outliers in outliers_data.items():
                for outlier in channel_outliers:
                    outlier["threshold"] = thresholds[channel]

            # Write table
            table_data, headers = format_outliers_table(outliers_data)
            if table_data:  # Only write if there's data
                write_table_to_log(table_data, headers, "calibration_outliers", overwrite=True)
        except Exception as e:
            log_warning(f"Failed to save outliers table: {e}", "VIEWER")

        if self._outlier_dialog and self._outlier_dialog.isVisible():
            self._outlier_dialog.update_rows(rows)
            self._outlier_dialog.raise_()
            self._outlier_dialog.activateWindow()
            return

        # Build calibration info for the dialog
        calibration_info = self._build_calibration_info()

        dialog = CalibrationOutliersDialog(
            rows,
            self,
            refresh_intrinsic_callback=self._refresh_outlier_selection_and_intrinsic,
            refresh_extrinsic_callback=self._refresh_outlier_selection_and_extrinsic,
            calibration_info=calibration_info,
        )
        dialog.setModal(False)
        dialog.setWindowModality(Qt.WindowModality.NonModal)
        self._outlier_dialog = dialog
        dialog.finished.connect(self._handle_outlier_dialog_finished)
        dialog.show()

    def _build_calibration_info(self) -> Dict[str, Any]:
        """Calibration info for the outliers dialog: the files the session applied and when they were solved."""
        info: Dict[str, Any] = {}
        if not self.session.dataset_path:
            return info
        resolution = self.session.loaded_calibration.resolution
        origin = ""
        if resolution.inherited:
            origin = " ({})".format(calibration_source_text(
                resolution.source.value, resolution.source_dataset, source_dir=resolution.source_dir,
                broken=resolution.broken))
        for kind, ref in (("intrinsic", resolution.intrinsic), ("extrinsic", resolution.extrinsic)):
            if ref is None:
                continue
            info[f"{kind}_path"] = ref.path.name + origin
            if ref.solved_at is not None:
                info[f"{kind}_date"] = ref.solved_at.astimezone().strftime("%Y-%m-%d %H:%M")
        return info

    def _apply_outlier_selection(
        self,
        include: Dict[str, Set[str]],
        exclude: Dict[str, Set[str]],
        *,
        show_status: bool,
    ) -> None:
        """Include/exclude candidates per channel, as a person chose in the outliers dialog: the
        flags that change are stamped manual (solver rejections go through apply_saved_solve)."""
        source = self.session.image_source
        if source is None:
            log_debug("No loader or collection available for outlier selection", "OUTLIERS")
            return
        valid = set(source.image_bases)

        include = {k: {b for b in include.get(k, set()) if b in valid} for k in OUTLIER_CHANNELS}
        exclude = {k: {b for b in exclude.get(k, set()) if b in valid} for k in OUTLIER_CHANNELS}

        # Log outlier changes for debugging
        total_include = sum(len(v) for v in include.values())
        total_exclude = sum(len(v) for v in exclude.values())
        log_debug(f"Applying outlier selection: include={total_include} exclude={total_exclude}", "OUTLIERS")

        # Include = clear the outlier flag, exclude = set it; only candidates are touched
        self.state.set_calibration_outliers(
            {
                channel: {**dict.fromkeys(include[channel], False), **dict.fromkeys(exclude[channel], True)}
                for channel in OUTLIER_CHANNELS
            },
            origin=ORIGIN_MANUAL,
        )
        self._mark_cache_dirty()
        self._update_stats_panel()
        changed = (
            include["lwir"]
            | include["visible"]
            | include["stereo"]
            | exclude["lwir"]
            | exclude["visible"]
            | exclude["stereo"]
        )
        current = self._current_base()
        if current in changed:
            self.invalidate_overlay_cache(current)
            self.load_current()
        if show_status:
            summary = (
                f"LWIR -{len(include['lwir'])}/+{len(exclude['lwir'])}; "
                f"Visible -{len(include['visible'])}/+{len(exclude['visible'])}; "
                f"Stereo -{len(include['stereo'])}/+{len(exclude['stereo'])}"
            )
            self._safe_status_message(f"Calibration outliers updated ({summary})", 6000)

    def _refresh_outlier_selection_and_intrinsic(self, include: Dict[str, Set[str]], exclude: Dict[str, Set[str]]) -> None:
        self._apply_outlier_selection(include, exclude, show_status=False)
        self._handle_compute_calibration_action()

    def _refresh_outlier_selection_and_extrinsic(self, include: Dict[str, Set[str]], exclude: Dict[str, Set[str]]) -> None:
        self._apply_outlier_selection(include, exclude, show_status=False)
        self._handle_compute_extrinsic_action()

    def _refresh_outlier_dialog_rows(self) -> None:
        if not self._outlier_dialog or not self._outlier_dialog.isVisible():
            return
        bases = self._outlier_review_bases()
        if not bases:
            return
        rows = self.session.build_outlier_rows(bases)
        self._outlier_dialog.update_rows(rows)

    def _handle_outlier_dialog_finished(self, _code: int) -> None:
        dialog = self._outlier_dialog
        self._outlier_dialog = None
        if not dialog:
            return
        include, exclude = dialog.selected_channel_sets()
        self._apply_outlier_selection(include, exclude, show_status=True)

    def _handle_calibration_solver_failed(self, message: str) -> None:
        self.progress_tracker.finish(config.progress_task_solver)
        self.cancel_controller.unregister(config.progress_task_solver)
        self._update_cancel_button()
        self._safe_status_message(f"Calibration solve failed: {message}", 6000)

    def _on_extrinsic_progress(self, channel: str, message: str) -> None:
        """Live status during the extrinsic (stereo) solve."""
        self.progress_tracker.set_busy(config.progress_task_extrinsic, f"Stereo · {message}")

    def _handle_extrinsic_solved(self, payload: Dict[str, Any]) -> None:
        """The stereo solve saved its files: apply it (calibration_store.apply_saved_solve)."""
        self.progress_tracker.finish(config.progress_task_extrinsic)
        self.cancel_controller.unregister(config.progress_task_extrinsic)
        self._update_cancel_button()
        # As for the intrinsic solve: stale per-child files, reload, then the rejected pairs.
        applied = apply_saved_solve(self.session, payload, stereo=True)
        if not applied.applied:  # solved for a dataset that is no longer open
            self._safe_status_message(f"Stereo calibration saved to {payload.get(RESULT_FILE_PATH)}", 8000)
            return
        auto_rejected = applied.rejected.get("stereo", set())
        self._mark_cache_dirty()
        self._on_calibration_changed()
        file_path = payload.get(RESULT_FILE_PATH)
        message = f"Stereo calibration saved to {Path(file_path).name}" if file_path else "Stereo calibration updated"
        if auto_rejected:
            message += f" ({len(auto_rejected)} outlier pair(s) auto-excluded)"
        message += _solve_notes(payload)
        self._safe_status_message(message, 8000)
        self._update_stats_panel()
        self._refresh_outlier_dialog_rows()
        self._warn_if_unreliable("Stereo calibration", [("Stereo", payload)])

    def _warn_if_unreliable(self, title: str, results: List[Tuple[str, Dict[str, Any]]]) -> None:
        """Warn once after a solve whose result was saved but flagged as unreliable."""
        flagged = [
            f"{name}: {data.get('unreliable_reason') or 'the error is above the ceiling.'}"
            for name, data in results
            if data.get("reliable") is False
        ]
        if not flagged:
            return
        QMessageBox.warning(
            self,
            title,
            "The calibration was saved, but it is unreliable:\n\n"
            + "\n\n".join(flagged)
            + "\n\nIt is also marked in the calibration report and the dataset statistics.",
        )

    def _handle_extrinsic_failed(self, message: str) -> None:
        self.progress_tracker.finish(config.progress_task_extrinsic)
        self.cancel_controller.unregister(config.progress_task_extrinsic)
        self._update_cancel_button()
        self._safe_status_message(f"Stereo calibration failed: {message}", 6000)

    def toggle_mark_current(self):
        self.marking_controller.toggle_mark_current()

    def toggle_calibration_current(self):
        base = self._current_base()
        if not base:
            return
        enable = not self.state.is_calibration_marked(base)
        if not self.dataset_actions.set_calibration_candidate(base, enable):
            return
        self.invalidate_overlay_cache(base)
        self.load_image_pair(base)
        self._update_stats_panel()
        self._mark_cache_dirty()
        self.filter_controller.reconcile_filter_state(show_warning=True)

    def import_calibration_data(self):
        self.dataset_actions.import_calibration_data()

    def export_calibration_debug(self) -> None:
        base = self._current_base()
        if not base:
            QMessageBox.information(
                self,
                "Calibration debug",
                "Load a dataset and select an image before exporting debug overlays.",
            )
            return
        results = self.state.get_calibration_results(base)
        corners = self.session.get_corners(base)  # Lazy load from disk
        if not results:
            QMessageBox.information(
                self,
                "Calibration debug",
                "No calibration detection data available yet. Run calibration detection first.",
            )
            return
        self.calibration_workflow.emit_calibration_debug(base, results, corners)

    def closeEvent(self, event):  # type: ignore[override]
        log_info("closeEvent triggered - beginning shutdown sequence", "VIEWER")

        self._is_closing = True
        # Saved first, while everything still runs: changes that cannot be saved are the
        # user's choice, and Cancel leaves the app as it was.
        if not self._save_before_closing().proceed:
            self._is_closing = False
            event.ignore()
            return
        self._cancel_locked_open()  # nothing opens while closing (the waits below process events)
        self._open_after_delete = None

        log_info("Shutting down label service...", "VIEWER")
        self.labelling_workflow.shutdown()

        log_info("Shutting down background tasks...", "VIEWER")
        self._shutdown_background_tasks()

        log_info("Flushing cache...", "VIEWER")
        # What stopping the background work recorded (Delete by reason: the pairs it moved).
        # Everything has stopped: no Cancel now, the user chooses what happens to it.
        self._save_before_closing(allow_cancel=False)
        # The summaries last: the dataset saves above mark their handlers dirty
        # (HandlerRegistry.notify_cache_changed), so .summary_cache.yaml gets their changes.
        log_info("Flushing pending handler changes...", "VIEWER")
        get_handler_registry().flush_all()
        self._warn_not_saved_on_close()

        # Saved: release the dataset locks, so a CLI can take the datasets at once.
        self._replace_workspace_reopen(None)
        self.session.reset_state()

        # Save recent datasets cache
        log_info("Saving recent datasets cache...", "VIEWER")
        self.session.cache_service.save()

        log_info("Calling parent closeEvent...", "VIEWER")
        super().closeEvent(event)
        log_info("closeEvent complete", "VIEWER")

    def _shutdown_background_tasks(self) -> None:
        # Stop timers and queues
        if self.cache_timer.isActive():
            self.cache_timer.stop()
        self.overlay_prefetcher.clear()
        self.calibration_queue.clear()
        panel = getattr(self, "workspace_panel", None)
        if panel is not None:
            try:
                panel.cancel_all()
            except Exception:
                pass
        # Cancel managers and controllers
        self.signature_manager.cancel_all()
        self.quality_manager.cancel_all()
        self.calibration_controller.cancel_all()
        self.calibration_solver.cancel()
        self.calibration_extrinsic_solver.cancel()
        self.dataset_actions.cancel_background_jobs()
        self._cancel_background_jobs()
        # Shut down pending progress/cancel state
        self.cancel_controller.clear()
        self.progress_tracker.clear()
        # Wait for the pools with no time cap: a task still running when Python exits would hit
        # a shut-down interpreter ("cannot schedule new futures after shutdown"). The tasks were
        # cancelled above and check it between stages (or images), so the wait is the step each
        # one is in. The workspace scan (_background_workspace_scan) has no cancel: it is waited for.
        self.calibration_thread_pool.waitForDone()
        self.thread_pool.waitForDone()

    def _cancel_background_jobs(self) -> None:
        """Cancel the viewer's own runnables (_background_jobs) that can be cancelled. The
        cancel_controller is not enough: its clear() (after a delete or restore) drops the
        handler of a sweep that keeps running."""
        for job in list(self._background_jobs):
            if isinstance(job, PatternSweepRunnable):  # the workspace scan only reads and cannot be cancelled
                job.cancel()

    def _handle_auto_calibration_search(self) -> None:
        """Auto-search for calibration candidates by detecting chessboards in all non-deleted images."""
        if not require_dataset(self, "Auto calibration search"):
            return

        source = self.session.image_source
        if source is None:
            return
        # Bases tagged for delete or without both channels are not scanned
        new_candidates, already_marked = chessboard_search_targets(
            source.image_bases,
            self.state.cache_data["marks"],
            self.state.cache_data["calibration"],
            source.channel_map,
        )

        if not new_candidates and not already_marked:
            QMessageBox.information(self, "Auto calibration search",
                                    "No candidate images found.\n\n"
                                    "All images are tagged for delete or miss a channel.")
            return

        # Build confirmation dialog with re-detect checkbox
        dlg = QDialog(self)
        dlg.setWindowTitle("Auto calibration search")
        layout = QVBoxLayout(dlg)
        layout.setSpacing(12)
        layout.setContentsMargins(16, 16, 16, 12)

        msg = QLabel(
            f"<b>{len(new_candidates)}</b> new images to scan"
            + (f", <b>{len(already_marked)}</b> already marked." if already_marked else ".")
        )
        msg.setWordWrap(True)
        layout.addWidget(msg)

        redetect_cb = QCheckBox("Re-detect already-marked images (clears existing corner data)")
        redetect_cb.setChecked(bool(already_marked))
        layout.addWidget(redetect_cb)

        note = QLabel("<i>Images with detected patterns will be auto-tagged as calibration candidates.</i>")
        note.setWordWrap(True)
        layout.addWidget(note)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addWidget(buttons)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        redetect = redetect_cb.isChecked()
        candidates = list(new_candidates)
        if redetect:
            candidates = list(already_marked) + candidates
            # Clear stale automatic outlier flags of re-detected images so calibration
            # re-evaluates them with the new corner data; manual exclusions stay.
            if self.state.reset_auto_outliers(OUTLIER_CHANNELS, already_marked):
                self._mark_cache_dirty()

        if not candidates:
            self._safe_status_message("No images to scan", 3000)
            return

        # Start progress tracking
        total = len(candidates)
        task_id = "calibration_search"
        self.progress_tracker.start(task_id, f"Searching calibration patterns (0/{total})", total)

        self._calib_search_total = total
        self._calib_search_pending = set(candidates)
        self._calib_search_found = 0
        self._calib_search_errors = set()
        self._calib_search_task_id = task_id

        self._calib_search_tqdm = tqdm(
            total=total,
            desc="Auto-search calibration",
            unit="img",
            leave=False,
            ncols=100,
        )

        queued = self.calibration_controller.prefetch(candidates, force=redetect)
        if queued > 0:
            self._safe_status_message(f"Searching calibration patterns in {queued} images…", 4000)
        else:
            self.progress_tracker.finish(task_id)
            self._safe_status_message("No images queued for pattern detection", 3000)

    def _ask_view_cap(
        self, available: int, default_cap: int, *, noun: str, detail: str, minimum: int,
        square_size: Optional[SolveSquareSize] = None,
    ) -> Tuple[bool, Optional[int], Optional[float]]:
        """Shared popup to cap how many views/pairs a calibration solve uses.

        Explains the time/precision trade-off and lets the user pick a number or tick
        "Use all" (disables the input → no cap). With ``square_size`` (the size the solve
        records by default, square_size_for_solve) it also asks the chessboard square side,
        filled with that size and where it comes from. Returns (ok, max_views,
        square_size_mm): ok=False if the dialog is cancelled; max_views=None means no cap (use
        every candidate); square_size_mm is the side confirmed, None without ``square_size``
        or when none is set.
        """
        from PyQt6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                                     QHBoxLayout, QSpinBox, QVBoxLayout)

        dialog = QDialog(self)
        dialog.setWindowTitle("Compute calibration")
        layout = QVBoxLayout(dialog)
        message = QLabel(detail)
        message.setWordWrap(True)
        # A top-level dialog does not size itself for the height a wrapped label needs, so the
        # text was clipped; fix the width and reserve the matching height.
        message.setMinimumWidth(520)
        message.setMinimumHeight(message.heightForWidth(520))
        layout.addWidget(message)

        row = QHBoxLayout()
        row.addWidget(QLabel(f"{noun} to keep:"))
        spin = QSpinBox()
        spin.setRange(min(minimum, available), max(1, available))
        spin.setValue(min(default_cap, available))
        row.addWidget(spin)
        use_all = QCheckBox("Use all")
        use_all.toggled.connect(spin.setDisabled)
        row.addWidget(use_all)
        row.addStretch(1)
        layout.addLayout(row)

        square_spin = None
        if square_size is not None:
            # The size the stereo translation is converted to metres with (parallax at a depth,
            # report): the solve writes it in the calibration file, which comes first.
            square_row = QHBoxLayout()
            square_row.addWidget(QLabel("Chessboard square side:"))
            square_spin = QDoubleSpinBox()
            square_spin.setDecimals(2)
            square_spin.setSuffix(" mm")
            if square_size.mm is None:
                square_spin.setRange(0.0, 1000.0)
                square_spin.setSpecialValueText("not set")
                origin = "none set"
            else:
                square_spin.setRange(0.01, 1000.0)
                origin = SQUARE_SIZE_ORIGIN[square_size.origin]
                if square_size.origin == SQUARE_SIZE_FROM_APP:
                    origin += ": check it is your board's"
            square_spin.setValue(square_size.mm or 0.0)
            square_row.addWidget(square_spin)
            square_row.addWidget(QLabel(f"({origin})"))
            square_row.addStretch(1)
            layout.addLayout(square_row)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return False, None, None
        square_size_mm = square_spin.value() if square_spin is not None and square_spin.value() > 0 else None
        return True, (None if use_all.isChecked() else spin.value()), square_size_mm

    def _ask_calibration_view_cap(
        self, views: Dict[str, AdmittedViews]
    ) -> Tuple[bool, Optional[int], Optional[float]]:
        """Intrinsic view-cap popup (per channel), on the views the solve takes, with the square
        side the solve records. Delegates to _ask_view_cap."""
        channel_counts = {channel: len(admitted.views) for channel, admitted in views.items()}
        available = max(channel_counts.get("lwir", 0), channel_counts.get("visible", 0))
        left_out = _left_out_lines(views, self.calibration_solver.pattern_size)
        detail = (
            f"Up to {channel_counts.get('lwir', 0)} LWIR and {channel_counts.get('visible', 0)} visible usable view(s)."
            + (f"\n{left_out}" if left_out else "") + "\n\n"
            "calibrateCamera time grows faster than linearly with the view count, but precision "
            "saturates from ~30-50 views, so keeping ~100-150 well-spread views gives the same result "
            "in minutes instead of ~1 hour on the full set. Views are picked by priority: direct "
            "(non-interpolated) corners, detected in both channels, and spread across image position "
            "and board pose.\n\n"
            "Outliers are still removed iteratively after the solve (robust median + MAD)."
        )
        resolution = self.session.loaded_calibration.resolution
        if resolution.inherited:
            warning = intrinsic_solve_inherited_warning(
                resolution.source.value, resolution.source_dataset, resolution.problem,
                source_dir=resolution.source_dir, broken=resolution.broken)
            detail = f"{warning}\n\n{detail}"
        return self._ask_view_cap(
            available,
            config.intrinsic_max_views_default,
            noun="Views per channel",
            detail=detail,
            minimum=config.intrinsic_reject_min_views,
            square_size=self._solve_square_size(),
        )

    def _solve_square_size(self) -> SolveSquareSize:
        """The square size an intrinsic solve of the open dataset records by default
        (square_size_for_solve); none when the workspace settings cannot be read."""
        loaded = self.session.loaded_calibration
        try:
            return square_size_for_solve(Path(self.session.dataset_path),
                                         loaded.resolution.workspace_root if loaded else None)
        except CalibrationReadError as exc:
            log_warning(f"The chessboard square size cannot be resolved: {exc}", "CALIB")
            return SolveSquareSize(None, None)

    def _handle_compute_calibration_action(self) -> None:
        if not require_dataset(self, "Calibration"):
            return

        # The views the solve takes, by its own rule (calibration_views): this loads the corner
        # files. Automatic outlier flags stay until a solve's result is saved, but their views
        # are offered again; a person's exclusions are honoured.
        pattern_size = self.calibration_solver.pattern_size
        views = intrinsic_views(self.session, pattern_size)
        if not any(admitted.views or admitted.left_out for admitted in views.values()):
            QMessageBox.information(
                self,
                "Calibration",
                "No calibration samples available.\n\n"
                "Tag images for calibration and run detection first.",
            )
            return
        if not any(admitted.enough for admitted in views.values()):
            QMessageBox.information(
                self,
                "Calibration",
                f"Need at least {MIN_VIEWS} usable views in a channel to calibrate.\n\n"
                + "\n".join(f"{channel.upper()}: " + shortfall(admitted, pattern_size=pattern_size,
                                                                image_size=admitted.image_sizes.get(channel))
                            for channel, admitted in views.items()),
            )
            return

        # Confirm + view-cap popup: explain the time/precision trade-off; the user picks a
        # per-channel cap, or ticks "Use all" to disable the cap and keep every view.
        ok, max_views, square_size_mm = self._ask_calibration_view_cap(views)
        if not ok:
            return

        # Capped per channel among the admitted views (view_selection's priority)
        samples = [sample for admitted in views.values()
                   for sample in select_views(admitted.views, max_views, pattern_size)]
        left_out = {channel: admitted.left_out for channel, admitted in views.items()}
        if self.calibration_solver.solve(samples, left_out=left_out, square_size_mm=square_size_mm):
            self._solve_progress = {}
            self.progress_tracker.set_busy(
                config.progress_task_solver,
                "Computing calibration matrices…",
            )
            self.cancel_controller.register(config.progress_task_solver, self.calibration_solver.cancel)
            self._update_cancel_button()
            self._safe_status_message("Computing calibration matrices…", 4000)

    def _handle_compute_extrinsic_action(self) -> None:
        if not require_dataset(self, "Calibration"):
            return

        # Check if intrinsic calibration is in progress
        if self.progress_tracker.is_busy(config.progress_task_solver):
            QMessageBox.warning(
                self,
                "Calibration in Progress",
                "Intrinsic calibration is currently running.\n\n"
                "Please wait for it to complete before computing extrinsic calibration, "
                "otherwise the extrinsic solver might use outdated intrinsic data.",
            )
            return

        # The pairs the stereo solve takes, by its own rule on the intrinsics in use
        # (calibration_views): this loads the corner files. As for the intrinsic solve, an
        # automatic outlier flag stays until a result is saved but its pair is offered again.
        pattern_size = self.calibration_extrinsic_solver.pattern_size
        pairs = stereo_pairs(self.session, pattern_size)
        sample_count = len(pairs.views)
        if not pairs.enough:
            QMessageBox.information(
                self,
                "Calibration",
                f"Need at least {MIN_VIEWS} calibration images with usable detections on both cameras.\n\n"
                f"Current: {shortfall(pairs, pattern_size=pattern_size, noun='pair')}.",
            )
            return
        left_out = describe_left_out(pairs.left_out, pattern_size=pattern_size, noun="pair")

        # Confirm + view-cap popup (same as intrinsic): stereoCalibrate is superlinear (~quadratic)
        # in pair count, so let the user cap the pairs (or tick "Use all"). Outlier rejection still runs.
        detail = (
            f"Up to {sample_count} usable pair(s) detected on both cameras."
            + (f"\n{left_out[:1].upper()}{left_out[1:]}." if left_out else "") + "\n\n"
            "stereoCalibrate time grows faster than linearly with the pair count (≈quadratic), while "
            "the rigid transform saturates with far fewer good pairs, so keeping ~200 well-spread pairs "
            "is much faster on large sets. Pairs are picked by priority: direct (non-interpolated) "
            "corners and spread across board pose.\n\n"
            "Pairs whose stereo reprojection error is an outlier are still removed iteratively after "
            "the solve (robust median + MAD); removed pairs appear in the calibration outlier panel."
        )
        ok, max_views, _square_size = self._ask_view_cap(
            sample_count,
            config.extrinsic_max_pairs_default,
            noun="Pairs",
            detail=detail,
            minimum=config.extrinsic_reject_min_pairs,
        )
        if not ok:
            return

        # Capped among the admitted pairs (view_selection's priority)
        samples = select_pairs(pairs.views, max_views, pattern_size)
        if self.calibration_extrinsic_solver.solve(samples, left_out=pairs.left_out):
            self.progress_tracker.set_busy(
                config.progress_task_extrinsic,
                "Computing stereo calibration…",
            )
            self.cancel_controller.register(config.progress_task_extrinsic, self.calibration_extrinsic_solver.cancel)
            self._update_cancel_button()
            self._safe_status_message("Computing stereo calibration…", 4000)

    def _handle_show_calibration_dialog(self) -> None:
        if not require_dataset(self, "Calibration"):
            return
        dialog = CalibrationCheckDialog(self, self.session.loaded_calibration)
        dialog.setModal(False)
        dialog.setWindowModality(Qt.WindowModality.NonModal)
        dialog.show()
        self._calibration_report_dialog = dialog
        dialog.destroyed.connect(lambda _obj=None: setattr(self, "_calibration_report_dialog", None))

    def _refresh_calibration_report_if_open(self) -> None:
        if not getattr(self, "_calibration_report_dialog", None):
            return
        dialog = self._calibration_report_dialog
        if not dialog or not dialog.isVisible():
            return
        dialog.refresh_data(self.session.loaded_calibration)

    def _handle_rectified_toggle(self, enabled: bool) -> None:
        # The view state saves it, redraws the image and shows the status message
        success = self.view_state.toggle_rectified(enabled)
        if not success and hasattr(self.ui, "action_toggle_rectified"):
            # Revert checkbox if validation failed
            self.ui.action_toggle_rectified.blockSignals(True)
            self.ui.action_toggle_rectified.setChecked(False)
            self.ui.action_toggle_rectified.blockSignals(False)

    def _set_grid_mode(self, mode: str) -> None:
        """Set grid display mode.

        Args:
            mode: Grid mode - "off", "thirds", or "detailed"
        """
        # Skip if we're syncing action states (avoid recursion)
        if getattr(self, "_syncing_actions", False):
            return
        self.view_state.grid_mode = mode
        self.overlay_orchestrator.set_grid_mode(mode)
        self._safe_status_message(f"Grid: {mode}", 2000)

    def _set_align_mode(self, mode: str) -> None:
        """Set stereo alignment mode.

        Args:
            mode: Alignment mode - "disabled", "full", "fov_focus", or "max_overlap"
        """
        # Skip if we're syncing action states (avoid recursion)
        if getattr(self, "_syncing_actions", False):
            return
        # Check if extrinsic calibration is available for non-disabled modes
        if mode != "disabled":
            extrinsic = self.session.calibration_extrinsic
            if not extrinsic:
                self._safe_status_message("No extrinsic calibration available. Run stereo calibration first.", 5000)
                # Force revert to disabled using the action group
                self._force_align_action("disabled")
                return

        self._align_mode = mode
        self.overlay_orchestrator.set_align_mode(mode)
        self.session.cache_service.set_preference("align_mode", mode)

        # The plane at the reference depth needs the square size: ask for it if none is known
        if mode != "disabled":
            self._ensure_square_size()

        self.invalidate_overlay_cache()

        base = self._current_base()
        if base:
            self.load_image_pair(base)

        mode_labels = {
            "disabled": "Disabled",
            "full": "Full View",
            "fov_focus": "FOV Focus",
            "max_overlap": "Max Overlap",
        }
        self._safe_status_message(f"Stereo alignment: {mode_labels.get(mode, mode)}", 2000)

    def _force_align_action(self, mode: str) -> None:
        """Force a specific alignment action to be checked, unchecking all others."""
        align_actions = {
            "disabled": getattr(self.ui, "action_align_disabled", None),
            "full": getattr(self.ui, "action_align_full", None),
            "fov_focus": getattr(self.ui, "action_align_fov_focus", None),
            "max_overlap": getattr(self.ui, "action_align_max_overlap", None),
        }
        target = align_actions.get(mode)
        if target:
            # Use the action group to handle exclusivity properly
            # First disconnect to avoid recursion, then trigger, then reconnect
            for action in align_actions.values():
                if action:
                    action.blockSignals(True)
            target.setChecked(True)
            for action in align_actions.values():
                if action:
                    action.blockSignals(False)

    def _adjust_parallax(self, dh: float, dv: float) -> None:
        """Fine-tune the parallax by *(dh, dv)* visible pixels on top of the reference depth.

        Only effective when stereo alignment is active (any mode other
        than 'disabled'). Shift+A/D change the horizontal value by -1/+1 px, and
        Shift+W/S change the vertical value by -1/+1 px.
        """
        if self._align_mode == "disabled":
            self._safe_status_message("Parallax adjustment requires stereo alignment enabled", 2000)
            return

        self._set_parallax_offset(self._parallax_offset_h + dh, self._parallax_offset_v + dv,
                                  PARALLAX_SOURCE_GUI_FINETUNED)
        self._remember_parallax_calibration()  # the fine-tuning belongs to this calibration

        base = self._current_base()
        if base:
            self.load_image_pair(base)

        self._export_stereo_alignment_snapshot()

        self._safe_status_message(
            f"Parallax fine-tuning: h={self._parallax_offset_h:+.0f} v={self._parallax_offset_v:+.0f} px "
            f"(Shift+WASD)",
            3000,
        )

    def _set_parallax_offset(self, h: float, v: float, source: str) -> None:
        """Set, apply and save the parallax fine-tuning offset and where it came from."""
        self._parallax_offset_h = h
        self._parallax_offset_v = v
        self.overlay_orchestrator.set_parallax_offset(h, v)
        self.session.cache_service.set_preference("parallax_offset_h", h)
        self.session.cache_service.set_preference("parallax_offset_v", v)
        self.session.cache_service.set_preference("parallax_source", source)
        self.invalidate_overlay_cache()

    def _reset_parallax(self) -> None:
        """Drop the fine-tuning: back to the plane at the reference depth alone."""
        self._set_parallax_offset(0.0, 0.0, PARALLAX_SOURCE_AUTO)
        self._export_stereo_alignment_snapshot()

        base = self._current_base()
        if base:
            self.load_image_pair(base)
        self._safe_status_message("Parallax fine-tuning reset", 2000)

    def _resolve_square_size_mm(self, *, ask: bool) -> Optional[float]:
        """Chessboard square side in mm of the applied calibration (effective_square_size_mm).

        Only if none is set (and `ask`), the user is asked and the value is saved in the
        workspace config. None, with the problem shown, when the workspace settings are malformed.
        """
        try:
            square_size_mm, _origin = effective_square_size_mm(self.session.loaded_calibration)
        except CalibrationReadError as exc:
            self._safe_status_message(f"Chessboard square size unknown: {exc}", 6000)
            return None
        if square_size_mm is not None:
            return square_size_mm
        if not ask:
            return None
        from PyQt6.QtWidgets import QInputDialog
        val, ok = QInputDialog.getDouble(
            self,
            "Chessboard Square Size",
            "Enter chessboard square side length (mm).\n"
            "This is needed to auto-compute the parallax correction\n"
            "for stereo alignment.",
            25.0, 1.0, 500.0, 1,
        )
        if not ok:
            return None
        ws = get_workspace_config_service()
        ws.config.calibration.square_size_mm = val
        ws.save()
        return val

    def _parallax_calibration_key(self) -> Optional[str]:
        """Fingerprint of what the fine-tuning was made for (the stereo pose, both camera
        matrices and the square size), or None when there is no stereo calibration."""
        extrinsic = self.session.calibration_extrinsic
        visible = self.session.calibration_matrices("visible") or {}
        lwir = self.session.calibration_matrices("lwir") or {}
        matrix = visible.get("camera_matrix") if isinstance(visible, dict) else None
        if extrinsic is None or not matrix:
            return None
        translation = [extrinsic.get("translation", []), extrinsic.get("rotation", []),
                       lwir.get("camera_matrix", []) if isinstance(lwir, dict) else []]

        def _flat(value: Any) -> List[float]:
            if isinstance(value, (list, tuple)):
                return [x for item in value for x in _flat(item)]
            return [float(value)]

        values = _flat(translation) + _flat(matrix) + [self._resolve_square_size_mm(ask=False) or 0.0]
        return ",".join(f"{v:.6g}" for v in values)

    def _remember_parallax_calibration(self) -> None:
        key = self._parallax_calibration_key()
        if key is not None:
            self.session.cache_service.set_preference("parallax_calibration_key", key)

    def _sync_parallax_with_calibration(self) -> None:
        """Drop the fine-tuning when the loaded calibration is not the one it was made for.

        The fine-tuning is a global preference. It is kept while the calibration stays the same;
        a dataset with a different calibration starts again from the plane at the reference depth.
        """
        key = self._parallax_calibration_key()
        if key is None or key == self.session.cache_service.get_preference("parallax_calibration_key"):
            return
        self._set_parallax_offset(0.0, 0.0, PARALLAX_SOURCE_AUTO)
        self.session.cache_service.set_preference("parallax_calibration_key", key)

    def _open_export_dialog(self) -> None:
        """Open the dataset export dialog."""
        if not self.workspace_dir:
            self._safe_status_message("Open a workspace before exporting", 3000)
            return
        from frontend.widgets.export_dialog import ExportDialog
        dialog = ExportDialog(Path(self.workspace_dir), parent=self)
        dialog.exec()

    def _open_workspace_config(self) -> None:
        """Open the workspace config YAML file in the system default editor."""
        import subprocess
        from backend.services.workspace_config import get_workspace_config_service

        ws = get_workspace_config_service()
        config_path = ws._get_config_path()
        if not config_path:
            self._safe_status_message("No workspace loaded", 2000)
            return

        # Ensure file exists (save defaults if needed)
        if not config_path.exists():
            ws.save()

        try:
            subprocess.Popen(["xdg-open", str(config_path)])
            self._safe_status_message(f"Opened {config_path.name}", 2000)
        except Exception as e:
            self._safe_status_message(f"Cannot open config: {e}", 3000)

    def _ensure_square_size(self) -> None:
        """Make sure the square size the plane at the reference depth needs is known (asked and
        saved only if none is set), then refresh the alignment snapshot."""
        if self.session.calibration_extrinsic is None:
            return
        known = self._resolve_square_size_mm(ask=False)
        if known is None and self._resolve_square_size_mm(ask=True) is not None:
            self.overlay_orchestrator.invalidate_alignment_cache()
        self._remember_parallax_calibration()
        self._export_stereo_alignment_snapshot()

    def _export_stereo_alignment_snapshot(self) -> None:
        """Dump current stereo alignment to .stereo_alignment.yaml (write-only).

        Pulls the applied calibration + parallax from the active session and refreshes the
        dataset-level export (rewritten only when the alignment changed). Skips
        silently if calibration is missing or no dataset is loaded; at a collection root, a
        child using another calibration keeps the file from being written, and an imported
        (session-only) calibration leaves the file on disk untouched. The GUI never reads
        this file back.
        """
        dataset_path = self.session.dataset_path
        if not dataset_path or self.session.loaded_calibration is None:
            return

        from config import get_config as _get_config

        collection = self.session.collection
        export_stereo_alignment(
            dataset_path,
            self.session.loaded_calibration,
            parallax_offset=(self._parallax_offset_h, self._parallax_offset_v),
            parallax_source=self.session.cache_service.get_preference("parallax_source", PARALLAX_SOURCE_AUTO),
            apply_parallax=self._apply_parallax_correction,
            reference_depth_m=_get_config().default_parallax_depth_m,
            square_size_mm=self._resolve_square_size_mm(ask=False),
            child_dirs=collection.child_dirs.values() if collection is not None else (),
        )

    def _handle_show_labels_toggle(self, enabled: bool) -> None:
        self.view_state.toggle_labels(enabled)

    def _handle_show_projected_labels_toggle(self, enabled: bool) -> None:
        self.view_state.toggle_projected_labels(enabled)

    def _handle_apply_parallax_toggle(self, enabled: bool) -> None:
        """Map through the plane at the reference depth (on) or at infinity (off), keeping the
        calibration's reprojection active."""
        self._apply_parallax_correction = enabled
        self.overlay_orchestrator.set_apply_parallax_correction(enabled)
        self.session.cache_service.set_preference("apply_parallax_correction", enabled)
        self.invalidate_overlay_cache()

        base = self._current_base()
        if base:
            self.load_image_pair(base)

        self._export_stereo_alignment_snapshot()

        status = "enabled" if enabled else "disabled"
        self._safe_status_message(f"Parallax correction: {status}", 2000)

    def _handle_show_overlays_toggle(self, enabled: bool) -> None:
        """Toggle visibility of image info overlays (status text, calibration markers, etc.)."""
        self.view_state.toggle_overlays(enabled)
        self._safe_status_message(f"Image info overlay: {'visible' if enabled else 'hidden'}", 2000)

    def clear_empty_datasets(self) -> None:
        self.dataset_actions.clear_empty_datasets()

    def delete_marked_images(self):
        debug = is_debug_enabled("viewer")
        if debug:
            log_debug(f"delete_marked_images: {len(self.state.cache_data['marks'])} images marked", "VIEWER")
        self.dataset_actions.delete_marked_images()
        if debug:
            log_debug("delete_marked_images completed", "VIEWER")

    def restore_images(self):
        debug = is_debug_enabled("viewer")
        if debug:
            log_debug(f"restore_images: {self.session.count_trash_pairs()} images in trash", "VIEWER")
        self.dataset_actions.restore_images()
        if debug:
            log_debug("restore_images completed", "VIEWER")

    def _untag_by_reason(self, reason: Optional[str], reason_label: str) -> None:
        """Untag (remove marks for) images with specific reason in current dataset."""
        self.operation_guard.run(OP_DATASET_UNTAG, self._dataset_untag_by_reason, reason, reason_label,
                                 moves=self.dataset_actions.open_folders())

    def _dataset_untag_by_reason(self, reason: Optional[str], reason_label: str) -> None:
        if not self.session.has_images():
            self._safe_status_message("No dataset loaded", 3000)
            return

        count = len(self.state.marked_bases(reason))
        if not count:
            self._safe_status_message(
                "No images tagged for deletion" if reason is None else f"No images tagged as {reason_label}", 3000
            )
            return
        what = f"'{reason_label}'" if reason else "all"
        reply = QMessageBox.question(
            self,
            f"Untag {reason_label}",
            f"Remove {what} delete tags ({count} images)?\n\n{MSG_UNTAG_IS_RESET}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        count = len(self.session.untag_by_reason(reason))
        self._update_stats_panel()
        self._safe_status_message(f"Untagged {count} {reason_label} images", 3000)

    def _restore_by_reason(self, reason: str, reason_label: str) -> None:
        """Restore the trashed pairs of the current dataset that were deleted with one reason."""
        self.dataset_actions.restore_images(reason, reason_label)

    def show_help_dialog(self):
        dialog = HelpDialog(self)
        dialog.exec()

    def show_about_dialog(self):
        dialog = AboutDialog(self)
        dialog.exec()

    def show_report_problem(self):
        """Help > Report a problem…: build an on-demand diagnostic bundle."""
        self._create_and_show_report("Help -> Report a problem")

    def offer_report_after_unclean_exit(self):
        """At startup: if the previous session did not close normally, offer a report.

        The bundle attaches that session's log (see ``crash_reporter._collect_artifacts``).
        """
        from PyQt6.QtWidgets import QMessageBox

        from common.crash_reporter import previous_session_unclean

        previous_log = previous_session_unclean()
        if previous_log is None:
            return
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Report a problem")
        box.setText("The previous session did not close normally.")
        box.setInformativeText(
            "It may have crashed, frozen, or been closed from outside the application. "
            "A diagnostic report with that session's log helps fix the problem. Create one now?"
        )
        create_btn = box.addButton("Create report", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Not now", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is create_btn:
            self._create_and_show_report(f"previous session did not close normally ({previous_log.name})")

    def _create_and_show_report(self, reason: str):
        """Build a diagnostic bundle and tell the user where it is and where to send it."""
        from PyQt6.QtWidgets import QMessageBox

        from common.crash_reporter import build_report_bundle
        from common.version_info import app_commit
        from config import APP_VERSION, PROJECT_ROOT, SUPPORT_EMAIL
        from frontend.widgets.crash_dialog import show_report_saved

        commit = app_commit(PROJECT_ROOT)

        try:
            bundle = build_report_bundle(PROJECT_ROOT, APP_VERSION, commit, reason=reason)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Report a problem", f"Could not create the report:\n{exc}")
            return

        show_report_saved(
            bundle,
            parent=self,
            icon=QMessageBox.Icon.Information,
            title="Report a problem",
            text="A diagnostic report has been created.",
            details=(
                f"Saved to:\n\n{bundle}\n\n"
                f"Please email this file to {SUPPORT_EMAIL} so the issue can be looked into."
            ),
        )

    def _show_empty_state(self):
        self.lwir_view.set_placeholder(STATUS_NO_IMAGES)
        self.vis_view.set_placeholder(STATUS_NO_IMAGES)
        self.ui.text_metadata_lwir.clear()
        self.ui.text_metadata_vis.clear()
        self.ui.btn_prev.setEnabled(False)
        self.ui.btn_next.setEnabled(False)
        self.ui.btn_prev_fast.setEnabled(False)
        self.ui.btn_next_fast.setEnabled(False)
        self.ui.btn_goto.setEnabled(False)
        self.setWindowTitle("Image Viewer")
        self.state.signatures = {}
        self.signature_manager.cancel_all()
        self._reset_calibration_jobs()
        self._clear_pending_calibration_marks()
        self.overlay_prefetcher.clear()
        self.invalidate_overlay_cache()
        self.progress_tracker.clear()
        self._reset_queue_progress_state()
        self.labelling_workflow.leave_manual_mode()
        self._sync_action_states()
        self._update_delete_button()
        self._update_restore_menu()
        self._update_stats_panel()
        self.progress_tracker.clear()

    def _update_delete_button(self):
        self.ui_helper.update_delete_button()

    def _update_restore_menu(self):
        self.ui_helper.update_restore_menu()

    def _update_stats_panel(self) -> None:
        self.ui_helper.update_stats_panel()
