"""Calibration workflow controller managing calibration targets, queuing, and debug bundles.

Collects calibration targets, manages queuing, emits debug bundles, and keeps cached results
normalized before refreshing overlays and UI state.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import QMessageBox

from backend.services.calibration.calibration_entries import ORIGIN_CHESSBOARD
from common.log_utils import log_debug

if TYPE_CHECKING:
    from backend.services.dataset_session import DatasetSession
    from backend.services.viewer_state import ViewerState
    from backend.services.calibration.calibration_debugger import CalibrationDebugger
    from backend.services.calibration.calibration_controller import CalibrationController


class CalibrationWorkflow(QObject):
    """Manages calibration workflow including target collection, queuing, and result handling."""

    calibrationUpdated = pyqtSignal(str)
    calibrationDetectionCompleted = pyqtSignal(str, bool)  # base, has_detection
    # base, message. Fired for a detection error (one channel or the whole task), always
    # before that base's calibrationDetectionCompleted. The traceback is already in the log.
    calibrationDetectionError = pyqtSignal(str, str)
    statusMessage = pyqtSignal(str, int)

    def __init__(
        self,
        session: DatasetSession,
        state: ViewerState,
        calibration_debugger: CalibrationDebugger,
        calibration_controller: CalibrationController,
        parent: Optional[QObject] = None,
        # Callbacks
        invalidate_overlay_cache: Optional[Callable[[str], None]] = None,
        load_image_pair: Optional[Callable[[str], None]] = None,
        get_current_base: Optional[Callable[[], Optional[str]]] = None,
        update_stats_panel: Optional[Callable[[], None]] = None,
        mark_cache_dirty: Optional[Callable[[], None]] = None,
    ):
        super().__init__(parent)
        self.session = session
        self.state = state
        self.calibration_debugger = calibration_debugger
        self.calibration_controller = calibration_controller

        self._invalidate_overlay_cache = invalidate_overlay_cache or (lambda base: None)
        self._load_image_pair = load_image_pair or (lambda base: None)
        self._get_current_base = get_current_base or (lambda: None)
        self._update_stats_panel = update_stats_panel or (lambda: None)
        self._mark_cache_dirty = mark_cache_dirty or (lambda: None)

    def collect_calibration_targets(self, *, force: bool = False) -> List[str]:
        """Collect bases that need calibration analysis."""
        source = self.session.image_source
        if source is None:
            return []

        pending: List[str] = []
        for base in source.image_bases:
            if not self.state.is_calibration_marked(base):
                continue
            results = self.state.get_calibration_results(base)
            # Don't load corners here - needs_corner_refresh only checks results
            # Corners will be lazy-loaded when detection is actually run
            if force or self.calibration_debugger.needs_corner_refresh(results, None):
                pending.append(base)
        return pending

    def prime_calibration_jobs(self, limit: Optional[int] = None) -> None:
        """Prefetch calibration jobs up to a limit."""
        pending = self.collect_calibration_targets()
        if limit is not None and limit > 0:
            pending = pending[:limit]
        if not pending:
            return
        queued = self.calibration_controller.prefetch(pending, force=False)
        if queued:
            self.statusMessage.emit(f"Preparando {queued} overlay(s) de calibración…", 3000)

    def handle_run_calibration_action(self, parent_widget: QObject) -> None:
        """Handle user request to run calibration detection on marked images."""
        if self.session.image_source is None:
            QMessageBox.information(parent_widget, "Calibration", "Load a dataset before running calibration detection.")
            return
        pending = self.collect_calibration_targets(force=True)
        if not pending:
            # No images marked for calibration - suggest using auto-search
            reply = QMessageBox.question(
                parent_widget,
                "Detect chessboards",
                "No images are marked as calibration candidates.\n\n"
                "Would you like to auto-search for calibration patterns in all images?\n"
                "(This will scan images not marked for deletion)",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            if reply == QMessageBox.StandardButton.Yes:
                # Trigger auto-search - parent_widget should be ImageViewer
                if hasattr(parent_widget, "_handle_auto_calibration_search"):
                    parent_widget._handle_auto_calibration_search()
            return
        reply = QMessageBox.question(
            parent_widget,
            "Detect chessboards",
            f"Run chessboard detection on {len(pending)} calibration candidate(s)?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        queued = self.calibration_controller.prefetch(pending, force=True)
        self.statusMessage.emit(f"Queued chessboard detection for {queued} image(s)", 6000)

    def ensure_calibration_analysis(self, base: str) -> None:
        """Ensure calibration analysis is scheduled for a base if needed."""
        if not self.state.is_calibration_marked(base):
            return
        results = self.state.get_calibration_results(base)
        corners = self.session.get_corners(base)  # Lazy load from disk
        if self.calibration_debugger.needs_corner_refresh(results, corners):
            if self.schedule_calibration_job(base, priority=True):
                self.statusMessage.emit(f"Analyzing calibration for {base}…", 2000)

    def emit_calibration_debug(
        self,
        base: str,
        results: Optional[Dict[str, Optional[bool]]],
        corners: Optional[Dict[str, Optional[List[List[float]]]]],
        bundle: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Emit calibration debug information and save debug bundle."""
        if not bundle:
            bundle = self.calibration_debugger.build_cached_debug_bundle(base, results, corners)
            if not bundle:
                self.statusMessage.emit(
                    f"No debug frames available for {base}. Run calibration detection first.",
                    4000,
                )
                return
        status_msg = self.calibration_debugger.format_status(
            base,
            results,
            corners,
            include_counts=True,
        )
        saved_path, log_lines = self.calibration_debugger.save_debug_bundle(base, bundle)
        if log_lines:
            for line in log_lines:
                log_debug(line, "CALIB_WORKFLOW")
        if saved_path:
            status_msg = f"{status_msg} | Debug saved to {saved_path.name}"
        self.statusMessage.emit(status_msg, 6000)

    def schedule_calibration_job(self, base: str, *, force: bool = False, priority: bool = False) -> bool:
        """Schedule a calibration job for a specific base."""
        if self.session.image_source is None or not base or not self.state.is_calibration_marked(base):
            return False
        results = self.state.get_calibration_results(base)
        corners = self.session.get_corners(base)  # Lazy load from disk
        if not force and not self.calibration_debugger.needs_corner_refresh(results, corners):
            return False
        scheduled = self.calibration_controller.schedule(
            base,
            force=force,
            priority="high" if priority else "normal",
        )
        return scheduled

    def handle_calibration_ready(
        self,
        base: str,
        results: Dict[str, Optional[bool]],
        corners: Dict[str, Optional[List[List[float]]]],
    ) -> None:
        """Store a detection: a non-candidate becomes an automatic candidate only when a board was found."""
        normalized_results = dict(results or {})
        normalized_corners = dict(corners or {})
        has_detection = any(v is True for v in normalized_results.values())

        was_candidate = self.state.is_calibration_marked(base)
        # The entry and the corners (saved with the next flush, stamped with this detection)
        if not self.session.record_calibration_detection(
            base, normalized_results, normalized_corners, origin=ORIGIN_CHESSBOARD
        ):
            # No pattern on a non-candidate: nothing is stored
            self.calibrationDetectionCompleted.emit(base, False)
            return
        if not was_candidate:
            log_debug(f"Auto-marked {base} as calibration candidate (pattern detected)", "CALIB_WORKFLOW")
        self._invalidate_overlay_cache(base)
        current = self._get_current_base()
        if current == base:
            status_msg = self.calibration_debugger.format_status(
                base,
                normalized_results,
                normalized_corners,
                include_counts=True,
            )
            self._load_image_pair(base)
            self.statusMessage.emit(status_msg, 6000)
        self._update_stats_panel()
        self._mark_cache_dirty()
        self.calibrationUpdated.emit(base)

        # Emit detection completed signal for progress tracking
        self.calibrationDetectionCompleted.emit(base, has_detection)

    def handle_calibration_channel_errors(self, base: str, errors: Dict[str, str]) -> None:
        """Report per-channel detection errors (the other channel's result is still kept)."""
        detail = "; ".join(f"{channel}: {message}" for channel, message in errors.items())
        self.statusMessage.emit(f"Chessboard detection error for {base} ({detail}), see log", 6000)
        self.calibrationDetectionError.emit(base, detail)

    def handle_calibration_failed(self, base: str, message: str) -> None:
        """Handle calibration failure."""
        self.statusMessage.emit(f"Calibration analysis failed for {base}: {message}", 6000)
        self.calibrationDetectionError.emit(base, message)
        self.calibrationDetectionCompleted.emit(base, False)
