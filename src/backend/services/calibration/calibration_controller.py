"""Schedules and manages calibration detection jobs across the dataset."""

from __future__ import annotations

from threading import Event
import time
import traceback
from typing import Dict, Iterable, Optional, Tuple

from PyQt6.QtCore import QObject, QRunnable, QThreadPool, pyqtSignal

from backend.services.base_queue_controller import BaseQueueController
from backend.services.image_source import ImageSource
from backend.utils.calibration import analyze_base
from common.log_utils import log_debug, log_info, log_warning, log_error, log_perf


class CalibrationTaskSignals(QObject):
    completed = pyqtSignal(int, str, dict, dict)
    channel_errors = pyqtSignal(int, str, dict)  # epoch, base, {channel: message}
    failed = pyqtSignal(int, str, str)
    finished = pyqtSignal(object)  # the task

    def __init__(self) -> None:
        super().__init__()


class CalibrationTask(QRunnable):
    def __init__(
        self,
        epoch: int,
        base: str,
        source: ImageSource,
        pattern_size: Tuple[int, int],
    ) -> None:
        super().__init__()
        self.epoch = epoch
        self.base = base  # Full base (namespaced for collections)
        self.source = source  # Resolves and reads the base's images (analyze_base)
        self.pattern_size = pattern_size
        self.signals = CalibrationTaskSignals()
        self._cancel_event = Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def _ensure_not_cancelled(self) -> None:
        if self._cancel_event.is_set():
            raise RuntimeError("Calibration detection cancelled")

    def run(self) -> None:  # noqa: D401
        start = time.perf_counter()
        try:
            self._ensure_not_cancelled()
            # Raises FileNotFoundError when a channel is missing. Per-channel exceptions are
            # caught and logged inside analyze_pair_images, so a failing channel no longer
            # discards the other channel's result. cancel() stops the detection between its
            # stages (DetectionCancelled), so cancel_all and the viewer's close do not wait for
            # a whole detection.
            results, corners, errors = analyze_base(
                self.source, self.base, self.pattern_size, cancel=self._cancel_event
            )
            self._ensure_not_cancelled()
            try:
                # Emitted before `completed` (same thread, queued in order) so listeners can
                # account for the errors before the completion is counted.
                if errors:
                    self.signals.channel_errors.emit(self.epoch, self.base, errors)
                self.signals.completed.emit(self.epoch, self.base, results, corners)
            except RuntimeError:
                # Signals object may be deleted if GUI closed
                pass
        except Exception as exc:  # noqa: BLE001
            if self._cancel_event.is_set():
                return  # cancelled: neither a result nor a failure; `finished` (below) still runs
            log_warning(
                f"Calibration detection task failed for {self.base}: {type(exc).__name__}: {exc}\n"
                f"{traceback.format_exc().rstrip()}",
                "CALIB",
            )
            try:
                self.signals.failed.emit(self.epoch, self.base, str(exc))
            except RuntimeError:
                # Signals object may be deleted if GUI closed
                pass
        finally:
            log_perf(f"detect base={self.base} in {time.perf_counter()-start:.3f}s")
            try:
                self.signals.finished.emit(self)
            except RuntimeError:
                # Signals object may be deleted if GUI closed
                pass


class CalibrationController(BaseQueueController[str, CalibrationTask]):
    """Manage background calibration detection tasks and emit results.

    Uses BaseQueueController for queue management, eliminating ~80 lines of duplicated code.
    """

    calibrationReady = pyqtSignal(str, dict, dict)
    calibrationChannelErrors = pyqtSignal(str, dict)  # base, {channel: message}; precedes calibrationReady
    calibrationFailed = pyqtSignal(str, str)

    def __init__(
        self,
        session,
        pattern_size: Tuple[int, int],
        thread_pool: Optional[QThreadPool] = None,
        max_workers: int = 2,
    ) -> None:
        super().__init__(thread_pool=thread_pool, max_concurrent=max_workers)
        self.session = session
        self.pattern_size = pattern_size

    # --------------------------------------------------------------
    # BaseQueueController abstract method implementations
    # --------------------------------------------------------------

    def _create_task(self, base: str) -> CalibrationTask:
        """Create calibration task for the given base.

        The task captures the current source (DatasetSession.image_source). A dataset
        switch bumps the epoch, so results of tasks created for the previous source are
        discarded.
        """
        task = CalibrationTask(self._epoch, base, self.session.image_source, self.pattern_size)
        task.signals.completed.connect(self._handle_task_completed)
        task.signals.channel_errors.connect(self._handle_task_channel_errors)
        task.signals.failed.connect(self._handle_task_failed)
        task.signals.finished.connect(self._handle_task_finished)
        return task

    def _can_schedule_item(self, base: str, force: bool) -> bool:
        """Check if base can be scheduled."""
        if not base:
            return False
        if self.session.image_source is None:
            return False
        if not force and (base in self._running or self._is_queued(base)):
            return False
        return True

    def _get_item_key(self, base: str) -> str:
        """Get key for base (base itself is the key)."""
        return base

    def _cancel_task(self, task: CalibrationTask) -> None:
        """Cancel a calibration task."""
        task.cancel()

    # --------------------------------------------------------------
    # Public API extensions
    # --------------------------------------------------------------

    def cancel(self, base: str) -> None:
        """Drop the detection of ``base``, queued or running: a result it has not delivered yet
        is discarded (_is_current), even one already on its way to the GUI thread.

        For a candidate the person unmarks: what the person did wins, so a late result does not
        make the image a candidate again nor write its corner file. The cancelled task still
        ends on its own (it checks the cancel between its stages).
        """
        self._remove_from_queue(base)
        task = self._running.pop(base, None)
        if task is not None:
            self._cancel_task(task)
            self._maybe_dispatch()
        self._emit_activity()

    def prefetch(
        self,
        bases: Iterable[str],
        *,
        force: bool = False,
    ) -> int:
        """Schedule multiple bases for detection.

        Args:
            bases: Image bases to detect
            force: Force reschedule even if queued

        Returns:
            Number of bases successfully scheduled
        """
        count = 0
        for base in bases:
            count += int(self.schedule(base, force=force))
        return count

    # --------------------------------------------------------------
    # Signal handlers
    # --------------------------------------------------------------

    def _is_current(self, epoch: int, base: str) -> bool:
        """Whether a task's signal still counts: it was created for the open source (epoch) and
        its base is still running, i.e. not cancelled (cancel) unless asked for again since (a
        detection of the same image). A task emits its result before 'finished', so while its
        result is delivered its base is still running, unless it was cancelled."""
        return epoch == self._epoch and base in self._running

    def _handle_task_completed(
        self,
        epoch: int,
        base: str,
        results: Dict,
        corners: Dict,
    ) -> None:
        if not self._is_current(epoch, base):
            return
        self.calibrationReady.emit(base, results, corners)

    def _handle_task_channel_errors(self, epoch: int, base: str, errors: Dict) -> None:
        if not self._is_current(epoch, base):
            return
        self.calibrationChannelErrors.emit(base, errors)

    def _handle_task_failed(self, epoch: int, base: str, message: str) -> None:
        if not self._is_current(epoch, base):
            return
        self.calibrationFailed.emit(base, message)

    def _handle_task_finished(self, task: CalibrationTask) -> None:
        self._mark_task_finished(task.base, task)
