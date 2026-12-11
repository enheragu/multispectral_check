"""Tracking of a GUI sweep that runs PairChannelTask jobs over every image of the open dataset.

The duplicate sweep (SignatureScanManager) and the blur/motion sweep (QualityScanManager) feed
the images of the open dataset to a PairChannelController a few at a time (TimedScanRunner) and
track them the same way: which bases are pending, done or failed, the progress bar and cancel
entry, and how the sweep ends. PairSweepManager holds that once; a subclass applies each result
and says what the end of a sweep does.

A sweep ends with exactly one outcome: _sweep_ended once every queued image got its result (with
a summary when some image could not be read), or sweepFailed when it was cancelled or a bug
stopped it.
"""
from __future__ import annotations

from typing import Callable, ClassVar, List, Optional, Set

from PyQt6.QtCore import QObject, pyqtSignal

from backend.services.dataset_session import DatasetSession
from backend.services.pair_channel_task import PairChannelController
from backend.services.progress_reporter import ProgressReporter
from backend.services.progress_tracker import ProgressTracker
from backend.services.scans.timed_scan_runner import TimedScanRunner
from backend.utils.duplicates import incomplete_sweep_message
from common.cancel_controller import CancelController


class PairSweepManager(QObject):
    """Pending/failed bookkeeping, progress and end of a sweep over the open dataset.

    Subclasses set the texts below and implement _result_ready, _result_failed and _sweep_ended.
    """

    # The summary of a sweep that did not complete (cancelled, stopped by a bug, or an image
    # that could not be read).
    sweepFailed = pyqtSignal(str)

    sweep_name: ClassVar[str]  # "<sweep_name> sweep cancelled after ..."
    progress_label: ClassVar[str]  # progress bar label
    terminal_label: ClassVar[str]  # terminal bar label, followed by the dataset name

    def __init__(
        self,
        *,
        parent: Optional[QObject],
        session: DatasetSession,
        controller: PairChannelController,
        progress_tracker: ProgressTracker,
        cancel_controller: CancelController,
        task_id: str,
        max_inflight: int,
        timer_interval_ms: int,
        on_cancel_state: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(parent)
        self.session = session
        self.state = session.state
        self.controller = controller
        self.progress_tracker = progress_tracker
        self.cancel_controller = cancel_controller
        self.task_id = task_id
        self.max_inflight = max_inflight
        self.timer_interval_ms = timer_interval_ms
        self._on_cancel_state = on_cancel_state

        self._pending: Set[str] = set()
        self._completed: Set[str] = set()
        self._failed: Set[str] = set()

        self._queue_runner = TimedScanRunner(
            parent=self,
            max_inflight=max_inflight,
            timer_interval_ms=timer_interval_ms,
            schedule_fn=self._schedule_index,
            on_progress=self._update_progress,
        )
        self._scan_target = 0
        self._progress_started = False
        # Images done in the running sweep (for the cancel summary), and how far the progress
        # bar was advanced. The bar only moves forward, so it never follows the brief
        # overshoot of `done` while the runner drains the queue.
        self._activity_done = 0
        self._reported = 0
        self._reporter: Optional[ProgressReporter] = None

        self.controller.itemReady.connect(self._handle_ready)
        self.controller.itemFailed.connect(self._handle_failed)
        self.controller.itemCrashed.connect(self._handle_crashed)
        self.controller.activityChanged.connect(self._handle_activity_changed)

    # Public API -------------------------------------------------
    def cancel_all(self) -> None:
        """Stop the running sweep, if any, and its jobs: it reports sweepFailed."""
        self.controller.cancel_all()
        self._stop_sweep("cancelled")

    # Subclass hooks ---------------------------------------------
    def _result_ready(self, index: int, base: str, lwir: object, visible: object) -> None:
        """Apply (or relay) the results of *base*."""
        raise NotImplementedError

    def _result_failed(self, base: str, message: str) -> None:
        """Report that the images of *base* could not be read."""
        raise NotImplementedError

    def _sweep_ended(self, incomplete: Optional[str], failed: List[str]) -> None:
        """Every queued image got its result; *incomplete* summarizes the *failed* images
        (None if none)."""
        raise NotImplementedError

    def _has_result(self, base: str) -> bool:  # noqa: ARG002
        """True if *base* needs no job unless forced (its result is already known)."""
        return False

    # Sweep life cycle ------------------------------------------
    def _no_images_status(self) -> Optional[str]:
        """Why there is nothing to sweep ("no-dataset", "no-images"), or None."""
        # Works for both datasets and collections
        if not self.session.has_images():
            return "no-dataset"
        if self.session.total_pairs() <= 0:
            return "no-images"
        return None

    def _start_sweep(self, targets: list[int]) -> None:
        """Queue the indices of a new sweep (none: nothing runs)."""
        self._stop_progress()
        self._scan_target = len(targets)
        self._failed.clear()
        if targets:
            self._queue_runner.start(targets)
        self._update_progress()

    def _reset_sweep(self) -> None:
        """Drop the tracking and the progress of the current sweep, without reporting it."""
        # Stop the progress before the runner reset below notifies _update_progress, so
        # that notification cannot take the emptied queue for a finished sweep.
        self._stop_progress()
        self._pending.clear()
        self._completed.clear()
        self._failed.clear()
        self._queue_runner.reset()
        if self._on_cancel_state:
            self._on_cancel_state()

    def _stop_sweep(self, cause: str) -> None:
        """_reset_sweep; a sweep that was running reports sweepFailed with *cause* ("cancelled", ...)."""
        total = self._scan_target
        was_running = self._progress_started
        done = self._activity_done
        self._reset_sweep()
        if was_running:
            self.sweepFailed.emit(f"{self.sweep_name} sweep {cause} after {done} of {total} image(s).")

    def _schedule_index(self, index: int) -> Optional[str]:
        """Runner callback: schedule the next index of the sweep."""
        return self._schedule(index, force=False)

    def _schedule(self, index: int, *, force: bool) -> Optional[str]:
        base = self.session.get_base(index)
        if not base:
            return None
        if not force:
            if base in self._pending or base in self._completed:
                return None
            if self._has_result(base):
                self._completed.add(base)
                return None
        # Track the base as pending before scheduling it: the controller reports its activity
        # from inside schedule(), and the runner has already taken the index off its queue, so
        # for the last queued image an untracked base would look like an empty sweep and end
        # it before its result is applied.
        was_pending = base in self._pending
        self._pending.add(base)
        # The item carries its source (DatasetSession.image_source)
        if self.controller.schedule((index, base, self.session.image_source)):
            return base
        # A forced sweep reaching an image still being scanned on demand is rejected by the
        # controller: that earlier scan keeps the base pending until its result is applied.
        if not was_pending:
            self._pending.discard(base)
        return None

    def _finalize_job(self, base: Optional[str], *, success: bool) -> None:
        if not base:
            return
        # Inform the runner to free the in-flight slot and advance the queue
        self._queue_runner.mark_completed(base)
        self._pending.discard(base)
        if success:
            self._completed.add(base)
            self._failed.discard(base)
        else:
            self._completed.discard(base)
            self._failed.add(base)
        self._update_progress()

    # Progress ---------------------------------------------------
    def _stop_progress(self) -> None:
        """Close the progress bars and the cancel entry of the current sweep."""
        if self._reporter is not None:
            self._reporter.finish()
            self._reporter = None
        self.progress_tracker.finish(self.task_id)
        self.cancel_controller.unregister(self.task_id)
        self._progress_started = False
        self._scan_target = 0
        self._activity_done = 0
        self._reported = 0

    def _update_progress(self) -> None:
        pending = len(self._pending) + self._queue_runner.queued_count
        total = self._scan_target
        if pending <= 0 or total <= 0:
            if self._progress_started:
                self._stop_progress()
                if pending == 0 and total > 0:
                    self._end_sweep(total)
            return
        done = max(0, min(total - pending, total))
        if not self._progress_started:
            dataset_name = self.session.dataset_path.name if self.session.dataset_path else "dataset"
            self._reporter = ProgressReporter(tracker=self.progress_tracker, task_id=self.task_id, unit="img")
            self._reporter.start(total, self.progress_label)
            self._reporter.set_description(f"{self.terminal_label} {dataset_name}")
            self.cancel_controller.register(self.task_id, self.cancel_all)
            self._progress_started = True
        if self._reporter is not None and done > self._reported:
            self._reporter.advance(done - self._reported)
            self._reported = done
        self._activity_done = done
        if self._on_cancel_state:
            self._on_cancel_state()

    def _end_sweep(self, total: int) -> None:
        """Every queued image of a sweep over *total* images got its result."""
        failed = list(self._failed)
        self._failed.clear()
        self._sweep_ended(incomplete_sweep_message(failed, total, sweep=self.sweep_name) if failed else None,
                          failed)

    # Signal handlers -------------------------------------------
    # Each result is applied before the job is finalized: finalizing the last job ends the
    # sweep, and its result must be applied by then.
    def _handle_ready(self, index: int, base: str, lwir: object, visible: object) -> None:
        self._result_ready(index, base, lwir, visible)
        self._finalize_job(base, success=True)

    def _handle_failed(self, base: str, message: str) -> None:
        self._result_failed(base, message)
        self._finalize_job(base, success=False)

    def _handle_crashed(self, base: str) -> None:  # noqa: ARG002
        """A bug while computing *base* (the crash handler reports it) stops the sweep, as it
        stops the session's sweeps (DatasetSession.run_duplicate_sweep, run_quality_sweep): the
        image is not counted as failed and the sweep is not recorded as done."""
        self.controller.cancel_all()
        self._stop_sweep("stopped by an internal error")

    def _handle_activity_changed(self, pending: int) -> None:  # noqa: ARG002
        self._update_progress()
