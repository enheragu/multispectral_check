"""Thread-pool tasks that compute one per-channel result for both images of a pair, and their controller.

The duplicate sweep (signatures) and the blur/motion sweep (quality metrics) run the same job: for one
base, compute a result for the LWIR image and one for the visible image. PairChannelTask holds that
job and its failure classification once; a subclass only says what to compute for one channel.
PairChannelController queues the tasks and relays their results for the current epoch.
"""
from __future__ import annotations

from threading import Event
from typing import ClassVar, Hashable, Optional, Tuple, Type

from PyQt6.QtCore import QObject, QRunnable, QThreadPool, pyqtSignal

from backend.services.base_queue_controller import BaseQueueController
from backend.services.image_source import ImageSource

# A scheduled sweep item: (index, base, source). The source is captured when the item is
# scheduled, so a queued item keeps resolving against the dataset it was scheduled for.
PairItem = Tuple[int, str, ImageSource]


class PairChannelTaskSignals(QObject):
    completed = pyqtSignal(int, int, str, object, object)  # epoch, index, base, lwir, visible
    failed = pyqtSignal(int, str, str)  # epoch, base, message
    crashed = pyqtSignal(int, str)  # epoch, base
    finished = pyqtSignal(object)  # the task

    def __init__(self) -> None:
        super().__init__()


class PairChannelTask(QRunnable):
    """Compute the LWIR and the visible result of one base (subclasses define _compute)."""

    def __init__(self, epoch: int, index: int, base: str, source: ImageSource) -> None:
        super().__init__()
        self.epoch = epoch
        self.index = index
        self.base = base  # Full base (namespaced for collections)
        self.source = source
        self.signals = PairChannelTaskSignals()
        self._cancel_event = Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def _compute(self, channel: str) -> object:
        """The result for the image of self.base in channel; raises ValueError/OSError for an unreadable image."""
        raise NotImplementedError

    def run(self) -> None:
        # Failures are classified as in the session's sweeps (DatasetSession.run_duplicate_sweep
        # and run_quality_sweep): only an image that cannot be read (ValueError from an
        # undecodable file, OSError) is a failed image; any other exception is a bug and reaches
        # the crash handler. The bug is reported as "crashed" first (never counted as a failed
        # image), so the scan manager stops the sweep as the session's sweep stops, instead of
        # waiting for this job forever. A cancelled task emits nothing but "finished":
        # cancel_all has already moved the controller to a new epoch.
        try:
            if self._cancel_event.is_set():
                return
            try:
                lwir_result = self._compute("lwir")
                if self._cancel_event.is_set():
                    return
                vis_result = self._compute("visible")
            except (ValueError, OSError) as exc:
                self.signals.failed.emit(self.epoch, self.base, str(exc))
                return
            except Exception:
                self.signals.crashed.emit(self.epoch, self.base)
                raise
            if self._cancel_event.is_set():
                return
            self.signals.completed.emit(self.epoch, self.index, self.base, lwir_result, vis_result)
        finally:
            self.signals.finished.emit(self)


class PairChannelController(BaseQueueController[PairItem, PairChannelTask]):
    """Queue of PairChannelTask jobs; each item carries its index, base and source.

    Subclasses set task_class. Results of an older epoch (before cancel_all) are dropped.
    """

    itemReady = pyqtSignal(int, str, object, object)  # index, base, lwir result, visible result
    itemFailed = pyqtSignal(str, str)  # base, message (an unreadable image)
    itemCrashed = pyqtSignal(str)  # base (a bug while computing it, not a failed image)

    task_class: ClassVar[Type[PairChannelTask]]

    def __init__(self, thread_pool: Optional[QThreadPool], *, max_concurrent: int) -> None:
        super().__init__(thread_pool=thread_pool, max_concurrent=max_concurrent)

    # Scheduling goes through BaseQueueController.schedule((index, base, source)), which
    # validates the item via _can_schedule_item below. Do NOT override schedule(): an earlier
    # override recursed back into schedule() and crashed the app on the first item.

    # --------------------------------------------------------------
    # BaseQueueController abstract method implementations
    # --------------------------------------------------------------

    def _create_task(self, item: PairItem) -> PairChannelTask:
        index, base, source = item
        task = self.task_class(self._epoch, index, base, source)
        task.signals.completed.connect(self._handle_task_completed)
        task.signals.failed.connect(self._handle_task_failed)
        task.signals.crashed.connect(self._handle_task_crashed)
        task.signals.finished.connect(self._handle_task_finished)
        return task

    def _can_schedule_item(self, item: PairItem, force: bool) -> bool:
        index, base, source = item
        if not base or source is None or index < 0:
            return False
        key = self._get_item_key(item)
        if not force and (key in self._running or self._is_queued(key)):
            return False
        return True

    def _get_item_key(self, item: PairItem) -> Hashable:
        """Key an item by (index, base): the source only says where to read it."""
        index, base, _source = item
        return (index, base)

    def _cancel_task(self, task: PairChannelTask) -> None:
        task.cancel()

    # --------------------------------------------------------------
    # Signal handlers
    # --------------------------------------------------------------

    def _handle_task_completed(self, epoch: int, index: int, base: str, lwir: object, vis: object) -> None:
        if epoch == self._epoch:
            self.itemReady.emit(index, base, lwir, vis)

    def _handle_task_failed(self, epoch: int, base: str, message: str) -> None:
        if epoch == self._epoch:
            self.itemFailed.emit(base, message)

    def _handle_task_crashed(self, epoch: int, base: str) -> None:
        if epoch == self._epoch:
            self.itemCrashed.emit(base)

    def _handle_task_finished(self, task: PairChannelTask) -> None:
        self._mark_task_finished((task.index, task.base), task)
