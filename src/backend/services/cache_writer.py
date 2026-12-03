"""Background cache persistence helpers for dataset state and overlay cache."""

from __future__ import annotations

from PyQt6.QtCore import QObject, QRunnable, pyqtSignal

from backend.services.cache_service import (SAVE_CONFLICT, SAVE_WRITTEN, CachePersistPayload,
                                            SaveOutcome, save_dataset_cache_file)
from common.log_utils import log_debug


def write_cache_payload(payload: CachePersistPayload) -> SaveOutcome:
    """Write a dataset cache payload to disk (the global app cache is saved by CacheService.save()).

    Concurrent writes are serialised by save_dataset_cache_file, which also refuses to replace
    a file changed on disk since the payload's entry was read (see its outcome).
    """
    import os
    debug = os.environ.get("DEBUG_CACHE", "").lower() in {"1", "true", "on"}
    # NOTE: Collections never produce a payload; they save through
    # DatasetSession.distribute_to_children() (each child writes its own cache).
    if debug:
        log_debug(f"Writing dataset cache: {payload.dataset_cache_path.parent.name}", "CACHE_WRITE")
    outcome = save_dataset_cache_file(payload.dataset_cache_path, payload.dataset_entry, payload.base)
    if outcome.status == SAVE_WRITTEN:
        # Notify handler registry that cache was written
        from backend.services.handler_registry import get_handler_registry
        get_handler_registry().notify_cache_changed(payload.dataset_cache_path.parent)
    return outcome


class CacheFlushNotifier(QObject):
    finished = pyqtSignal()
    # A flush found the dataset cache changed on disk: (cache file, conflict copy).
    conflict = pyqtSignal(str, str)


class CacheFlushRunnable(QRunnable):
    def __init__(self, payload: CachePersistPayload, notifier: CacheFlushNotifier) -> None:
        super().__init__()
        self._payload = payload
        self._notifier = notifier

    def run(self) -> None:
        outcome = write_cache_payload(self._payload)
        try:
            if outcome.status == SAVE_CONFLICT:
                self._notifier.conflict.emit(str(outcome.cache_path), str(outcome.conflict_path or ""))
            self._notifier.finished.emit()
        except RuntimeError:
            # Notifier may be deleted if the UI closed while the flush was running.
            pass
