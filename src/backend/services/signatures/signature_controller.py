"""Runs duplicate-signature jobs in the thread pool and emits progress signals."""

from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import QThreadPool

from backend.services.pair_channel_task import PairChannelController, PairChannelTask
from backend.utils.duplicates import image_signature

class SignatureTask(PairChannelTask):
    """The duplicate signatures of both images of one base."""

    def _compute(self, channel: str) -> object:
        return image_signature(self.source, self.base, channel)


class SignatureController(PairChannelController):
    """Controller for signature scan tasks (itemReady carries the two signatures)."""

    task_class = SignatureTask

    def __init__(self, thread_pool: Optional[QThreadPool], *, max_concurrent: int) -> None:
        """*max_concurrent* comes from WorkerLimits.signature_scan_inflight."""
        super().__init__(thread_pool, max_concurrent=max_concurrent)
