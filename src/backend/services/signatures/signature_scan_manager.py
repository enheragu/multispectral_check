"""Queues and tracks duplicate signature scans across a dataset.

The sweep tracking (pending/failed images, progress, cancellation, end of the sweep) is
PairSweepManager's; this manager relays the signatures, skips the images whose signatures are
already known, and also scans single images on demand (the current image).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from PyQt6.QtCore import pyqtSignal

from backend.services.pair_sweep_manager import PairSweepManager
from common.provenance import stamp, sweep_origin


@dataclass
class PrimeResult:
    status: str
    queued: int = 0
    total: int = 0


class SignatureScanManager(PairSweepManager):
    signatureReady = pyqtSignal(int, str, object, object)
    signatureFailed = pyqtSignal(str, str)
    # A sweep ends with exactly one of these: sweepCompleted when every queued image got its
    # signatures, sweepFailed (with a summary) when an image failed, the sweep was cancelled
    # or a bug stopped it. A sweep that went to its end is recorded on the session first
    # (DatasetSession.mark_sweep_done: in a collection, the children swept whole).
    sweepCompleted = pyqtSignal()

    sweep_name = "Duplicate"
    progress_label = "Scanning duplicates"
    terminal_label = "Duplicates"

    def __init__(self, **kwargs) -> None:
        """Arguments as PairSweepManager (the controller is a SignatureController)."""
        super().__init__(**kwargs)
        # Whether the running sweep was primed with force=True (every image rescanned)
        self._force = False
        # Provenance of the running sweep's duplicate marks: one stamp per run (prime)
        self._stamp: Optional[Dict[str, str]] = None

    # Public API -------------------------------------------------
    @property
    def forced_sweep_running(self) -> bool:
        """True while a sweep primed with force=True (the user's "Run duplicate sweep") runs;
        the automatic sweep started when a dataset opens is not forced."""
        return self._force and self._progress_started

    def reset_epoch(self) -> None:
        self.controller.reset()
        self._pending.clear()
        self._completed.clear()

    def reset_progress(self) -> None:
        """Stop the running sweep, if any, and clear its progress.

        A sweep stopped here did not complete: it reports sweepFailed, never sweepCompleted.
        """
        self._stop_sweep("cancelled")

    def prime(self, *, force: bool = False) -> PrimeResult:
        status = self._no_images_status()
        if status is not None:
            return PrimeResult(status=status)
        total_pairs = self.session.total_pairs()
        if force:
            self.reset_epoch()
            self.reset_progress()
            # Every image again, compared only with fresh signatures: one may have changed
            # since the last sweep (as DatasetSession.run_duplicate_sweep)
            self.state.signatures = {}
            targets = list(range(total_pairs))
        else:
            # Get image bases from session (works for both datasets and collections)
            all_bases = self.session.get_all_bases()
            targets = [
                idx
                for idx, base in enumerate(all_bases)
                if base and not self._has_result(base)
            ]
        if targets:
            self._force = force
            self._stamp = stamp(sweep_origin("duplicates"))
        self._start_sweep(targets)
        if not targets:
            return PrimeResult(status="cached", queued=0, total=total_pairs)
        return PrimeResult(status="queued", queued=len(targets), total=total_pairs)

    def mark_stamp(self) -> Dict[str, str]:
        """Provenance for the duplicate marks of a signature that just arrived.

        The running sweep's stamp (made by prime, kept until the sweep ends), else a fresh one:
        an image scanned on its own (schedule_index outside a sweep) is a run by itself.
        """
        return self._stamp if self._stamp is not None else stamp(sweep_origin("duplicates"))

    def schedule_index(self, index: int, *, force: bool = False) -> Optional[str]:
        """Public entry to schedule a single index (used by viewer on demand).

        *force* applies to this index only; it does not change the running sweep's force.
        """
        return self._schedule(index, force=force)

    # PairSweepManager hooks -------------------------------------
    def _schedule_index(self, index: int) -> Optional[str]:
        """Runner callback: schedule the next index of the sweep with the sweep's force."""
        return self._schedule(index, force=self._force)

    def _has_result(self, base: str) -> bool:
        bucket = self.state.signatures.get(base)
        if not bucket:
            return False
        return bucket.get("lwir") is not None and bucket.get("visible") is not None

    def _reset_sweep(self) -> None:
        super()._reset_sweep()
        self._force = False
        self._stamp = None

    def _result_ready(self, index: int, base: str, lwir: object, visible: object) -> None:
        self.signatureReady.emit(index, base, lwir, visible)

    def _result_failed(self, base: str, message: str) -> None:
        self.signatureFailed.emit(base, message)

    def _sweep_ended(self, incomplete: Optional[str], failed: List[str]) -> None:
        """Record the sweep (all but the *failed* images went through), then sweepCompleted
        when every queued image succeeded, else sweepFailed."""
        self._force = False
        self._stamp = None
        if not failed:
            self.session.settle_duplicate_marks()
        self.session.mark_sweep_done('duplicates', failed_bases=failed)
        if incomplete is None:
            self.sweepCompleted.emit()
        else:
            self.sweepFailed.emit(incomplete)
