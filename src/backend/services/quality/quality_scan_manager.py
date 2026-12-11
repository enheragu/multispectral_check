"""Runs blur/motion sweeps (experimental) across a dataset and auto-marks outliers.

The sweep tracking (pending/failed images, progress, cancellation, end of the sweep) is
PairSweepManager's; this manager collects the metrics and marks the candidates at the end.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

from PyQt6.QtCore import pyqtSignal

from backend.services.pair_sweep_manager import PairSweepManager
from backend.services.quality.quality_controller import (QualityMetrics,
                                                         QualityRecord)
from common.log_utils import log_warning
from common.provenance import stamp, sweep_origin


class QualityScanManager(PairSweepManager):
    # finished(blurry, motion) when the sweep has marked its candidates (the counts of those
    # found, marked or not); then sweepFailed (with a summary) when an image failed, so the
    # sweep is not recorded as done. A sweep cancelled, stopped by a change to the dataset
    # (stop) or by a bug emits only sweepFailed. Mirrors SignatureScanManager's
    # sweepCompleted/sweepFailed.
    finished = pyqtSignal(int, int)

    sweep_name = "Quality"
    progress_label = "Scanning blur/motion"
    terminal_label = "Quality"

    def __init__(self, **kwargs) -> None:
        """Arguments as PairSweepManager (the controller is a QualityController)."""
        super().__init__(**kwargs)
        self._records: List[QualityRecord] = []

    # Public API -------------------------------------------------
    def reset(self) -> None:
        """Drop the running sweep, if any, and its jobs, without reporting it."""
        self.controller.reset()
        self._reset_sweep()

    def stop(self) -> None:
        """Stop the running sweep, if any, and drop its jobs, as reset; a sweep that was
        running reports sweepFailed ("cancelled"), as the duplicate sweep does
        (SignatureScanManager.reset_progress): the dataset changed under it."""
        self.controller.reset()
        self._stop_sweep("cancelled")

    def prime(self, *, force: bool = False) -> Tuple[str, int]:  # noqa: ARG002
        """Measure every image again (a quality sweep is always complete; *force* changes nothing)."""
        status = self._no_images_status()
        if status is not None:
            return (status, 0)
        self.reset()
        targets = list(range(self.session.total_pairs()))
        self._start_sweep(targets)
        return ("queued", len(targets))

    # PairSweepManager hooks -------------------------------------
    def _reset_sweep(self) -> None:
        super()._reset_sweep()
        self._records.clear()

    def _result_ready(self, index: int, base: str, lwir: QualityMetrics, visible: QualityMetrics) -> None:  # noqa: ARG002
        self._records.append(QualityRecord(base, lwir, visible))

    def _result_failed(self, base: str, message: str) -> None:
        log_warning(f"Quality sweep: {base} failed: {message}", "QUALITY")

    def _sweep_ended(self, incomplete: Optional[str], failed: List[str]) -> None:
        """Mark the candidates of the finished sweep (DatasetSession.apply_quality_marks).

        The run marks all its candidates here, under one stamp. A cancelled or crashed sweep
        never gets here (_stop_sweep resets the records). The sweep is recorded as in
        DatasetSession.run_quality_sweep: done only when no image failed (in a collection,
        in each child swept whole); when one did (*incomplete*), sweepFailed follows finished.
        """
        blurry_count, motion_count = self.session.apply_quality_marks(
            self._records, stamp(sweep_origin("quality")))
        self._records.clear()
        self.session.mark_sweep_done('quality', failed_bases=failed)
        self.finished.emit(blurry_count, motion_count)
        if incomplete is not None:
            self.sweepFailed.emit(incomplete)
