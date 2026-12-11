"""Intrinsic camera calibration solver (per channel, in a background task).

The views come in as CalibrationSample (calibration_views); the task admits them with the one
view rule (admit_views: known size, pattern's corner count, finite values, the size most views
have), solves each channel with MIN_VIEWS admitted views or more, and saves through
calibration_store.save_intrinsic_solve (merged by channel and section, written together, the
cancel checked before anything is written). A channel with too few views, or whose solve is
not finite, is not solved and keeps its previous calibration; the result says why.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import cv2
import numpy as np
from PyQt6.QtCore import QObject, QRunnable, QThreadPool, pyqtSignal

from backend.services.calibration.calibration_entries import ORIGIN_SWEEP_INTRINSIC
from backend.services.calibration.calibration_store import (RESULT_LEFT_OUT, RESULT_SKIPPED, ChannelSolve,
                                                            SolveCancelled, ordered_channels, save_intrinsic_solve)
from backend.services.calibration.calibration_views import (AdmittedViews, CalibrationSample, admit_views,
                                                            describe_left_out, merge_left_out, shortfall)
from backend.services.calibration.outlier_rejection import compute_reject_threshold, unreliable_reason
from backend.services.dataset_session import DatasetSession
from common.log_utils import log_info, log_warning
from common.provenance import stamp
from config import get_config

__all__ = ["CalibrationSample", "CalibrationSolver"]


class _ChannelNotSolved(Exception):
    """One channel cannot be solved; the message says why (its previous calibration stays)."""


class _SolverTaskSignals(QObject):
    completed = pyqtSignal(dict)
    failed = pyqtSignal(str)
    progress = pyqtSignal(str, str)  # (channel, live status message)

    def __init__(self) -> None:
        super().__init__()


class _CalibrationSolverTask(QRunnable):
    def __init__(
        self,
        dataset_path: Path,
        pattern_size: Tuple[int, int],
        samples: List[CalibrationSample],
        *,
        left_out: Optional[Mapping[str, Mapping[str, int]]] = None,
        workspace_root: Optional[Path] = None,
        square_size_mm: Optional[float] = None,
    ) -> None:
        """``left_out``: channel -> views the caller already left out per reason (LEFT_OUT_*),
        reported with the solve's own. ``workspace_root``: the root the dataset's calibration
        resolves against (for the square size the solve records). ``square_size_mm``: the
        square side the person confirmed, recorded instead (save_intrinsic_solve)."""
        super().__init__()
        self.dataset_path = dataset_path
        self.pattern_size = pattern_size
        self.samples = samples
        self.left_out = {ch: dict(counts) for ch, counts in (left_out or {}).items()}
        self.workspace_root = workspace_root
        self.square_size_mm = square_size_mm
        self.signals = _SolverTaskSignals()
        self._cancel_event = Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def _ensure_not_cancelled(self) -> None:
        if self._cancel_event.is_set():
            raise SolveCancelled("Calibration solve cancelled")

    def _object_points(self) -> Any:
        cols, rows = self.pattern_size
        objp = np.zeros((rows * cols, 3), dtype=np.float32)
        objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
        return objp

    def _channel_payload(self, channel_samples: List[CalibrationSample]) -> dict:
        """Solve one channel from its views (corners and sizes already loaded).

        Returns ``calibration`` (the file section), ``per_view_errors``, ``rejected_views`` and
        ``left_out`` (views admit_views left out, per reason). Raises _ChannelNotSolved when
        fewer than MIN_VIEWS views are admitted or the solve is not finite.
        """
        self._ensure_not_cancelled()
        channel = channel_samples[0].channel
        admitted = admit_views(channel_samples, self.pattern_size)
        image_size = admitted.image_sizes.get(channel)
        if not admitted.enough or image_size is None:
            raise _ChannelNotSolved(shortfall(admitted, pattern_size=self.pattern_size, image_size=image_size,
                                              left_out=self.left_out.get(channel)))
        obj_pattern = self._object_points()
        width, height = image_size
        obj_points: List[Any] = [obj_pattern.copy() for _ in admitted.views]
        img_points: List[Any] = [
            np.array([[float(u) * width, float(v) * height] for (u, v) in view.corners], dtype=np.float32)
            for view in admitted.views
        ]
        view_ids: List[str] = [view.base for view in admitted.views]

        # Iteratively calibrate and drop views whose per-view reprojection error is a
        # robust (median + k*MAD) outlier, refitting after each round. The solve runs at
        # the top of each round, so the final intrinsics always match the surviving views.
        config = get_config()
        active = list(range(len(obj_points)))
        rejected_ids: List[str] = []
        camera_matrix = distortion = None
        retval = 0.0
        kept_errors: Dict[str, float] = {}
        iteration = 0
        while True:
            self._ensure_not_cancelled()
            retval, camera_matrix, distortion, rvecs, tvecs = cv2.calibrateCamera(
                [obj_points[i] for i in active],
                [img_points[i] for i in active],
                image_size,
                None,
                None,
            )
            # Detailed line scrolls in the terminal (room for full info); the GUI bar gets a
            # short label (it only has the progress-bar width).
            log_info(
                f"[calib {channel}] iter {iteration + 1}/{config.intrinsic_reject_max_iters} · "
                f"{len(active)} views · RMS {retval:.3f}px"
            )
            self.signals.progress.emit(channel, f"i{iteration + 1} {retval:.2f}px")
            view_err: List[float] = []
            for pos, i in enumerate(active):
                projected, _ = cv2.projectPoints(obj_points[i], rvecs[pos], tvecs[pos], camera_matrix, distortion)
                reproj = np.linalg.norm(projected.reshape(-1, 2) - img_points[i], axis=1)
                view_err.append(float(np.sqrt(np.mean(reproj ** 2))) if reproj.size else float("inf"))
            kept_errors = {view_ids[i]: e for i, e in zip(active, view_err) if np.isfinite(e)}
            finite = [e for e in view_err if np.isfinite(e)]
            if not finite:
                break
            # Ceiling-first robust band (shared with the extrinsic solve): drop absurd
            # views before computing median/MAD so they don't loosen the cutoff.
            threshold = compute_reject_threshold(
                view_err,
                k_mad=config.intrinsic_reject_k_mad,
                floor_px=config.intrinsic_reject_floor_px,
                ceiling_px=config.intrinsic_reject_ceiling_px,
            )
            keep = [i for i, e in zip(active, view_err) if e <= threshold]
            if (
                len(keep) == len(active)
                or len(keep) < config.intrinsic_reject_min_views
                or iteration >= config.intrinsic_reject_max_iters - 1
            ):
                break
            rejected_ids.extend(view_ids[i] for i in active if i not in keep)
            active = keep
            iteration += 1

        if camera_matrix is None or distortion is None:
            raise _ChannelNotSolved("the solve gave no camera matrix")
        if not (np.isfinite(camera_matrix).all() and np.isfinite(distortion).all() and np.isfinite(retval)):
            raise _ChannelNotSolved(f"the solve gave values that are not finite numbers (RMS {retval})")

        # Kept views report their joint-calibration residual; rejected views report their
        # error against the final intrinsics (solvePnP pose) so the outlier dialog shows why
        # they were dropped.
        per_view_errors: Dict[str, float] = dict(kept_errors)
        for i in range(len(obj_points)):
            base = view_ids[i]
            if base in per_view_errors:
                continue
            ok, rvec, tvec = cv2.solvePnP(obj_points[i], img_points[i], camera_matrix, distortion)
            if not ok:
                continue
            projected, _ = cv2.projectPoints(obj_points[i], rvec, tvec, camera_matrix, distortion)
            reproj = np.linalg.norm(projected.reshape(-1, 2) - img_points[i], axis=1)
            error = float(np.sqrt(np.mean(reproj ** 2))) if reproj.size else float("nan")
            if np.isfinite(error):
                per_view_errors[base] = error

        calibration = {
            "camera_matrix": camera_matrix.tolist(),
            "distortion": distortion.reshape(-1).tolist(),
            "image_size": list(image_size),
            "samples": len(active),
            "rejected_views": len(rejected_ids),
            "reprojection_error": float(retval),
        }
        reason = unreliable_reason(
            float(retval), ceiling_px=config.intrinsic_reject_ceiling_px, kept=len(active), unit="views"
        )
        calibration["reliable"] = reason is None
        if reason:
            calibration["unreliable_reason"] = reason
            log_warning(f"Intrinsic calibration ({channel}) flagged as unreliable: {reason}", "CALIB")
        return {
            "calibration": calibration,
            "per_view_errors": per_view_errors,
            "rejected_views": rejected_ids,
            "left_out": admitted.left_out,
        }

    def _solve_channel(self, channel_samples: List[CalibrationSample]) -> dict:
        """_channel_payload, with a channel that cannot be solved turned into its reason."""
        try:
            return self._channel_payload(channel_samples)
        except SolveCancelled:
            raise
        except _ChannelNotSolved as exc:
            return {"skipped": str(exc)}
        except Exception as exc:  # noqa: BLE001 - one channel failing must not lose the other
            log_warning(f"Calibration channel '{channel_samples[0].channel}' failed: {exc}", "CALIB")
            return {"skipped": f"the solve failed: {exc}"}

    def run(self) -> None:  # noqa: D401
        try:
            self._ensure_not_cancelled()
            channel_map: Dict[str, List[CalibrationSample]] = {}
            for sample in self.samples:
                channel_map.setdefault(sample.channel, []).append(sample)
            channel_map = ordered_channels(channel_map)

            # The channels are independent: solve them in parallel.
            with ThreadPoolExecutor(max_workers=max(1, len(channel_map))) as executor:
                futures = {channel: executor.submit(self._solve_channel, samples)
                           for channel, samples in channel_map.items()}
                outcomes = {channel: future.result() for channel, future in futures.items()}
            self._ensure_not_cancelled()

            solved: Dict[str, ChannelSolve] = {}
            skipped: Dict[str, str] = {}
            left_out: Dict[str, str] = {}
            for channel, counts in self.left_out.items():
                if channel not in outcomes and any(counts.values()):  # every view left out by the caller
                    outcomes[channel] = {"skipped": shortfall(AdmittedViews([]), pattern_size=self.pattern_size,
                                                              left_out=counts)}
            for channel, outcome in ordered_channels(outcomes).items():
                if "skipped" in outcome:
                    skipped[channel] = outcome["skipped"]
                    log_warning(f"[calib {channel}] not solved: {outcome['skipped']}", "CALIB")
                    continue
                solved[channel] = ChannelSolve(outcome["calibration"], outcome["per_view_errors"],
                                               outcome["rejected_views"])
                text = describe_left_out(merge_left_out(outcome["left_out"], self.left_out.get(channel)),
                                         pattern_size=self.pattern_size,
                                         image_size=tuple(outcome["calibration"]["image_size"]))
                if text:
                    left_out[channel] = text
                    log_warning(f"[calib {channel}] {text}", "CALIB")
            if not solved:
                reasons = "; ".join(f"{ch.upper()}: {why}" for ch, why in skipped.items()) or "no views"
                raise RuntimeError(f"Nothing was solved ({reasons})")

            # One stamp for the files of this solve. updated_at (the resolver's solved_at) is its
            # time: local with UTC offset (provenance.now_iso).
            result = save_intrinsic_solve(
                self.dataset_path,
                pattern_size=self.pattern_size,
                solved=solved,
                solve_stamp=stamp(ORIGIN_SWEEP_INTRINSIC),
                workspace_root=self.workspace_root,
                square_size_mm=self.square_size_mm,
                check_cancel=self._ensure_not_cancelled,
            )
            result[RESULT_SKIPPED] = skipped
            result[RESULT_LEFT_OUT] = left_out

            try:
                self.signals.completed.emit(result)
            except RuntimeError:
                # Signals object may be deleted if GUI closed
                pass
        except Exception as exc:  # noqa: BLE001
            try:
                self.signals.failed.emit(str(exc))
            except RuntimeError:
                # Signals object may be deleted if GUI closed
                pass


class CalibrationSolver(QObject):
    """Wrap the QRunnable solver with Qt friendly signals."""

    calibrationSolved = pyqtSignal(dict)
    calibrationFailed = pyqtSignal(str)
    calibrationProgress = pyqtSignal(str, str)  # (channel, live status message)

    def __init__(
        self,
        session: DatasetSession,
        pattern_size: Tuple[int, int],
        thread_pool: Optional[QThreadPool] = None,
    ) -> None:
        super().__init__()
        self.session = session
        self.pattern_size = pattern_size
        self.thread_pool = thread_pool or QThreadPool.globalInstance()
        self._active_task: Optional[_CalibrationSolverTask] = None

    def solve(self, samples: Iterable[CalibrationSample], *,
              left_out: Optional[Mapping[str, Mapping[str, int]]] = None,
              square_size_mm: Optional[float] = None) -> bool:
        """Start solving ``samples`` in the background; False (and calibrationFailed) when it
        cannot start. ``left_out``: views the caller left out per channel and reason, reported
        with the result. ``square_size_mm``: the chessboard square side the person confirmed,
        recorded in the file (None: the size of the chain)."""
        dataset_path = self.session.dataset_path
        if not dataset_path:
            self.calibrationFailed.emit("Dataset path is not available")
            return False
        if self._active_task is not None:
            self.calibrationFailed.emit("Calibration solve is already running")
            return False
        sample_list = list(samples)
        if not sample_list:
            self.calibrationFailed.emit("No calibration samples available")
            return False
        loaded = self.session.loaded_calibration
        task = _CalibrationSolverTask(dataset_path, self.pattern_size, sample_list, left_out=left_out,
                                      workspace_root=loaded.resolution.workspace_root if loaded else None,
                                      square_size_mm=square_size_mm)
        task.signals.completed.connect(self._handle_task_completed)
        task.signals.failed.connect(self._handle_task_failed)
        task.signals.progress.connect(self.calibrationProgress)
        self._active_task = task
        if self.thread_pool is not None:
            self.thread_pool.start(task)
        return True

    def cancel(self) -> bool:
        if not self._active_task:
            return False
        self._active_task.cancel()
        return True

    def _handle_task_completed(self, payload: dict) -> None:
        self._active_task = None
        self.calibrationSolved.emit(payload)

    def _handle_task_failed(self, message: str) -> None:
        self._active_task = None
        self.calibrationFailed.emit(message)
