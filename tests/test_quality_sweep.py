"""Regression tests for the blur/motion quality sweep.

Covers what broke (or could break) the feature:
  1. The scheduling recursion that crashed the app on the first image: a controller's own
     schedule() override that called back into BaseQueueController.schedule().
  2. The auto-marking heuristic (blur_threshold, motion_threshold, classify_quality):
     thresholds, the min-sample guard, and the motion<->sharpness coupling that stops
     sharp-but-directional scenes (a horizon, a road) from being flagged as motion blur.
  3. The GUI manager marks through that heuristic and records the 'quality' sweep as done.
Honest completion (a cancelled sweep, or one in which an image failed, is not recorded as done)
and the parity of the GUI and workspace sweeps are in test_quality_parity.py.
"""
import pytest

from backend.services.base_queue_controller import BaseQueueController
from backend.services.dataset_session import DatasetSession
from backend.services.quality.quality_controller import (QualityController,
                                                         QualityMetrics,
                                                         QualityRecord,
                                                         blur_threshold,
                                                         classify_quality,
                                                         motion_threshold)
from backend.services.quality.quality_scan_manager import QualityScanManager
from backend.services.signatures.signature_controller import SignatureController
from common.reasons import REASON_BLURRY, REASON_MOTION


class TestSchedulingRecursionGuard:
    """The crash was an infinite recursion through a controller's own schedule()."""

    @pytest.mark.parametrize("controller", [QualityController, SignatureController])
    def test_controller_does_not_override_schedule(self, controller):
        # A controller that defines its own schedule() and calls back into the base
        # scheduling recursed forever on the first item. The base class already validates
        # items via _can_schedule_item, so there must be no override.
        assert "schedule" not in controller.__dict__
        assert controller.schedule is BaseQueueController.schedule


class TestThresholds:
    def test_below_min_samples_returns_no_threshold(self):
        assert blur_threshold([100.0] * 5) is None
        assert motion_threshold([1.1] * 5) is None

    def test_uniform_sharp_set_marks_nothing(self):
        vals = [100.0, 102.0, 98.0, 101.0, 99.0, 100.5] * 5  # tight, all sharp
        thr = blur_threshold(vals)
        assert thr is not None
        assert all(v > thr for v in vals)

    def test_clear_blur_outlier_is_caught(self):
        vals = [100.0] * 29 + [8.0]
        thr = blur_threshold(vals)
        assert 8.0 <= thr < 100.0

    def test_motion_threshold_has_absolute_floor(self):
        calm = [1.05, 1.1, 1.15, 1.2, 1.08, 1.12] * 5  # low anisotropy everywhere
        thr = motion_threshold(calm)
        assert thr >= 2.0  # default quality_motion_floor; no false motion on a calm set


class TestClassifyQuality:
    def test_blur_motion_and_coupling(self):
        records = [_rec(f"ok{i}", 100.0, 1.1) for i in range(12)]  # bulk sets the medians
        records += [
            _rec("blurry", 20.0, 1.1),
            _rec("motion", 40.0, 3.0),
            _rec("sharp_structured", 200.0, 3.0),
        ]
        assert classify_quality(records) == {"blurry": REASON_BLURRY, "motion": REASON_MOTION}

    def test_below_min_samples_classifies_nothing(self):
        records = [_rec("a", 100.0, 1.1), _rec("b", 5.0, 5.0), _rec("c", 4.0, 6.0)]
        assert classify_quality(records) == {}


_QAPP = None  # keep a reference alive; a GC'd QApplication drops the global QThreadPool


def _make_manager(ds=None):
    """A QualityScanManager on a session with ``ds`` open (nothing open when None)."""
    global _QAPP
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication
    if QApplication.instance() is None:
        try:
            _QAPP = QApplication([])
        except Exception:  # noqa: BLE001 - headless without offscreen platform
            pytest.skip("No Qt platform available")

    class _Stub:
        def __getattr__(self, _):
            return lambda *a, **k: None

    session = DatasetSession()
    if ds is not None:
        assert session.load(ds)
    mgr = QualityScanManager(
        parent=None,
        session=session,
        controller=QualityController(),
        progress_tracker=_Stub(),
        cancel_controller=_Stub(),
        task_id="test",
        max_inflight=8,
        timer_interval_ms=10,
    )
    return mgr, session.state


def _rec(base, lap, aniso):
    m = QualityMetrics(laplacian_var=lap, anisotropy=aniso)
    return QualityRecord(base=base, lwir=m, visible=m)


class TestFinalizeMarks:
    def test_sweep_end_marks_the_classified_records_and_records_sweep_done(self, tmp_path):
        from viewer_harness import make_dataset

        records = [_rec(f"ok{i}", 100.0, 1.1) for i in range(12)]  # bulk sets the medians
        records += [
            _rec("blurry", 20.0, 1.1),            # low sharpness, isotropic -> blurry
            _rec("motion", 40.0, 3.0),            # below-median + anisotropic -> motion
            _rec("sharp_structured", 200.0, 3.0),  # anisotropic but very sharp -> NOT motion
        ]
        # The sweep is recorded on a dataset with these pairs (never on one without pairs)
        mgr, state = _make_manager(make_dataset(tmp_path / "ds", [r.base for r in records]))
        expected = classify_quality(records)  # the manager consumes its records
        mgr._records = records
        mgr._sweep_ended(None, [])

        # The manager marks exactly what the heuristic classifies (TestClassifyQuality)
        marks = {base: entry["reason"] for base, entry in state.cache_data["marks"].items()}
        assert marks == expected == {"blurry": REASON_BLURRY, "motion": REASON_MOTION}
        assert state.cache_data.get("sweep_flags", {}).get("quality") is True
