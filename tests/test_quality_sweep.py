"""Regression tests for the blur/motion quality sweep.

Covers two things that broke (or could break) the feature:
  1. The scheduling recursion that crashed the app on the first image
     (QualityController.schedule -> schedule_indexed -> schedule -> ...).
  2. The auto-marking heuristic: thresholds, the min-sample guard, and the
     motion<->sharpness coupling that stops sharp-but-directional scenes
     (a horizon, a road) from being flagged as motion blur.
"""
import pytest

from backend.services.base_queue_controller import BaseQueueController
from backend.services.quality.quality_controller import QualityController, QualityMetrics
from backend.services.quality.quality_scan_manager import QualityScanManager, QualityRecord
from backend.services.viewer_state import ViewerState
from common.reasons import REASON_BLURRY, REASON_MOTION


class TestSchedulingRecursionGuard:
    """The crash was an infinite schedule()<->schedule_indexed() loop."""

    def test_quality_controller_does_not_override_schedule(self):
        # If QualityController defines its own schedule() and that body calls
        # schedule_indexed(), the indexed controller calls schedule() back and
        # it recurses forever. The base class already validates via
        # _can_schedule_item, so there must be no override.
        assert "schedule" not in QualityController.__dict__
        assert QualityController.schedule is BaseQueueController.schedule


class TestThresholds:
    def test_below_min_samples_returns_no_threshold(self):
        assert QualityScanManager._compute_blur_threshold([100.0] * 5) is None
        assert QualityScanManager._compute_aniso_threshold([1.1] * 5) is None

    def test_uniform_sharp_set_marks_nothing(self):
        vals = [100.0, 102.0, 98.0, 101.0, 99.0, 100.5] * 5  # tight, all sharp
        thr = QualityScanManager._compute_blur_threshold(vals)
        assert thr is not None
        assert all(v > thr for v in vals)

    def test_clear_blur_outlier_is_caught(self):
        vals = [100.0] * 29 + [8.0]
        thr = QualityScanManager._compute_blur_threshold(vals)
        assert 8.0 <= thr < 100.0

    def test_motion_threshold_has_absolute_floor(self):
        calm = [1.05, 1.1, 1.15, 1.2, 1.08, 1.12] * 5  # low anisotropy everywhere
        thr = QualityScanManager._compute_aniso_threshold(calm)
        assert thr >= 2.0  # default quality_motion_floor; no false motion on a calm set


_QAPP = None  # keep a reference alive; a GC'd QApplication drops the global QThreadPool


def _make_manager():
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

    class _FakeSession:
        def __init__(self, state):
            self.state = state

        def has_images(self):
            return True

        def total_pairs(self):
            return 0

        def mark_sweep_done(self, sweep_type):
            self.state.cache_data.setdefault("sweep_flags", {})[sweep_type] = True

    state = ViewerState()
    mgr = QualityScanManager(
        parent=None,
        session=_FakeSession(state),
        controller=QualityController(),
        progress_tracker=_Stub(),
        cancel_controller=_Stub(),
        task_id="test",
        max_inflight=8,
        timer_interval_ms=10,
    )
    return mgr, state


def _rec(base, lap, aniso):
    m = QualityMetrics(laplacian_var=lap, anisotropy=aniso)
    return QualityRecord(base=base, lwir=m, visible=m)


class TestFinalizeMarks:
    def test_blur_motion_and_coupling(self):
        mgr, state = _make_manager()
        records = [_rec(f"ok{i}", 100.0, 1.1) for i in range(12)]  # bulk sets the medians
        records += [
            _rec("blurry", 20.0, 1.1),            # low sharpness, isotropic -> blurry
            _rec("motion", 40.0, 3.0),            # below-median + anisotropic -> motion
            _rec("sharp_structured", 200.0, 3.0),  # anisotropic but very sharp -> NOT motion
        ]
        mgr._records = records
        mgr._finalize_marks()

        marks = state.cache_data["marks"]

        def reason(base):
            return (marks.get(base) or {}).get("reason")

        assert reason("blurry") == REASON_BLURRY
        assert reason("motion") == REASON_MOTION
        # The coupling: a sharp scene is never motion blur even if anisotropic.
        assert reason("sharp_structured") is None
        assert all(reason(f"ok{i}") is None for i in range(12))

    def test_below_min_samples_marks_nothing(self):
        mgr, state = _make_manager()
        mgr._records = [_rec("a", 100.0, 1.1), _rec("b", 5.0, 5.0), _rec("c", 4.0, 6.0)]
        mgr._finalize_marks()
        assert len(state.cache_data["marks"]) == 0

    def test_finalize_marks_records_sweep_done(self):
        # Completing the sweep must record the 'quality' flag on the session, even when
        # there are no records — the interactive path previously never did this.
        mgr, state = _make_manager()
        mgr._records = []
        mgr._finalize_marks()
        assert state.cache_data.get("sweep_flags", {}).get("quality") is True

    def test_finalize_marks_records_sweep_done_with_candidates(self):
        mgr, state = _make_manager()
        mgr._records = [_rec(f"ok{i}", 100.0, 1.1) for i in range(12)] + [_rec("blurry", 20.0, 1.1)]
        mgr._finalize_marks()
        assert state.cache_data.get("sweep_flags", {}).get("quality") is True
