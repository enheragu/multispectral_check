"""The GUI and workspace blur/motion sweeps are one implementation.

QualityScanManager (GUI, thread pool) and DatasetSession.run_quality_sweep (workspace) both
measure through measure_quality and mark through DatasetSession.apply_quality_marks
(classify_quality), so the same metrics give the same marks. Both follow the duplicate sweep's
honest-completion rule: a cancelled sweep, or one in which an existing image cannot be decoded,
does not record the 'quality' sweep as done, and reports itself as incomplete (the failed_bases
out-list of the workspace sweep, sweepFailed and the status bar in the GUI); a missing pair is no
failure. Both classify failures alike: only ValueError/OSError is a failed image; any other
exception is a bug that propagates and stops the sweep without counting a failed image (the GUI
task's classification is pinned once for both GUI sweeps in test_pair_channel_task).
"""
from pathlib import Path

import cv2
import numpy as np
import pytest
from PyQt6.QtWidgets import QApplication

import backend.services.dataset_session as session_mod
from backend.services.dataset_session import DatasetSession
from backend.services.quality import quality_controller as quality_mod
from backend.services.quality.quality_controller import (QualityController,
                                                         QualityMetrics,
                                                         measure_quality)
from backend.services.quality.quality_scan_manager import QualityScanManager
from common.reasons import REASON_BLURRY, REASON_DUPLICATE, REASON_MOTION
import viewer_harness as vh
from viewer_harness import make_dataset, wait_for_workers, wait_until

_QAPP = None  # keep a reference: an unreferenced QApplication is collected at once

OK = [f"ok{i}" for i in range(12)]
# base -> (lwir metrics, visible metrics); twelve ordinary images set the medians
METRICS = {base: (QualityMetrics(50.0 + i, 1.2), QualityMetrics(100.0 + i, 1.1 + 0.02 * i))
           for i, base in enumerate(OK)}
METRICS.update({
    "blur_in_visible": (QualityMetrics(52.0, 1.2), QualityMetrics(20.0, 1.1)),
    "blur_in_lwir": (QualityMetrics(10.0, 1.2), QualityMetrics(105.0, 1.1)),
    "motion_in_visible": (QualityMetrics(50.0, 1.2), QualityMetrics(60.0, 3.5)),
    "sharp_aniso": (QualityMetrics(55.0, 1.2), QualityMetrics(300.0, 4.0)),  # sharp: never motion
    "manual": (QualityMetrics(52.0, 1.2), QualityMetrics(15.0, 1.1)),  # blurry, but tagged by hand
})


@pytest.fixture(autouse=True)
def _app():
    global _QAPP
    _QAPP = QApplication.instance() or QApplication([])


def _stub_metrics(monkeypatch, real_bases=()):
    """Both sweeps get METRICS; the bases in real_bases are measured for real."""
    def fake(source, base, channel):
        if base in real_bases:
            return measure_quality(source, base, channel)
        lwir, visible = METRICS[base]
        return lwir if channel == "lwir" else visible

    monkeypatch.setattr(session_mod, "measure_quality", fake)  # workspace sweep
    monkeypatch.setattr(quality_mod, "measure_quality", fake)  # QualityTask (GUI sweep)


def _manager(session):
    class _Stub:
        def __getattr__(self, _name):
            return lambda *args, **kwargs: None

    return QualityScanManager(
        parent=None, session=session, controller=QualityController(),
        progress_tracker=_Stub(), cancel_controller=_Stub(),
        task_id="test", max_inflight=4, timer_interval_ms=1,
    )


def _open(ds: Path) -> DatasetSession:
    session = DatasetSession()
    assert session.load(ds)
    # A mark set by hand, which no automatic sweep may replace
    assert session.state.set_mark_reason("manual", REASON_DUPLICATE, REASON_DUPLICATE)
    return session


def _run_gui_sweep(session, failures=None):
    """Run the GUI sweep to its end; the sweepFailed summaries go to failures."""
    manager = _manager(session)
    finished = []
    manager.finished.connect(lambda blurry, motion: finished.append((blurry, motion)))
    if failures is not None:
        manager.sweepFailed.connect(failures.append)
    assert manager.prime(force=True)[0] == "queued"
    wait_until(lambda: finished)
    QApplication.instance().processEvents()  # sweepFailed follows finished
    return finished


def _marks(session):
    return {b: (e["reason"], e["auto"]) for b, e in session.state.cache_data["marks"].items()}


def _write_undecodable(ds: Path, base: str) -> None:
    (ds / "visible" / f"{base}.png").write_bytes(b"\x89PNG\r\n\x1a\nnot really a png")


def test_gui_and_workspace_sweeps_give_identical_marks(tmp_path, monkeypatch):
    ds = make_dataset(tmp_path / "ds", sorted(METRICS))
    _stub_metrics(monkeypatch)

    workspace = _open(ds)
    counts = workspace.run_quality_sweep()
    gui = _open(ds)
    finished = _run_gui_sweep(gui)

    expected = {
        "blur_in_visible": (REASON_BLURRY, True),
        "blur_in_lwir": (REASON_BLURRY, True),
        "motion_in_visible": (REASON_MOTION, True),
        "manual": (REASON_DUPLICATE, False),  # untouched by either sweep
    }
    assert _marks(workspace) == _marks(gui) == expected
    # Every candidate found, tagged or not: "manual" is blurry too
    assert counts == (3, 1)
    assert finished == [(3, 1)]
    for session in (workspace, gui):
        assert session.state.cache_data["sweep_flags"]["quality"] is True
        assert session.cache_dirty


def test_undecodable_image_keeps_the_marks_but_leaves_the_flag_unset(tmp_path, monkeypatch):
    ds = make_dataset(tmp_path / "ds", sorted(METRICS) + ["bad"])
    _write_undecodable(ds, "bad")
    _stub_metrics(monkeypatch, real_bases={"bad"})

    workspace = _open(ds)
    failed_bases = []
    assert workspace.run_quality_sweep(failed_bases=failed_bases) == (3, 1)
    gui = _open(ds)
    failures = []
    assert _run_gui_sweep(gui, failures) == [(3, 1)]

    assert failed_bases == ["bad"]
    total = len(METRICS) + 1
    assert failures == [f"Quality sweep incomplete: 1 of {total} image(s) failed (bad)."]
    assert _marks(workspace) == _marks(gui)
    assert "blur_in_visible" in _marks(gui)
    for session in (workspace, gui):
        assert session.state.cache_data["sweep_flags"]["quality"] is False


def test_complete_sweeps_report_no_failure(tmp_path, monkeypatch):
    ds = make_dataset(tmp_path / "ds", sorted(METRICS))
    _stub_metrics(monkeypatch)

    failed_bases = []
    _open(ds).run_quality_sweep(failed_bases=failed_bases)
    failures = []
    _run_gui_sweep(_open(ds), failures)

    assert failed_bases == [] and failures == []


def test_viewer_shows_an_incomplete_quality_sweep_in_the_status_bar(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    ds = make_dataset(workspace / "ds", ["b1", "b2", "b3"])
    _write_undecodable(ds, "b2")
    vh.prepare_dataset(ds)  # no background duplicate sweep whose summary could land last
    viewer = vh.open_viewer(monkeypatch, workspace)
    try:
        viewer._load_dataset(ds)
        wait_for_workers()
        shown = []
        monkeypatch.setattr(viewer, "_safe_status_message",
                            lambda msg, *args, **kwargs: shown.append(msg))
        viewer._handle_run_quality_scan()
        expected = "Quality sweep incomplete: 1 of 3 image(s) failed (b2)."
        wait_until(lambda: expected in shown)
        assert shown[-1] == expected  # shown after the sweep's own summary
        assert viewer.session.state.cache_data["sweep_flags"]["quality"] is False
    finally:
        vh.close_viewer(viewer)
    assert vh.saved_sweep_flag(ds, "quality") is False


def test_missing_pair_is_no_failure(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["b1", "b2"])
    cv2.imwrite(str(ds / "lwir" / "orphan.png"), np.zeros((16, 16, 3), dtype=np.uint8))

    workspace = DatasetSession()
    assert workspace.load(ds)
    assert "orphan" in workspace.get_all_bases()
    workspace.run_quality_sweep()
    gui = DatasetSession()
    assert gui.load(ds)
    _run_gui_sweep(gui)

    for session in (workspace, gui):
        assert session.state.cache_data["sweep_flags"]["quality"] is True


def test_measure_quality_tells_a_missing_image_from_an_undecodable_one(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["b1", "b2"])
    cv2.imwrite(str(ds / "lwir" / "orphan.png"), np.zeros((16, 16, 3), dtype=np.uint8))
    _write_undecodable(ds, "b2")
    session = DatasetSession()
    assert session.load(ds)
    source = session.image_source

    assert measure_quality(source, "orphan", "visible") == QualityMetrics(None, None)
    with pytest.raises(ValueError):
        measure_quality(source, "b2", "visible")
    assert measure_quality(source, "b1", "visible").laplacian_var is not None


def test_cancelled_sweeps_mark_nothing_and_leave_the_flag_unset(tmp_path, monkeypatch):
    ds = make_dataset(tmp_path / "ds", sorted(METRICS))
    _stub_metrics(monkeypatch)

    workspace = _open(ds)
    calls = []
    assert workspace.run_quality_sweep(cancel_check=lambda: len(calls) > 3 or bool(calls.append(1))) == (0, 0)

    gui = _open(ds)
    manager = _manager(gui)
    finished = []
    failures = []
    manager.finished.connect(lambda blurry, motion: finished.append((blurry, motion)))
    manager.sweepFailed.connect(failures.append)
    assert manager.prime(force=True)[0] == "queued"
    QApplication.instance().processEvents()  # the first images are dispatched
    manager.cancel_all()
    wait_for_workers()
    manager.cancel_all()  # nothing is running any more: no second report

    assert finished == []
    assert len(failures) == 1 and failures[0].startswith("Quality sweep cancelled after ")
    for session in (workspace, gui):
        assert _marks(session) == {"manual": (REASON_DUPLICATE, False)}
        assert session.state.cache_data["sweep_flags"]["quality"] is False


def _raising_metrics(exc, bases=None):
    """A measure_quality that raises *exc* for *bases* (every base when None), else METRICS."""
    def fake(source, base, channel):
        if bases is None or base in bases:
            raise exc
        lwir, visible = METRICS[base]
        return lwir if channel == "lwir" else visible
    return fake


# The task-level classification (failed vs crashed vs cancelled) of the GUI sweep is pinned
# once for both GUI sweeps in test_pair_channel_task.
@pytest.mark.parametrize("exc", [ValueError("cannot decode"), OSError("unreadable image")])
def test_session_sweep_counts_an_unreadable_image_as_failed(tmp_path, monkeypatch, exc):
    ds = make_dataset(tmp_path / "ds", ["f1", "f2"])
    monkeypatch.setattr(session_mod, "measure_quality", _raising_metrics(exc))

    session = DatasetSession()
    assert session.load(ds)
    failed_bases = []
    session.run_quality_sweep(failed_bases=failed_bases)
    assert failed_bases == ["f1", "f2"]


def test_session_sweep_lets_a_programming_error_propagate(tmp_path, monkeypatch):
    ds = make_dataset(tmp_path / "ds", ["f1", "f2"])
    bug = AttributeError("'NoneType' object has no attribute 'shape'")
    monkeypatch.setattr(session_mod, "measure_quality", _raising_metrics(bug))

    session = DatasetSession()
    assert session.load(ds)
    with pytest.raises(AttributeError):
        session.run_quality_sweep()


def test_gui_sweep_stopped_by_a_programming_error_counts_no_failed_image(tmp_path, monkeypatch):
    """As in the session's sweep, a bug stops the GUI sweep: it is not reported as a failed
    image, nothing is marked, the sweep ends as not done, and the bug itself goes to the crash
    handler (here caught at the task, so it does not escape the worker thread of the test)."""
    ds = make_dataset(tmp_path / "ds", sorted(METRICS))
    bug = AttributeError("'NoneType' object has no attribute 'shape'")
    monkeypatch.setattr(quality_mod, "measure_quality", _raising_metrics(bug, {"ok3"}))
    escaped = []
    real_run = quality_mod.QualityTask.run

    def run(task):
        try:
            real_run(task)
        except AttributeError as exc:
            escaped.append((task.base, str(exc)))

    monkeypatch.setattr(quality_mod.QualityTask, "run", run)
    session = _open(ds)
    manager = _manager(session)
    finished, failures = [], []
    manager.finished.connect(lambda blurry, motion: finished.append((blurry, motion)))
    manager.sweepFailed.connect(failures.append)
    assert manager.prime(force=True)[0] == "queued"
    wait_until(lambda: failures)
    wait_for_workers()
    QApplication.instance().processEvents()

    assert escaped == [("ok3", "'NoneType' object has no attribute 'shape'")]
    assert finished == []
    assert len(failures) == 1 and "stopped by an internal error" in failures[0]
    assert "failed" not in failures[0]
    assert _marks(session) == {"manual": (REASON_DUPLICATE, False)}
    assert session.state.cache_data["sweep_flags"]["quality"] is False

