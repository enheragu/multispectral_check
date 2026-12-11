"""Chessboard detection and background tasks: memory, cancellation and thread-safety fixes.

- The SB detectors get contiguous images: a crop (a numpy view) made cv2 describe a buffer that
  ran past the end of the parent image (a heap corruption with OpenCL on).
- A cancelled detection stops between its stages, and the viewer's close cancels its tasks (the
  pattern sweep too) and waits for its pools with no time cap, so no task runs on into
  interpreter shutdown.
- The queue controller keeps a newer task of a base counted when a cancelled task of that base
  finishes, and keeps a forced re-run of a running base queued instead of dropping it.
- An auto-search counts each of its images once, even when one completes twice.
- A dataset save noted on a pool thread reaches the workspace table on the GUI thread (its
  dataset's handler); a hidden workspace table is not rescanned after every save.
"""
import dataclasses
import threading
import time

import cv2
import numpy as np
import pytest
from PyQt6.QtWidgets import QApplication, QWidget

import viewer_harness as vh
from backend.services import pattern_sweep as pattern_mod
from backend.services.calibration import calibration_controller as ctrl_mod
from backend.services.calibration.calibration_controller import CalibrationController, CalibrationTask
from backend.services.handler_registry import get_handler_registry
from backend.utils import calibration as calib_mod
from chessboard_helpers import make_chessboard
from frontend import image_viewer as viewer_mod
from frontend.widgets import workspace_dialog as workspace_mod

_QAPP = None  # keep a reference: an unreferenced QApplication is collected at once


@pytest.fixture(autouse=True)
def _app():
    global _QAPP
    _QAPP = QApplication.instance() or QApplication([])


# --- contiguous SB input -------------------------------------------------------------------

def _spy_sb(monkeypatch):
    """Record (shape, C-contiguous) of every image the SB detectors get."""
    calls = []
    for name in ("findChessboardCornersSB", "findChessboardCornersSBWithMeta"):
        real = getattr(calib_mod.cv2, name)

        def wrapper(image, *args, _real=real, **kwargs):
            calls.append((image.shape, image.flags["C_CONTIGUOUS"]))
            return _real(image, *args, **kwargs)
        monkeypatch.setattr(calib_mod.cv2, name, wrapper)
    return calls


@pytest.mark.parametrize("stage", ["roi_sb", "withmeta_refine"])
def test_roi_stages_pass_contiguous_crops_with_unchanged_results(tmp_path, monkeypatch, stage):
    path = tmp_path / "board.png"
    make_chessboard(path, border=150)  # wide margins: the ROI is a strict crop of the image
    array = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    run = {"roi_sb": calib_mod._try_roi_based_sb, "withmeta_refine": calib_mod._try_with_meta}[stage]

    calls = _spy_sb(monkeypatch)
    found, corners, meta = run(array, (7, 7), calib_mod._ColorSpaceCache(array))
    assert found is True and meta is None and len(corners) == 49
    crops = [shape for shape, _ in calls if shape[1] < array.shape[1]]
    assert crops, "no SB call got a crop of the image"
    assert all(contiguous for _, contiguous in calls), calls

    # The same detection on the views themselves (no copy) finds the same corners.
    monkeypatch.setattr(calib_mod, "_sb_input", lambda gray: gray)
    calls.clear()
    view_found, view_corners, _ = run(array, (7, 7), calib_mod._ColorSpaceCache(array))
    assert not all(contiguous for _, contiguous in calls)  # the crops really are views
    assert view_found is True
    np.testing.assert_array_equal(np.asarray(corners), np.asarray(view_corners))


# --- cancellation between stages ---------------------------------------------------------

def test_a_cancelled_detection_stops_after_its_current_stage(monkeypatch):
    array = np.full((200, 200, 3), 127, np.uint8)  # no board: every stage would run
    cancel = threading.Event()
    stages = []
    real_base = calib_mod._run_chessboard_detection

    def base_then_cancel(arr, pattern_size):
        stages.append("base")
        result = real_base(arr, pattern_size)
        cancel.set()
        return result

    monkeypatch.setattr(calib_mod, "_run_chessboard_detection", base_then_cancel)
    for name in ("_fast_pattern_present", "_try_roi_based_sb", "_try_with_meta"):
        monkeypatch.setattr(calib_mod, name, lambda *a, _n=name, **k: stages.append(_n))

    with pytest.raises(calib_mod.DetectionCancelled):
        calib_mod._detect_chessboard_from_array(array, (7, 7), cancel)
    assert stages == ["base"]


def test_a_cancelled_pair_is_not_reported_as_a_channel_error(tmp_path, monkeypatch):
    warnings = []
    monkeypatch.setattr(calib_mod, "log_warning", lambda msg, *a, **k: warnings.append(msg))
    cancel = threading.Event()
    cancel.set()
    image = np.full((64, 64, 3), 127, np.uint8)
    with pytest.raises(calib_mod.DetectionCancelled):
        calib_mod.analyze_pair_images("b0", image, image, (7, 7), cancel=cancel)
    assert warnings == []


def test_a_task_cancelled_mid_detection_reports_nothing(tmp_path, monkeypatch):
    ds = vh.make_dataset(tmp_path / "ds", ["b0"])
    from backend.dataset_loader import DatasetLoader
    loader = DatasetLoader(str(ds))
    assert loader.load_dataset()
    task = CalibrationTask(0, "b0", loader, (7, 7))
    real_base = calib_mod._run_chessboard_detection
    stages = []

    def base_then_cancel(arr, pattern_size):
        stages.append("base")
        task.cancel()
        return real_base(arr, pattern_size)

    monkeypatch.setattr(calib_mod, "_run_chessboard_detection", base_then_cancel)
    warnings = []
    monkeypatch.setattr(ctrl_mod, "log_warning", lambda msg, *a, **k: warnings.append(msg))
    monkeypatch.setattr(calib_mod, "log_warning", lambda msg, *a, **k: warnings.append(msg))
    events = []
    task.signals.completed.connect(lambda *args: events.append("completed"))
    task.signals.channel_errors.connect(lambda *args: events.append("channel_errors"))
    task.signals.finished.connect(lambda t: events.append(("finished", t)))
    task.signals.failed.connect(lambda *args: events.append("failed"))
    task.run()

    assert stages == ["base"]  # the visible channel never started
    assert events == [("finished", task)]  # no result and no failure: only its slot is freed
    assert warnings == []


def test_closing_the_viewer_waits_for_a_running_detection(tmp_path, monkeypatch):
    """The old close waited 500 ms; a detection then ran on into interpreter shutdown."""
    vh.isolate_app_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    ds = vh.prepare_dataset(vh.make_dataset(workspace / "A", ["a1"]))
    viewer = vh.open_viewer(monkeypatch, workspace)
    viewer._load_dataset(ds)
    vh.wait_for_workers()
    viewer.calibration_thread_pool.waitForDone()
    started = threading.Event()
    stages = []

    def slow_base_stage(arr, pattern_size):
        stages.append("base")
        started.set()
        while not viewer._is_closing:
            time.sleep(0.01)
        time.sleep(1.0)  # longer than the old wait, and the close has cancelled the task by now
        stages.append("base done")
        return False, None, None

    monkeypatch.setattr(calib_mod, "_run_chessboard_detection", slow_base_stage)
    monkeypatch.setattr(calib_mod, "_fast_pattern_present", lambda *a: stages.append("precheck"))
    assert viewer.calibration_controller.schedule("a1", force=True)
    assert started.wait(30)

    vh.close_viewer(viewer)

    assert stages == ["base", "base done"]  # waited for, and cancelled before the next stage
    assert viewer.calibration_thread_pool.activeThreadCount() == 0


@pytest.mark.parametrize("handler_dropped", [False, True])
def test_closing_the_viewer_cancels_a_running_pattern_sweep(tmp_path, monkeypatch, handler_dropped):
    """The close waits for the pools with no cap, so it must cancel the sweep (it ran to its end)."""
    vh.isolate_app_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    ds = vh.prepare_dataset(vh.make_dataset(workspace / "A", ["a1", "a2"]))
    viewer = vh.open_viewer(monkeypatch, workspace)
    viewer._load_dataset(ds)
    vh.wait_for_workers()
    patterns = tmp_path / "patterns"
    patterns.mkdir()
    monkeypatch.setattr(viewer_mod, "config", dataclasses.replace(viewer_mod.config, patterns_dir=str(patterns)))

    class _Matcher:
        has_patterns = True

        def __init__(self, *args, **kwargs):
            pass

        def load(self):
            pass

    started = threading.Event()
    outcome = {}

    def slow_match(source, bases, matcher, *, cancel_check=None, on_progress=None, failed_bases=None):
        started.set()
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if cancel_check():
                outcome["cancelled"] = True
                return {}, False
            time.sleep(0.01)
        outcome["cancelled"] = False
        return {}, True

    monkeypatch.setattr(pattern_mod, "PatternMatcher", _Matcher)
    monkeypatch.setattr(pattern_mod, "match_patterns", slow_match)
    viewer._handle_run_pattern_scan_action()
    assert started.wait(30)
    if handler_dropped:
        viewer._bump_signature_epoch()  # after a delete or restore: clears the cancel handlers

    start = time.monotonic()
    viewer.close()
    elapsed = time.monotonic() - start
    vh.close_viewer(viewer)

    assert outcome == {"cancelled": True}
    assert elapsed < 10


def test_a_cancelled_labels_totals_worker_stops_and_reports_nothing(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    vh.prepare_dataset(vh.make_dataset(workspace / "A", ["a1"]))
    viewer = vh.open_viewer(monkeypatch, workspace)
    panel = viewer.workspace_panel
    read = []
    monkeypatch.setattr(workspace_mod, "load_labels_total", lambda path: read.append(path) or 0)
    worker = workspace_mod._LabelsTotalsWorker([tmp_path / "x", tmp_path / "y"])
    reported = []
    worker.signals.finished.connect(reported.append)
    panel._labels_workers.append(worker)

    panel.cancel_all()  # the viewer's close calls it before waiting for the pools
    worker.run()
    QApplication.processEvents()

    assert read == [] and reported == []
    vh.close_viewer(viewer)


def test_an_auto_search_counts_each_image_once(tmp_path, monkeypatch):
    """A base being detected when a re-detecting search starts completes twice (its task, then
    the forced re-run): the search ended one result early and could count it found twice."""
    from PyQt6.QtWidgets import QDialog
    vh.isolate_app_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    ds = vh.prepare_dataset(vh.make_dataset(workspace / "A", ["a1", "a2"]))
    viewer = vh.open_viewer(monkeypatch, workspace)
    viewer._load_dataset(ds)
    vh.wait_for_workers()
    monkeypatch.setattr(viewer.calibration_controller, "prefetch", lambda bases, force=False: len(bases))
    with monkeypatch.context() as m:
        m.setattr(QDialog, "exec", lambda dialog: QDialog.DialogCode.Accepted)
        viewer._handle_auto_calibration_search()
    assert viewer._calib_search_task_id is not None
    total = viewer._calib_search_total
    assert total == 2

    viewer._handle_calibration_detection_completed("a1", True)
    viewer._handle_calibration_detection_completed("a1", True)  # its re-run
    viewer._handle_calibration_detection_completed("other", True)  # not a base of the search
    assert viewer._calib_search_task_id is not None  # a2 is still to come
    viewer._handle_calibration_detection_completed("a2", False)
    assert viewer._calib_search_task_id is None
    assert viewer._calib_search_found == 1
    vh.close_viewer(viewer)


# --- queue controller ----------------------------------------------------------------------

class _RecordingPool:
    """Stands in for the QThreadPool: records the started tasks, runs none."""

    def __init__(self):
        self.started = []

    def start(self, task):
        self.started.append(task)


class _Session:
    image_source = object()


def _controller(max_workers):
    pool = _RecordingPool()
    return CalibrationController(_Session(), (7, 7), thread_pool=pool, max_workers=max_workers), pool


def test_a_cancelled_task_finishing_late_keeps_the_newer_task_of_its_base_counted():
    controller, pool = _controller(max_workers=1)
    assert controller.schedule("a")
    old = pool.started[-1]
    controller.cancel_all()
    assert controller.schedule("a")
    new = pool.started[-1]
    assert controller.schedule("b")  # waits: one task at a time

    old.signals.finished.emit(old)  # the cancelled task ends after the new one started

    assert pool.started == [old, new]  # "b" still waits: never two tasks at once
    assert controller.pending_count() == 2
    new.signals.finished.emit(new)
    assert [task.base for task in pool.started] == ["a", "a", "b"]


def test_a_forced_rerun_of_a_running_base_starts_when_it_finishes():
    controller, pool = _controller(max_workers=2)
    assert controller.schedule("a")
    first = pool.started[-1]
    assert controller.schedule("a", force=True)

    assert pool.started == [first]  # not two tasks of one base at once
    assert controller.pending_count() == 2  # but kept, not dropped
    first.signals.finished.emit(first)
    assert [task.base for task in pool.started] == ["a", "a"] and pool.started[1] is not first


# --- dataset changed, to the workspace table ------------------------------------------------

def test_a_save_noted_on_a_pool_thread_reaches_the_workspace_table_on_the_gui_thread(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    registry = get_handler_registry()
    monkeypatch.setattr(registry, "_handlers", {})
    workspace = tmp_path / "ws"
    ds = vh.make_dataset(workspace / "ds", ["b1"])
    parent = QWidget()  # keep a reference: the panel is deleted with an unreferenced parent
    panel = workspace_mod.WorkspacePanel(parent, workspace, autoload=False)
    try:
        panel._refresh()
        vh.wait_until(lambda: bool(panel._infos))
        changed = []
        monkeypatch.setattr(panel, "_on_dataset_changed", lambda path: changed.append(
            (path, threading.current_thread() is threading.main_thread())))

        worker = threading.Thread(target=registry.notify_cache_changed, args=(ds,))  # as cache_writer
        worker.start()
        worker.join()
        vh.wait_until(lambda: bool(changed))

        assert changed == [(ds, True)]
    finally:
        panel.cancel_all()


def test_after_a_workspace_switch_a_save_in_the_old_one_does_not_refresh_the_table(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    registry = get_handler_registry()
    monkeypatch.setattr(registry, "_handlers", {})
    old_ds = vh.make_dataset(tmp_path / "ws_a" / "ds", ["b1"])
    new_ds = vh.make_dataset(tmp_path / "ws_b" / "ds", ["b1"])
    parent = QWidget()  # keep a reference: the panel is deleted with an unreferenced parent
    panel = workspace_mod.WorkspacePanel(parent, tmp_path / "ws_a", autoload=False)
    try:
        panel._refresh()
        vh.wait_until(lambda: bool(panel._infos))
        panel.set_workspace_dir(tmp_path / "ws_b")
        vh.wait_until(lambda: [info.path for info in panel._infos] == [new_ds])
        changed = []
        monkeypatch.setattr(panel, "_on_dataset_changed", changed.append)

        registry.notify_cache_changed(old_ds)
        registry.notify_cache_changed(new_ds)
        vh.wait_until(lambda: bool(changed))
        vh.wait_for_workers()

        assert changed == [new_ds]
    finally:
        panel.cancel_all()


def _count_scans(monkeypatch):
    scans = []
    real = workspace_mod.WorkspacePanel._do_scan

    def counting(panel):
        scans.append(time.monotonic())
        real(panel)
    monkeypatch.setattr(workspace_mod.WorkspacePanel, "_do_scan", counting)
    return scans


def _save_a_change_and_wait(viewer):
    viewer.toggle_mark_current()
    viewer._flush_cache(wait=True)
    vh.wait_for_workers()
    deadline = time.monotonic() + 2.5  # past the panel's 1 s debounce
    while time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.02)


@pytest.mark.parametrize("shown", [False, True])
def test_a_save_rescans_the_workspace_table_only_when_it_is_shown(tmp_path, monkeypatch, shown):
    vh.isolate_app_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    ds = vh.prepare_dataset(vh.make_dataset(workspace / "A", ["a1", "a2"]))
    vh.prepare_dataset(vh.make_dataset(workspace / "B", ["b1"]))
    scans = _count_scans(monkeypatch)
    viewer = vh.open_viewer(monkeypatch, workspace)
    viewer._load_dataset(ds)
    vh.wait_for_workers()
    panel = viewer.workspace_panel
    if shown:
        viewer.show()
        viewer.ui.tab_widget.setCurrentWidget(viewer.ui.tab_workspace)  # rescans once
    vh.wait_for_workers()
    assert panel.isVisible() is shown
    before = len(scans)

    _save_a_change_and_wait(viewer)

    assert len(scans) - before == (1 if shown else 0)
    vh.close_viewer(viewer)
