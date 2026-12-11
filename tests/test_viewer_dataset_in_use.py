"""The viewer and datasets another process holds (real ImageViewer, offscreen; U4, Q3).

The viewer holds the lock of what it has open. A dataset a CLI holds is not opened: the
viewer asks to open it when it is free (polling) or to cancel, and keeps what was open. A
lock copied from another host can be taken over after a confirmation. Workspace operations
skip the datasets another process holds, and keep the viewer's own dataset locked while
they write it.
"""
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

pytest.importorskip("PyQt6")

import time

from PyQt6.QtWidgets import QApplication, QDialog, QFileDialog, QInputDialog, QMessageBox

import viewer_harness as vh
from backend.services import dataset_lock
from backend.services.dataset_lock import LockState
from backend.services.dataset_session import DatasetSession
from common.provenance import host_name
from common.reasons import REASON_BLURRY, REASON_DUPLICATE, REASON_USER
from common.ui_messages import waiting_for_dataset_message
from config import get_config
from lock_helpers import hold_in_subprocess, probe_in_subprocess

LOCK_NAME = get_config().dataset_lock_filename


def _held_by_us(path: Path) -> bool:
    state, holder = probe_in_subprocess(path)
    return state is LockState.IN_USE and holder.pid == os.getpid()


def _answer_in_use_dialog(monkeypatch, answer):
    """Answer the 'Dataset in use' dialog with ``answer``; returns the texts shown."""
    shown = []

    def fake_exec(box):
        shown.append(box.text())
        return answer

    monkeypatch.setattr(QMessageBox, "exec", fake_exec)
    return shown


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


@pytest.fixture
def viewers():
    opened = []
    yield opened
    for viewer in opened:
        vh.close_viewer(viewer)


@pytest.fixture
def two_datasets(workspace):
    return (vh.prepare_dataset(vh.make_dataset(workspace / "A", ["a1", "a2"])),
            vh.prepare_dataset(vh.make_dataset(workspace / "B", ["b1", "b2"])))


def _open(monkeypatch, workspace, viewers, ds):
    viewer = vh.open_viewer(monkeypatch, workspace)
    viewers.append(viewer)
    viewer._load_dataset(ds)
    assert viewer.session.dataset_path == ds
    return viewer


def test_cancel_keeps_the_open_dataset_and_its_lock(workspace, two_datasets, viewers, monkeypatch):
    a, b = two_datasets
    viewer = _open(monkeypatch, workspace, viewers, a)
    with hold_in_subprocess([b], tool="autolabel_cli") as proc:
        shown = _answer_in_use_dialog(monkeypatch, QMessageBox.StandardButton.Cancel)
        viewer._load_dataset(b)

        assert len(shown) == 1 and "autolabel_cli" in shown[0] and str(proc.pid) in shown[0]
        assert viewer.session.dataset_path == a
        assert viewer.session.get_all_bases() == ["a1", "a2"]
        assert not viewer._locked_open_timer.isActive()
        assert _held_by_us(a)


def test_open_when_free_opens_the_dataset_once_the_other_process_releases_it(
        workspace, two_datasets, viewers, monkeypatch):
    a, b = two_datasets
    viewer = _open(monkeypatch, workspace, viewers, a)
    with hold_in_subprocess([b]):
        _answer_in_use_dialog(monkeypatch, QMessageBox.StandardButton.Yes)
        viewer._load_dataset(b)
        assert viewer._locked_open_timer.isActive()
        assert viewer._locked_open_timer.interval() == get_config().dataset_lock_poll_interval_ms

        viewer._retry_locked_open()  # still held: keep waiting
        assert viewer._locked_open_timer.isActive()
        assert viewer.session.dataset_path == a

    viewer._retry_locked_open()
    assert not viewer._locked_open_timer.isActive()
    assert viewer.session.dataset_path == b
    assert viewer.session.get_all_bases() == ["b1", "b2"]
    assert _held_by_us(b)
    assert probe_in_subprocess(a) == (LockState.FREE, None)


def test_any_other_load_cancels_the_wait(workspace, two_datasets, viewers, monkeypatch):
    a, b = two_datasets
    viewer = _open(monkeypatch, workspace, viewers, a)
    c = vh.prepare_dataset(vh.make_dataset(workspace / "C", ["c1"]))
    with hold_in_subprocess([b]):
        _answer_in_use_dialog(monkeypatch, QMessageBox.StandardButton.Yes)
        viewer._load_dataset(b)
        assert viewer._locked_open_timer.isActive()
        viewer._load_dataset(c)
        assert not viewer._locked_open_timer.isActive()
        assert viewer.session.dataset_path == c
        assert viewer.statusBar().currentMessage() != waiting_for_dataset_message("B")


def _wait_for(viewer, monkeypatch, ds):
    """Ask to open ``ds`` (held by a subprocess meanwhile) when it is free; it is free afterwards."""
    with hold_in_subprocess([ds]):
        _answer_in_use_dialog(monkeypatch, QMessageBox.StandardButton.Yes)
        viewer._load_dataset(ds)
    assert viewer._locked_open_timer.isActive()


def test_the_wait_does_not_switch_datasets_while_a_dialog_is_open(
        workspace, two_datasets, viewers, monkeypatch):
    a, b = two_datasets
    viewer = _open(monkeypatch, workspace, viewers, a)
    _wait_for(viewer, monkeypatch, b)
    dialog = QDialog(viewer)
    dialog.setModal(True)
    dialog.show()
    try:
        assert QApplication.activeModalWidget() is dialog
        viewer._retry_locked_open()  # B is free, but a dialog asks something about A
        assert viewer.session.dataset_path == a
        assert viewer._locked_open_timer.isActive()
    finally:
        dialog.close()

    viewer._retry_locked_open()  # the next tick after the dialog closed
    assert viewer.session.dataset_path == b
    assert not viewer._locked_open_timer.isActive()


def test_the_wait_does_not_switch_datasets_during_label_dataset(workspace, viewers, monkeypatch):
    from backend.services.labels.detection.base import ClassMapper, DetectionModel, ModelInfo
    from frontend.widgets.autolabel_dialog import AutolabelDialog

    a = vh.prepare_dataset(vh.make_dataset(workspace / "A", [f"a{i}" for i in range(12)]))
    b = vh.prepare_dataset(vh.make_dataset(workspace / "B", ["b1", "b2"]))
    viewer = _open(monkeypatch, workspace, viewers, a)
    viewer._locked_open_timer.setInterval(1)
    _wait_for(viewer, monkeypatch, b)  # B is free from here on
    workflow = viewer.labelling_workflow
    open_during_batch = []

    class FakeDetector(DetectionModel):  # a slow run in the background (the poll ticks meanwhile)
        def detect(self, image, confidence_threshold=None):
            time.sleep(0.005)
            open_during_batch.append(viewer.session.dataset_path)
            return []

        def get_model_info(self):
            return ModelInfo(name="fake", version="0", source="test", confidence_threshold=0.3, key="fake")

        @property
        def supported_class_ids(self):
            return [1]

        @property
        def class_names(self):
            return {1: "person"}

    workflow.label_service.set_detector(FakeDetector(), ClassMapper(model_to_schema={1: 1}))
    monkeypatch.setattr(AutolabelDialog, "ask", staticmethod(lambda *_args: ("all", False)))
    workflow.handle_label_dataset()
    assert workflow.busy  # busy before the first event is processed
    ticks = 0
    deadline = time.monotonic() + 10
    while workflow.busy and time.monotonic() < deadline:
        QApplication.processEvents()
        ticks += 1

    assert len(open_during_batch) == 12 and set(open_during_batch) == {a}
    assert ticks  # events (the poll) were processed while it ran
    assert not workflow.busy
    vh.wait_until(lambda: viewer.session.dataset_path == b, timeout=5)


def test_the_wait_does_not_switch_datasets_during_delete_by_reason(workspace, viewers, monkeypatch):
    from backend.dataset_loader import DatasetLoader

    bases = [f"a{i}" for i in range(20)]
    a = vh.prepare_dataset(vh.make_dataset(workspace / "A", bases), {base: REASON_BLURRY for base in bases[:15]})
    b = vh.prepare_dataset(vh.make_dataset(workspace / "B", ["b1", "b2"]))
    viewer = _open(monkeypatch, workspace, viewers, a)
    viewer._locked_open_timer.setInterval(1)
    _wait_for(viewer, monkeypatch, b)
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Yes))
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *args, **kwargs: None))
    delete_entry = DatasetLoader.delete_entry
    open_during_job = []

    def slow_delete_entry(self, *args, **kwargs):
        open_during_job.append(viewer.session.dataset_path)
        time.sleep(0.01)  # the poll ticks many times while the worker moves A's files
        return delete_entry(self, *args, **kwargs)

    actions = viewer.dataset_actions
    finished = actions._handle_delete_by_reason_finished
    open_when_finished = []

    def recording_finished(*args):
        open_when_finished.append(viewer.session.dataset_path)
        finished(*args)

    monkeypatch.setattr(DatasetLoader, "delete_entry", slow_delete_entry)
    monkeypatch.setattr(actions, "_handle_delete_by_reason_finished", recording_finished)
    actions.delete_by_reason(REASON_BLURRY)
    assert actions.delete_job_active
    deadline = time.monotonic() + 10
    while actions.delete_job_active and time.monotonic() < deadline:
        QApplication.processEvents()  # the poll ticks while the worker runs
        time.sleep(0.002)
    vh.wait_until(lambda: viewer.session.dataset_path == b, timeout=5)  # once the job ended

    assert len(open_during_job) == 15 and set(open_during_job) == {a}
    assert open_when_finished == [a]
    session = DatasetSession()
    try:
        assert session.load(a)
        assert session.get_all_bases() == bases[15:]
        assert session.state.cache_data["marks"] == {}  # the job's result was saved
    finally:
        session.reset_state()


def test_the_wait_does_not_switch_datasets_while_a_save_is_in_flight(
        workspace, two_datasets, viewers, monkeypatch):
    a, b = two_datasets
    viewer = _open(monkeypatch, workspace, viewers, a)
    _wait_for(viewer, monkeypatch, b)
    with monkeypatch.context() as m:
        m.setattr(viewer._cache_flush_coordinator, "is_idle", lambda: False)
        viewer._retry_locked_open()
        assert viewer.session.dataset_path == a and viewer._locked_open_timer.isActive()

    viewer._retry_locked_open()
    assert viewer.session.dataset_path == b


def test_the_wait_does_not_switch_datasets_during_auto_calibration_search(
        workspace, two_datasets, viewers, monkeypatch):
    a, b = two_datasets
    viewer = _open(monkeypatch, workspace, viewers, a)
    _wait_for(viewer, monkeypatch, b)
    queued = []

    def fake_prefetch(bases, force=False):  # the detections stay queued on the pool
        queued.extend(bases)
        return len(bases)

    monkeypatch.setattr(viewer.calibration_controller, "prefetch", fake_prefetch)
    with monkeypatch.context() as m:
        m.setattr(QDialog, "exec", lambda dialog: QDialog.DialogCode.Accepted)
        viewer._handle_auto_calibration_search()
    assert queued

    viewer._retry_locked_open()  # B is free, but the search still detects on A
    assert viewer.session.dataset_path == a and viewer._locked_open_timer.isActive()

    for base in queued:
        viewer._handle_calibration_detection_completed(base, False)
    viewer._retry_locked_open()
    assert viewer.session.dataset_path == b


def _gate_signatures(monkeypatch, bases):
    """Hold the duplicate signatures of *bases* until the returned event is set."""
    import backend.services.signatures.signature_controller as signature_mod

    gate = threading.Event()
    real_signature = signature_mod.image_signature

    def gated(source, base, channel):
        if base in bases:
            gate.wait(10)
        return real_signature(source, base, channel)

    monkeypatch.setattr(signature_mod, "image_signature", gated)
    return gate


def test_the_wait_does_not_switch_datasets_during_a_duplicate_sweep_the_user_ran(
        workspace, two_datasets, viewers, monkeypatch):
    a, b = two_datasets
    viewer = _open(monkeypatch, workspace, viewers, a)  # sweep recorded: none starts on open
    _wait_for(viewer, monkeypatch, b)
    ends = []
    viewer.signature_manager.sweepCompleted.connect(lambda: ends.append("completed"))
    gate = _gate_signatures(monkeypatch, {"a1", "a2"})
    try:
        viewer._handle_run_duplicate_scan_action()  # Dataset > Run duplicate sweep
        viewer._retry_locked_open()  # B is free, but the sweep the user ran still scans A
        assert viewer.session.dataset_path == a and viewer._locked_open_timer.isActive()
    finally:
        gate.set()

    vh.wait_until(lambda: ends)
    vh.wait_for_workers()
    assert not viewer.signature_manager.forced_sweep_running
    viewer._retry_locked_open()
    assert viewer.session.dataset_path == b


def test_the_wait_switches_datasets_during_the_duplicate_sweep_started_on_open(
        workspace, two_datasets, viewers, monkeypatch):
    _, b = two_datasets
    gate = _gate_signatures(monkeypatch, {"c1", "c2"})
    try:
        c = vh.make_dataset(workspace / "C", ["c1", "c2"])  # no sweep recorded: opening starts one
        viewer = _open(monkeypatch, workspace, viewers, c)
        _wait_for(viewer, monkeypatch, b)
        assert viewer.progress_tracker.is_busy(get_config().progress_task_signatures)
        assert not viewer.signature_manager.forced_sweep_running

        viewer._retry_locked_open()  # the automatic sweep does not hold the wait
        assert viewer.session.dataset_path == b
        assert not viewer.progress_tracker.is_busy(get_config().progress_task_signatures)
    finally:
        gate.set()


def test_closing_cancels_the_wait(workspace, two_datasets, viewers, monkeypatch):
    a, b = two_datasets
    viewer = _open(monkeypatch, workspace, viewers, a)
    _wait_for(viewer, monkeypatch, b)
    shutdown = viewer._shutdown_background_tasks
    open_at_shutdown = []

    def shutdown_with_a_tick():  # the shutdown waits process events: a poll tick may fire
        viewer._retry_locked_open()
        open_at_shutdown.append(viewer.session.dataset_path)
        shutdown()

    monkeypatch.setattr(viewer, "_shutdown_background_tasks", shutdown_with_a_tick)
    viewers.remove(viewer)
    vh.close_viewer(viewer)

    assert open_at_shutdown == [a]
    assert not viewer._locked_open_timer.isActive()
    assert probe_in_subprocess(a) == (LockState.FREE, None)
    assert probe_in_subprocess(b) == (LockState.FREE, None)


def test_reopening_the_dataset_a_workspace_operation_holds_keeps_it_locked(
        workspace, two_datasets, viewers, monkeypatch):
    a, _b = two_datasets
    viewer = _open(monkeypatch, workspace, viewers, a)
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *args, **kwargs: None))
    viewer._begin_workspace_write([a])  # a background operation closes A, still locked
    try:
        viewer._load_dataset(a)  # deferred until the operation ends
        assert viewer.session.dataset_path is None
        assert _held_by_us(a)
    finally:
        viewer._end_workspace_write()
    assert viewer.session.dataset_path == a
    assert _held_by_us(a)


def test_cancel_during_a_workspace_operation_keeps_the_dataset_to_reopen(
        workspace, two_datasets, viewers, monkeypatch):
    a, b = two_datasets
    viewer = _open(monkeypatch, workspace, viewers, a)
    viewer._begin_workspace_write([a])  # a background operation closes A, still locked
    try:
        with hold_in_subprocess([b]):
            _answer_in_use_dialog(monkeypatch, QMessageBox.StandardButton.Cancel)
            viewer._load_dataset(b)
        assert viewer._workspace_reopen is not None and viewer._workspace_reopen.path == a
        assert _held_by_us(a)
    finally:
        viewer._end_workspace_write()
    assert viewer.session.dataset_path == a


def test_opening_another_dataset_during_a_workspace_operation_drops_the_reopen(
        workspace, two_datasets, viewers, monkeypatch):
    a, b = two_datasets
    viewer = _open(monkeypatch, workspace, viewers, a)
    viewer._begin_workspace_write([a])
    try:
        viewer._load_dataset(b)
        assert viewer._workspace_reopen is None
        assert probe_in_subprocess(a) == (LockState.FREE, None)
    finally:
        viewer._end_workspace_write()
    assert viewer.session.dataset_path == b


def test_opening_another_dataset_waits_for_a_save_in_flight(workspace, two_datasets, viewers, monkeypatch):
    a, b = two_datasets
    viewer = _open(monkeypatch, workspace, viewers, a)
    assert not viewer.session.cache_dirty
    in_flight = [True]  # a save already dispatched: cache_dirty is False again
    held_while_waiting = []

    def wait_for_flush():
        held_while_waiting.append(_held_by_us(a))
        in_flight[0] = False

    monkeypatch.setattr(viewer._cache_flush_coordinator, "is_idle", lambda: not in_flight[0])
    monkeypatch.setattr(viewer, "_wait_for_cache_flush", wait_for_flush)
    viewer._load_dataset(b)

    assert held_while_waiting == [True]  # A stayed locked until its save ended
    assert viewer.session.dataset_path == b


def test_workspace_reset_reports_a_dataset_that_cannot_be_locked(workspace):
    from frontend.widgets.workspace_dialog import _WorkspaceResetWorker

    vh.prepare_dataset(vh.make_dataset(workspace / "A", ["a1"]))
    read_only = vh.make_dataset(workspace / "R", ["r1"])  # never opened: no lock file to reuse
    worker = _WorkspaceResetWorker(workspace)
    finished = []
    worker.signals.finished.connect(lambda *args: finished.append(args))
    read_only.chmod(0o555)
    try:
        worker._reset()
    finally:
        read_only.chmod(0o755)

    [(success, failures, writes, _left_in_trash)] = finished
    assert (success, failures) == (1, 0)  # R is reported as skipped, not as a failed reset
    assert (writes.unavailable, writes.in_use, writes.foreign) == ([read_only], [], [])
    assert "cannot be locked (read-only or no permission): R" in writes.with_skipped("Reset", workspace)
    assert dataset_lock.held_paths() == []


def _foreign_lock(ds: Path) -> None:
    """A lock file copied with the dataset from another computer."""
    (ds / LOCK_NAME).write_text(yaml.safe_dump({
        "kind": "gui", "tool": "viewer", "pid": 4242, "host": "other-host", "user": "someone",
        "app_version": "0.1.0", "started_at": "2026-11-30T10:00:00+01:00",
    }, sort_keys=False), encoding="utf-8")


def test_workspace_reset_and_sweep_report_a_lock_from_another_computer_as_foreign(workspace):
    from frontend.widgets.workspace_dialog import _WorkspaceResetWorker, _WorkspaceSweepWorker

    vh.prepare_dataset(vh.make_dataset(workspace / "A", ["a1"]))
    copied = vh.prepare_dataset(vh.make_dataset(workspace / "F", ["f1"]), {"f1": REASON_BLURRY}, trash=["f1"])
    _foreign_lock(copied)

    sweep = _WorkspaceSweepWorker(workspace, run_missing=False, delete_marked=False, restore_all=True,
                                  run_duplicates=False, run_quality=False, run_patterns=False)
    swept = []
    sweep.signals.finished.connect(lambda *args: swept.append(args))
    sweep._sweep()
    reset = _WorkspaceResetWorker(workspace)
    reset_done = []
    reset.signals.finished.connect(lambda *args: reset_done.append(args))
    reset._reset()

    [(sweep_result, sweep_writes)] = swept
    [(success, failures, reset_writes, _left_in_trash)] = reset_done
    assert sweep_result.failure_lines() == [] and (success, failures) == (1, 0)
    for writes in (sweep_writes, reset_writes):
        assert (writes.foreign, writes.in_use, writes.unavailable) == ([copied], [], [])
        report = writes.with_skipped("Done", workspace)
        assert "marked as open on another computer" in report and report.endswith(": F")
        assert "in use by another program" not in report
    assert (copied / "to_delete").is_dir()  # neither touched it
    assert dataset_lock.probe(copied)[0] is LockState.FOREIGN


def test_empty_folder_cleanup_reports_a_lock_from_another_computer(workspace, viewers, monkeypatch):
    viewer = vh.open_viewer(monkeypatch, workspace)
    viewers.append(viewer)
    copied = workspace / "copied"
    for channel in ("lwir", "visible"):  # a dataset without images
        (copied / channel).mkdir(parents=True)
    _foreign_lock(copied)
    warnings = []
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *args: str(workspace)))
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Yes))
    monkeypatch.setattr(QMessageBox, "warning",
                        staticmethod(lambda _parent, _title, text, *args: warnings.append(text)))
    viewer.dataset_actions.clear_empty_datasets()

    assert copied.exists()
    assert len(warnings) == 1
    assert "marked as open on another computer" in warnings[0] and "copied." in warnings[0]
    assert "another program" not in warnings[0]


def test_opening_a_collection_with_a_child_that_cannot_be_locked_names_the_child(
        workspace, viewers, monkeypatch):
    collection = workspace / "col"
    vh.prepare_dataset(vh.make_dataset(collection / "a", ["a1"]))
    read_only = vh.make_dataset(collection / "night" / "r", ["r1"])  # never opened: no lock file
    viewer = vh.open_viewer(monkeypatch, workspace)
    viewers.append(viewer)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning",
                        staticmethod(lambda _parent, _title, text, *args: warnings.append(text)))
    read_only.chmod(0o555)
    try:
        viewer._load_collection(collection)
    finally:
        read_only.chmod(0o755)

    assert viewer.session.dataset_path != collection
    assert len(warnings) == 1
    assert warnings[0].startswith("'col' cannot be opened: its dataset 'night/r' cannot be marked as in use.")


def test_a_confirmed_reset_resets_the_dataset_it_asked_about(workspace, viewers, monkeypatch):
    a = vh.prepare_dataset(vh.make_dataset(workspace / "A", ["a1", "a2"]), {"a1": REASON_BLURRY})
    b = vh.prepare_dataset(vh.make_dataset(workspace / "B", ["b1", "b2"]), {"b1": REASON_BLURRY})
    viewer = _open(monkeypatch, workspace, viewers, a)
    viewer._locked_open_timer.setInterval(10)
    _wait_for(viewer, monkeypatch, b)
    open_while_asking = []

    def question(parent, *args, **kwargs):
        # B is free while the user reads the confirmation: the poll must not open it now.
        dialog = QDialog(parent)
        dialog.setModal(True)
        dialog.show()
        deadline = time.monotonic() + 0.3
        while time.monotonic() < deadline:
            QApplication.processEvents()
            time.sleep(0.01)
        open_while_asking.append(viewer.session.dataset_path)
        dialog.close()
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *args, **kwargs: ("A", True)))
    viewer.dataset_actions.reset_dataset()

    assert open_while_asking == [a]
    assert vh.saved_marks(a) == {}
    assert vh.saved_marks(b) == {"b1": REASON_BLURRY}
    vh.wait_until(lambda: viewer.session.dataset_path == b, timeout=5)  # the reload kept the wait


def test_a_reset_is_cancelled_if_another_dataset_opened_while_asking(
        workspace, viewers, monkeypatch):
    a = vh.prepare_dataset(vh.make_dataset(workspace / "A", ["a1", "a2"]), {"a1": REASON_BLURRY})
    b = vh.prepare_dataset(vh.make_dataset(workspace / "B", ["b1", "b2"]), {"b1": REASON_BLURRY})
    viewer = _open(monkeypatch, workspace, viewers, a)
    informed = []

    def question(*args, **kwargs):
        viewer._load_dataset(b)  # whatever opened it, the confirmation was about A
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
    monkeypatch.setattr(QMessageBox, "information",
                        staticmethod(lambda _parent, _title, text, *args: informed.append(text)))
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *args, **kwargs: ("A", True)))
    viewer.dataset_actions.reset_dataset()

    assert viewer.session.dataset_path == b
    assert len(informed) == 1 and "Nothing was changed" in informed[0]
    assert vh.saved_marks(a) == {"a1": REASON_BLURRY}
    assert vh.saved_marks(b) == {"b1": REASON_BLURRY}


def test_a_workspace_operation_on_the_open_dataset_keeps_the_wait(workspace, viewers, monkeypatch):
    a = vh.prepare_dataset(vh.make_dataset(workspace / "A", ["a1", "a2"]), {"a1": REASON_BLURRY})
    b = vh.prepare_dataset(vh.make_dataset(workspace / "B", ["b1", "b2"]))
    viewer = _open(monkeypatch, workspace, viewers, a)
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Yes))
    with hold_in_subprocess([b]):
        _answer_in_use_dialog(monkeypatch, QMessageBox.StandardButton.Yes)
        viewer._load_dataset(b)
        viewer._run_workspace_untag_by_reason(REASON_BLURRY, "blurry")  # writes A: reopens it

        assert viewer.session.dataset_path == a
        assert viewer.state.cache_data["marks"] == {}
        assert viewer._locked_open_timer.isActive()
        assert viewer._locked_open.path == b

    viewer._retry_locked_open()
    assert viewer.session.dataset_path == b


def test_empty_folder_cleanup_tells_apart_folders_open_here(workspace, viewers, monkeypatch):
    viewer = vh.open_viewer(monkeypatch, workspace)
    viewers.append(viewer)
    here, free = workspace / "here", workspace / "free"
    for folder in (here, free):  # datasets without images
        for channel in ("lwir", "visible"):
            (folder / channel).mkdir(parents=True)
    warnings = []
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *args: str(workspace)))
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Yes))
    monkeypatch.setattr(QMessageBox, "warning",
                        staticmethod(lambda _parent, _title, text, *args: warnings.append(text)))
    with dataset_lock.acquire([here]):
        viewer.dataset_actions.clear_empty_datasets()

    assert here.exists() and not free.exists()
    assert len(warnings) == 1
    assert "open in this viewer: here" in warnings[0]
    assert "another program" not in warnings[0]


def _clean_empty_folders(viewer, workspace, monkeypatch):
    """Run "Clear empty dataset folders" on ``workspace``; returns the (kind, text) it showed."""
    shown = []
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *args: str(workspace)))
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Yes))
    for kind in ("warning", "information"):
        monkeypatch.setattr(QMessageBox, kind, staticmethod(
            lambda _parent, _title, text, *args, kind=kind: shown.append((kind, text))))
    viewer.dataset_actions.clear_empty_datasets()
    return shown


def test_empty_folder_cleanup_joins_every_skipped_kind_in_one_report(workspace, viewers, monkeypatch):
    viewer = vh.open_viewer(monkeypatch, workspace)
    viewers.append(viewer)
    here, copied, free = workspace / "here", workspace / "copied", workspace / "free"
    for folder in (here, copied, free):  # datasets without images
        for channel in ("lwir", "visible"):
            (folder / channel).mkdir(parents=True)
    _foreign_lock(copied)
    with dataset_lock.acquire([here]):
        shown = _clean_empty_folders(viewer, workspace, monkeypatch)

    assert here.exists() and copied.exists() and not free.exists()
    assert shown == [("warning",
                      "Removed 1 empty dataset folder(s). 1 dataset skipped, marked as open on another "
                      "computer (open it in the viewer to take the lock over): copied. "
                      "1 folder skipped, open in this viewer: here.")]
    assert viewer.statusBar().currentMessage() == shown[0][1]


def test_empty_folder_cleanup_with_nothing_skipped_is_an_information(workspace, viewers, monkeypatch):
    viewer = vh.open_viewer(monkeypatch, workspace)
    viewers.append(viewer)
    for channel in ("lwir", "visible"):  # a dataset without images
        (workspace / "free" / channel).mkdir(parents=True)

    assert _clean_empty_folders(viewer, workspace, monkeypatch) == [
        ("information", "Removed 1 empty dataset folder(s).")]


def test_take_over_a_lock_copied_from_another_host(workspace, two_datasets, viewers, monkeypatch):
    a, b = two_datasets
    (b / LOCK_NAME).write_text(yaml.safe_dump({
        "kind": "gui", "tool": "viewer", "pid": 4242, "host": "other-host", "user": "someone",
        "app_version": "0.1.0", "started_at": "2026-11-30T10:00:00+01:00",
    }, sort_keys=False), encoding="utf-8")
    viewer = _open(monkeypatch, workspace, viewers, a)
    shown = _answer_in_use_dialog(monkeypatch, QMessageBox.StandardButton.Yes)
    confirmations = []

    def confirm(_parent, title, text, *args, **kwargs):
        confirmations.append(text)
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", staticmethod(confirm))
    viewer._load_dataset(b)

    assert "other-host" in shown[0] and LOCK_NAME in shown[0]
    assert len(confirmations) == 1
    assert viewer.session.dataset_path == b
    written = yaml.safe_load((b / LOCK_NAME).read_text(encoding="utf-8"))
    assert (written["pid"], written["host"]) == (os.getpid(), host_name())
    assert probe_in_subprocess(a) == (LockState.FREE, None)


def test_close_saves_then_releases_the_lock(workspace, two_datasets, viewers, monkeypatch):
    a, _b = two_datasets
    viewer = _open(monkeypatch, workspace, viewers, a)
    viewer.current_index = 0
    viewer.marking_controller.apply_mark_reason("a1", REASON_USER)  # not saved yet

    viewers.remove(viewer)
    vh.close_viewer(viewer)

    assert (a / LOCK_NAME).read_text(encoding="utf-8") == ""
    assert probe_in_subprocess(a) == (LockState.FREE, None)
    assert vh.saved_marks(a) == {"a1": REASON_USER}


def test_workspace_sweep_on_the_open_dataset_keeps_it_locked(workspace, viewers, monkeypatch):
    ds = vh.prepare_dataset(vh.make_dataset(workspace / "A", ["a1", "a2"]), {"a1": REASON_BLURRY}, trash=["a1"])
    viewer = _open(monkeypatch, workspace, viewers, ds)
    import backend.services.batch_operations as batch_operations
    run_sweeps = batch_operations.run_sweeps_on_session
    states = []

    def probing_sweep(session, *args, **kwargs):
        states.append(probe_in_subprocess(ds))
        return run_sweeps(session, *args, **kwargs)

    monkeypatch.setattr(batch_operations, "run_sweeps_on_session", probing_sweep)
    viewer.workspace_panel._start_sweep(
        run_missing=False, run_duplicates=False, run_quality=False,
        run_patterns=False, delete_marked=False, restore_all=True,
    )
    assert viewer.session.dataset_path is None  # closed while the sweep runs, still locked
    states.append(probe_in_subprocess(ds))
    vh.wait_until(lambda: viewer._workspace_write_count == 0)

    assert len(states) == 2
    assert all(state is LockState.IN_USE and holder.pid == os.getpid() for state, holder in states)
    assert viewer.session.dataset_path == ds  # reopened, with the sweep's result
    assert viewer.session.get_all_bases() == ["a1", "a2"]
    assert _held_by_us(ds)


def test_workspace_untag_skips_a_dataset_held_by_another_process(workspace):
    from frontend.image_viewer import ImageViewer

    held = vh.prepare_dataset(vh.make_dataset(workspace / "S", ["s1", "s2"]), {"s1": REASON_BLURRY})
    others = [vh.prepare_dataset(vh.make_dataset(workspace / name, ["x1", "x2"]),
                       {"x1": REASON_BLURRY, "x2": REASON_DUPLICATE})
              for name in ("T", "U")]
    held_cache = held / get_config().dataset_cache_filename
    before = held_cache.read_bytes()
    shown = []
    host = SimpleNamespace(
        _workspace_path_or_warn=lambda: workspace,
        _safe_status_message=lambda msg, *args, **kwargs: shown.append(msg),
        workspace_panel=None,
        _hold_open_dataset=lambda targets: (True, None),
        _changes_not_saved=lambda held_dataset: (),
        _finish_workspace_write=lambda held_dataset, written: None,
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(QMessageBox, "question",
                      staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Yes))
        with hold_in_subprocess([held]):
            ImageViewer._workspace_untag_by_reason(host, REASON_BLURRY, "blurry")  # the menu entry's body

    assert held_cache.read_bytes() == before
    for ds in others:
        assert vh.saved_marks(ds) == {"x2": REASON_DUPLICATE}
    assert shown[-1] == ("Untagged 2 blurry images across workspace. "
                         "1 dataset skipped, in use by another program: S")
