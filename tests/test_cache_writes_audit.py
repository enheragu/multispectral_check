"""Adversarial tests of the dataset cache writes (.image_labels.yaml, .summary_cache.yaml).

Each test reproduces a fault found by auditing the code of v0.12.2, and pins its fix: a
change made in the viewer, a workspace operation or the workspace table that did not reach
the disk, or reached it on top of another writer's change, or left the files incoherent.
The race windows are opened deterministically with threading.Event around the real code.
"""
import errno
import os
import sys
import threading
from pathlib import Path
from typing import List

import pytest
import yaml

pytest.importorskip("PyQt6")

import viewer_harness as vh
import backend.services.cache_service as cache_service
import backend.services.cache_writer as cache_writer
import backend.services.calibration_corners_io as corners_io
import backend.services.dataset_handler as dataset_handler
from backend.services.cache_service import SAVE_CONFLICT, SAVE_REFUSED, SAVE_UNREADABLE, SAVE_WRITTEN
from backend.services.calibration.calibration_entries import ORIGIN_CHESSBOARD
from backend.services.calibration_corners_io import conflict_corners_file, load_corners
from backend.services.dataset_handler import DatasetHandler
from backend.services.dataset_session import DatasetSession, DatasetWriteStatus, write_dataset, write_datasets
from backend.services.handler_registry import get_handler_registry
from backend.services.workspace_inspector import _load_dataset_note, removable_dataset_contents, save_dataset_note
from common.provenance import ORIGIN_MANUAL
from common.reasons import REASON_BLURRY, REASON_DUPLICATE, REASON_USER
from common.ui_messages import (TITLE_CACHE_UNREADABLE, TITLE_CANNOT_SAVE_RECORD,
                                TITLE_NOT_SAVING_UNREADABLE)
from common.yaml_utils import load_yaml
from config import get_config

CORNERS = {"lwir": [[1.0, 2.0], [3.0, 4.0]], "visible": [[5.0, 6.0], [7.0, 8.0]]}


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


@pytest.fixture
def viewers():
    """Viewers to close at the end; a test that closes one itself removes it first."""
    opened: List = []
    yield opened
    for viewer in opened:
        vh.close_viewer(viewer)


def _cache(ds: Path) -> Path:
    return ds / get_config().dataset_cache_filename


def _open_viewer(monkeypatch, workspace, viewers, ds=None):
    viewer = vh.open_viewer(monkeypatch, workspace)
    viewers.append(viewer)
    if ds is not None:
        viewer._load_dataset(ds)
        assert viewer.session.dataset_path == ds
    return viewer


def _go_to(viewer, base):
    viewer.current_index = viewer.session.get_all_bases().index(base)
    viewer.load_current()


def _fail_first_call(monkeypatch, module, name):
    """Make module.save_yaml (``name``) fail once as on a full disk (it returns False), then work."""
    real = getattr(module, name)
    calls = []

    def flaky(*args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            return False
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, flaky)
    return calls


def _select_in_table(panel, ds):
    panel._selected_index = [info.path for info in panel._infos].index(ds)


def _always_fail(monkeypatch, module, name="save_yaml"):
    """Make module.save_yaml (``name``) fail every time, as on a disk that stays full."""
    monkeypatch.setattr(module, name, lambda *args, **kwargs: False)


def _record_boxes(monkeypatch) -> List[str]:
    """Record the texts of the message boxes shown with exec() (the close warning); answer Yes."""
    from PyQt6.QtWidgets import QMessageBox
    texts: List[str] = []

    def _exec(box):
        texts.append(box.text())
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "exec", _exec)
    return texts


def _write(session: DatasetSession):
    """What the viewer's flush does: the session's payload, written."""
    return cache_writer.write_cache_payload(session.snapshot_cache_payload())


def _disk_marks(path: Path) -> dict:
    return {base: entry["reason"] for base, entry in yaml.safe_load(path.read_text(encoding="utf-8"))["marks"].items()}


def _conflict_copies(ds: Path) -> List[Path]:
    infix = get_config().dataset_conflict_infix
    corners = get_config().dataset_conflict_corners_suffix
    return sorted(path for path in ds.glob(f"{_cache(ds).name}{infix}*") if not path.name.endswith(corners))


# ----------------------------------------------------------------------
# A failed save of the open dataset
# ----------------------------------------------------------------------
def test_a_change_whose_background_save_failed_is_saved_when_the_viewer_closes(workspace, viewers, monkeypatch):
    ds = vh.prepare_dataset(vh.make_dataset(workspace / "dsA", ["b1", "b2"]), {})
    viewer = _open_viewer(monkeypatch, workspace, viewers, ds)
    _go_to(viewer, "b1")
    viewer.marking_controller.apply_mark_reason("b1", REASON_USER)

    # The timer's save meets a full disk once (save_yaml logs it and returns False).
    calls = _fail_first_call(monkeypatch, cache_service, "save_yaml")
    viewer._flush_cache()  # what cache_timer runs
    vh.wait_for_workers()
    assert len(calls) == 1 and vh.saved_marks(ds) == {}

    # Space is freed; the user closes the app without touching anything else.
    viewers.remove(viewer)
    vh.close_viewer(viewer)

    assert vh.saved_marks(ds) == {"b1": REASON_USER}


def test_a_collection_child_whose_save_failed_is_saved_by_the_next_flush(tmp_path, monkeypatch):
    col = tmp_path / "col"
    a = vh.prepare_dataset(vh.make_dataset(col / "a", ["a1", "a2"]), {})
    b = vh.prepare_dataset(vh.make_dataset(col / "b", ["b1"]), {})
    session = DatasetSession()
    assert session.load_collection(col)
    try:
        session.state.set_mark_reason("a/a1", REASON_BLURRY, REASON_BLURRY)
        session.state.set_mark_reason("b/b1", REASON_BLURRY, REASON_BLURRY)
        session.mark_cache_dirty()
        _fail_first_call(monkeypatch, cache_service, "save_yaml")  # the first child meets a full disk
        statuses = sorted(o.status for o in session.distribute_to_children())
        assert statuses == [cache_service.SAVE_FAILED, SAVE_WRITTEN]

        session.distribute_to_children()  # the viewer's next flush (timer, switch or close)
    finally:
        session.reset_state()

    assert vh.saved_marks(a) == {"a1": REASON_BLURRY}
    assert vh.saved_marks(b) == {"b1": REASON_BLURRY}


def test_a_failed_background_save_is_not_reported_as_saved(workspace, viewers, monkeypatch):
    ds = vh.prepare_dataset(vh.make_dataset(workspace / "dsA", ["b1", "b2"]), {})
    viewer = _open_viewer(monkeypatch, workspace, viewers, ds)
    _go_to(viewer, "b1")
    viewer.marking_controller.apply_mark_reason("b1", REASON_USER)

    _fail_first_call(monkeypatch, cache_service, "save_yaml")
    viewer._flush_cache()
    vh.wait_for_workers()
    assert vh.saved_marks(ds) == {}

    assert viewer.statusBar().currentMessage() != "Workspace saved"


def test_a_save_that_raised_does_not_block_the_saves_after_it(workspace, viewers, monkeypatch):
    raised = []
    # The app routes unhandled exceptions to its crash reporter (sys.excepthook): PyQt then goes on.
    monkeypatch.setattr(sys, "excepthook", lambda *exc_info: raised.append(exc_info[1]))
    ds = vh.prepare_dataset(vh.make_dataset(workspace / "dsA", ["b1", "b2"]), {})
    viewer = _open_viewer(monkeypatch, workspace, viewers, ds)

    # The dataset is on a failing external disk: one stat of the cache file in the save gives EIO
    # (file_stamp only catches FileNotFoundError and NotADirectoryError).
    real_stamp = cache_service.file_stamp
    failed = []

    def stamp_with_one_io_error(path):
        if threading.current_thread() is not threading.main_thread() and not failed:
            failed.append(path)
            raise OSError(errno.EIO, "Input/output error", str(path))
        return real_stamp(path)

    monkeypatch.setattr(cache_service, "file_stamp", stamp_with_one_io_error)
    try:
        _go_to(viewer, "b1")
        viewer.marking_controller.apply_mark_reason("b1", REASON_USER)
        viewer._flush_cache()
        vh.wait_for_workers()
        assert failed and raised  # the background save raised

        # The disk answers again; the next change is saved by the timer as usual.
        _go_to(viewer, "b2")
        viewer.marking_controller.apply_mark_reason("b2", REASON_USER)
        viewer._flush_cache()
        vh.wait_for_workers()

        assert viewer._cache_flush_coordinator.is_idle()
        assert vh.saved_marks(ds) == {"b1": REASON_USER, "b2": REASON_USER}
    finally:
        # Otherwise closing the viewer (teardown) waits forever for the flush that never ended.
        viewer._cache_flush_coordinator.reset()


def test_a_corner_file_whose_write_failed_is_written_by_the_next_save(tmp_path, monkeypatch):
    ds = vh.prepare_dataset(vh.make_dataset(tmp_path / "ds", ["b1", "b2"]), {})
    session = DatasetSession()
    assert session.load(ds)
    try:
        assert session.record_calibration_detection(
            "b1", {"lwir": True, "visible": True}, CORNERS, origin=ORIGIN_CHESSBOARD)
        session.mark_cache_dirty()
        calls = _fail_first_call(monkeypatch, corners_io, "save_yaml")  # full disk for the corner file
        assert cache_writer.write_cache_payload(session.snapshot_cache_payload()).status == SAVE_WRITTEN
        assert len(calls) == 1 and load_corners(ds, "b1") is None

        # The user goes on working: the next save has room.
        session.state.set_mark_reason("b2", REASON_BLURRY, REASON_BLURRY)
        session.mark_cache_dirty()
        assert cache_writer.write_cache_payload(session.snapshot_cache_payload()).status == SAVE_WRITTEN
    finally:
        session.reset_state()

    reopened = DatasetSession()
    try:
        assert reopened.load(ds)
        assert reopened.state.get_calibration_results("b1") == {"lwir": True, "visible": True}
        assert load_corners(ds, "b1") is not None
    finally:
        reopened.reset_state()



def test_a_corner_file_its_save_could_not_write_counts_as_not_saved(tmp_path, monkeypatch):
    """The cache file was written but the corner file that goes with it was not: the change
    is still to save, and closing the dataset must ask about it (unsaved_cache_files), not
    drop it in silence."""
    ds = vh.prepare_dataset(vh.make_dataset(tmp_path / "ds", ["b1"]), {})
    session = DatasetSession()
    assert session.load(ds)
    try:
        assert session.record_calibration_detection(
            "b1", {"lwir": True, "visible": True}, CORNERS, origin=ORIGIN_CHESSBOARD)
        session.mark_cache_dirty()
        calls = _fail_first_call(monkeypatch, corners_io, "save_yaml")
        assert cache_writer.write_cache_payload(session.snapshot_cache_payload()).status == SAVE_WRITTEN
        assert len(calls) == 1 and load_corners(ds, "b1") is None

        assert session.unsaved_cache_files() == [ds / get_config().dataset_cache_filename]
        assert cache_writer.write_cache_payload(session.snapshot_cache_payload()).status == SAVE_WRITTEN
        assert load_corners(ds, "b1") is not None and session.unsaved_cache_files() == []
    finally:
        session.reset_state()

def _answer_unsaved(monkeypatch, choice) -> List[List[str]]:
    """Answer the question about changes that could not be saved (unsaved_changes_dialog)."""
    from frontend.widgets import unsaved_changes_dialog
    asked: List[List[str]] = []

    def ask(_parent, names, *, allow_cancel):
        asked.append(list(names))
        return choice

    monkeypatch.setattr(unsaved_changes_dialog, "ask_unsaved_changes", ask)
    return asked


def test_closing_while_the_save_still_fails_asks_about_the_dataset_not_saved(workspace, viewers, monkeypatch):
    from frontend.widgets.unsaved_changes_dialog import CHOICE_DISCARD

    ds = vh.prepare_dataset(vh.make_dataset(workspace / "dsA", ["b1", "b2"]), {})
    viewer = _open_viewer(monkeypatch, workspace, viewers, ds)
    _go_to(viewer, "b1")
    viewer.marking_controller.apply_mark_reason("b1", REASON_USER)
    _always_fail(monkeypatch, cache_service)  # the disk stays full
    asked = _answer_unsaved(monkeypatch, CHOICE_DISCARD)  # confirmed (the harness answers Yes)
    boxes = _record_boxes(monkeypatch)

    viewers.remove(viewer)
    vh.close_viewer(viewer)  # closing saves, and the save fails

    assert vh.saved_marks(ds) == {}
    assert asked == [["dsA"]] and boxes == []  # asked once; nothing else to say at close


def test_opening_another_dataset_after_a_failed_save_asks_first(workspace, viewers, monkeypatch):
    from frontend.widgets.unsaved_changes_dialog import CHOICE_DISCARD

    ds_a = vh.prepare_dataset(vh.make_dataset(workspace / "dsA", ["a1"]), {})
    ds_b = vh.prepare_dataset(vh.make_dataset(workspace / "dsB", ["b1"]), {})
    viewer = _open_viewer(monkeypatch, workspace, viewers, ds_a)
    _go_to(viewer, "a1")
    viewer.marking_controller.apply_mark_reason("a1", REASON_USER)
    _always_fail(monkeypatch, cache_service)
    asked = _answer_unsaved(monkeypatch, CHOICE_DISCARD)

    viewer._load_dataset(ds_b)  # the switch saves dsA first, and the save fails

    assert viewer.session.dataset_path == ds_b
    assert asked == [["dsA"]]


def test_save_status_with_a_save_that_fails_does_not_say_saved(workspace, viewers, monkeypatch):
    ds = vh.prepare_dataset(vh.make_dataset(workspace / "dsA", ["b1", "b2"]), {})
    viewer = _open_viewer(monkeypatch, workspace, viewers, ds)
    _go_to(viewer, "b1")
    viewer.marking_controller.apply_mark_reason("b1", REASON_USER)
    _always_fail(monkeypatch, cache_service)

    viewer._handle_save_status_action()  # Ctrl+S

    shown = viewer.statusBar().currentMessage()
    assert shown != "Dataset status saved." and "dsA" in shown
    assert vh.saved_marks(ds) == {}


# ----------------------------------------------------------------------
# A .image_labels.yaml that cannot be parsed
# ----------------------------------------------------------------------
def _damage(ds: Path) -> str:
    """A merge marker left in the file (or a hand edit gone wrong): it no longer parses."""
    cache = _cache(ds)
    damaged = "<<<<<<< HEAD\n" + cache.read_text(encoding="utf-8")
    cache.write_text(damaged, encoding="utf-8")
    with pytest.raises(yaml.YAMLError):
        yaml.safe_load(damaged)
    return damaged


def _missing_sweep(session: DatasetSession) -> int:
    session.run_missing_pair_sweep()  # records the sweep as done: always a change to save
    return 1


@pytest.mark.parametrize("writer", ["workspace_sweep", "workspace_note"])
def test_a_cache_file_that_cannot_be_parsed_is_kept(tmp_path, writer):
    ds = vh.prepare_dataset(vh.make_dataset(tmp_path / "ds", ["b1", "b2", "b3"]),
                            {"b1": REASON_BLURRY, "b2": REASON_DUPLICATE}, trash=["b2"])
    damaged = _damage(ds)

    if writer == "workspace_sweep":
        outcome = write_dataset(ds, _missing_sweep)  # what every workspace operation does per dataset
        assert outcome.status is not DatasetWriteStatus.UNCHANGED
    else:
        save_dataset_note(ds, "checked")  # a note typed in the workspace table

    # Kept as it is (as an unreadable label file is), or at least kept aside in the folder.
    kept = [path.read_text(encoding="utf-8") for path in ds.glob(f"{_cache(ds).name}*") if path.is_file()]
    assert damaged in kept


def test_the_viewer_opens_a_dataset_whose_cache_file_cannot_be_read_and_never_saves_over_it(
        workspace, viewers, monkeypatch):
    ds = vh.prepare_dataset(vh.make_dataset(workspace / "dsA", ["b1", "b2"]), {"b2": REASON_BLURRY})
    damaged = _damage(ds)
    viewer = _open_viewer(monkeypatch, workspace, viewers, ds)

    warned = [text for title, text in viewer.test_messages if title == TITLE_CACHE_UNREADABLE]
    assert len(warned) == 1 and str(_cache(ds)) in warned[0]
    assert TITLE_NOT_SAVING_UNREADABLE in viewer.windowTitle()
    viewer._flush_cache(wait=True)
    assert _conflict_copies(ds) == []  # opening it alone writes nothing, not even a copy

    _go_to(viewer, "b1")
    viewer.marking_controller.apply_mark_reason("b1", REASON_USER)
    boxes = _record_boxes(monkeypatch)
    viewers.remove(viewer)
    vh.close_viewer(viewer)

    assert _cache(ds).read_text(encoding="utf-8") == damaged
    copies = _conflict_copies(ds)
    assert len(copies) == 1 and _disk_marks(copies[0]) == {"b1": REASON_USER}
    assert len(boxes) == 1 and copies[0].name in boxes[0]


def test_workspace_operations_skip_a_dataset_whose_cache_file_cannot_be_read_and_say_so(tmp_path):
    ds = vh.prepare_dataset(vh.make_dataset(tmp_path / "ws" / "ds", ["b1", "b2"]), {"b1": REASON_BLURRY})
    damaged = _damage(ds)

    outcome = write_datasets([ds], lambda session: session.delete_marked_entries().moved)

    assert outcome.unreadable == [ds] and outcome.has_skipped()
    assert "ds" in outcome.with_skipped("Deleted 0 images", tmp_path / "ws").split("cannot be read")[1]
    assert _cache(ds).read_text(encoding="utf-8") == damaged
    assert len(list((ds / "lwir").glob("*.png"))) == 2


def test_clear_empty_keeps_a_dataset_folder_whose_cache_file_cannot_be_read(tmp_path):
    folder = tmp_path / "ws" / "emptied"
    (folder / "lwir").mkdir(parents=True)
    _cache(folder).write_text("<<<<<<< HEAD\nnote: board in frames 10-40\n", encoding="utf-8")

    assert removable_dataset_contents(folder) is None


def test_reset_refuses_a_dataset_whose_cache_file_cannot_be_read(workspace, viewers, monkeypatch):
    ds = vh.prepare_dataset(vh.make_dataset(workspace / "dsA", ["b1", "b2"]), {"b2": REASON_BLURRY}, trash=["b2"])
    damaged = _damage(ds)
    viewer = _open_viewer(monkeypatch, workspace, viewers, ds)
    vh.answer_text(monkeypatch, "dsA")

    viewer.dataset_actions.reset_dataset()

    assert _cache(ds).read_text(encoding="utf-8") == damaged
    assert any(title == TITLE_CANNOT_SAVE_RECORD and "Reset dataset" in text and "could not be read" in text
               for title, text in viewer.test_messages)
    assert viewer.session.reset_dataset_pristine() is False  # the session refuses it too
    assert _cache(ds).read_text(encoding="utf-8") == damaged


# ----------------------------------------------------------------------
# Two writers of the same process
# ----------------------------------------------------------------------
def test_a_note_saved_during_a_background_workspace_sweep_survives_it(workspace, viewers, monkeypatch):
    import backend.services.batch_operations as batch_operations

    ds = vh.prepare_dataset(vh.make_dataset(workspace / "dsA", ["b1", "b2"]), {"b1": REASON_BLURRY})
    viewer = _open_viewer(monkeypatch, workspace, viewers)
    panel = viewer.workspace_panel

    entered, release = threading.Event(), threading.Event()
    real_run = batch_operations.run_sweeps_on_session

    def gated_run(session, *args, **kwargs):
        entered.set()  # the sweep's session has read the dataset
        release.wait(20)
        return real_run(session, *args, **kwargs)

    monkeypatch.setattr(batch_operations, "run_sweeps_on_session", gated_run)
    panel._start_sweep(run_missing=True, run_duplicates=False, run_quality=False,
                       run_patterns=False, delete_marked=False, restore_all=False)
    try:
        assert entered.wait(20)
        # Meanwhile (a quality sweep of a large dataset takes minutes) the user types a note.
        _select_in_table(panel, ds)
        panel.note_edit.setPlainText("Checked: board in frames 10-40")
        panel._save_note()
        assert _load_dataset_note(ds) == "Checked: board in frames 10-40"
    finally:
        release.set()
    vh.wait_for_workers()
    assert vh.saved_sweep_flag(ds, "missing")  # the sweep saved its result

    assert _load_dataset_note(ds) == "Checked: board in frames 10-40"
    assert vh.saved_marks(ds) == {"b1": REASON_BLURRY}


def test_a_note_saved_while_a_viewer_save_is_in_flight_survives(workspace, viewers, monkeypatch):
    ds = vh.prepare_dataset(vh.make_dataset(workspace / "dsA", ["b1", "b2"]), {})
    viewer = _open_viewer(monkeypatch, workspace, viewers, ds)
    panel = viewer.workspace_panel

    entered, release = threading.Event(), threading.Event()
    real_save = cache_writer.save_dataset_cache_file

    def gated_save(path, entry, base, *args):
        if threading.current_thread() is not threading.main_thread() and not release.is_set():
            entered.set()  # the payload was snapshotted on the UI thread before the note
            release.wait(20)
        return real_save(path, entry, base, *args)

    monkeypatch.setattr(cache_writer, "save_dataset_cache_file", gated_save)
    _go_to(viewer, "b1")
    viewer.marking_controller.apply_mark_reason("b1", REASON_USER)
    viewer._flush_cache()  # the timer's save, on the thread pool
    try:
        assert entered.wait(20)
        _select_in_table(panel, ds)
        panel.note_edit.setPlainText("checked")
        panel._save_note()
    finally:
        release.set()
    vh.wait_for_workers()
    viewers.remove(viewer)
    vh.close_viewer(viewer)  # nothing else changed: closing has nothing more to save

    assert vh.saved_marks(ds) == {"b1": REASON_USER}
    assert _load_dataset_note(ds) == "checked"


def test_a_save_never_replaces_what_another_holder_of_this_process_wrote_after_its_read(tmp_path):
    ds = vh.prepare_dataset(vh.make_dataset(tmp_path / "ds", ["b1", "b2"]), {})
    first, second = DatasetSession(), DatasetSession()
    try:
        assert first.load(ds) and second.load(ds)
        second.state.set_mark_reason("b2", REASON_BLURRY, REASON_BLURRY)
        second.mark_cache_dirty()
        assert _write(second).status == SAVE_WRITTEN

        first.state.set_mark_reason("b1", REASON_DUPLICATE, REASON_DUPLICATE)
        first.mark_cache_dirty()
        outcome = _write(first)
    finally:
        first.reset_state()
        second.reset_state()

    assert outcome.status == SAVE_CONFLICT
    assert _disk_marks(_cache(ds)) == {"b2": REASON_BLURRY}
    assert _disk_marks(outcome.conflict_path) == {"b1": REASON_DUPLICATE}


def test_a_note_saved_here_does_not_let_an_older_holder_replace_an_external_change(tmp_path):
    ds = vh.prepare_dataset(vh.make_dataset(tmp_path / "ds", ["b1", "b2"]), {})
    session = DatasetSession()
    try:
        assert session.load(ds)
        _external_mark(ds, "b2", REASON_DUPLICATE)  # not seen by any save here yet
        assert save_dataset_note(ds, "checked").status == SAVE_WRITTEN
        session.state.set_mark_reason("b1", REASON_BLURRY, REASON_BLURRY)
        session.mark_cache_dirty()
        assert _write(session).status == SAVE_CONFLICT
    finally:
        session.reset_state()

    assert _disk_marks(_cache(ds)) == {"b2": REASON_DUPLICATE}
    assert _load_dataset_note(ds) == "checked"


def test_a_note_save_writes_only_the_note_and_nothing_of_an_unreadable_file(tmp_path):
    ds = vh.prepare_dataset(vh.make_dataset(tmp_path / "ds", ["b1"]), {"b1": REASON_BLURRY})
    assert save_dataset_note(ds, "checked").status == SAVE_WRITTEN
    assert _disk_marks(_cache(ds)) == {"b1": REASON_BLURRY} and _load_dataset_note(ds) == "checked"

    damaged = _damage(ds)
    assert save_dataset_note(ds, "again").status == SAVE_UNREADABLE
    assert _cache(ds).read_text(encoding="utf-8") == damaged and _conflict_copies(ds) == []


# ----------------------------------------------------------------------
# The summary cache (DatasetHandler)
# ----------------------------------------------------------------------
def test_a_summary_that_could_not_be_written_is_not_reported_as_saved(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    ds = vh.prepare_dataset(vh.make_dataset(tmp_path / "ds", ["b1", "b2"]), {"b1": REASON_BLURRY})
    handler = DatasetHandler(ds)
    statuses: List[str] = []
    handler.saveStatusChanged.connect(statuses.append)
    handler.load_summary()
    handler.mark_dirty()
    monkeypatch.setattr(dataset_handler, "save_yaml", lambda *args, **kwargs: False)

    handler.force_flush()

    assert not (ds / get_config().summary_cache_filename).exists()
    assert statuses[-1] == "error"


def test_the_summary_falls_back_to_the_summary_file_and_follows_a_rewritten_cache(tmp_path, monkeypatch):
    """load_summary without .image_labels.yaml reads .summary_cache.yaml; once the dataset cache
    is written, a flush without a session rebuilds the summary from it (the counts on disk)."""
    vh.isolate_app_home(tmp_path, monkeypatch)
    ds = vh.prepare_dataset(vh.make_dataset(tmp_path / "ds", ["b1", "b2", "b3"]), {"b1": REASON_BLURRY})
    summary_path = ds / get_config().summary_cache_filename
    handler = DatasetHandler(ds)
    handler.load_summary()
    handler.mark_dirty()
    handler.force_flush()
    assert summary_path.exists()

    _cache(ds).unlink()
    fallback = DatasetHandler(ds).load_summary()
    assert fallback.to_stats().total_pairs == 3
    assert fallback.data["stats"] == handler.summary.data["stats"]

    session = DatasetSession()
    try:
        assert session.load(ds)
        session.state.set_mark_reason("b2", REASON_BLURRY, REASON_BLURRY)
        session.state.set_mark_reason("b3", REASON_DUPLICATE, REASON_DUPLICATE)
        session.mark_cache_dirty()
        assert cache_writer.write_cache_payload(session.snapshot_cache_payload()).status == SAVE_WRITTEN
    finally:
        session.reset_state()
    handler.mark_dirty()  # what HandlerRegistry.notify_cache_changed does after the save
    handler.force_flush()

    on_disk = load_yaml(summary_path)
    assert on_disk["stats"] == DatasetHandler(ds).load_summary(force_rebuild=True).data["stats"]
    assert on_disk["stats"]["tagged"] != fallback.data["stats"]["tagged"]


def test_a_dataset_save_during_a_summary_flush_is_flushed_again(tmp_path, monkeypatch):
    """A dataset save lands while the summary is being rebuilt (its handler marked dirty from
    the save's thread): the handler stays dirty, and its timer's next flush writes the change."""
    vh.isolate_app_home(tmp_path, monkeypatch)
    ds = vh.prepare_dataset(vh.make_dataset(tmp_path / "ds", ["b1", "b2"]), {"b1": REASON_BLURRY})
    handler = DatasetHandler(ds)
    handler.load_summary()
    handler.mark_dirty()
    rebuild = handler._rebuild_summary_from_full_cache
    landed = []

    def rebuild_while_a_save_lands():
        summary = rebuild()
        if not landed:
            session = DatasetSession()
            try:
                assert session.load(ds)
                session.state.set_mark_reason("b2", REASON_DUPLICATE, REASON_DUPLICATE)
                session.mark_cache_dirty()
                assert _write(session).status == SAVE_WRITTEN
            finally:
                session.reset_state()
            handler.mark_dirty()  # what HandlerRegistry.notify_cache_changed does after the save
            landed.append(True)
        return summary

    monkeypatch.setattr(handler, "_rebuild_summary_from_full_cache", rebuild_while_a_save_lands)
    handler.force_flush()
    handler.force_flush()  # the flush its timer makes

    on_disk = load_yaml(ds / get_config().summary_cache_filename)
    assert on_disk["stats"] == DatasetHandler(ds).load_summary(force_rebuild=True).data["stats"]


def test_the_summary_on_disk_has_the_change_saved_when_the_viewer_closes(workspace, viewers, monkeypatch):
    ds = vh.prepare_dataset(vh.make_dataset(workspace / "dsA", ["b1", "b2"]), {})
    viewer = _open_viewer(monkeypatch, workspace, viewers, ds)
    _go_to(viewer, "b1")
    viewer.marking_controller.apply_mark_reason("b1", REASON_USER)
    viewer._flush_cache()  # the timer's save notifies the dataset's handler ...
    vh.wait_for_workers()
    get_handler_registry().get(ds).force_flush()  # ... whose own timer writes the summary
    summary_path = ds / get_config().summary_cache_filename
    assert load_yaml(summary_path)["stats"]["tagged"] != {}

    _go_to(viewer, "b2")
    viewer.marking_controller.apply_mark_reason("b2", REASON_USER)
    viewers.remove(viewer)
    vh.close_viewer(viewer)  # saves b2

    assert vh.saved_marks(ds) == {"b1": REASON_USER, "b2": REASON_USER}
    on_disk = load_yaml(summary_path)
    assert on_disk["stats"] == DatasetHandler(ds).load_summary(force_rebuild=True).data["stats"]


# ----------------------------------------------------------------------
# Changed on disk by another program
# ----------------------------------------------------------------------
def _external_mark(ds: Path, base: str, reason: str) -> None:
    """Another program adds a mark, replacing the file as an atomic save does."""
    data = yaml.safe_load(_cache(ds).read_text(encoding="utf-8"))
    data["marks"][base] = {"reason": reason, "auto": False}
    tmp = ds / "external.tmp"
    tmp.write_text(yaml.safe_dump(data), encoding="utf-8")
    os.replace(tmp, _cache(ds))


def test_reload_after_a_conflict_shows_only_the_other_programs_version(tmp_path):
    ds = vh.prepare_dataset(vh.make_dataset(tmp_path / "ds", ["b1", "b2"]), {})
    session = DatasetSession()
    assert session.load(ds)
    try:
        _external_mark(ds, "b2", REASON_DUPLICATE)
        assert session.record_calibration_detection(
            "b1", {"lwir": True, "visible": True}, CORNERS, origin=ORIGIN_CHESSBOARD)
        session.mark_cache_dirty()
        outcome = cache_writer.write_cache_payload(session.snapshot_cache_payload())
        assert outcome.status == cache_service.SAVE_CONFLICT

        assert session.load(ds)  # "Reload now": the other program's version
        assert session.state.cache_data["marks"].keys() == {"b2"}
        assert not session.state.is_calibration_marked("b1")
    finally:
        session.reset_state()


def test_corners_found_while_not_saving_are_kept_next_to_the_conflict_copy(tmp_path):
    ds = vh.prepare_dataset(vh.make_dataset(tmp_path / "ds", ["b1", "b2", "b3", "b4"]), {})
    found = {"lwir": True, "visible": True}
    session = DatasetSession()
    assert session.load(ds)
    try:
        assert session.record_calibration_detection("b3", found, CORNERS, origin=ORIGIN_CHESSBOARD)
        session.mark_cache_dirty()
        assert _write(session).status == SAVE_WRITTEN and load_corners(ds, "b3") is not None

        _external_mark(ds, "b2", REASON_DUPLICATE)
        assert session.record_calibration_detection("b1", found, CORNERS, origin=ORIGIN_CHESSBOARD)
        session.mark_cache_dirty()
        conflict = _write(session)
        assert conflict.status == SAVE_CONFLICT
        kept = conflict_corners_file(conflict.conflict_path)
        assert set(yaml.safe_load(kept.read_text(encoding="utf-8"))) == {"b1"}

        # Still not saving: a new detection joins them; unmarking leaves the dataset's file alone.
        assert session.record_calibration_detection("b4", found, CORNERS, origin=ORIGIN_CHESSBOARD)
        session.delete_corners("b3")
        session.mark_cache_dirty()
        refused = _write(session)
        assert refused.status == SAVE_REFUSED and refused.conflict_path == conflict.conflict_path
    finally:
        session.reset_state()

    kept_corners = yaml.safe_load(kept.read_text(encoding="utf-8"))
    assert set(kept_corners) == {"b1", "b4"}
    assert kept_corners["b1"]["lwir"] == CORNERS["lwir"] and "detection" not in kept_corners["b1"]
    assert kept_corners["b1"]["provenance"]["origin"] == ORIGIN_CHESSBOARD
    assert load_corners(ds, "b1") is None and load_corners(ds, "b4") is None
    assert load_corners(ds, "b3") is not None  # the version on disk keeps its corner file


def test_a_collection_child_not_saving_keeps_its_corners_next_to_its_conflict_copy(tmp_path):
    col = tmp_path / "col"
    a = vh.prepare_dataset(vh.make_dataset(col / "a", ["a1", "a2"]), {})
    b = vh.prepare_dataset(vh.make_dataset(col / "b", ["b1"]), {})
    found = {"lwir": True, "visible": True}
    session = DatasetSession()
    assert session.load_collection(col)
    try:
        _external_mark(a, "a2", REASON_DUPLICATE)
        assert session.record_calibration_detection("a/a1", found, CORNERS, origin=ORIGIN_CHESSBOARD)
        assert session.record_calibration_detection("b/b1", found, CORNERS, origin=ORIGIN_CHESSBOARD)
        session.mark_cache_dirty()
        outcomes = {outcome.cache_path: outcome for outcome in session.distribute_to_children()}
    finally:
        session.reset_state()

    assert outcomes[_cache(a)].status == SAVE_CONFLICT and outcomes[_cache(b)].status == SAVE_WRITTEN
    kept = conflict_corners_file(outcomes[_cache(a)].conflict_path)
    assert set(yaml.safe_load(kept.read_text(encoding="utf-8"))) == {"a1"}
    assert load_corners(a, "a1") is None and load_corners(b, "b1") is not None


@pytest.mark.parametrize("change", ["corners found", "candidate unmarked"])
def test_corners_wait_for_the_save_that_finds_the_file_changed_after_the_snapshot(tmp_path, change):
    """The viewer takes its payload on the UI thread and saves it later on the thread pool.
    Another program changing the dataset file in between makes that save a conflict: the
    corner files must not change in the dataset, which still holds the other version."""
    ds = vh.prepare_dataset(vh.make_dataset(tmp_path / "ds", ["b1", "b2", "b3"]), {})
    found = {"lwir": True, "visible": True}
    session = DatasetSession()
    assert session.load(ds)
    try:
        assert session.record_calibration_detection("b3", found, CORNERS, origin=ORIGIN_CHESSBOARD)
        assert _write(session).status == SAVE_WRITTEN and load_corners(ds, "b3") is not None
        if change == "corners found":
            assert session.record_calibration_detection("b1", found, CORNERS, origin=ORIGIN_CHESSBOARD)
        else:
            assert session.set_calibration_candidate("b3", False, origin=ORIGIN_MANUAL)
        payload = session.snapshot_cache_payload()  # the timer's flush, on the UI thread
        _external_mark(ds, "b2", REASON_DUPLICATE)    # meanwhile, before the pool runs the save
        outcome = cache_writer.write_cache_payload(payload)

        assert outcome.status == SAVE_CONFLICT
        assert load_corners(ds, "b1") is None and load_corners(ds, "b3") is not None
        if change == "corners found":
            kept = yaml.safe_load(conflict_corners_file(outcome.conflict_path).read_text(encoding="utf-8"))
            assert set(kept) == {"b1"}  # next to the conflict copy, with the entry that lists it
    finally:
        session.reset_state()


def test_corners_changed_while_their_save_runs_stay_to_save(tmp_path):
    """A save applies the corners of its own snapshot, and the session drops only those that
    did not change again since; a save that wrote everything leaves nothing to save."""
    ds = vh.prepare_dataset(vh.make_dataset(tmp_path / "ds", ["b1", "b2"]), {})
    newer = {"lwir": [[9.0, 9.0], [8.0, 8.0]], "visible": [[7.0, 7.0], [6.0, 6.0]]}
    session = DatasetSession()
    assert session.load(ds)
    try:
        assert session.record_calibration_detection("b1", {"lwir": True, "visible": True}, CORNERS,
                                                    origin=ORIGIN_CHESSBOARD)
        first = session.snapshot_cache_payload()
        session.set_corners("b1", dict(newer))  # found again before the first save ran
        assert cache_writer.write_cache_payload(first).status == SAVE_WRITTEN
        assert load_corners(ds, "b1")["lwir"] == CORNERS["lwir"]

        assert _write(session).status == SAVE_WRITTEN
        assert load_corners(ds, "b1")["lwir"] == newer["lwir"]
        assert session.snapshot_cache_payload() is None  # nothing left to save
    finally:
        session.reset_state()


# ----------------------------------------------------------------------
# Calibration candidates
# ----------------------------------------------------------------------
def test_a_candidate_unmarked_while_its_detection_runs_stays_unmarked(workspace, viewers, monkeypatch):
    import backend.services.calibration.calibration_controller as calibration_controller

    ds = vh.prepare_dataset(vh.make_dataset(workspace / "dsA", ["b1", "b2"]), {})
    viewer = _open_viewer(monkeypatch, workspace, viewers, ds)
    entered, release = threading.Event(), threading.Event()

    def gated_detection(source, base, pattern_size, cancel=None):
        entered.set()
        release.wait(20)
        return {"lwir": True, "visible": True}, dict(CORNERS), {}

    monkeypatch.setattr(calibration_controller, "analyze_base", gated_detection)
    _go_to(viewer, "b1")
    viewer.toggle_calibration_current()  # mark b1 as a candidate: its detection is queued
    viewer.calibration_queue.flush()  # the queue's debounce timer
    try:
        assert entered.wait(20)
        viewer.toggle_calibration_current()  # the user changes their mind
        assert not viewer.state.is_calibration_marked("b1")
    finally:
        release.set()
    vh.wait_for_workers()
    viewer._flush_cache(wait=True)

    assert not viewer.state.is_calibration_marked("b1")
    assert load_corners(ds, "b1") is None


# ----------------------------------------------------------------------
# Notes
# ----------------------------------------------------------------------
def _table_row(panel, path: Path) -> int:
    """The table row that shows ``path`` (each row's tooltip is its folder)."""
    for row in range(panel.table.rowCount()):
        item = panel.table.item(row, 0)
        if item is not None and item.toolTip() == str(path):
            return row
    raise AssertionError(f"{path} is not in the workspace table")


def test_a_note_typed_for_a_table_row_is_saved_to_that_dataset(workspace, viewers, monkeypatch):
    col_a, col_b, lone = workspace / "col" / "a", workspace / "col" / "b", workspace / "zz"
    for ds in (col_a, col_b, lone):
        vh.prepare_dataset(vh.make_dataset(ds, [f"{ds.name}1"]), {})
    assert save_dataset_note(col_b, "b: board too far").status == SAVE_WRITTEN
    viewer = _open_viewer(monkeypatch, workspace, viewers)
    panel = viewer.workspace_panel

    panel.table.selectRow(_table_row(panel, col_a))
    panel.note_edit.setPlainText("a: checked")
    panel._save_note()

    assert _load_dataset_note(col_a) == "a: checked"
    assert _load_dataset_note(col_b) == "b: board too far"


def _three_datasets(workspace: Path):
    """A collection with children a and b, and a lone dataset zz: the table shows zz first."""
    col_a, col_b, lone = workspace / "col" / "a", workspace / "col" / "b", workspace / "zz"
    for ds in (col_a, col_b, lone):
        vh.prepare_dataset(vh.make_dataset(ds, [f"{ds.name}1"]), {f"{ds.name}1": REASON_BLURRY})
    return col_a, col_b, lone


def test_reset_from_a_table_row_resets_that_dataset(workspace, viewers, monkeypatch):
    col_a, col_b, lone = _three_datasets(workspace)
    viewer = _open_viewer(monkeypatch, workspace, viewers)
    panel = viewer.workspace_panel
    vh.answer_text(monkeypatch, "a")  # the name typed to confirm

    panel.table.selectRow(_table_row(panel, col_a))
    panel._reset_selected_dataset()

    assert vh.saved_marks(col_a) == {}
    assert vh.saved_marks(col_b) == {"b1": REASON_BLURRY}
    assert vh.saved_marks(lone) == {"zz1": REASON_BLURRY}


def test_a_table_refresh_keeps_the_selected_dataset_and_its_note(workspace, viewers, monkeypatch):
    col_a, col_b, _ = _three_datasets(workspace)
    assert save_dataset_note(col_a, "a: checked").status == SAVE_WRITTEN
    viewer = _open_viewer(monkeypatch, workspace, viewers)
    panel = viewer.workspace_panel
    panel.table.selectRow(_table_row(panel, col_a))
    assert panel.note_edit.toPlainText() == "a: checked"

    panel.refresh_workspace()  # what a save or the Refresh button does
    vh.wait_for_workers()

    assert not panel._note_timer.isActive()  # the cleared editor is no edit of the note
    assert panel._infos[panel._selected_index].path == col_a
    assert panel.note_edit.toPlainText() == "a: checked"
    assert _load_dataset_note(col_a) == "a: checked" and _load_dataset_note(col_b) == ""


def test_a_collections_note_is_shown_and_kept_by_a_table_refresh(workspace, viewers, monkeypatch):
    """A collection row's note is saved in the collection's folder, and the table shows it."""
    _three_datasets(workspace)
    col = workspace / "col"
    assert save_dataset_note(col, "col: all from day 2").status == SAVE_WRITTEN
    viewer = _open_viewer(monkeypatch, workspace, viewers)
    panel = viewer.workspace_panel
    panel.table.selectRow(_table_row(panel, col))
    assert panel.note_edit.toPlainText() == "col: all from day 2"

    panel.refresh_workspace()
    vh.wait_for_workers()

    assert panel._infos[panel._selected_index].path == col
    assert panel.note_edit.toPlainText() == "col: all from day 2"
    assert _load_dataset_note(col) == "col: all from day 2"


def test_a_note_typed_just_before_selecting_another_row_is_saved_to_its_dataset(workspace, viewers, monkeypatch):
    col_a, col_b, _ = _three_datasets(workspace)
    viewer = _open_viewer(monkeypatch, workspace, viewers)
    panel = viewer.workspace_panel
    panel.table.selectRow(_table_row(panel, col_a))

    panel.note_edit.setPlainText("a: board too far")  # its save waits for the typing to stop
    panel.table.selectRow(_table_row(panel, col_b))

    assert _load_dataset_note(col_a) == "a: board too far"
    assert _load_dataset_note(col_b) == ""
    assert panel.note_edit.toPlainText() == ""


def test_a_note_whose_save_fails_is_kept_when_another_row_is_selected(workspace, viewers, monkeypatch):
    col_a, col_b, _ = _three_datasets(workspace)
    viewer = _open_viewer(monkeypatch, workspace, viewers)
    panel = viewer.workspace_panel
    panel.table.selectRow(_table_row(panel, col_a))
    real = cache_service.save_yaml
    _always_fail(monkeypatch, cache_service)  # the disk is full
    viewer.test_messages.clear()

    panel.note_edit.setPlainText("a: board too far")
    panel.table.selectRow(_table_row(panel, col_b))  # its save fails as the row changes

    assert _load_dataset_note(col_a) == ""
    assert any("'a'" in text and "kept" in text for _, text in viewer.test_messages)  # said
    panel.table.selectRow(_table_row(panel, col_a))
    assert panel.note_edit.toPlainText() == "a: board too far"  # ...and kept, not lost

    monkeypatch.setattr(cache_service, "save_yaml", real)
    panel.note_edit.setPlainText("a: board too far.")  # the next edit saves it
    panel._save_pending_note()
    assert _load_dataset_note(col_a) == "a: board too far."
