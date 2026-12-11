"""Data operations of the viewer (real ImageViewer, offscreen): faults found by the review of the
fixes for data loss in deleting, restoring and resetting.

An operation whose start failed after taking the one-operation guard never released it; a
collection's Delete marked moved what each child had on disk, not what the user confirmed;
closing during Delete by reason waited for a worker queued behind other tasks; pairs moved by
Delete by reason could be tagged meanwhile; and pairs were moved, restored, untagged or reset
while the open dataset could not save the record of it.
"""
import threading
import time
from pathlib import Path
from typing import List

import pytest
import yaml

pytest.importorskip("PyQt6")

import viewer_harness as vh
import backend.services.cache_service as cache_service
from common.reasons import REASON_BLURRY, REASON_USER
from common.ui_messages import MSG_PAIR_BEING_MOVED, TITLE_CANNOT_SAVE_RECORD
from config import get_config
from frontend.widgets import unsaved_changes_dialog as dialog


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


@pytest.fixture
def viewer(monkeypatch, workspace):
    opened = vh.open_viewer(monkeypatch, workspace)
    yield opened
    vh.close_viewer(opened)


def _trashed(ds: Path) -> List[str]:
    return sorted(p.stem for p in (ds / get_config().to_delete_dir / "lwir").glob("*.png"))


def _go_to(viewer, base):
    viewer.current_index = viewer.session.get_all_bases().index(base)
    viewer.load_current()


def _sweep_args(**flags):
    args = dict(run_missing=True, run_duplicates=False, run_quality=False, run_patterns=False,
                delete_marked=False, restore_all=False)
    args.update(flags)
    return args


def _change_on_disk(ds: Path) -> None:
    """Another program changes the dataset file after the viewer read it."""
    cache = ds / get_config().dataset_cache_filename
    content = yaml.safe_load(cache.read_text(encoding="utf-8"))
    content["note"] = "edited elsewhere"
    cache.write_text(yaml.safe_dump(content), encoding="utf-8")


# ----------------------------------------------------------------------
# A start that fails after taking the guard releases it
# ----------------------------------------------------------------------
def test_a_workspace_reset_whose_start_fails_releases_the_guard(workspace, viewer, monkeypatch):
    import frontend.widgets.workspace_dialog as workspace_dialog

    vh.prepare_dataset(vh.make_dataset(workspace / "dsA", ["a1"]), {})

    def unreadable_workspace(path):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(workspace_dialog, "discover_workspace", unreadable_workspace)
    with pytest.raises(PermissionError):
        viewer.workspace_panel._start_reset()

    assert viewer.operation_guard.running is None
    assert viewer._workspace_write_count == 0


def test_a_workspace_sweep_whose_start_fails_releases_the_guard_and_reopens_nothing_twice(
        workspace, viewer, monkeypatch):
    ds = vh.prepare_dataset(vh.make_dataset(workspace / "dsA", ["a1", "a2"]), {})
    viewer._load_dataset(ds)
    finished = []
    viewer.workspace_panel.writeFinished.connect(lambda: finished.append(True))

    from frontend.widgets.workspace_dialog import _WorkspaceSweepWorker
    pool = viewer.workspace_panel.thread_pool
    real_start = pool.start

    def broken_start(runnable, *args):
        if isinstance(runnable, _WorkspaceSweepWorker):
            raise RuntimeError("cannot start a thread")
        return real_start(runnable, *args)

    monkeypatch.setattr(pool, "start", broken_start)
    with pytest.raises(RuntimeError):
        viewer.workspace_panel._start_sweep(**_sweep_args())

    assert viewer.operation_guard.running is None
    assert not viewer.workspace_panel._sweep_in_progress
    assert viewer._workspace_write_count == 0 and finished == [True]  # begun once, ended once
    assert viewer.session.dataset_path == ds  # read again after the operation that never ran


def test_a_workspace_sweep_without_a_pool_takes_nothing(workspace, viewer):
    viewer.workspace_panel.thread_pool = None

    viewer.workspace_panel._start_sweep(**_sweep_args())

    assert viewer.operation_guard.running is None
    assert viewer._workspace_write_count == 0


def test_delete_by_reason_whose_worker_cannot_start_releases_the_guard_and_the_lock(workspace, viewer, monkeypatch):
    ds_a = vh.prepare_dataset(vh.make_dataset(workspace / "dsA", ["a1", "a2"]), {"a1": REASON_BLURRY})
    ds_b = vh.prepare_dataset(vh.make_dataset(workspace / "dsB", ["b1"]), {})
    viewer._load_dataset(ds_a)

    from frontend.services.dataset_actions import _DeleteByReasonWorker
    pool = viewer.dataset_actions.thread_pool
    real_start = pool.start

    def broken_start(runnable, *args):
        if isinstance(runnable, _DeleteByReasonWorker):
            raise RuntimeError("cannot start a thread")
        return real_start(runnable, *args)

    monkeypatch.setattr(pool, "start", broken_start)
    with pytest.raises(RuntimeError):
        viewer.dataset_actions.delete_by_reason(REASON_BLURRY)

    assert viewer.operation_guard.running is None
    assert not viewer.dataset_actions.delete_job_active
    assert viewer.dataset_actions._delete_job_locks is None
    viewer._load_dataset(ds_b)  # not deferred to the end of a job that never ran
    assert viewer.session.dataset_path == ds_b
    assert _trashed(ds_a) == []


# ----------------------------------------------------------------------
# Delete marked in a collection moves what the user confirmed
# ----------------------------------------------------------------------
def test_collection_delete_skips_a_child_whose_changes_were_not_saved(workspace, viewer, monkeypatch):
    col = workspace / "col"
    a = vh.prepare_dataset(vh.make_dataset(col / "a", ["a1", "a2"]), {"a1": REASON_BLURRY})
    b = vh.prepare_dataset(vh.make_dataset(col / "b", ["b1"]), {})
    viewer._load_collection(col)
    _go_to(viewer, "a/a1")
    viewer.marking_controller.apply_mark_reason("a/a1", None)  # the user untags a1...
    _go_to(viewer, "b/b1")
    viewer.marking_controller.apply_mark_reason("b/b1", REASON_USER)  # ...and tags b1
    real = cache_service.save_yaml
    child_a = a.resolve()

    def full_disk_in_a(path, *args, **kwargs):
        return False if Path(path).resolve().is_relative_to(child_a) else real(path, *args, **kwargs)

    monkeypatch.setattr(cache_service, "save_yaml", full_disk_in_a)
    monkeypatch.setattr(dialog, "ask_unsaved_changes",
                        lambda *args, **kwargs: dialog.CHOICE_DISCARD)  # confirmed by the harness
    viewer.test_messages.clear()

    viewer.delete_marked_images()  # Delete selected (1): only b1 is tagged in the view

    assert _trashed(a) == []  # a1, tagged on a's disk only, is not moved
    assert _trashed(b) == ["b1"]
    assert any("a" in text and "could not be saved" in text for _, text in viewer.test_messages)
    monkeypatch.setattr(cache_service, "save_yaml", real)


def _discard_after_full_disk_in(monkeypatch, folder: Path) -> None:
    """Saves into ``folder`` fail as on a full disk until the user is asked; the user discards
    (the harness confirms), and the disk has room again for the operation."""
    real = cache_service.save_yaml
    blocked = folder.resolve()

    def full_disk(path, *args, **kwargs):
        return False if Path(path).resolve().is_relative_to(blocked) else real(path, *args, **kwargs)

    def discard(*_args, **_kwargs):
        monkeypatch.setattr(cache_service, "save_yaml", real)
        return dialog.CHOICE_DISCARD

    monkeypatch.setattr(cache_service, "save_yaml", full_disk)
    monkeypatch.setattr(dialog, "ask_unsaved_changes", discard)


_RUN_ON_THE_WORKSPACE = {
    "workspace delete by reason": lambda viewer: viewer._run_workspace_delete_by_reason(REASON_BLURRY, "blurry"),
    "workspace untag by reason": lambda viewer: viewer._run_workspace_untag_by_reason(REASON_BLURRY, "blurry"),
    "workspace restore by reason": lambda viewer: viewer._run_workspace_restore_by_reason(REASON_BLURRY, "blurry"),
    "panel sweep that deletes": lambda viewer: viewer.workspace_panel._start_sweep(**_sweep_args(delete_marked=True)),
    "panel reset": lambda viewer: viewer.workspace_panel._start_reset(),
    "collection restore": lambda viewer: viewer.dataset_actions.restore_images(),
}


@pytest.mark.parametrize("operation", list(_RUN_ON_THE_WORKSPACE))
def test_an_operation_skips_and_names_a_dataset_closed_without_its_changes(workspace, viewer, monkeypatch,
                                                                            operation):
    """Child a was closed without its changes (Discard): its file is not what the user saw (a1
    untagged), so no operation may act on it; child b is not affected."""
    col = workspace / "col"
    a = vh.prepare_dataset(vh.make_dataset(col / "a", ["a1", "a2", "a3"]),
                           {"a1": REASON_BLURRY, "a3": REASON_BLURRY}, trash=["a3"])
    vh.prepare_dataset(vh.make_dataset(col / "b", ["b1", "b2"]), {"b1": REASON_BLURRY})
    viewer._load_collection(col)
    _go_to(viewer, "a/a1")
    viewer.marking_controller.apply_mark_reason("a/a1", None)  # the user untags a1
    _discard_after_full_disk_in(monkeypatch, a)
    cache = a / get_config().dataset_cache_filename
    before = cache.read_text(encoding="utf-8")
    viewer.test_messages.clear()

    _RUN_ON_THE_WORKSPACE[operation](viewer)
    vh.wait_until(lambda: viewer.operation_guard.running is None)
    vh.wait_for_workers()

    assert _trashed(a) == ["a3"] and cache.read_text(encoding="utf-8") == before  # untouched
    said = [text for _, text in viewer.test_messages] + [viewer.statusBar().currentMessage()]
    assert any("1 dataset skipped" in text and "could not be saved" in text for text in said), said


# ----------------------------------------------------------------------
# Closing while Delete by reason waits in the pool's queue
# ----------------------------------------------------------------------
def test_closing_does_not_wait_for_a_delete_job_queued_behind_other_tasks(workspace, viewer):
    from PyQt6.QtCore import QRunnable

    ds = vh.prepare_dataset(vh.make_dataset(workspace / "dsA", ["a1", "a2"]), {"a1": REASON_BLURRY})
    viewer._load_dataset(ds)
    vh.wait_for_workers()
    pool = viewer.dataset_actions.thread_pool
    release = threading.Event()

    class Busy(QRunnable):
        def run(self):
            release.wait(30)

    blockers = [Busy() for _ in range(pool.maxThreadCount())]
    for blocker in blockers:
        pool.start(blocker)  # every thread of the shared pool is busy: the job waits in the queue
    try:
        viewer.dataset_actions.delete_by_reason(REASON_BLURRY)
        assert viewer.dataset_actions.delete_job_active
        start = time.monotonic()
        viewer.dataset_actions.cancel_background_jobs()  # what closing the viewer runs
        waited = time.monotonic() - start
    finally:
        release.set()
    vh.wait_for_workers()

    assert waited < 5
    assert not viewer.dataset_actions.delete_job_active and viewer.operation_guard.running is None
    assert _trashed(ds) == []  # it never ran: nothing moved, nothing to record
    assert viewer.state.get_mark_reason("a1") == REASON_BLURRY


# ----------------------------------------------------------------------
# Pairs that Delete by reason is moving are busy until it ends
# ----------------------------------------------------------------------
def test_pairs_being_moved_are_not_tagged_or_shown_until_the_job_ends(workspace, viewer, monkeypatch):
    from backend.dataset_loader import DatasetLoader

    ds = vh.make_dataset(workspace / "dsA", ["a1", "a2", "a3", "a4"])
    (ds / "lwir" / "a4.png").unlink()  # really missing: not something the job moves
    vh.prepare_dataset(ds, {"a1": REASON_BLURRY, "a2": REASON_BLURRY})
    reached, release = threading.Event(), threading.Event()
    original = DatasetLoader.delete_entry

    def delete_entry(self, base, mark):
        if base == "a2":
            reached.set()
            assert release.wait(20)
        return original(self, base, mark)

    monkeypatch.setattr(DatasetLoader, "delete_entry", delete_entry)
    viewer._load_dataset(ds)
    viewer.dataset_actions.delete_by_reason(REASON_BLURRY)
    try:
        assert reached.wait(20)  # a1 is in the trash already, a2 is being moved
        _go_to(viewer, "a1")
        assert viewer.lwir_view._label.text() == MSG_PAIR_BEING_MOVED  # not "Missing LWIR image"
        assert viewer.vis_view._label.text() == MSG_PAIR_BEING_MOVED
        _go_to(viewer, "a4")
        assert viewer.lwir_view._label.text() == "Missing LWIR image"  # missing, not being moved
        assert not viewer.marking_controller.apply_mark_reason("a1", REASON_USER)
        assert not viewer.dataset_actions.set_calibration_candidate("a2", True)
        _go_to(viewer, "a3")
        assert viewer.marking_controller.apply_mark_reason("a3", REASON_USER)  # not one of them
    finally:
        release.set()
    vh.wait_until(lambda: not viewer.dataset_actions.delete_job_active)

    assert _trashed(ds) == ["a1", "a2"]
    viewer._flush_cache(wait=True)
    viewer._restore_by_reason(REASON_BLURRY, "blurry")
    assert viewer.state.get_mark_reason("a1") == REASON_BLURRY  # moved with the tag it had
    assert not viewer.state.is_calibration_marked("a2")


# ----------------------------------------------------------------------
# Nothing is moved while the open dataset cannot save the record of it
# ----------------------------------------------------------------------
def _refusals(viewer):
    return [text for title, text in viewer.test_messages if title == TITLE_CANNOT_SAVE_RECORD]


@pytest.mark.parametrize("operation", ["delete_by_reason", "delete_selected", "restore", "untag",
                                       "workspace_delete", "workspace_sweep_delete"])
def test_data_operations_are_refused_while_the_open_dataset_was_changed_on_disk(
        workspace, viewer, monkeypatch, operation):
    ds = vh.prepare_dataset(vh.make_dataset(workspace / "dsA", ["a1", "a2", "a3"]),
                            {"a1": REASON_BLURRY, "a2": REASON_BLURRY}, trash=["a2"])
    viewer._load_dataset(ds)
    _change_on_disk(ds)
    viewer.test_messages.clear()
    started = []
    monkeypatch.setattr(viewer.workspace_panel.thread_pool, "start", started.append)

    {
        "delete_by_reason": lambda: viewer.dataset_actions.delete_by_reason(REASON_BLURRY),
        "delete_selected": viewer.delete_marked_images,
        "restore": lambda: viewer._restore_by_reason(REASON_BLURRY, "blurry"),
        "untag": lambda: viewer._untag_by_reason(REASON_BLURRY, "blurry"),
        "workspace_delete": lambda: viewer._run_workspace_delete_by_reason(REASON_BLURRY, "blurry"),
        "workspace_sweep_delete": lambda: viewer.workspace_panel._start_sweep(**_sweep_args(delete_marked=True)),
    }[operation]()

    refusals = _refusals(viewer)
    assert len(refusals) == 1 and "'dsA'" in refusals[0] and "another program" in refusals[0]
    assert _trashed(ds) == ["a2"] and started == []
    assert viewer.state.get_mark_reason("a1") == REASON_BLURRY
    assert viewer.operation_guard.running is None


def test_restore_is_refused_after_a_save_that_failed_and_runs_once_saved(workspace, viewer, monkeypatch):
    ds = vh.prepare_dataset(vh.make_dataset(workspace / "dsA", ["a1", "a2"]), {"a2": REASON_BLURRY}, trash=["a2"])
    viewer._load_dataset(ds)
    _go_to(viewer, "a1")
    viewer.marking_controller.apply_mark_reason("a1", REASON_USER)
    real = cache_service.save_yaml
    monkeypatch.setattr(cache_service, "save_yaml", lambda *args, **kwargs: False)
    viewer._flush_cache(wait=True)  # the timer's save fails
    viewer.test_messages.clear()

    viewer._restore_by_reason(REASON_BLURRY, "blurry")

    assert len(_refusals(viewer)) == 1 and _trashed(ds) == ["a2"]
    monkeypatch.setattr(cache_service, "save_yaml", real)
    viewer._handle_save_status_action()  # File › Save current status
    viewer._restore_by_reason(REASON_BLURRY, "blurry")
    assert _trashed(ds) == []


def test_a_collection_operation_is_refused_while_a_child_cannot_save(workspace, viewer):
    col = workspace / "col"
    a = vh.prepare_dataset(vh.make_dataset(col / "a", ["a1"]), {"a1": REASON_BLURRY})
    b = vh.prepare_dataset(vh.make_dataset(col / "b", ["b1"]), {"b1": REASON_BLURRY})
    viewer._load_collection(col)
    _change_on_disk(b)
    viewer.test_messages.clear()

    viewer.dataset_actions.delete_by_reason(REASON_BLURRY)

    assert len(_refusals(viewer)) == 1 and "'b'" in _refusals(viewer)[0]
    assert _trashed(a) == [] and _trashed(b) == []


def test_an_image_view_placeholder_shows_its_text(workspace):
    """QLabel.setPixmap clears the label's text: set after it, the text of every placeholder
    (missing image, all pairs in the trash, workspace operation running...) was never shown."""
    from frontend.widgets.zoom_pan import ZoomPanView

    view = ZoomPanView()
    view.set_placeholder("Missing LWIR image")

    assert view._label.text() == "Missing LWIR image"


# ----------------------------------------------------------------------
# A dataset file that cannot be read is said once per open
# ----------------------------------------------------------------------
def test_the_unreadable_file_warning_is_not_repeated_when_the_dataset_is_read_again(workspace, viewer):
    from common.ui_messages import TITLE_CACHE_UNREADABLE

    ds = vh.prepare_dataset(vh.make_dataset(workspace / "dsA", ["a1"]), {})
    cache = ds / get_config().dataset_cache_filename
    cache.write_text("<<<<<<< HEAD\n" + cache.read_text(encoding="utf-8"), encoding="utf-8")

    def warnings():
        return [text for title, text in viewer.test_messages if title == TITLE_CACHE_UNREADABLE]

    viewer._load_dataset(ds)  # the user opens it: said
    assert len(warnings()) == 1
    assert viewer._begin_workspace_write([workspace]) is not None  # a workspace sweep closes it...
    viewer._end_workspace_write()  # ...and reads it again when it ends: not said again
    assert viewer.session.dataset_path == ds and len(warnings()) == 1
    viewer._load_dataset(ds)  # opened by the user again: said again
    assert len(warnings()) == 2
