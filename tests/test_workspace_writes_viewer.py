"""Workspace operations and the dataset open in the viewer (real ImageViewer, offscreen).

Workspace operations (sweeps, delete/untag/restore by reason, resets, dataset notes) write
the dataset caches through their own sessions. The viewer must save its pending changes
before such an operation, so the operation starts from them, and reload the open dataset or
collection afterwards, so a later viewer save never writes back a state that predates the
operation. While a background operation runs, the open dataset is closed, and opening a
dataset it is changing waits until it ends.
"""
from pathlib import Path

import pytest

pytest.importorskip("PyQt6")

import viewer_harness as vh
from common.reasons import REASON_BLURRY, REASON_DUPLICATE, REASON_USER


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


@pytest.fixture
def open_viewer(monkeypatch, workspace):
    viewers = []

    def _open():
        viewer = vh.open_viewer(monkeypatch, workspace)
        viewers.append(viewer)
        return viewer

    yield _open
    for viewer in viewers:
        vh.close_viewer(viewer)


def _go_to(viewer, base):
    viewer.current_index = viewer.session.get_all_bases().index(base)
    viewer.load_current()


def _viewer_save(viewer):
    """What the viewer does on its next save (timer, Ctrl+S, dataset switch, or close)."""
    viewer.session.mark_cache_dirty()
    viewer._flush_cache(wait=True)


def _start_restore_sweep(viewer):
    viewer.workspace_panel._start_sweep(
        run_missing=False, run_duplicates=False, run_quality=False,
        run_patterns=False, delete_marked=False, restore_all=True,
    )


def test_workspace_untag_keeps_both_its_result_and_the_pending_viewer_change(workspace, open_viewer):
    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3", "b4"])
    vh.prepare_dataset(ds, {"b1": REASON_BLURRY, "b2": REASON_DUPLICATE})
    viewer = open_viewer()
    viewer._load_dataset(ds)
    _go_to(viewer, "b3")
    viewer.marking_controller.apply_mark_reason("b3", REASON_USER)  # not saved yet

    viewer._run_workspace_untag_by_reason(REASON_BLURRY, "blurry")
    _viewer_save(viewer)

    assert vh.saved_marks(ds) == {"b2": REASON_DUPLICATE, "b3": REASON_USER}
    assert viewer.state.get_mark_reason("b1") is None  # the viewer shows the result
    assert viewer._current_base() == "b3"  # and stays on the same image


def test_workspace_restore_with_a_collection_open(workspace, open_viewer):
    ds_a = vh.make_dataset(workspace / "col" / "dsA", ["b1", "b2", "b3"])
    ds_b = vh.make_dataset(workspace / "col" / "dsB", ["c1", "c2"])
    vh.prepare_dataset(ds_a, {"b1": REASON_BLURRY}, trash=["b1"])
    vh.prepare_dataset(ds_b, {})
    viewer = open_viewer()
    viewer._load_collection(workspace / "col")
    _go_to(viewer, "dsA/b2")

    viewer._run_workspace_restore_by_reason(REASON_BLURRY, "blurry")
    _viewer_save(viewer)  # a collection save rewrites the marks of every child

    assert vh.saved_marks(ds_a) == {"b1": REASON_BLURRY}
    assert "dsA/b1" in viewer.session.get_all_bases()
    assert viewer._current_base() == "dsA/b2"


def test_background_sweep_reloads_the_open_dataset(workspace, open_viewer):
    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3", "b4"])
    vh.prepare_dataset(ds, {"b1": REASON_BLURRY, "b2": REASON_DUPLICATE}, trash=["b1"])
    viewer = open_viewer()
    viewer._load_dataset(ds)
    _go_to(viewer, "b3")

    _start_restore_sweep(viewer)
    vh.wait_for_workers()
    _viewer_save(viewer)

    assert vh.saved_marks(ds) == {"b1": REASON_BLURRY, "b2": REASON_DUPLICATE}
    assert "b1" in viewer.session.get_all_bases()
    assert viewer._current_base() == "b3"


def test_workspace_sweep_processes_every_dataset(workspace, monkeypatch):
    # Without the viewer: the sweep worker alone must reach every dataset of the workspace.
    from PyQt6.QtWidgets import QWidget
    from frontend.widgets.workspace_dialog import WorkspacePanel

    vh.answer_dialogs(monkeypatch)
    datasets = [workspace / "dsA", workspace / "col" / "dsB", workspace / "col" / "dsC"]
    for ds in datasets:
        vh.make_dataset(ds, ["b1", "b2"])
        vh.prepare_dataset(ds, {"b1": REASON_BLURRY}, trash=["b1"])
    parent = QWidget()
    panel = WorkspacePanel(parent, workspace, autoload=False)

    panel._start_sweep(
        run_missing=False, run_duplicates=False, run_quality=False,
        run_patterns=False, delete_marked=False, restore_all=True,
    )
    vh.wait_for_workers()

    for ds in datasets:
        assert (ds / "lwir" / "b1.png").exists(), ds.name


def test_opening_a_dataset_during_a_background_operation_waits_for_it(workspace, open_viewer):
    ds_a = vh.make_dataset(workspace / "dsA", ["b1", "b2"])
    ds_b = vh.make_dataset(workspace / "dsB", ["c1", "c2"])
    vh.prepare_dataset(ds_a, {})
    vh.prepare_dataset(ds_b, {})
    viewer = open_viewer()
    viewer._load_dataset(ds_a)

    _start_restore_sweep(viewer)
    # The worker runs, but its "finished" signal is not delivered before wait_for_workers.
    assert viewer.session.dataset_path is None  # closed while the operation runs
    viewer._load_dataset(ds_b)
    assert viewer.session.dataset_path is None  # deferred, not opened mid-operation

    vh.wait_for_workers()
    assert viewer.session.dataset_path == ds_b  # the dataset asked for opens at the end


def test_reset_of_the_open_dataset_from_the_workspace_table(workspace, open_viewer, monkeypatch):
    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3"])
    vh.prepare_dataset(ds, {"b1": REASON_BLURRY})
    viewer = open_viewer()
    viewer._load_dataset(ds)
    panel = viewer.workspace_panel
    panel._selected_index = [info.path for info in panel._infos].index(ds)
    vh.answer_text(monkeypatch, "dsA")

    panel._reset_selected_dataset()
    _viewer_save(viewer)

    assert vh.saved_marks(ds) == {}
    assert viewer.state.cache_data["marks"] == {}
    assert viewer.session.dataset_path == ds


def test_dataset_note_from_the_workspace_table_survives_a_viewer_save(workspace, open_viewer):
    from backend.services.workspace_inspector import _load_dataset_note

    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2"])
    vh.prepare_dataset(ds, {})
    viewer = open_viewer()
    viewer._load_dataset(ds)
    panel = viewer.workspace_panel
    panel._selected_index = [info.path for info in panel._infos].index(ds)

    panel.note_edit.setPlainText("Checked: calibration board in frames 10-40")
    panel._save_note()
    _viewer_save(viewer)

    assert _load_dataset_note(ds) == "Checked: calibration board in frames 10-40"


def test_a_failing_sweep_still_ends_the_operation(workspace, open_viewer, monkeypatch):
    import frontend.widgets.workspace_dialog as workspace_dialog

    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2"])
    vh.prepare_dataset(ds, {})
    viewer = open_viewer()
    viewer._load_dataset(ds)

    def _broken_scan(_path):
        raise OSError("disk unplugged")

    monkeypatch.setattr(workspace_dialog, "discover_workspace", _broken_scan)
    _start_restore_sweep(viewer)
    vh.wait_for_workers()

    assert any("disk unplugged" in text for _title, text in viewer.test_messages)  # error shown
    assert not viewer.workspace_panel._sweep_workers  # the panel left the sweep state
    assert viewer.session.dataset_path == ds  # and the viewer reopened the dataset


def test_dataset_outside_the_operation_is_not_reloaded(workspace, open_viewer, tmp_path):
    inside = vh.make_dataset(workspace / "dsA", ["b1", "b2"])
    vh.prepare_dataset(inside, {"b1": REASON_BLURRY})
    outside = vh.make_dataset(tmp_path / "elsewhere" / "dsX", ["x1", "x2"])
    vh.prepare_dataset(outside, {"x1": REASON_BLURRY})
    viewer = open_viewer()
    viewer._load_dataset(outside)
    loader = viewer.session.loader

    viewer._run_workspace_untag_by_reason(REASON_BLURRY, "blurry")

    assert viewer.session.loader is loader  # not reloaded
    assert vh.saved_marks(inside) == {}
    assert vh.saved_marks(outside) == {"x1": REASON_BLURRY}


def test_open_dataset_that_the_operation_did_not_write_is_not_reloaded(workspace, open_viewer):
    ds_a = vh.make_dataset(workspace / "dsA", ["b1", "b2"])
    ds_b = vh.make_dataset(workspace / "dsB", ["c1", "c2"])
    vh.prepare_dataset(ds_a, {})
    vh.prepare_dataset(ds_b, {"c1": REASON_BLURRY}, trash=["c1"])
    viewer = open_viewer()
    viewer._load_dataset(ds_a)
    loader = viewer.session.loader

    viewer._run_workspace_restore_by_reason(REASON_BLURRY, "blurry")

    assert viewer.session.loader is loader  # dsA was not written: no reload
    assert vh.saved_marks(ds_b) == {"c1": REASON_BLURRY}


def test_workspace_reset_reloads_the_open_dataset(workspace, open_viewer, monkeypatch):
    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3"])
    vh.prepare_dataset(ds, {"b1": REASON_BLURRY, "b2": REASON_DUPLICATE}, trash=["b2"])
    viewer = open_viewer()
    viewer._load_dataset(ds)
    vh.answer_text(monkeypatch, "RESET")

    viewer._handle_workspace_reset_all()  # Workspace › Reset workspace (dangerous)…
    vh.wait_for_workers()
    _viewer_save(viewer)

    assert vh.saved_marks(ds) == {}
    assert viewer.session.get_all_bases() == ["b1", "b2", "b3"]  # trash restored by the reset
    assert viewer.state.cache_data["marks"] == {}


def test_workspace_actions_skip_a_dataset_that_holds_child_datasets(workspace, open_viewer, monkeypatch):
    """ws/col/parent is a dataset that also holds ws/col/parent/child, so it is a collection:
    the by-reason actions and the reset act on its child (as the sweep and the table do),
    never on the parent's own images."""
    from backend.services.cache_service import load_dataset_cache_file
    from config import get_config

    parent = vh.make_dataset(workspace / "col" / "parent", ["p1", "p2"])
    vh.prepare_dataset(parent, {"p1": REASON_BLURRY, "p2": REASON_DUPLICATE})
    parent_cache = parent / get_config().dataset_cache_filename
    parent_marks = dict(load_dataset_cache_file(parent_cache)[0]["marks"])
    child = vh.make_dataset(parent / "child", ["c1", "c2"])
    vh.prepare_dataset(child, {"c1": REASON_BLURRY, "c2": REASON_DUPLICATE})
    solo = vh.make_dataset(workspace / "solo", ["s1"])
    vh.prepare_dataset(solo, {"s1": REASON_BLURRY})
    viewer = open_viewer()

    viewer._run_workspace_untag_by_reason(REASON_BLURRY, "blurry")

    assert vh.saved_marks(child) == {"c2": REASON_DUPLICATE}
    assert vh.saved_marks(solo) == {}
    assert load_dataset_cache_file(parent_cache)[0]["marks"] == parent_marks

    vh.answer_text(monkeypatch, "RESET")
    viewer._handle_workspace_reset_all()
    vh.wait_for_workers()

    assert vh.saved_marks(child) == {}
    assert load_dataset_cache_file(parent_cache)[0]["marks"] == parent_marks
