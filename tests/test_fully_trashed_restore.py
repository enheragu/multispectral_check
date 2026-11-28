"""A dataset whose pairs are all in the trash can still be restored.

Its folders hold no active pair, so it used to fail to load. Every restore starts by
loading the dataset, so neither the Dataset menu nor the workspace could bring it back.
It now loads with no pairs as long as its trash holds images.
"""
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("cv2")

import viewer_harness as vh
from backend.services.dataset_session import DatasetSession
from common.reasons import REASON_BLURRY, REASON_DUPLICATE


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


def _fully_trashed(ds):
    vh.make_dataset(ds, ["b1", "b2"])
    vh.prepare_dataset(ds, {"b1": REASON_BLURRY, "b2": REASON_DUPLICATE}, trash=["b1", "b2"])
    assert not list((ds / "lwir").glob("*.png"))
    return ds


def test_session_loads_and_restores_a_fully_trashed_dataset(workspace):
    ds = _fully_trashed(workspace / "dsA")
    session = DatasetSession()
    assert session.load(ds)
    assert session.total_pairs() == 0

    assert session.restore_from_trash() == 2
    assert session.get_all_bases() == ["b1", "b2"]
    assert session.state.get_mark_reason("b1") == REASON_BLURRY  # archived tags come back


def test_a_folder_without_pairs_or_trash_still_fails_to_load(workspace):
    (workspace / "empty" / "lwir").mkdir(parents=True)
    (workspace / "empty" / "visible").mkdir()
    assert not DatasetSession().load(workspace / "empty")


def test_workspace_restore_all_reaches_a_fully_trashed_dataset(workspace, monkeypatch):
    from PyQt6.QtWidgets import QWidget
    from frontend.widgets.workspace_dialog import WorkspacePanel

    vh.answer_dialogs(monkeypatch)
    ds = _fully_trashed(workspace / "dsA")
    parent = QWidget()  # keep a reference: the panel is deleted with its parent
    panel = WorkspacePanel(parent, workspace, autoload=False)

    panel._start_sweep(
        run_missing=False, run_duplicates=False, run_quality=False,
        run_patterns=False, delete_marked=False, restore_all=True,
    )
    vh.wait_for_workers()

    assert vh.saved_marks(ds) == {"b1": REASON_BLURRY, "b2": REASON_DUPLICATE}


def test_workspace_restore_by_reason_reaches_a_fully_trashed_dataset(workspace, monkeypatch):
    ds = _fully_trashed(workspace / "dsA")
    viewer = vh.open_viewer(monkeypatch, workspace)
    try:
        viewer._run_workspace_restore_by_reason(REASON_BLURRY, "blurry")
    finally:
        vh.close_viewer(viewer)

    assert (ds / "lwir" / "b1.png").exists()
    assert not (ds / "lwir" / "b2.png").exists()
    assert vh.saved_marks(ds) == {"b1": REASON_BLURRY}


def test_dataset_menu_restore_of_a_fully_trashed_dataset(workspace, monkeypatch):
    ds = _fully_trashed(workspace / "dsA")
    viewer = vh.open_viewer(monkeypatch, workspace)
    try:
        viewer._load_dataset(ds)
        assert viewer.session.dataset_path == ds  # open, with no pair to show
        assert not viewer.session.has_images()

        viewer.restore_images()  # Dataset › Restore from trash › Restore all

        assert viewer.session.get_all_bases() == ["b1", "b2"]
        assert viewer._current_base() == "b1"
        assert ("Restore", "Restored 2 pairs from to_delete.") in viewer.test_messages
    finally:
        vh.close_viewer(viewer)
