"""Dataset › Restore from trash and Reset dataset with a collection open (real ImageViewer, offscreen).

Restoring used to need a single dataset ("Load a dataset first."). With a collection open,
it now restores each child dataset through its own session, and the collection is read
again at the same image. Reset stays per dataset: it says how to reset the collection's datasets.
"""
import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QInputDialog

import viewer_harness as vh
from common.reasons import REASON_BLURRY, REASON_DUPLICATE
from common.ui_messages import MSG_RESET_IS_PER_DATASET


@pytest.fixture
def collection(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    col = tmp_path / "ws" / "col"
    vh.make_dataset(col / "dsA", ["b1", "b2", "b3"])
    vh.prepare_dataset(col / "dsA", {"b1": REASON_BLURRY, "b2": REASON_DUPLICATE}, trash=["b1", "b2"])
    vh.make_dataset(col / "dsB", ["c1", "c2"])
    vh.prepare_dataset(col / "dsB", {"c1": REASON_BLURRY}, trash=["c1"])
    vh.make_dataset(col / "dsC", ["d1"])  # every pair of this child is in the trash
    vh.prepare_dataset(col / "dsC", {"d1": REASON_BLURRY}, trash=["d1"])
    return col


def test_restore_by_reason_and_all_with_a_collection_open(collection, monkeypatch):
    viewer = vh.open_viewer(monkeypatch, collection.parent)
    try:
        viewer._load_collection(collection)
        viewer.current_index = viewer.session.get_all_bases().index("dsA/b3")
        viewer.load_current()

        viewer._restore_by_reason(REASON_BLURRY, "blurry")

        assert viewer.test_messages[-1][1] != "Load a dataset first."
        bases = viewer.session.get_all_bases()
        assert {"dsA/b1", "dsB/c1", "dsC/d1"} <= set(bases)
        assert "dsA/b2" not in bases  # deleted as duplicate: stays in the trash
        assert viewer.state.get_mark_reason("dsA/b1") == REASON_BLURRY
        assert viewer._current_base() == "dsA/b3"

        viewer.restore_images()  # Restore all
        assert "dsA/b2" in viewer.session.get_all_bases()

        viewer.session.mark_cache_dirty()
        viewer._flush_cache(wait=True)  # a collection save rewrites each child's marks
        assert vh.saved_marks(collection / "dsA") == {"b1": REASON_BLURRY, "b2": REASON_DUPLICATE}
        assert vh.saved_marks(collection / "dsC") == {"d1": REASON_BLURRY}
    finally:
        vh.close_viewer(viewer)


def test_collection_restore_with_nothing_to_restore(collection, monkeypatch):
    viewer = vh.open_viewer(monkeypatch, collection.parent)
    try:
        viewer._load_collection(collection)
        loader_count = len(viewer.session.get_all_bases())

        viewer._restore_by_reason("sync_error", "sync")

        assert viewer.test_messages[-1] == ("Restore", "No image pairs deleted as 'sync' in to_delete.")
        assert len(viewer.session.get_all_bases()) == loader_count
    finally:
        vh.close_viewer(viewer)


def test_reset_with_a_collection_open_says_it_is_per_dataset(collection, monkeypatch):
    viewer = vh.open_viewer(monkeypatch, collection.parent)
    try:
        viewer._load_collection(collection)
        asked = []
        monkeypatch.setattr(QInputDialog, "getText",
                            staticmethod(lambda *args, **kwargs: asked.append(args) or ("", False)))

        viewer.dataset_actions.reset_dataset()

        assert viewer.test_messages[-1] == ("Reset dataset", MSG_RESET_IS_PER_DATASET)
        assert asked == []
        assert viewer.session.collection is not None
        for child in ("dsA", "dsB", "dsC"):  # nothing was reset: each trash is still there
            assert (collection / child / "to_delete").is_dir()
    finally:
        vh.close_viewer(viewer)
