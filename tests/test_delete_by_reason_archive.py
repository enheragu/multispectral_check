"""Dataset › Delete marked › "Delete <reason> images" (real ImageViewer, offscreen).

That entry moves the pairs in a background worker. It used to clear their tags without
archiving them, so restoring the pairs did not bring the tags back. It must leave the state
exactly as "Delete selected pairs" (DatasetSession.delete_marked_entries) does.
"""
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("cv2")

import viewer_harness as vh
from backend.services.dataset_session import DatasetSession
from common.reasons import REASON_BLURRY, REASON_DUPLICATE


def _state_after_delete(session):
    state = session.state.cache_data
    return {
        "bases": session.get_all_bases(),
        "marks": {b: e["reason"] for b, e in state["marks"].items()},
        "archived": {b: e["mark_reason"]["reason"] for b, e in session._archived_entries.items()},
        "overrides": sorted(state["overrides"]),
        "calibration": sorted(state["calibration"]),
    }


def test_delete_by_reason_archives_like_delete_selected(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3", "b4"])
    vh.prepare_dataset(ds, {"b1": REASON_BLURRY, "b2": REASON_BLURRY, "b3": REASON_DUPLICATE})

    # Reference: the same pairs deleted with delete_marked_entries.
    reference = vh.make_dataset(tmp_path / "reference" / "dsA", ["b1", "b2", "b3", "b4"])
    vh.prepare_dataset(reference, {"b1": REASON_BLURRY, "b2": REASON_BLURRY, "b3": REASON_DUPLICATE})
    expected = DatasetSession()
    assert expected.load(reference)
    kept = {b: e for b, e in expected.state.cache_data["marks"].items() if b == "b3"}
    expected.state.cache_data["marks"] = {
        b: e for b, e in expected.state.cache_data["marks"].items() if b != "b3"
    }
    expected.delete_marked_entries()
    expected.state.cache_data["marks"].update(kept)

    viewer = vh.open_viewer(monkeypatch, workspace)
    try:
        viewer._load_dataset(ds)
        viewer.dataset_actions.delete_by_reason(REASON_BLURRY)
        vh.wait_for_workers()

        assert _state_after_delete(viewer.session) == _state_after_delete(expected)

        viewer._restore_by_reason(REASON_BLURRY, "blurry")
        assert viewer.state.get_mark_reason("b1") == REASON_BLURRY  # tags come back
        assert viewer.state.get_mark_reason("b2") == REASON_BLURRY
        assert viewer.state.get_mark_reason("b3") == REASON_DUPLICATE
    finally:
        vh.close_viewer(viewer)
