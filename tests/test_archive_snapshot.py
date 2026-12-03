"""Archived image entries must be independent snapshots.

ViewerState.archive_base snapshots a base before it goes to the trash, and restore_base
brings that snapshot back. The mark and the calibration entry hold nested dicts (outliers,
results, corners); sharing them with the live state would let a later change corrupt the
snapshot, or let a change after the restore reach the archive.
"""
from unittest.mock import ANY

from backend.services.calibration.calibration_entries import ORIGIN_CHESSBOARD
from backend.services.viewer_state import ViewerState
from common.provenance import sweep_origin


def _state_with_candidate() -> ViewerState:
    state = ViewerState()
    state.set_mark_reason("b1", "blurry", "blurry", origin=sweep_origin("quality"))
    state.set_calibration_candidate("b1", True, origin=ORIGIN_CHESSBOARD)
    state.cache_data["_corners"]["b1"] = {"lwir": [[1.0, 2.0]], "visible": None}
    return state


def test_archive_is_isolated_from_later_live_changes():
    state = _state_with_candidate()

    archived = state.archive_base("b1")
    state.cache_data["marks"]["b1"]["reason"] = "duplicate"
    state.cache_data["calibration"]["b1"]["outlier"]["lwir"] = True
    state.cache_data["_corners"]["b1"]["lwir"].append([3.0, 4.0])

    assert archived["mark_reason"] == {"reason": "blurry", "auto": True, "provenance": ANY}
    assert archived["calibration"]["outlier"]["lwir"] is False
    assert archived["calibration"]["corners"]["lwir"] == [[1.0, 2.0]]


def test_restored_state_does_not_share_the_archive():
    state = _state_with_candidate()
    archived = state.archive_base("b1")
    state.forget_base("b1")

    state.restore_base("b1", archived)
    state.cache_data["calibration"]["b1"]["outlier"]["stereo"] = True
    state.cache_data["marks"]["b1"]["auto"] = False

    assert archived["calibration"]["outlier"]["stereo"] is False
    assert archived["mark_reason"]["auto"] is True
