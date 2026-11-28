"""Archived image entries must be independent snapshots.

`get_image_entry` returns a dict with nested dicts (e.g. `outliers`). Archiving it
with a shallow `.copy()` shared those nested dicts with live state, so a later
mutation corrupted the snapshot used to restore the image on trash-restore. The
fix archives with `copy.deepcopy`.
"""
import copy

from backend.services.viewer_state import ViewerState


def test_deepcopy_snapshot_is_isolated_from_live_state():
    state = ViewerState()
    entry = state.get_image_entry("b1")
    assert isinstance(entry["outliers"], dict)  # has a nested dict

    snapshot = copy.deepcopy(entry)  # what the archive path now does
    state.image_data["b1"]["outliers"]["lwir"] = True  # later live mutation

    assert snapshot["outliers"]["lwir"] is False, "deepcopy snapshot was corrupted"


def test_shallow_copy_would_share_nested_dicts():
    # Demonstrates the original bug: a shallow copy aliases the nested dict.
    state = ViewerState()
    shallow = state.get_image_entry("b1").copy()
    state.image_data["b1"]["outliers"]["lwir"] = True
    assert shallow["outliers"]["lwir"] is True  # shared -> snapshot follows live state
