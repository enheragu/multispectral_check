"""Save-status messages in the status bar (real ImageViewer, offscreen), move wording, and the
wording of a dataset skipped by a workspace sweep.

The handler registry keeps one handler per dataset across loads, so the viewer must link its
save-status slot to it once, and only to the dataset that is open.
"""
import pytest

pytest.importorskip("PyQt6")

import viewer_harness as vh
from backend.services.dataset_session import SKIPPED, DatasetWriteStatus
from common.ui_messages import (dataset_skipped_label, datasets_foreign_lock_summary, datasets_in_use_summary,
                                datasets_unavailable_summary, datasets_unreadable_summary, format_move_confirmation,
                                format_move_success)


def test_save_status_shown_once_for_the_open_dataset(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    first = vh.make_dataset(ws / "first", ["a", "b"])
    other = vh.make_dataset(ws / "other", ["c"])
    vh.prepare_dataset(first, {})
    vh.prepare_dataset(other, {})
    viewer = vh.open_viewer(monkeypatch, ws)
    try:
        for path in (first, other, first):  # reopen the first dataset
            viewer._load_dataset(path)
            vh.wait_for_workers()

        shown = []
        monkeypatch.setattr(viewer, "_safe_status_message", lambda msg, *args, **kwargs: shown.append(msg))
        from backend.services.handler_registry import get_handler_registry
        get_handler_registry().get_or_create(first).saveStatusChanged.emit("saved")
        get_handler_registry().get_or_create(other).saveStatusChanged.emit("saved")

        assert shown == ["✓ Dataset saved"]
    finally:
        vh.close_viewer(viewer)


def test_move_messages_singular_and_plural():
    assert format_move_confirmation(1) == "1 pair will be moved into to_delete. Continue?"
    assert format_move_confirmation(3) == "3 pairs will be moved into to_delete. Continue?"
    assert format_move_success(1, "/d/to_delete") == "Moved 1 pair into /d/to_delete"
    assert format_move_success(2, "/d/to_delete") == "Moved 2 pairs into /d/to_delete"


# A workspace sweep labels the datasets it did not run on; the others show the sweep's results.
_SKIPPED_BY_SWEEP = [DatasetWriteStatus.NOT_LOADED, *sorted(SKIPPED, key=lambda status: status.value)]


@pytest.mark.parametrize("status", _SKIPPED_BY_SWEEP)
def test_a_skipped_dataset_label_uses_words_not_the_status_value(status):
    label = dataset_skipped_label("ds", status.value)
    assert label.startswith("Skip ds: ")
    assert "_" not in label


@pytest.mark.parametrize("status, summary", [
    (DatasetWriteStatus.IN_USE, datasets_in_use_summary),
    (DatasetWriteStatus.FOREIGN, datasets_foreign_lock_summary),
    (DatasetWriteStatus.UNAVAILABLE, datasets_unavailable_summary),
    (DatasetWriteStatus.UNREADABLE, datasets_unreadable_summary),
])
def test_the_skip_label_and_the_final_summary_give_the_same_reason(status, summary):
    reason = dataset_skipped_label("ds", status.value).removeprefix("Skip ds: ")
    assert summary(["ds"]).startswith(f"1 dataset skipped, {reason}")


@pytest.mark.parametrize("status", sorted(set(DatasetWriteStatus) - set(_SKIPPED_BY_SWEEP),
                                          key=lambda status: status.value))
def test_a_status_the_sweep_ran_on_has_no_skip_label(status):
    with pytest.raises(KeyError):
        dataset_skipped_label("ds", status.value)

