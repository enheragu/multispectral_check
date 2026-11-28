"""Save-status messages in the status bar (real ImageViewer, offscreen), and move wording.

The handler registry keeps one handler per dataset across loads, so the viewer must link its
save-status slot to it once, and only to the dataset that is open.
"""
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("cv2")

import viewer_harness as vh
from common.ui_messages import format_move_confirmation, format_move_success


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
