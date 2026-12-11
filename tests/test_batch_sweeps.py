"""Sweeps run through batch_operations and the workspace sweep worker.

The missing-pair sweep is a public session sweep: run from the workspace batch runner it
records its sweep flag like the other sweeps. An image that cannot be decoded leaves the
duplicate and quality sweeps unflagged and is reported as an incomplete sweep, in the dataset
result and in the workspace sweep summary, but neither drops the duplicates found in the other
images nor stops the dataset's following sweeps.
"""
import cv2
import numpy as np
import pytest

pytest.importorskip("PyQt6")

import viewer_harness as vh
from backend.services.batch_operations import SweepConfig, run_sweeps_on_session
from backend.services.cache_writer import write_cache_payload
from backend.services.dataset_session import DatasetSession
from common.reasons import REASON_DUPLICATE, REASON_MISSING_PAIR


def _dataset_with_orphan(root):
    """Two complete pairs plus 'orphan', which has only its LWIR image."""
    ds = vh.make_dataset(root, ["b1", "b2"])
    cv2.imwrite(str(ds / "lwir" / "orphan.png"), np.zeros((16, 16, 3), dtype=np.uint8))
    return ds


def test_missing_sweep_records_its_flag(tmp_path):
    ds = _dataset_with_orphan(tmp_path / "ds")
    session = DatasetSession()
    assert session.load(ds)
    assert session.state.cache_data["sweep_flags"]["missing"] is False
    session.cache_dirty = False

    result = run_sweeps_on_session(session, SweepConfig(run_missing=True))

    assert result.success
    assert session.state.cache_data["sweep_flags"]["missing"] is True
    assert session.state.get_mark_reason("orphan") == REASON_MISSING_PAIR
    assert session.cache_dirty

    # The flag is saved with the dataset cache
    write_cache_payload(session.snapshot_cache_payload())
    reloaded = DatasetSession()
    assert reloaded.load(ds)
    assert reloaded.state.cache_data["sweep_flags"]["missing"] is True


def test_undecodable_image_keeps_the_duplicates_found_and_the_following_sweeps(tmp_path):
    ds = vh.make_dataset(tmp_path / "ds", ["b1", "b2", "b3", "b4", "b5"])
    for channel in ("lwir", "visible"):
        (ds / channel / "b2.png").write_bytes((ds / channel / "b1.png").read_bytes())
    (ds / "visible" / "b4.png").write_bytes(b"\x89PNG\r\n\x1a\nnot really a png")
    session = DatasetSession()
    assert session.load(ds)
    session.cache_dirty = False

    result = run_sweeps_on_session(session, SweepConfig(run_duplicates=True, run_quality=True))

    assert result.duplicates == 1
    assert not result.success
    # The quality sweep still ran, but it is incomplete too: b4 cannot be decoded
    assert result.error == ("Duplicate sweep incomplete: 1 of 5 image(s) failed (b4).; "
                            "Quality sweep incomplete: 1 of 5 image(s) failed (b4).")
    flags = session.state.cache_data["sweep_flags"]
    assert flags["duplicates"] is False
    # The quality sweep ran but is not recorded as done, because b4 cannot be decoded
    assert flags["quality"] is False
    write_cache_payload(session.snapshot_cache_payload())
    saved = vh.saved_marks(ds)
    assert {b for b, reason in saved.items() if reason == REASON_DUPLICATE} == {"b2"}  # b1, the first copy, kept
    assert vh.saved_sweep_flag(ds) is False
    assert vh.saved_sweep_flag(ds, "quality") is False  # incomplete: b4 cannot be decoded


def test_workspace_sweep_summary_names_the_dataset_with_an_incomplete_duplicate_sweep(tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QWidget
    from frontend.widgets.workspace_dialog import WorkspacePanel

    vh.isolate_app_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    vh.make_dataset(workspace / "good", ["c1", "c2"])
    bad = vh.make_dataset(workspace / "bad", ["b1", "b2", "b3"])
    (bad / "visible" / "b2.png").write_bytes(b"\x89PNG\r\n\x1a\nnot really a png")
    messages = vh.answer_dialogs(monkeypatch)
    parent = QWidget()  # keep a reference: the panel is deleted with an unreferenced parent
    panel = WorkspacePanel(parent, workspace, autoload=False)

    panel._start_sweep(run_missing=False, run_duplicates=True, run_quality=False,
                       run_patterns=False, delete_marked=False, restore_all=False)
    vh.wait_for_workers()

    summaries = [text for title, text in messages if title == "Workspace sweep"]
    assert len(summaries) == 1
    assert "Processed 2 dataset(s)." in summaries[0]
    assert "Failed or incomplete: 1 dataset(s)" in summaries[0]
    assert "bad: Duplicate sweep incomplete: 1 of 3 image(s) failed (b2)." in summaries[0]
    assert "good:" not in summaries[0]
