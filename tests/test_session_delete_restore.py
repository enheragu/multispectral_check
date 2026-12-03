"""Session-level delete/restore flow (DatasetSession orchestration).

Higher layer than test_delete_restore.py (which covers the loader file-moves):
deleting marked entries must clear the mark, archive the entry, and move the files;
restoring must bring the files back AND reinstate the mark (the 0.11.0 fix + the
deep-copied archive snapshot).
"""
from pathlib import Path

import cv2
import numpy as np

from backend.dataset_loader import DatasetLoader
from backend.services.cache_writer import write_cache_payload
from backend.services.calibration_corners_io import get_corners_file, load_corners, save_corners
from backend.services.dataset_session import DatasetSession
from common.provenance import sweep_origin
from common.reasons import REASON_BLURRY


def _make_dataset(root: Path, bases):
    for channel in ("lwir", "visible"):
        (root / channel).mkdir(parents=True, exist_ok=True)
        for base in bases:
            cv2.imwrite(str(root / channel / f"{base}.png"), np.full((8, 8, 3), 128, np.uint8))


def _session_for(ds: Path) -> DatasetSession:
    session = DatasetSession()
    session.loader = DatasetLoader(str(ds))
    assert session.loader.load_dataset()
    return session


def test_session_delete_and_restore(tmp_path):
    ds = tmp_path / "ds"
    _make_dataset(ds, ["b1", "b2", "b3"])
    session = _session_for(ds)

    session.state.set_mark_reason("b2", REASON_BLURRY, REASON_BLURRY, origin=sweep_origin("quality"))

    outcome = session.delete_marked_entries()
    assert outcome.moved == 1
    assert outcome.failed == []
    assert "b2" not in session.state.cache_data["marks"]      # mark cleared
    assert "b2" in session._archived_entries                  # state archived
    assert not (ds / "lwir" / "b2.png").exists()              # files moved out
    assert session.loader.image_bases == ["b1", "b3"]

    restored = session.restore_from_trash()
    assert restored >= 1
    assert session.loader.image_bases == ["b1", "b2", "b3"]   # files back
    assert (ds / "lwir" / "b2.png").exists()
    assert session.state.get_mark_reason("b2") == REASON_BLURRY  # mark reinstated


def test_delete_with_no_marks_is_noop(tmp_path):
    ds = tmp_path / "ds"
    _make_dataset(ds, ["b1"])
    session = _session_for(ds)
    outcome = session.delete_marked_entries()
    assert outcome.moved == 0
    assert session.loader.image_bases == ["b1"]


def test_trashed_candidate_gets_its_corner_file_back_in_a_later_session(tmp_path):
    """The corner file leaves with the pair; its corners travel in the archive (loaded from
    disk first, even if this session never read them) and a restore writes the file back."""
    ds = tmp_path / "ds"
    _make_dataset(ds, ["b1", "b2"])
    corners = {"lwir": [[1.0, 2.0], [3.0, 4.0]], "visible": [[5.0, 6.0]], "lwir_meta": [1.0, 0.0],
               "image_size": {"lwir": (8, 8), "visible": (8, 8)}}
    save_corners(ds, "b2", corners, image_sizes=corners["image_size"])
    original = load_corners(ds, "b2")

    first = DatasetSession()
    assert first.load(ds)
    assert first.state.is_calibration_marked("b2")
    assert "b2" not in first.state.cache_data["_corners"]  # never loaded in this session
    first.state.set_mark_reason("b2", REASON_BLURRY, REASON_BLURRY, origin=sweep_origin("quality"))
    assert first.delete_marked_entries().moved == 1
    assert not get_corners_file(ds, "b2").exists()
    write_cache_payload(first.snapshot_cache_payload())

    later = DatasetSession()
    assert later.load(ds)
    assert later.restore_from_trash() == 1
    write_cache_payload(later.snapshot_cache_payload())
    assert get_corners_file(ds, "b2").exists()

    reopened = DatasetSession()
    assert reopened.load(ds)
    assert reopened.get_corners("b2") == original
    assert reopened.state.is_calibration_marked("b2")
