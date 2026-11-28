"""Session-level delete/restore flow (DatasetSession orchestration).

Higher layer than test_delete_restore.py (which covers the loader file-moves):
deleting marked entries must clear the mark, archive the entry, and move the files;
restoring must bring the files back AND reinstate the mark (the 0.11.0 fix + the
deep-copied archive snapshot).
"""
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from backend.dataset_loader import DatasetLoader
from backend.services.dataset_session import DatasetSession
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

    session.state.set_mark_reason("b2", REASON_BLURRY, REASON_BLURRY, auto=True)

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
