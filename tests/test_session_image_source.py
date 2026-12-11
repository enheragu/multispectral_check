"""The session reads images through one ImageSource and the sweeps share one completion shape.

- The session readers (image path, size, metadata, display pair, missing-pair marking) resolve
  a base through session.image_source, for a dataset and for a collection, and give nothing
  when nothing is open.
- The calibration targets of a collection are its candidates still lacking detections.
- The apply_* methods only mark: the code that runs a sweep records it (mark_sweep_done).
- The reason counts stay right after each sweep without a rebuild (set_mark_reason keeps
  them in step).
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("PyQt6")

from backend.services.dataset_session import DatasetSession
from backend.services.quality.quality_controller import QualityRecord
from common.provenance import ORIGIN_MANUAL, stamp, sweep_origin
from common.reasons import REASON_MISSING_PAIR, REASON_USER


def _write(path: Path, width: int, height: int, seed: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.random.default_rng(seed).integers(0, 255, (height, width, 3), dtype=np.uint8)
    cv2.imwrite(str(path), image)


@pytest.fixture
def collection(tmp_path):
    """dsA/a1 is a full pair (with metadata next to its visible image); dsB/b1 has no visible
    image and dsB/b2 a full pair."""
    root = tmp_path / "col"
    _write(root / "dsA" / "lwir" / "a1.png", 30, 20, 1)
    _write(root / "dsA" / "visible" / "a1.png", 60, 40, 2)
    (root / "dsA" / "visible" / "a1.yaml").write_text("imgName: 000730\n")
    _write(root / "dsB" / "lwir" / "b1.png", 30, 20, 3)
    _write(root / "dsB" / "lwir" / "b2.png", 30, 20, 4)
    _write(root / "dsB" / "visible" / "b2.png", 60, 40, 5)
    return root


def _collection_session(root: Path) -> DatasetSession:
    session = DatasetSession()
    assert session.load_collection(root)
    return session


_QAPP = None  # keep a reference: an unreferenced QApplication is collected at once


def _qapp():
    global _QAPP
    from PyQt6.QtWidgets import QApplication
    _QAPP = QApplication.instance() or QApplication([])


def test_nothing_open_gives_nothing():
    _qapp()
    session = DatasetSession()
    assert session.image_source is None
    assert session.get_image_path("a1", "lwir") is None
    assert session.get_original_image_size("a1", "lwir") is None
    assert session.get_metadata_text("a1", "visible") == "No metadata found"
    assert session.prepare_display_pair("a1", view_rectified=False) == (None, None)
    assert session._auto_mark_missing_pairs() == 0


def test_a_missing_channel_is_not_warned_on_every_redraw(collection, monkeypatch):
    import backend.services.dataset_session as dataset_session
    _qapp()
    warnings = []
    monkeypatch.setattr(dataset_session, "log_warning", lambda msg, prefix="": warnings.append(msg))
    session = _collection_session(collection)

    for _ in range(3):
        lwir, visible = session.prepare_display_pair("dsB/b1", view_rectified=False)
        assert lwir is not None and visible is None

    assert not [msg for msg in warnings if "Missing visible image" in msg]


def test_collection_readers_resolve_through_the_collection(collection):
    _qapp()
    session = _collection_session(collection)
    assert session.image_source is session.collection

    assert session.get_image_path("dsA/a1", "visible") == collection / "dsA" / "visible" / "a1.png"
    assert session.get_original_image_size("dsA/a1", "visible") == (60, 40)
    assert session.get_metadata_text("dsA/a1", "visible") == "imgName: 000730"
    assert session.get_metadata_text("dsA/a1", "lwir") == "No metadata found"

    lwir, visible = session.prepare_display_pair("dsA/a1", view_rectified=False)
    assert (lwir.width(), lwir.height()) == (30, 20)
    assert (visible.width(), visible.height()) == (60, 40)
    lwir, visible = session.prepare_display_pair("dsB/b1", view_rectified=False)
    assert lwir is not None and visible is None


def test_dataset_readers_resolve_through_the_loader_after_a_collection(collection):
    session = _collection_session(collection)
    assert session.load(collection / "dsA")
    assert session.image_source is session.loader
    assert session.get_image_path("a1", "lwir") == collection / "dsA" / "lwir" / "a1.png"
    assert session.get_image_path("dsA/a1", "lwir") is None  # collection bases are gone
    assert session.get_metadata_text("a1", "visible") == "imgName: 000730"


def test_missing_pair_sweep_marks_the_incomplete_pairs_of_a_collection(collection):
    session = _collection_session(collection)
    session.run_missing_pair_sweep()

    marks = {b: e["reason"] for b, e in session.state.cache_data["marks"].items()}
    assert marks == {"dsB/b1": REASON_MISSING_PAIR}
    assert session.state.missing_counts == {"lwir": 0, "visible": 1}
    assert session.state.reason_counts == {REASON_MISSING_PAIR: 1}
    assert session.state.cache_data["sweep_flags"]["missing"] is True


def test_calibration_targets_of_a_collection(collection):
    from backend.services.calibration.calibration_debugger import CalibrationDebugger
    from backend.services.calibration.calibration_entries import ORIGIN_CHESSBOARD
    from frontend.services.calibration_workflow import CalibrationWorkflow

    session = _collection_session(collection)
    state = session.state
    for base in ("dsA/a1", "dsB/b2"):
        assert state.set_calibration_candidate(base, True, origin=ORIGIN_MANUAL)
    assert state.record_calibration_detection("dsB/b2", {"lwir": True, "visible": False}, None,
                                              origin=ORIGIN_CHESSBOARD)
    workflow = CalibrationWorkflow(session, state, CalibrationDebugger(session, (9, 6)), None)

    assert workflow.collect_calibration_targets() == ["dsA/a1"]  # b2 already has detections
    assert workflow.collect_calibration_targets(force=True) == ["dsA/a1", "dsB/b2"]

    empty = DatasetSession()
    assert CalibrationWorkflow(empty, empty.state, CalibrationDebugger(empty, (9, 6)), None
                               ).collect_calibration_targets(force=True) == []


def _counts_after_rebuild(session: DatasetSession):
    counts = dict(session.state.reason_counts)
    session.state.rebuild_reason_counts()
    return counts, dict(session.state.reason_counts)


def test_apply_methods_only_mark_and_keep_the_reason_counts(collection, monkeypatch):
    import backend.services.dataset_session as dataset_session_mod

    session = _collection_session(collection)
    session.state.remove_marks(REASON_MISSING_PAIR)  # dsB/b1, tagged when the collection opened
    assert session.state.set_mark_reason("dsB/b2", REASON_USER, REASON_USER)
    found = {"dsA/a1": "blurry", "dsB/b2": "motion"}
    monkeypatch.setattr(dataset_session_mod, "classify_quality",
                        lambda records: {r.base: found[r.base] for r in records if r.base in found})

    assert session.apply_quality_marks([QualityRecord("dsA/a1", None, None)], stamp(sweep_origin("quality"))) == (1, 0)
    assert session.apply_pattern_matches({"dsB/b1": "logo.png", "dsB/b2": "logo.png"},
                                         stamp(sweep_origin("patterns"))) == 1

    flags = session.state.cache_data["sweep_flags"]
    assert flags["quality"] is False and flags["patterns"] is False
    kept, rebuilt = _counts_after_rebuild(session)
    assert kept == rebuilt == {"blurry": 1, "pattern:logo.png": 1, REASON_USER: 1}


def test_duplicate_sweep_keeps_the_reason_counts(tmp_path):
    """Two identical pairs are duplicates; the counts are kept in step while they are marked."""
    ds = tmp_path / "ds"
    for base in ("d1", "d2"):
        _write(ds / "lwir" / f"{base}.png", 32, 32, 7)
        _write(ds / "visible" / f"{base}.png", 32, 32, 8)
    session = DatasetSession()
    assert session.load(ds)

    assert session.run_duplicate_sweep() == 1
    kept, rebuilt = _counts_after_rebuild(session)
    assert kept == rebuilt == {"duplicate": 1}  # d2; d1, the first copy, is kept
    assert session.state.cache_data["sweep_flags"]["duplicates"] is True
