"""Corner files reconciled with the calibration entries when a dataset is opened.

A corner file is the output of a chessboard detection (GUI or chessboard CLI). On open,
DatasetSession._reconcile_corner_files brings the entries in line with them:
- a base of the dataset without an entry becomes an automatic candidate whose results say
  which channels have corners;
- an entry without results gets the results only (auto flag and outliers stay);
- any other entry is never overwritten, and a corner file of a base not in the dataset is ignored.
Opening a collection reconciles every child's corner files under the namespaced base and saves
the children whose entries changed when the collection is saved (distribute_to_children).
"""
from pathlib import Path

import cv2
import numpy as np

from backend.services.cache_writer import write_cache_payload
from backend.services.calibration_corners_io import get_corners_file, save_corners
from backend.services.dataset_session import DatasetSession
from backend.services.summary_derivation import derive_stats
from common.provenance import ORIGIN_CLI, ORIGIN_MANUAL, stamp
from config import get_config

LWIR_ONLY = {"lwir": [[1.0, 2.0], [3.0, 4.0]]}


def _make_dataset(root: Path, bases):
    for channel in ("lwir", "visible"):
        (root / channel).mkdir(parents=True, exist_ok=True)
        for base in bases:
            cv2.imwrite(str(root / channel / f"{base}.png"), np.full((8, 8, 3), 128, np.uint8))
    return root


def _open(ds: Path) -> DatasetSession:
    session = DatasetSession()
    assert session.load(ds)
    return session


def _save(session: DatasetSession) -> None:
    session.mark_cache_dirty()  # the state is set directly, as the viewer does before saving
    write_cache_payload(session.snapshot_cache_payload())


def test_corner_file_without_entry_becomes_an_auto_candidate_with_results(tmp_path):
    ds = _make_dataset(tmp_path / "ds", ["b1", "b2"])
    save_corners(ds, "b1", LWIR_ONLY)

    state = _open(ds).state

    entry = state.cache_data["calibration"]["b1"]
    assert entry["auto"] is True
    assert entry["results"] == {"lwir": True, "visible": False}
    assert state.calibration_marked == {"b1"}
    # Stats count it as automatic, not manual
    assert state.calibration_count_auto == 1
    assert state.calibration_count_manual == 0
    assert derive_stats(state.cache_data)["calibration"]["auto"]["partial"] == 1


def test_manual_entry_with_results_is_untouched(tmp_path):
    ds = _make_dataset(tmp_path / "ds", ["b1"])
    session = _open(ds)
    session.state.set_calibration_candidate("b1", True, origin=ORIGIN_MANUAL)
    session.state.record_calibration_detection(
        "b1", {"lwir": False, "visible": True}, {"visible": [[5.0, 6.0]]}, origin=ORIGIN_MANUAL
    )
    session.state.set_calibration_outliers({"visible": {"b1": True}}, origin=ORIGIN_MANUAL)
    before = dict(session.state.cache_data["calibration"]["b1"])
    assert before["auto"] is False
    _save(session)
    save_corners(ds, "b1", LWIR_ONLY)  # disagrees with the entry

    assert _open(ds).state.cache_data["calibration"]["b1"] == before


def test_manual_entry_without_results_gets_them_and_stays_manual(tmp_path):
    ds = _make_dataset(tmp_path / "ds", ["b1"])
    session = _open(ds)
    session.state.set_calibration_candidate("b1", True, origin=ORIGIN_MANUAL)
    session.state.set_calibration_outliers({"lwir": {"b1": True}}, origin=ORIGIN_MANUAL)
    before = dict(session.state.cache_data["calibration"]["b1"])
    assert before["results"] == {}
    _save(session)
    save_corners(ds, "b1", LWIR_ONLY)

    entry = _open(ds).state.cache_data["calibration"]["b1"]
    assert entry["auto"] is False
    assert entry["results"] == {"lwir": True, "visible": False}
    assert entry["outlier"] == before["outlier"]
    assert {k: v for k, v in entry.items() if k != "results"} == {
        k: v for k, v in before.items() if k != "results"
    }


def test_corner_file_of_unknown_base_is_ignored(tmp_path):
    ds = _make_dataset(tmp_path / "ds", ["b1"])
    save_corners(ds, "gone", LWIR_ONLY)

    session = _open(ds)

    assert session.state.cache_data["calibration"] == {}
    assert session._reconcile_corner_files() == 0
    assert get_corners_file(ds, "gone").exists()  # the file itself is not touched


def test_loading_twice_is_idempotent(tmp_path):
    ds = _make_dataset(tmp_path / "ds", ["b1", "b2"])
    save_corners(ds, "b1", LWIR_ONLY)
    save_corners(ds, "b2", {"lwir": [[1.0, 2.0]], "visible": [[3.0, 4.0]]})
    first = _open(ds)
    calibration = first.state.cache_data["calibration"]
    _save(first)
    corner_files = {p: p.read_bytes() for p in (ds / get_config().calibration_corners_dir).rglob("*.yaml")}

    second = _open(ds)

    assert second._reconcile_corner_files() == 0
    assert second.state.cache_data["calibration"] == calibration
    _save(second)
    assert _open(ds).state.cache_data["calibration"] == calibration
    assert {p: p.read_bytes() for p in corner_files} == corner_files


def _open_collection(col: Path) -> DatasetSession:
    session = DatasetSession()
    assert session.load_collection(col)
    return session


def test_opening_a_collection_imports_the_corner_files_of_every_child(tmp_path):
    col = tmp_path / "col"
    a = _make_dataset(col / "a", ["a1", "a2"])
    b = _make_dataset(col / "grp" / "b", ["b1"])
    cli_stamp = stamp(ORIGIN_CLI)
    # What the chessboard CLI leaves in two children: corner files only, no entries.
    save_corners(a, "a1", LWIR_ONLY, provenance=cli_stamp)
    save_corners(b, "b1", {"lwir": [[1.0, 2.0]], "visible": [[3.0, 4.0]]}, provenance=cli_stamp)
    save_corners(a, "gone", LWIR_ONLY, provenance=cli_stamp)  # not an image of the child

    session = _open_collection(col)

    calibration = session.state.cache_data["calibration"]
    assert set(calibration) == {"a/a1", "grp/b/b1"}
    assert calibration["a/a1"]["auto"] is True
    assert calibration["a/a1"]["results"] == {"lwir": True, "visible": False}
    assert calibration["grp/b/b1"]["results"] == {"lwir": True, "visible": True}
    assert calibration["grp/b/b1"]["provenance"]["candidate"] == cli_stamp
    assert session.state.calibration_count_auto == 2
    assert session.cache_dirty, "the new entries are saved with the collection"

    session.distribute_to_children()

    assert set(_open(a).state.cache_data["calibration"]) == {"a1"}
    assert set(_open(b).state.cache_data["calibration"]) == {"b1"}
    reopened = _open_collection(col)
    assert reopened.state.cache_data["calibration"] == calibration
    assert not reopened.cache_dirty, "nothing left to import"


def test_a_collection_entry_without_results_gets_them_and_one_with_results_is_kept(tmp_path):
    col = tmp_path / "col"
    a = _make_dataset(col / "a", ["a1", "a2"])
    _make_dataset(col / "b", ["b1"])
    session = _open(a)
    session.state.set_calibration_candidate("a1", True, origin=ORIGIN_MANUAL)
    session.state.set_calibration_candidate("a2", True, origin=ORIGIN_MANUAL)
    session.state.record_calibration_detection(
        "a2", {"lwir": False, "visible": True}, {"visible": [[5.0, 6.0]]}, origin=ORIGIN_MANUAL
    )
    _save(session)
    kept = dict(_open(a).state.cache_data["calibration"]["a2"])
    save_corners(a, "a1", LWIR_ONLY)
    save_corners(a, "a2", LWIR_ONLY)  # disagrees with the entry, which wins

    calibration = _open_collection(col).state.cache_data["calibration"]

    assert calibration["a/a1"]["auto"] is False  # the manual candidate stays manual
    assert calibration["a/a1"]["results"] == {"lwir": True, "visible": False}
    assert calibration["a/a2"] == kept
