"""Characterization: marks and calibration candidates through load, save, trash and collections.

Pins what the marks/calibration consolidation (single write point, provenance) must keep:

- DatasetSession load -> save -> reload keeps, for each mark, its reason and whether it
  was automatic (a mark with no "auto" is manual); for each calibration candidate, its
  auto flag, per-channel outliers, detection results and has_interp; plus the note, the
  overrides and the sweep flags.
- A corner file in calibration/ makes its image a calibration candidate when the dataset
  is opened, and its corners are readable.
- Deleting marked pairs to the trash and restoring them brings back the marks, the
  calibration candidate (outliers, results, corners in memory) and leaves label files in
  place, also when the restore happens in a later session.
- A collection aggregates marks and calibration from its children and writes changes back
  to each child.

Only these fields are pinned. Extra fields on marks and calibration entries are kept
(tests/test_collection_verbatim.py pins that for collections).
"""
from pathlib import Path

import pytest
import yaml

from backend.services.calibration.calibration_entries import ORIGIN_CHESSBOARD
from backend.services.calibration_corners_io import save_corners
from backend.services.collection import Collection
from backend.services.labels.label_storage import LabelStorage
from backend.services.labels.label_types import Annotation, AnnotationSource
from common.provenance import ORIGIN_MANUAL, sweep_origin
from config import get_config
from viewer_harness import isolate_app_home, make_dataset

OUTLIER_NONE = {"lwir": False, "visible": False, "stereo": False}


@pytest.fixture
def home(tmp_path, monkeypatch):
    isolate_app_home(tmp_path, monkeypatch)


def _cache_file(ds: Path) -> Path:
    return ds / get_config().dataset_cache_filename


def _write_cache(ds: Path, entry: dict) -> None:
    _cache_file(ds).write_text(yaml.safe_dump(entry), encoding="utf-8")


def _read_cache(ds: Path) -> dict:
    return yaml.safe_load(_cache_file(ds).read_text(encoding="utf-8"))


def _open(ds: Path):
    from backend.services.dataset_session import DatasetSession
    session = DatasetSession()
    assert session.load(ds)
    return session


def _save(session) -> None:
    from backend.services.cache_writer import write_cache_payload
    session.mark_cache_dirty()
    if session.loaded_kind == "collection":
        session.distribute_to_children()
        return
    payload = session.snapshot_cache_payload()
    if payload is not None:
        write_cache_payload(payload)


def _marks(session) -> dict:
    return {b: (e["reason"], bool(e.get("auto", False))) for b, e in session.state.cache_data["marks"].items()}


def _calib(session, base) -> dict:
    entry = session.state.cache_data["calibration"][base]
    return {
        "auto": bool(entry.get("auto", False)),
        "outlier": dict(entry.get("outlier", OUTLIER_NONE)),
        "results": dict(entry.get("results", {})),
        "has_interp": bool(entry.get("has_interp", False)),
    }


def _labels(ds: Path, channel: str, base: str):
    return [(a.class_id, a.source.value) for a in LabelStorage(ds).load(channel, base).annotations]


# --- load -> save -> reload ------------------------------------------------------------

def test_marks_and_calibration_survive_load_save_reload(tmp_path, home):
    ds = make_dataset(tmp_path / "ds", ["b1", "b2", "b3", "b4"])
    _write_cache(ds, {
        "marks": {
            "b1": {"reason": "blurry", "auto": True},
            "b2": {"reason": "user_marked", "auto": False},
            "b4": {"reason": "sync_error"},                  # no auto flag: manual
        },
        "calibration": {
            "b3": {"auto": True, "has_interp": True,
                   "outlier": {"lwir": True, "visible": False, "stereo": True},
                   "results": {"lwir": True, "visible": False}},
        },
        "note": "night drive",
        "overrides": ["b2"],
        "sweep_flags": {"duplicates": True, "quality": True},
    })
    expected_marks = {"b1": ("blurry", True), "b2": ("user_marked", False), "b4": ("sync_error", False)}
    expected_b3 = {"auto": True, "outlier": {"lwir": True, "visible": False, "stereo": True},
                   "results": {"lwir": True, "visible": False}, "has_interp": True}

    session = _open(ds)
    assert _marks(session) == expected_marks
    assert _calib(session, "b3") == expected_b3
    _save(session)

    on_disk = _read_cache(ds)
    assert {b: (e["reason"], e["auto"]) for b, e in on_disk["marks"].items()} == expected_marks
    assert on_disk["calibration"]["b3"]["outlier"] == expected_b3["outlier"]
    assert on_disk["calibration"]["b3"]["results"] == expected_b3["results"]
    assert on_disk["note"] == "night drive"
    assert on_disk["overrides"] == ["b2"]

    reloaded = _open(ds)
    assert _marks(reloaded) == expected_marks
    assert _calib(reloaded, "b3") == expected_b3
    assert reloaded.state.cache_data["overrides"] == {"b2"}
    assert reloaded.state.is_sweep_done("duplicates") and reloaded.state.is_sweep_done("quality")
    assert not reloaded.state.is_sweep_done("patterns")


def test_marks_and_candidates_set_in_a_session_are_saved(tmp_path, home):
    ds = make_dataset(tmp_path / "ds", ["b1", "b2", "b3"])
    session = _open(ds)
    session.state.set_mark_reason("b1", "motion", "motion", origin=sweep_origin("quality"))
    session.state.set_mark_reason("b2", "user_marked", "user_marked")
    session.state.record_calibration_detection("b3", {"lwir": True, "visible": True}, {}, origin=ORIGIN_CHESSBOARD)
    session.state.set_calibration_outliers({"visible": {"b3": True}}, origin=ORIGIN_MANUAL)
    _save(session)

    reloaded = _open(ds)
    assert _marks(reloaded) == {"b1": ("motion", True), "b2": ("user_marked", False)}
    assert _calib(reloaded, "b3") == {"auto": True, "outlier": {"lwir": False, "visible": True, "stereo": False},
                                      "results": {"lwir": True, "visible": True}, "has_interp": False}

    # Untagging removes the mark from disk as well.
    reloaded.state.set_mark_reason("b1", None, "user_marked")
    reloaded.state.set_calibration_candidate("b3", False, origin=ORIGIN_MANUAL)
    _save(reloaded)
    again = _open(ds)
    assert _marks(again) == {"b2": ("user_marked", False)}
    assert "b3" not in again.state.cache_data["calibration"]


def test_corner_file_makes_a_calibration_candidate(tmp_path, home):
    ds = make_dataset(tmp_path / "ds", ["b1", "b2"])
    corners = {"lwir": [[1.0, 2.0], [3.0, 4.0]], "visible": [[5.0, 6.0]]}
    save_corners(ds, "b2", corners)

    session = _open(ds)

    assert session.state.calibration_marked == {"b2"}
    assert session.get_corners("b2") == corners


# --- trash -----------------------------------------------------------------------------

def _labelled_calibration_dataset(tmp_path: Path) -> Path:
    ds = make_dataset(tmp_path / "ds", ["b1", "b2", "b3"])
    storage = LabelStorage(ds)
    for base in ("b1", "b2"):
        storage.add("visible", base, Annotation("1", (0.5, 0.5, 0.1, 0.1), AnnotationSource.MANUAL))
        storage.add("lwir", base, Annotation("1", (0.5, 0.5, 0.1, 0.1), AnnotationSource.REVIEWED))
    _write_cache(ds, {
        "marks": {"b1": {"reason": "blurry", "auto": True}, "b2": {"reason": "user_marked", "auto": False}},
        "calibration": {"b2": {"auto": False, "outlier": {"lwir": True, "visible": False, "stereo": False},
                               "results": {"lwir": True, "visible": False}}},
    })
    save_corners(ds, "b2", {"lwir": [[1.0, 2.0]], "visible": [[3.0, 4.0]]})
    return ds


def test_delete_and_restore_bring_back_marks_candidates_and_keep_labels(tmp_path, home):
    ds = _labelled_calibration_dataset(tmp_path)
    session = _open(ds)
    corners = session.get_corners("b2")  # viewed in the GUI before deleting

    outcome = session.delete_marked_entries()

    assert outcome.moved == 2 and outcome.failed == []
    assert session.get_all_bases() == ["b3"]
    assert session.state.cache_data["marks"] == {}
    assert "b2" not in session.state.cache_data["calibration"]
    assert (ds / "to_delete" / "lwir" / "b1.png").is_file()
    for base in ("b1", "b2"):  # label files stay where they are
        assert _labels(ds, "visible", base) == [("1", "manual")]
        assert _labels(ds, "lwir", base) == [("1", "reviewed")]

    assert session.restore_from_trash() == 2

    assert session.get_all_bases() == ["b1", "b2", "b3"]
    assert _marks(session) == {"b1": ("blurry", True), "b2": ("user_marked", False)}
    restored = _calib(session, "b2")
    assert restored["outlier"] == {"lwir": True, "visible": False, "stereo": False}
    assert restored["results"] == {"lwir": True, "visible": False}
    assert session.get_corners("b2") == corners
    for base in ("b1", "b2"):
        assert _labels(ds, "visible", base) == [("1", "manual")]
        assert _labels(ds, "lwir", base) == [("1", "reviewed")]


def test_restore_in_a_later_session_brings_back_the_marks(tmp_path, home):
    ds = _labelled_calibration_dataset(tmp_path)
    session = _open(ds)
    session.delete_marked_entries()
    _save(session)

    later = _open(ds)
    assert later.get_all_bases() == ["b3"]
    assert later.restore_from_trash_by_reason("blurry") == 1
    assert _marks(later) == {"b1": ("blurry", True)}
    assert later.get_all_bases() == ["b1", "b3"]

    assert later.restore_from_trash() == 1
    assert _marks(later) == {"b1": ("blurry", True), "b2": ("user_marked", False)}
    assert later.state.is_calibration_marked("b2")
    _save(later)
    assert _marks(_open(ds)) == {"b1": ("blurry", True), "b2": ("user_marked", False)}


# --- collections -----------------------------------------------------------------------

@pytest.fixture
def collection(tmp_path):
    col = tmp_path / "col"
    make_dataset(col / "a", ["000001", "000002"])
    make_dataset(col / "night" / "b", ["000001", "000002"])
    _write_cache(col / "a", {
        "marks": {"000001": {"reason": "blurry", "auto": True}},
        "calibration": {"000002": {"auto": True, "has_interp": True,
                                   "outlier": {"lwir": False, "visible": True, "stereo": False},
                                   "results": {"lwir": True, "visible": True}}},
        "sweep_flags": {"duplicates": True, "quality": True},
    })
    _write_cache(col / "night" / "b", {
        "marks": {"000001": {"reason": "user_marked", "auto": False}},
        "sweep_flags": {"duplicates": False, "quality": True},
    })
    return col


def test_collection_aggregates_children(collection):
    col = Collection(collection)
    assert col.discover_children()
    col.aggregate_from_children()

    assert {b: (e["reason"], e["auto"]) for b, e in col.marks.items()} == {
        "a/000001": ("blurry", True),
        "night/b/000001": ("user_marked", False),
    }
    calibration = col.calibration
    assert set(calibration) == {"a/000002"}
    assert {b: e["auto"] for b, e in calibration.items()} == {"a/000002": True}
    assert {b: e["results"] for b, e in calibration.items()} == {"a/000002": {"lwir": True, "visible": True}}
    assert {b: e["outlier"] for b, e in calibration.items()} == {"a/000002": {"lwir": False, "visible": True, "stereo": False}}
    flags = col.sweep_flags
    assert flags["duplicates"] is False and flags["quality"] is True  # all children must be done


def test_collection_session_writes_changes_back_to_each_child(collection, home):
    from backend.services.dataset_session import DatasetSession
    session = DatasetSession()
    assert session.load_collection(collection)
    assert _marks(session) == {"a/000001": ("blurry", True), "night/b/000001": ("user_marked", False)}
    assert session.state.is_calibration_marked("a/000002")
    assert session.state.is_calibration_auto("a/000002")

    session.state.set_mark_reason("night/b/000001", None, "user_marked")
    session.state.set_mark_reason("a/000002", "motion", "user_marked")
    session.state.set_mark_reason("night/b/000002", "blurry", "blurry", origin=sweep_origin("quality"))
    session.state.set_calibration_candidate("night/b/000001", True, origin=ORIGIN_MANUAL)
    session.state.set_calibration_outliers({"stereo": {"night/b/000001": True}}, origin=ORIGIN_MANUAL)
    _save(session)

    a = _open(collection / "a")
    assert _marks(a) == {"000001": ("blurry", True), "000002": ("motion", False)}
    assert _calib(a, "000002") == {"auto": True, "outlier": {"lwir": False, "visible": True, "stereo": False},
                                   "results": {"lwir": True, "visible": True}, "has_interp": True}
    b = _open(collection / "night" / "b")
    assert _marks(b) == {"000002": ("blurry", True)}
    assert _calib(b, "000001")["outlier"] == {"lwir": False, "visible": False, "stereo": True}
    assert _calib(b, "000001")["auto"] is False


def test_distribute_adds_and_removes_per_child(collection):
    col = Collection(collection)
    assert col.discover_children()

    col.aggregate_from_children()  # the read each child save is based on
    col.distribute_to_children(
        marks={"night/b/000002": {"reason": "duplicate", "auto": True}},
        calibration={"night/b/000002": {"auto": True, "results": {"lwir": False, "visible": True},
                                        "outlier": {"lwir": False, "visible": False, "stereo": False}}},
        overrides=set(),
        sweep_flags={},
    )

    a = _read_cache(collection / "a")
    assert a["marks"] == {} and a["calibration"] == {}
    b = _read_cache(collection / "night" / "b")
    assert b["marks"] == {"000002": {"reason": "duplicate", "auto": True}}
    assert b["calibration"]["000002"]["auto"] is True
    assert b["calibration"]["000002"]["results"] == {"lwir": False, "visible": True}
