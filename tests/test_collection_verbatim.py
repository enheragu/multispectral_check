"""A collection carries its children's marks, calibration entries and overrides verbatim.

Opening a collection aggregates each child's entries under "<child key>/<local base>" as the
child stores them; saving it writes each child's slice back. Fields this version does not
know survive, a person's unmark in a child keeps blocking collection-level sweeps (and an
unmark in the collection view is remembered by the child), nested child keys such as
'night/b' route like flat ones, and an unchanged collection rewrites no child file.
"""
from pathlib import Path
from unittest.mock import ANY

import pytest
import yaml

from backend.services.dataset_session import DatasetSession
from backend.services.handler_registry import get_handler_registry
from common.provenance import stamp, sweep_origin
from config import get_config
from viewer_harness import make_dataset

OUTLIER_NONE = {"lwir": False, "visible": False, "stereo": False}
PROVENANCE = {"candidate": {"origin": "sweep:chessboard", "at": "2026-11-30T10:00:00+00:00"}}


def _cache_file(ds: Path) -> Path:
    return ds / get_config().dataset_cache_filename


def _write_cache(ds: Path, entry: dict) -> None:
    _cache_file(ds).write_text(yaml.safe_dump(entry), encoding="utf-8")


def _read_cache(ds: Path) -> dict:
    return yaml.safe_load(_cache_file(ds).read_text(encoding="utf-8"))


def _open(col: Path) -> DatasetSession:
    session = DatasetSession()
    assert session.load_collection(col)
    return session


def _save(session: DatasetSession) -> None:
    session.mark_cache_dirty()
    session.distribute_to_children()


@pytest.fixture
def collection(tmp_path):
    """col/a and col/night/b (nested child key), each with marks, a candidate and an override."""
    col = tmp_path / "col"
    make_dataset(col / "a", ["000001", "000002", "000003"])
    make_dataset(col / "night" / "b", ["000001", "000002", "000003"])
    _write_cache(col / "a", {
        "marks": {"000001": {"reason": "blurry", "auto": True, "provenance": {"origin": "sweep:blur"},
                             "future_field": 7}},
        "calibration": {"000002": {"auto": True, "has_interp": True, "outlier": OUTLIER_NONE,
                                   "results": {"lwir": True, "visible": True}, "provenance": PROVENANCE,
                                   "future_field": "kept"}},
        "overrides": ["000003"],
        "note": "child note",
        "future_top_level": {"x": 1},
        "sweep_flags": {"duplicates": True, "quality": True, "patterns": True},
    })
    _write_cache(col / "night" / "b", {
        "marks": {"000001": {"reason": "duplicate", "auto": True}},
        "calibration": {"000003": {"auto": False, "outlier": OUTLIER_NONE, "results": {}}},
        "overrides": ["000002"],
        "sweep_flags": {"duplicates": True, "quality": True, "patterns": True},
    })
    return col


def test_extra_fields_survive_a_collection_load_and_save(collection):
    session = _open(collection)
    # The state holds the children's entries as stored, extra fields included
    assert session.state.cache_data["marks"]["a/000001"]["future_field"] == 7
    assert session.state.cache_data["calibration"]["a/000002"]["provenance"] == PROVENANCE

    # A change in child 'a' makes the collection write it back
    session.state.set_mark_reason("a/000002", "motion", "user_marked")
    _save(session)

    a = _read_cache(collection / "a")
    assert a["marks"]["000001"] == {"reason": "blurry", "auto": True, "provenance": {"origin": "sweep:blur"},
                                    "future_field": 7}
    assert a["marks"]["000002"] == {"reason": "motion", "auto": False, "provenance": ANY}
    assert a["calibration"]["000002"] == {"auto": True, "has_interp": True, "outlier": OUTLIER_NONE,
                                          "results": {"lwir": True, "visible": True},
                                          "provenance": PROVENANCE, "future_field": "kept"}
    assert a["note"] == "child note"
    assert a["future_top_level"] == {"x": 1}
    assert "reason_counts" not in a  # derived, never persisted


def test_overrides_round_trip_per_child(collection):
    session = _open(collection)
    assert session.state.cache_data["overrides"] == {"a/000003", "night/b/000002"}

    # A person unmarks an automatic mark in the collection view: the child remembers it
    session.state.set_mark_reason("night/b/000001", None, "user_marked")
    # A manual mark keeps the override of child 'a': no sweep marks it again once untagged
    session.state.set_mark_reason("a/000003", "motion", "user_marked")
    _save(session)

    assert _read_cache(collection / "a")["overrides"] == ["000003"]
    b = _read_cache(collection / "night" / "b")
    assert b["overrides"] == ["000001", "000002"]
    assert b["marks"] == {}

    reopened = _open(collection)
    assert reopened.state.cache_data["overrides"] == {"a/000003", "night/b/000001", "night/b/000002"}


def test_collection_level_auto_mark_skips_a_child_override(collection):
    session = _open(collection)

    changed = session.state.apply_auto_marks({
        "a/000003": "blurry",        # override in child 'a'
        "night/b/000002": "blurry",  # override in nested child 'night/b'
        "night/b/000003": "blurry",
    }, stamp(sweep_origin("quality")))
    assert changed == 1
    _save(session)

    assert "000003" not in _read_cache(collection / "a")["marks"]
    b = _read_cache(collection / "night" / "b")
    assert set(b["marks"]) == {"000001", "000003"}
    assert b["overrides"] == ["000002"]


def test_nested_child_key_routes_marks_and_calibration(collection):
    session = _open(collection)
    assert session.state.cache_data["marks"]["night/b/000001"]["reason"] == "duplicate"
    assert session.state.is_calibration_marked("night/b/000003")
    assert not session.state.is_calibration_auto("night/b/000003")

    session.state.set_mark_reason("night/b/000002", "motion", "user_marked")
    _save(session)

    b = _read_cache(collection / "night" / "b")
    assert b["marks"]["000002"] == {"reason": "motion", "auto": False, "provenance": ANY}
    assert b["calibration"]["000003"]["auto"] is False
    assert not (collection / "night" / get_config().dataset_cache_filename).exists()


def test_opening_and_closing_an_unchanged_collection_writes_no_child_file(collection, monkeypatch):
    monkeypatch.setattr(get_handler_registry(), "_handlers", {})
    children = [collection / "a", collection / "night" / "b"]
    for child in children:
        handler = get_handler_registry().get_or_create(child)
        handler.mark_dirty()
        handler.force_flush()
    files = [child / name for child in children
             for name in (get_config().dataset_cache_filename, get_config().summary_cache_filename)]
    assert all(path.is_file() for path in files)
    before = {path: path.stat().st_mtime_ns for path in files}

    session = _open(collection)
    _save(session)

    assert {path: path.stat().st_mtime_ns for path in files} == before
