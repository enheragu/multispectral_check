"""Dataset-file round trip keeps fields this version does not know.

Opening and saving a dataset (or editing its note in the workspace) must not erase extra keys
on marks or calibration entries (provenance, fields written by a newer version) nor unknown
top-level keys. Derived and runtime keys are never written, and the file metadata is
regenerated on each save.
"""
from pathlib import Path

import pytest
import yaml

from backend.services.calibration.calibration_entries import ORIGIN_CHESSBOARD
from backend.services.workspace_inspector import save_dataset_note
from common.provenance import parse_iso
from config import get_config
from viewer_harness import isolate_app_home, make_dataset

PROVENANCE = {"source": "sweep:blur", "at": "2026-11-30T10:00:00+00:00"}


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
    payload = session.snapshot_cache_payload()
    assert payload is not None
    write_cache_payload(payload)


@pytest.fixture
def dataset(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["b1", "b2", "b3"])
    _write_cache(ds, {
        "marks": {
            "b1": {"reason": "blurry", "auto": True, "provenance": PROVENANCE, "foo": 7},
            "b2": {"reason": None, "auto": False},
        },
        "calibration": {
            "b3": {"auto": True, "outlier": {"lwir": False, "visible": True, "stereo": False},
                   "results": {"lwir": True, "visible": True},
                   "provenance": PROVENANCE, "board": "A3"},
        },
        "future_section": {"x": [1, 2]},
        "note": "before",
        # Derived / runtime / obsolete keys and stale file metadata.
        "reason_counts": {"blurry": 99},
        "total_pairs": 1234,
        "workspace_sig": 1.5,
        "signatures": {"b1": {"lwir": "00ff"}},
        "_detection_bins": {"x": 1},
        "last_updated": 1.0,
        "last_updated_str": "2000-01-01 00:00:00",  # written by earlier versions
        "app_version": "0.0.1",
        "generated_by": "old",
    })
    return ds


def _assert_extras_kept(on_disk: dict) -> None:
    assert on_disk["marks"]["b1"] == {"reason": "blurry", "auto": True, "provenance": PROVENANCE, "foo": 7}
    assert on_disk["calibration"]["b3"]["provenance"] == PROVENANCE
    assert on_disk["calibration"]["b3"]["board"] == "A3"
    assert on_disk["calibration"]["b3"]["outlier"] == {"lwir": False, "visible": True, "stereo": False}
    assert on_disk["future_section"] == {"x": [1, 2]}


def _assert_runtime_keys_dropped_and_metadata_fresh(on_disk: dict) -> None:
    for key in ("reason_counts", "total_pairs", "workspace_sig", "signatures", "_detection_bins",
                "extrinsic_errors", "reproj_errors", "last_updated_str"):
        assert key not in on_disk
    assert parse_iso(on_disk["last_updated"]) is not None  # a fresh tz-aware ISO time
    assert on_disk["app_version"] != "0.0.1"
    assert on_disk["generated_by"] != "old"


def test_session_load_save_reload_keeps_unknown_fields(dataset, home):
    session = _open(dataset)
    assert "b2" not in session.state.cache_data["marks"]  # null reason: skipped, not "None"
    _save(session)

    on_disk = _read_cache(dataset)
    _assert_extras_kept(on_disk)
    _assert_runtime_keys_dropped_and_metadata_fresh(on_disk)
    assert set(on_disk["marks"]) == {"b1"}

    reloaded = _open(dataset)
    assert reloaded.state.cache_data["marks"]["b1"]["provenance"] == PROVENANCE
    assert reloaded.state.cache_data["calibration"]["b3"]["board"] == "A3"
    _save(reloaded)
    _assert_extras_kept(_read_cache(dataset))


def test_save_dataset_note_keeps_unknown_fields(dataset):
    save_dataset_note(dataset, "  after  ")

    on_disk = _read_cache(dataset)
    assert on_disk["note"] == "after"
    _assert_extras_kept(on_disk)
    _assert_runtime_keys_dropped_and_metadata_fresh(on_disk)
    assert set(on_disk["marks"]) == {"b1"}


def test_runtime_calibration_keys_are_not_saved(tmp_path, home):
    ds = make_dataset(tmp_path / "ds", ["b1"])
    session = _open(ds)
    session.state.set_calibration_candidate("b1", True, origin=ORIGIN_CHESSBOARD)
    entry = session.state.cache_data["calibration"]["b1"]
    entry["corners"] = {"lwir": [[1.0, 2.0]], "visible": None}
    entry["_scratch"] = 1
    entry["provenance"] = PROVENANCE
    _save(session)

    saved = _read_cache(ds)["calibration"]["b1"]
    assert "corners" not in saved and "_scratch" not in saved
    assert saved["provenance"] == PROVENANCE
    assert saved["auto"] is True


def test_the_empty_entry_has_the_shape_of_a_loaded_one():
    """One schema: the entry of a dataset without a cache file has the sections, the types (the
    overrides a set) and the sweep flags of a loaded entry, and the viewer's empty state holds
    the same persisted sections."""
    from backend.services.cache_service import load_dataset_cache_file
    from backend.services.viewer_state import ViewerState
    from backend.utils.cache import normalize_dataset_entry, serialize_dataset_entry

    empty, _ = load_dataset_cache_file(Path("/nonexistent") / get_config().dataset_cache_filename)
    loaded = normalize_dataset_entry(yaml.safe_load(yaml.safe_dump(serialize_dataset_entry(empty))))

    assert empty == loaded
    assert empty["overrides"] == set()
    assert empty["sweep_flags"] == {"duplicates": False, "missing": False, "quality": False, "patterns": False}
    state = ViewerState().cache_data
    assert {key: value for key, value in state.items() if key in empty} == empty
