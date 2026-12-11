"""The global app cache (~/.config/multispectral_viewer/cache.yaml) holds only recents and preferences.

Older versions also kept every dataset's marks, calibration and overrides there, a
``dataset_kinds`` map that _load_path trusted over the filesystem, and the collection recents
(``recent_collections``, ``last_collection``) among the preferences. Loading such a cache keeps
the preferences, the recents order and any unknown top-level key, drops those dead keys, and
empties the dataset entries (their state lives in each dataset's own cache file). Only
CacheService.save() writes the file, on the UI thread: dataset cache flushes never do.
_load_path classifies the path on disk only.
"""
from pathlib import Path
from unittest.mock import ANY

import pytest
import yaml

pytest.importorskip("PyQt6")

import backend.utils.cache as cache_mod
import viewer_harness as vh
from backend.services.cache_service import CacheService
from backend.services.cache_writer import write_cache_payload
from backend.services.dataset_session import DatasetSession
from common.reasons import REASON_BLURRY

_PREFERENCES = {
    "align_mode": "max_overlap",
    "grid_mode": "detailed",
    "label_model": "gdino-base",
    "parallax_offset_h": 2.0,
    "show_labels": True,
    "workspace_dir": "/media/arvc/Datasets",
}


def _heavy_entry(base: str) -> dict:
    """A dataset entry as older versions wrote it into the global cache."""
    return {
        "archived": {},
        "calibration": {base: {"auto": True, "outlier": {"lwir": False, "visible": True, "stereo": False},
                               "results": {"lwir": True, "visible": True}}},
        "extrinsic_errors": {},
        "marks": {base: {"auto": True, "reason": "missing_pair"}, "seq/000002": {"auto": False, "reason": "blurry"}},
        "note": "old note",
        "overrides": ["seq/000003"],
        "sweep_flags": {"duplicates": True, "missing": True, "quality": False, "patterns": False},
        "total_pairs": 120,
    }


def _write_old_heavy_cache(recents: list) -> dict:
    raw = {
        "app_version": "0.10.1",
        "dataset_kinds": {str(recents[0]): "collection"},
        "datasets": {str(path): _heavy_entry("seq/000001") for path in recents},
        "generated_by": "Multispectral Dataset Viewer",
        "last_dataset": str(recents[-1]),
        "last_updated": 1779377865.26,
        "last_updated_str": "2026-05-21 17:37:45",
        "preferences": {**_PREFERENCES, "parallax_h": 6.4, "recent_collections": [str(recents[0])],
                        "last_collection": str(recents[0])},
        "unknown_tool_setting": {"keep": [1, 2]},
        "version": 1,
    }
    cache_mod.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_mod.CACHE_FILE.write_text(yaml.safe_dump(raw, sort_keys=False))
    return raw


def _read_cache_file() -> dict:
    return yaml.safe_load(cache_mod.CACHE_FILE.read_text())


def test_old_heavy_cache_keeps_preferences_unknown_keys_and_recents_order(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    recents = [vh.make_dataset(workspace / name, ["b1"]) for name in ("dsC", "dsA", "dsB")]
    old = _write_old_heavy_cache(recents)

    service = CacheService(app_cache=True)
    service.set_workspace_root(workspace)
    assert service.get_preferences() == _PREFERENCES
    assert service.last_dataset() == str(recents[-1])
    # Newest first, in the order the old file had them (not sorted by name, also once saved).
    assert service.recent_datasets() == [str(p) for p in reversed(recents)]

    service.set_preference("grid_mode", "simple")  # any preference change saves the cache
    saved = _read_cache_file()
    assert list(saved["datasets"]) == [str(p) for p in recents]
    assert all(entry == {} for entry in saved["datasets"].values())
    assert saved["preferences"] == {**_PREFERENCES, "grid_mode": "simple"}
    assert saved["last_dataset"] == str(recents[-1])
    assert saved["unknown_tool_setting"] == old["unknown_tool_setting"]
    assert "dataset_kinds" not in saved  # dead keys are dropped; preferences above lost theirs too
    assert "last_updated_str" not in saved and saved["last_updated"] != old["last_updated"]


def test_gui_session_records_recents_but_not_dataset_state(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    old_ds = vh.make_dataset(workspace / "old", ["b1"])
    ds = vh.make_dataset(workspace / "ds", ["b1", "b2"])
    _write_old_heavy_cache([old_ds])

    session = DatasetSession(app_cache=True)
    session.cache_service.set_workspace_root(workspace)
    assert session.load(ds)
    assert session.last_dataset() == str(ds)
    # Opening the dataset saved the recents (as empty entries) and the last dataset.
    saved = _read_cache_file()
    assert saved["datasets"] == {str(old_ds): {}, str(ds): {}}
    assert saved["last_dataset"] == str(ds)
    assert saved["preferences"] == _PREFERENCES

    session.state.set_mark_reason("b1", REASON_BLURRY, REASON_BLURRY)
    session.mark_cache_dirty()
    payload = session.snapshot_cache_payload()
    assert payload is not None
    assert payload.dataset_entry["marks"] == {"b1": {"reason": REASON_BLURRY, "auto": False, "provenance": ANY}}
    # A dataset flush writes the dataset cache only, never the global cache.
    before = cache_mod.CACHE_FILE.read_bytes(), cache_mod.CACHE_FILE.stat().st_mtime_ns
    write_cache_payload(payload)
    assert (cache_mod.CACHE_FILE.read_bytes(), cache_mod.CACHE_FILE.stat().st_mtime_ns) == before
    assert vh.saved_marks(ds) == {"b1": REASON_BLURRY}


def test_load_path_classifies_on_disk(tmp_path: Path, monkeypatch) -> None:
    """A stale kind left by an old cache does not decide how a path opens."""
    vh.isolate_app_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    dataset = vh.make_dataset(workspace / "ds", ["000001", "000002"])
    labelled = vh.make_dataset(workspace / "labelled", ["000001", "000002", "000003"])
    for channel in ("lwir", "visible"):
        (labelled / "labels" / channel).mkdir(parents=True)
    (labelled / "labels" / "visible" / "000001.yaml").write_text(
        "channel: visible\nannotations:\n- {class_id: '1', bbox: [0.5, 0.5, 0.2, 0.2]}\n", encoding="utf-8"
    )
    collection = workspace / "coll"
    vh.make_dataset(collection / "a", ["000001", "000002"])
    vh.make_dataset(collection / "b", ["000001"])
    _write_old_heavy_cache([dataset, labelled, collection])
    raw = _read_cache_file()
    raw["dataset_kinds"] = {str(dataset): "collection", str(labelled): "collection", str(collection): "dataset"}
    cache_mod.CACHE_FILE.write_text(yaml.safe_dump(raw, sort_keys=False))

    viewer = vh.open_viewer(monkeypatch, workspace)
    try:
        assert viewer._format_recent_label(dataset) == "Dataset: ds"
        assert viewer._format_recent_label(collection) == "Collection: coll"

        viewer._load_path(collection)
        vh.wait_for_workers()
        assert viewer.session.loaded_kind == "collection"
        assert viewer.session.total_pairs() == 3

        viewer._load_path(dataset)
        vh.wait_for_workers()
        assert viewer.session.loaded_kind == "dataset"
        assert viewer.session.total_pairs() == 2

        viewer._load_path(labelled)
        vh.wait_for_workers()
        assert viewer.session.loaded_kind == "dataset"
        assert viewer.session.total_pairs() == 3
    finally:
        vh.close_viewer(viewer)


@pytest.mark.parametrize("where", ["dataset_menu", "workspace_table"])
def test_a_reset_keeps_the_dataset_in_the_recents_in_their_order(tmp_path: Path, monkeypatch, where) -> None:
    """A reset dataset still exists: it stays in the recent datasets, where it was."""
    vh.isolate_app_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    reset = vh.prepare_dataset(vh.make_dataset(workspace / "dsA", ["a1", "a2"]), {"a1": REASON_BLURRY})
    other = vh.prepare_dataset(vh.make_dataset(workspace / "dsB", ["b1"]), {})
    viewer = vh.open_viewer(monkeypatch, workspace)
    try:
        viewer._load_dataset(reset)
        viewer._load_dataset(other)
        recents = viewer.session.cache_service.recent_datasets()
        assert recents == [str(other), str(reset)]
        vh.answer_text(monkeypatch, "dsA")
        import backend.services.cache_service as cache_service
        saved_recents = []  # the recents of each save of the app cache during the reset
        real_save = cache_service.save_cache
        monkeypatch.setattr(cache_service, "save_cache",
                            lambda cache: saved_recents.append(list(cache["datasets"])) or real_save(cache))

        if where == "dataset_menu":
            viewer._load_dataset(reset)
            recents = [str(reset), str(other)]
            viewer.dataset_actions.reset_dataset()
        else:
            panel = viewer.workspace_panel
            panel._selected_index = [info.path for info in panel._infos].index(reset)
            panel.reset_selected()
        vh.wait_for_workers()

        assert vh.saved_marks(reset) == {}  # it was reset
        assert all(str(reset) in saved for saved in saved_recents)  # not even for a moment
        assert viewer.session.cache_service.recent_datasets() == recents
        assert list(_read_cache_file()["datasets"]) == list(reversed(recents))
    finally:
        vh.close_viewer(viewer)
