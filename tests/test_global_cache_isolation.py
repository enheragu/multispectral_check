"""Workspace operations never touch the global app cache (~/.config/.../cache.yaml).

Only the GUI's own session reads and writes recents, last dataset and preferences. The sessions
that workspace operations open per dataset are headless: they write the dataset caches only, so
they neither change 'last opened dataset' and the recents nor rewrite the global cache from
worker threads.
"""
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

pytest.importorskip("PyQt6")

import backend.services.cache_service as cache_service_mod
import backend.utils.cache as cache_mod
import viewer_harness as vh
from backend.services.cache_service import CacheService
from backend.services.cache_writer import write_cache_payload
from backend.services.dataset_session import DatasetSession
from common.provenance import sweep_origin
from common.reasons import REASON_BLURRY, REASON_MISSING_PAIR


def _global_cache_view(raw: dict = None) -> dict:
    """What the user sees of the global cache (``raw``, else cache.yaml): last dataset, recents
    order and preferences."""
    if raw is None:
        raw = yaml.safe_load(cache_mod.CACHE_FILE.read_text())
    return {
        "last_dataset": raw.get("last_dataset"),
        "recents": list((raw.get("datasets") or {}).keys()),
        "preferences": raw.get("preferences"),
    }


def _file_state(path: Path) -> tuple:
    return path.read_bytes(), path.stat().st_mtime_ns


def _record_global_saves(monkeypatch) -> list:
    """Record a copy of every global cache saved (CacheService.save() is its only writer)."""
    saves = []
    real_save = cache_mod.save_cache

    def _save(cache):
        saves.append(deepcopy(cache))
        real_save(cache)

    monkeypatch.setattr(cache_service_mod, "save_cache", _save)
    return saves


def test_headless_session_never_reads_or_writes_the_global_cache(tmp_path: Path) -> None:
    ds = vh.make_dataset(tmp_path / "ws" / "ds", ["b1", "b2"])
    gui = CacheService(app_cache=True)
    gui.set_workspace_root(tmp_path / "ws")
    gui.set_preference("filter_mode", "all")
    gui.set_active_dataset(ds)
    gui.save()
    assert gui.last_dataset() == str(ds)
    seeded = _file_state(cache_mod.CACHE_FILE)

    session = DatasetSession()
    assert session.load(ds)
    # It did not read the seeded global cache...
    assert session.last_dataset() is None
    assert session.cache_service.get_preference("filter_mode") is None
    session.state.set_mark_reason("b1", REASON_BLURRY, REASON_BLURRY, origin=sweep_origin("quality"))
    session.mark_cache_dirty()
    payload = session.snapshot_cache_payload()
    assert payload is not None
    write_cache_payload(payload)

    # ...and wrote only its dataset cache.
    assert _file_state(cache_mod.CACHE_FILE) == seeded
    assert vh.saved_marks(ds) == {"b1": REASON_BLURRY}


def test_workspace_operations_leave_the_global_cache_unchanged(tmp_path: Path, monkeypatch) -> None:
    vh.isolate_app_home(tmp_path, monkeypatch)  # open_viewer needs the QApplication it creates
    workspace = tmp_path / "ws"
    ds_x = vh.make_dataset(workspace / "dsX", ["x1", "x2"])
    ds_a = vh.make_dataset(workspace / "dsA", ["a1", "a2", "a3"])
    ds_b = vh.make_dataset(workspace / "col" / "dsB", ["b1", "b2"])
    (ds_b / "lwir" / "b2.png").unlink()  # a missing pair for the sweep to mark
    vh.prepare_dataset(ds_x, {})
    vh.prepare_dataset(ds_a, {"a1": REASON_BLURRY})

    viewer = vh.open_viewer(monkeypatch, workspace)
    try:
        viewer._load_dataset(ds_x)
        viewer.session.cache_service.set_preference("filter_mode", "all")
        viewer.session.mark_cache_dirty()
        viewer._flush_cache(wait=True)
        vh.wait_for_workers()
        before = _global_cache_view()
        assert before["last_dataset"] == str(ds_x)
        saves = _record_global_saves(monkeypatch)

        def assert_untouched(after: str) -> None:
            # Checked right after each operation, with no GUI flush in between. The GUI may save
            # its own cache (the operations flush it first), but every save must still hold what
            # the GUI opened: a session that recorded its dataset would show up here.
            assert _global_cache_view() == before, f"file after {after}"
            assert [_global_cache_view(saved) for saved in saves] == [before] * len(saves), \
                f"a save after {after} changed the global cache"

        viewer._run_workspace_delete_by_reason(REASON_BLURRY, "blurry")
        vh.wait_for_workers()
        assert_untouched("delete-by-reason")
        assert not (ds_a / "lwir" / "a1.png").exists()

        viewer._run_workspace_restore_by_reason(REASON_BLURRY, "blurry")
        vh.wait_for_workers()
        assert_untouched("restore-by-reason")
        assert (ds_a / "lwir" / "a1.png").exists()
        assert vh.saved_marks(ds_a) == {"a1": REASON_BLURRY}

        viewer._run_workspace_untag_by_reason(REASON_BLURRY, "blurry")
        vh.wait_for_workers()
        assert_untouched("untag-by-reason")
        assert vh.saved_marks(ds_a) == {}

        panel = viewer.workspace_panel
        panel._start_sweep(
            run_missing=True, run_duplicates=False, run_quality=False,
            run_patterns=False, delete_marked=False, restore_all=False,
        )
        vh.wait_for_workers()
        assert_untouched("sweep")
        assert vh.saved_marks(ds_b).get("b2") == REASON_MISSING_PAIR

        # A reset drops the tags (the missing pair is found again on load).
        vh.prepare_dataset(ds_b, {"b1": REASON_BLURRY})
        panel._selected_index = [info.path for info in panel._infos].index(ds_b)
        vh.answer_text(monkeypatch, "dsB")
        panel._reset_selected_dataset()
        vh.wait_for_workers()
        assert_untouched("dataset reset")
        assert "b1" not in vh.saved_marks(ds_b)

        vh.prepare_dataset(ds_a, {"a2": REASON_BLURRY})
        panel._start_reset()
        vh.wait_for_workers()
        assert_untouched("workspace reset")
        assert vh.saved_marks(ds_a) == {}
    finally:
        vh.close_viewer(viewer)
