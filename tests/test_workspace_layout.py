"""One workspace enumeration: discover_workspace feeds both workspace scanners.

workspace_inspector.scan_workspace (workspace table cache, sweeps, export) and
WorkspaceManager.scan_workspace (workspace dialog) must list the same datasets with the same
parents, kinds and label totals, including datasets nested deeper than one level and
skipping reserved-name folders. WorkspaceManager runs on the UI thread, so it reads only the
cached label totals; the workspace panel derives the missing ones in the background.
"""
from pathlib import Path

import pytest
import yaml

from backend.dataset_layout import discover_workspace
from backend.services.workspace_inspector import invalidate_workspace_cache, scan_workspace
from config import get_config
from viewer_harness import isolate_app_home, make_dataset


def _write_label(ds: Path, channel: str, base: str, count: int) -> None:
    path = ds / "labels" / channel / f"{base}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({
        "image_file": f"{base}.png", "channel": channel,
        "annotations": [{"class_id": "1", "bbox": [0.5, 0.5, 0.1, 0.1], "source": "manual", "id": i + 1}
                        for i in range(count)],
    }), encoding="utf-8")


@pytest.fixture
def workspace(tmp_path):
    """ws/ds (standalone, labelled), ws/col/{a, b} (flat), ws/deep/night/c (depth 2, labelled),
    ws/calibration/set1 (reserved name), ws/to_delete/old (system folder)."""
    ws = tmp_path / "ws"
    ds = make_dataset(ws / "ds", ["b1", "b2"])
    _write_label(ds, "visible", "b1", 2)
    _write_label(ds, "lwir", "b2", 1)
    a = make_dataset(ws / "col" / "a", ["000001", "000002"])
    _write_label(a, "visible", "000001", 1)
    make_dataset(ws / "col" / "b", ["000001"])
    c = make_dataset(ws / "deep" / "night" / "c", ["000001", "000002", "000003"])
    _write_label(c, "lwir", "000003", 4)
    make_dataset(ws / "calibration" / "set1", ["000001"])
    make_dataset(ws / "to_delete" / "old", ["000001"])
    yield ws
    invalidate_workspace_cache(ws)


def _rows(infos, ws: Path):
    return {info.path.relative_to(ws).as_posix():
            (info.name, info.parent, info.is_collection, info.labels_total, info.stats.total_pairs)
            for info in infos}


def test_discover_workspace_groups_top_level_folders(workspace):
    layout = discover_workspace(workspace)

    assert layout.standalone == [workspace / "ds"]
    assert layout.collections == {
        "col": [workspace / "col" / "a", workspace / "col" / "b"],
        "deep": [workspace / "deep" / "night" / "c"],
    }
    assert layout.skipped_reserved == ["calibration"]     # system folders are not listed
    assert layout.dataset_dirs() == [workspace / "col" / "a", workspace / "col" / "b",
                                     workspace / "deep" / "night" / "c", workspace / "ds"]


def test_top_level_dataset_with_children_is_a_collection(tmp_path):
    ws = tmp_path / "ws"
    make_dataset(ws / "parent", ["000001"])
    make_dataset(ws / "parent" / "child", ["000001"])

    layout = discover_workspace(ws)

    assert layout.standalone == []
    assert layout.collections == {"parent": [ws / "parent" / "child"]}


def test_both_scanners_list_the_same_rows(workspace, tmp_path, monkeypatch):
    isolate_app_home(tmp_path, monkeypatch)
    from backend.services.handler_registry import get_handler_registry
    from backend.services.workspace_manager import WorkspaceManager
    # The manager registers its handlers globally: keep them out of later tests.
    from backend.services.workspace_inspector import load_labels_total
    monkeypatch.setattr(get_handler_registry(), "_handlers", {})

    # That this scan writes nothing into the datasets is pinned in test_dataset_lock.
    inspector_rows = _rows(scan_workspace(workspace), workspace)
    # GUI flow: the manager reads only cached totals; the workspace panel's background
    # job derives the uncached ones and fills them in.
    manager = WorkspaceManager(workspace)
    infos = manager.scan_workspace()
    manager.fill_labels_totals(infos, {path: load_labels_total(path) for path in manager.uncached_labels_totals})
    manager_rows = _rows(infos, workspace)

    assert inspector_rows == {
        "ds": ("ds", None, False, 3, 2),
        "col": ("col", None, True, 1, 3),
        "col/a": ("a", "col", False, 1, 2),
        "col/b": ("b", "col", False, 0, 1),
        "deep": ("deep", None, True, 4, 3),
        "deep/night/c": ("c", "deep", False, 4, 3),
    }
    assert manager_rows == inspector_rows
    assert manager.skipped_reserved == ["calibration"]


_EXPECTED_LABELS = {"ds": 3, "col": 1, "col/a": 1, "col/b": 0, "deep": 4, "deep/night/c": 4}


def _labels(infos, ws: Path):
    return {info.path.relative_to(ws).as_posix(): info.labels_total for info in infos}


def test_manager_scan_reads_only_cached_label_totals(workspace, tmp_path, monkeypatch):
    """The manager scans on the UI thread: it never derives a missing label summary itself."""
    isolate_app_home(tmp_path, monkeypatch)
    from backend.services.handler_registry import get_handler_registry
    from backend.services.workspace_inspector import load_labels_total
    from backend.services.workspace_manager import WorkspaceManager
    monkeypatch.setattr(get_handler_registry(), "_handlers", {})
    summary_cache = get_config().labels_summary_cache_filename

    manager = WorkspaceManager(workspace)
    infos = manager.scan_workspace()

    assert not list(workspace.rglob(summary_cache))
    assert set(_labels(infos, workspace).values()) == {0}
    leaves = [workspace / p for p in ("col/a", "col/b", "deep/night/c", "ds")]
    assert sorted(manager.uncached_labels_totals) == leaves

    manager.fill_labels_totals(infos, {path: load_labels_total(path) for path in manager.uncached_labels_totals})
    assert _labels(infos, workspace) == _EXPECTED_LABELS

    # The derivation wrote the caches of the labelled datasets: the next scan reads them.
    infos = manager.scan_workspace()
    assert _labels(infos, workspace) == _EXPECTED_LABELS
    assert manager.uncached_labels_totals == [workspace / "col" / "b"]  # no labels, no cache


def test_workspace_panel_fills_label_totals_in_the_background(workspace, tmp_path, monkeypatch):
    isolate_app_home(tmp_path, monkeypatch)
    from PyQt6.QtWidgets import QWidget
    from backend.services.handler_registry import get_handler_registry
    from frontend.widgets.workspace_dialog import LABELS_COLUMN, WorkspacePanel
    from viewer_harness import wait_for_workers, wait_until
    monkeypatch.setattr(get_handler_registry(), "_handlers", {})

    parent = QWidget()  # keep a reference: the panel is deleted with an unreferenced parent
    panel = WorkspacePanel(parent, workspace, autoload=False)
    try:
        panel._refresh()
        wait_until(lambda: _labels(panel._infos, workspace) == _EXPECTED_LABELS)
        wait_for_workers()
        assert not panel._labels_workers

        column = {panel.table.item(row, 0).text().strip(): panel.table.item(row, LABELS_COLUMN).text().strip()
                  for row in range(panel.table.rowCount())}
        assert column == {"Workspace total": "8", "ds": "3", "col": "1", "↳ a": "1", "↳ b": "–",
                          "deep": "4", "↳ c": "4"}
    finally:
        panel.cancel_all()


@pytest.mark.parametrize("relative", ["labels/suggestions/x.yaml", "labels/autolabel_runs.yaml",
                                      "calibration/x.yaml"])
def test_workspace_signature_tracks_suggestions_runs_and_corner_files(tmp_path, relative):
    """A CLI autolabel or chessboard run writes only these files: the workspace table must
    see the change instead of serving its cached row."""
    import os
    from backend.services.workspace_inspector import _workspace_signature
    from common.yaml_utils import save_yaml

    ws = tmp_path / "ws"
    ds = make_dataset(ws / "ds", ["000001"])
    target = ds / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.name == "autolabel_runs.yaml":
        save_yaml(target, {"runs": {}})
    # Age every path so a write now is the newest mtime in the dataset.
    old = 1_000_000_000.0
    for path in [ds, *ds.rglob("*")]:
        os.utime(path, (old, old))
    layout = discover_workspace(ws)
    before = _workspace_signature(layout)
    assert before == old

    # Written in place, not through save_yaml's rename: rewriting the existing run log then
    # changes only the file's own mtime, so the case checks its explicit signature entry.
    target.write_text(yaml.safe_dump({"x": 1}), encoding="utf-8")

    assert _workspace_signature(layout) > before
