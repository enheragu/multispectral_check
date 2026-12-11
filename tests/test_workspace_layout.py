"""One workspace enumeration and one scan: discover_workspace feeds
workspace_inspector.scan_workspace, the only workspace scan (workspace table, sweeps, export).

It lists the datasets with their parents, kinds and label totals, including datasets nested
deeper than one level and skipping reserved-name folders. The workspace table scans on the UI
thread, so it reads only the cached label totals (derive_labels=False) and derives the missing
ones in the background; both ways give the same rows.
"""
from pathlib import Path

import pytest
import yaml

from backend.dataset_layout import discover_workspace
from backend.services.workspace_inspector import (fill_labels_totals, invalidate_workspace_cache,
                                                  load_labels_total, scan_workspace)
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


def _pending(infos):
    return sorted(info.path for info in infos if info.labels_pending)


def _fill_pending(infos) -> None:
    """What the workspace panel's background job does with the totals its scan left pending."""
    fill_labels_totals(infos, {path: load_labels_total(path) for path in _pending(infos)})


def test_the_scan_with_cached_label_totals_lists_the_same_rows(workspace, tmp_path, monkeypatch):
    isolate_app_home(tmp_path, monkeypatch)

    # That this scan writes nothing into the datasets is pinned in test_dataset_lock.
    inspector_rows = _rows(scan_workspace(workspace), workspace)
    # GUI flow: the table's scan reads only cached totals; the workspace panel's background
    # job derives the uncached ones and fills them in.
    invalidate_workspace_cache(workspace)
    infos = scan_workspace(workspace, derive_labels=False)
    _fill_pending(infos)
    table_rows = _rows(infos, workspace)

    assert inspector_rows == {
        "ds": ("ds", None, False, 3, 2),
        "col": ("col", None, True, 1, 3),
        "col/a": ("a", "col", False, 1, 2),
        "col/b": ("b", "col", False, 0, 1),
        "deep": ("deep", None, True, 4, 3),
        "deep/night/c": ("c", "deep", False, 4, 3),
    }
    assert table_rows == inspector_rows
    assert not _pending(infos)


_EXPECTED_LABELS = {"ds": 3, "col": 1, "col/a": 1, "col/b": 0, "deep": 4, "deep/night/c": 4}


def _labels(infos, ws: Path):
    return {info.path.relative_to(ws).as_posix(): info.labels_total for info in infos}


def test_the_table_scan_reads_only_cached_label_totals(workspace, tmp_path, monkeypatch):
    """The workspace table scans on the UI thread: it never derives a missing label summary itself."""
    isolate_app_home(tmp_path, monkeypatch)
    summary_cache = get_config().labels_summary_cache_filename

    infos = scan_workspace(workspace, derive_labels=False)

    assert not list(workspace.rglob(summary_cache))
    assert set(_labels(infos, workspace).values()) == {0}
    leaves = [workspace / p for p in ("col/a", "col/b", "deep/night/c", "ds")]
    assert _pending(infos) == leaves

    _fill_pending(infos)
    assert _labels(infos, workspace) == _EXPECTED_LABELS

    # The derivation wrote the caches of the labelled datasets: the next scan reads them.
    infos = scan_workspace(workspace, derive_labels=False)
    assert _labels(infos, workspace) == _EXPECTED_LABELS
    assert _pending(infos) == [workspace / "col" / "b"]  # no labels, no cache


def test_the_workspace_panel_registers_one_handler_per_folder_and_shows_the_reserved_names(
        workspace, tmp_path, monkeypatch):
    isolate_app_home(tmp_path, monkeypatch)
    from PyQt6.QtWidgets import QWidget
    from backend.services.handler_registry import get_handler_registry
    from frontend.widgets.workspace_dialog import WorkspacePanel
    from viewer_harness import wait_for_workers, wait_until
    registry = get_handler_registry()
    monkeypatch.setattr(registry, "_handlers", {})
    opened = registry.get_or_create(workspace / "ds")  # the viewer's, from opening "ds"

    parent = QWidget()  # keep a reference: the panel is deleted with an unreferenced parent
    panel = WorkspacePanel(parent, workspace, autoload=False)
    try:
        panel._refresh()
        wait_until(lambda: bool(panel._infos))
        wait_for_workers()

        assert sorted(registry._handlers) == sorted(info.path for info in panel._infos)
        assert registry.get(workspace / "ds") is opened
        assert "'calibration'" in panel._reserved_banner_label.text()
    finally:
        panel.cancel_all()


def test_a_workspace_that_cannot_be_read_says_so_and_a_later_refresh_shows_it(workspace, tmp_path, monkeypatch):
    """A scan that fails (a disk unplugged) shows why and keeps no dataset of the earlier scan
    behind its rows; once the workspace can be read again, the next refresh lists it."""
    isolate_app_home(tmp_path, monkeypatch)
    from PyQt6.QtWidgets import QWidget
    from backend.services.handler_registry import get_handler_registry
    from frontend.widgets import workspace_dialog
    from frontend.widgets.workspace_dialog import WorkspacePanel
    from viewer_harness import wait_for_workers, wait_until
    monkeypatch.setattr(get_handler_registry(), "_handlers", {})
    readable_scan = workspace_dialog.scan_workspace

    def _unplugged(*args, **kwargs):
        raise OSError(5, "Input/output error")

    parent = QWidget()  # keep a reference: the panel is deleted with an unreferenced parent
    panel = WorkspacePanel(parent, workspace, autoload=False)
    try:
        panel._refresh()
        wait_until(lambda: bool(panel._infos))
        wait_for_workers()

        monkeypatch.setattr(workspace_dialog, "scan_workspace", _unplugged)
        panel._refresh()
        wait_until(lambda: panel.table.item(0, 0).text().startswith("Could not read the workspace"))

        assert panel._infos == [] and panel._row_to_info_index == {}
        assert not panel.open_button.isEnabled()

        monkeypatch.setattr(workspace_dialog, "scan_workspace", readable_scan)
        panel._refresh()
        wait_until(lambda: bool(panel._infos))
        assert any(info.path == workspace / "ds" for info in panel._infos)
    finally:
        panel.cancel_all()


def test_workspace_panel_fills_label_totals_in_the_background(workspace, tmp_path, monkeypatch):
    isolate_app_home(tmp_path, monkeypatch)
    from PyQt6.QtWidgets import QWidget
    from backend.services.handler_registry import get_handler_registry
    from frontend.widgets.workspace_dialog import LABELS_COLUMN, WorkspacePanel
    from viewer_harness import wait_for_workers, wait_until
    monkeypatch.setattr(get_handler_registry(), "_handlers", {})  # the panel's scan registers handlers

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
