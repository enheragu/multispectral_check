"""Characterization: dataset vs collection detection and the workspace scan counts.

A dataset's own labels/ folder (labels/lwir + labels/visible) must never make it look like
a collection. The persisted-suggestions layout adds labels/suggestions/<base>.yaml (one file
per image, no channel subfolders) and labels/autolabel_runs.yaml; neither may change how a
dataset is detected, listed or counted.

Pinned through the public entry points: Collection, workspace_inspector.scan_workspace,
WorkspaceManager.scan_workspace and DatasetSession.load.
"""
from pathlib import Path

import pytest
import yaml

from backend.dataset_layout import is_collection_dir
from backend.services.collection import Collection
from backend.services.workspace_inspector import invalidate_workspace_cache, scan_workspace
from viewer_harness import isolate_app_home, make_dataset


def _write_label(ds: Path, channel: str, base: str, count: int, source: str = "manual"):
    path = ds / "labels" / channel / f"{base}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({
        "image_file": f"{base}.png", "channel": channel,
        "annotations": [{"class_id": "1", "bbox": [0.5, 0.5, 0.1, 0.1], "source": source, "id": i + 1}
                        for i in range(count)],
    }), encoding="utf-8")


def _add_suggestions(ds: Path, base: str):
    folder = ds / "labels" / "suggestions"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{base}.yaml").write_text(yaml.safe_dump({
        "visible": {"run": "r1", "suggestions": [
            {"id": 1, "class_id": "1", "bbox": [0.2, 0.2, 0.1, 0.1], "score": 0.5, "status": "pending"},
            {"id": 2, "class_id": "1", "bbox": [0.6, 0.6, 0.1, 0.1], "score": 0.7, "status": "pending"},
        ]},
        "lwir": {"run": "r1", "suggestions": []},
    }), encoding="utf-8")
    (ds / "labels" / "autolabel_runs.yaml").write_text(yaml.safe_dump({"runs": {"r1": {"model": "x"}}}))


@pytest.fixture
def workspace(tmp_path):
    """ws/ds (standalone, labelled, with suggestions), ws/col/{a (labelled), b}."""
    ws = tmp_path / "ws"
    ds = make_dataset(ws / "ds", ["b1", "b2", "b3"])
    _write_label(ds, "visible", "b1", 2)
    _write_label(ds, "lwir", "b2", 1, "reviewed")
    _add_suggestions(ds, "b1")
    _add_suggestions(ds, "b3")
    (ds / ".image_labels.yaml").write_text(yaml.safe_dump({"marks": {
        "b1": {"reason": "blurry", "auto": True},
        "b3": {"reason": "user_marked", "auto": False},
    }}), encoding="utf-8")
    a = make_dataset(ws / "col" / "a", ["000001", "000002"])
    _write_label(a, "visible", "000001", 1)
    _add_suggestions(a, "000002")
    make_dataset(ws / "col" / "b", ["000001"])
    yield ws
    invalidate_workspace_cache(ws)


def test_labelled_dataset_with_suggestions_is_not_a_collection(workspace):
    ds = workspace / "ds"
    assert not is_collection_dir(ds)
    assert not is_collection_dir(ds / "labels")
    assert is_collection_dir(workspace / "col")


def test_collection_children_skip_labels_and_trash(workspace):
    col = workspace / "col"
    make_dataset(col / "night" / "c", ["000009"])        # nested child
    make_dataset(col / "to_delete" / "z", ["000001"])    # never a child
    collection = Collection(col)

    assert collection.discover_children()

    assert sorted(collection.child_dirs) == ["a", "b", "night/c"]
    assert collection.image_bases == ["a/000001", "a/000002", "b/000001", "night/c/000009"]
    assert collection.get_image_path("night/c/000009", "lwir") == col / "night" / "c" / "lwir" / "000009.png"


def test_scan_workspace_kinds_and_counts(workspace):
    entries = {info.name: info for info in scan_workspace(workspace)}

    assert set(entries) == {"ds", "col", "a", "b"}
    ds, col, a, b = entries["ds"], entries["col"], entries["a"], entries["b"]
    assert (ds.is_collection, ds.parent) == (False, None)
    assert (col.is_collection, col.parent) == (True, None)
    assert sorted(child.name for child in col.children) == ["a", "b"]
    assert (a.parent, b.parent) == ("col", "col")

    assert ds.stats.total_pairs == 3
    assert ds.labels_total == 3                     # suggestions are not labels
    assert (ds.stats.tagged_auto, ds.stats.tagged_manual) == (1, 1)
    assert (a.stats.total_pairs, a.labels_total) == (2, 1)
    assert (b.stats.total_pairs, b.labels_total) == (1, 0)
    assert (col.stats.total_pairs, col.labels_total) == (3, 1)


def test_workspace_manager_discovers_the_same_datasets(workspace, tmp_path, monkeypatch):
    isolate_app_home(tmp_path, monkeypatch)
    from backend.services.handler_registry import get_handler_registry
    from backend.services.workspace_manager import WorkspaceManager
    # The manager registers its handlers globally: keep them out of later tests.
    monkeypatch.setattr(get_handler_registry(), "_handlers", {})

    infos = {info.path.relative_to(workspace).as_posix(): info
             for info in WorkspaceManager(workspace).scan_workspace()}

    assert set(infos) == {"ds", "col", "col/a", "col/b"}
    assert not infos["ds"].is_collection and infos["ds"].parent is None
    assert infos["col"].is_collection
    assert infos["col/a"].parent == "col"
    assert infos["ds"].stats.total_pairs == 3
    assert infos["col"].stats.total_pairs == 3


def test_labelled_dataset_opens_as_a_dataset(workspace, tmp_path, monkeypatch):
    isolate_app_home(tmp_path, monkeypatch)
    from backend.services.dataset_session import DatasetSession

    session = DatasetSession()
    assert session.load(workspace / "ds")
    assert session.loaded_kind == "dataset"
    assert session.get_all_bases() == ["b1", "b2", "b3"]

    session = DatasetSession()
    assert session.load_collection(workspace / "col")
    assert session.loaded_kind == "collection"
    assert session.get_all_bases() == ["a/000001", "a/000002", "b/000001"]
