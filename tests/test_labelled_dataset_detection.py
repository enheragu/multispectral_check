"""A dataset's labels/ folder (labels/lwir, labels/visible) is not a child dataset.

A labelled dataset used to be taken for a collection when its kind was not cached yet:
it opened with no pair through _load_path (recent list, startup), and a collection logged
"Failed to load child labels".
"""
from pathlib import Path

import pytest

pytest.importorskip("PyQt6")

from viewer_harness import close_viewer, isolate_app_home, make_dataset, open_viewer, wait_for_workers  # noqa: E402


def _labelled_dataset(root: Path) -> Path:
    make_dataset(root, ["000001", "000002", "000003"])
    for channel in ("lwir", "visible"):
        (root / "labels" / channel).mkdir(parents=True)
    (root / "labels" / "visible" / "000001.yaml").write_text(
        "channel: visible\nannotations:\n- {class_id: '1', bbox: [0.5, 0.5, 0.2, 0.2], source: manual}\n",
        encoding="utf-8",
    )
    return root


def test_labelled_dataset_is_not_a_collection(tmp_path: Path) -> None:
    from backend.dataset_layout import is_collection_dir
    from backend.services.collection import Collection

    dataset = _labelled_dataset(tmp_path / "ds")
    assert not is_collection_dir(dataset)

    make_dataset(tmp_path / "coll" / "b", ["000001", "000002"])
    _labelled_dataset(tmp_path / "coll" / "a")
    collection = Collection(tmp_path / "coll")
    assert collection.discover_children()
    assert sorted(collection.child_dirs) == ["a", "b"]


def test_labelled_dataset_with_suggestions_is_not_a_collection(tmp_path: Path) -> None:
    """labels/suggestions/ (nested image subfolders, even stray channel folders) adds no child."""
    from backend.dataset_layout import classify_path, is_collection_dir, is_dataset_dir
    from backend.services.collection import Collection

    def add_suggestions(ds: Path) -> None:
        suggestions = ds / "labels" / "suggestions"
        (suggestions / "seq1").mkdir(parents=True)
        (suggestions / "000001.yaml").write_text("visible: {suggestions: []}\n", encoding="utf-8")
        (suggestions / "seq1" / "000002.yaml").write_text("lwir: {suggestions: []}\n", encoding="utf-8")
        for channel in ("lwir", "visible"):
            (suggestions / channel).mkdir()
        (ds / "labels" / "autolabel_runs.yaml").write_text("runs: {}\n", encoding="utf-8")

    dataset = _labelled_dataset(tmp_path / "ds")
    add_suggestions(dataset)
    assert not is_collection_dir(dataset)
    assert classify_path(dataset) == "dataset"
    assert not is_dataset_dir(dataset / "labels" / "suggestions")

    make_dataset(tmp_path / "coll" / "b", ["000001", "000002"])
    add_suggestions(_labelled_dataset(tmp_path / "coll" / "a"))
    collection = Collection(tmp_path / "coll")
    assert collection.discover_children()
    assert sorted(collection.child_dirs) == ["a", "b"]


def test_recents_record_a_labelled_dataset_as_itself(tmp_path: Path) -> None:
    """A labelled dataset is not a collection for the recents: a child records its collection."""
    from backend.services.cache_service import CacheService

    workspace = tmp_path / "ws"
    dataset = _labelled_dataset(workspace / "ds")
    child = _labelled_dataset(workspace / "coll" / "a")
    make_dataset(workspace / "coll" / "b", ["000001"])
    service = CacheService(app_cache=True)
    service.set_workspace_root(workspace)

    service.set_active_dataset(dataset)
    assert service.last_dataset() == str(dataset)

    service.set_active_dataset(child)
    assert service.last_dataset() == str(workspace / "coll")


def test_labelled_dataset_opens_with_an_empty_cache(tmp_path: Path, monkeypatch) -> None:
    isolate_app_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    dataset = _labelled_dataset(workspace / "ds")
    child = _labelled_dataset(workspace / "coll" / "a")
    make_dataset(workspace / "coll" / "b", ["000001", "000002"])
    viewer = open_viewer(monkeypatch, workspace)
    try:
        viewer._load_path(dataset)
        wait_for_workers()
        assert viewer.session.loaded_kind == "dataset"
        assert viewer.session.total_pairs() == 3
        assert viewer._collection_root_for(child) == workspace / "coll"
    finally:
        close_viewer(viewer)
