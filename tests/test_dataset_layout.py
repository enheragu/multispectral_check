"""dataset_layout: the one set of dataset/collection predicates and reserved folder names."""
import os
from pathlib import Path

import pytest

from backend.dataset_layout import (MANAGED_SUBDIRS, RESERVED_CONTENT_NAMES, SYSTEM_DIR_NAMES,
                                    classify_path, has_channel_dir, is_collection_dir,
                                    is_dataset_dir, is_reserved_dataset_dir, is_reserved_dir_name,
                                    is_system_dir_name, iter_dataset_dirs)


def _dataset(path: Path, bases=("000001",)) -> Path:
    for channel in ("lwir", "visible"):
        (path / channel).mkdir(parents=True, exist_ok=True)
        for base in bases:
            (path / channel / f"{base}.png").write_bytes(b"png")
    return path


def _labelled(path: Path) -> Path:
    _dataset(path)
    for channel in ("lwir", "visible"):
        (path / "labels" / channel).mkdir(parents=True)
        (path / "labels" / channel / "000001.yaml").write_text("annotations: []\n", encoding="utf-8")
    suggestions = path / "labels" / "suggestions"
    for channel in ("lwir", "visible"):
        (suggestions / channel).mkdir(parents=True)
    (suggestions / "000001.yaml").write_text("visible: {suggestions: []}\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("name", ["labels", "LABELS", "Suggestions", "calibration_corners",
                                  "to_delete", ".git", "__pycache__", "Trash", ".trash"])
def test_reserved_and_system_names_case_insensitive(tmp_path: Path, name: str) -> None:
    assert is_reserved_dir_name(name)
    assert not is_dataset_dir(_dataset(tmp_path / name))


def test_name_sets() -> None:
    assert "suggestions" in RESERVED_CONTENT_NAMES
    assert {".git", "__pycache__", "to_delete"} <= SYSTEM_DIR_NAMES
    assert {"lwir", "visible", "labels"} <= MANAGED_SUBDIRS
    assert not is_reserved_dir_name("night_01")


def test_dataset_needs_both_channels(tmp_path: Path) -> None:
    half = tmp_path / "half"
    (half / "lwir").mkdir(parents=True)
    assert has_channel_dir(half)
    assert not is_dataset_dir(half)
    assert classify_path(half) is None
    assert not has_channel_dir(tmp_path / "missing")
    assert classify_path(tmp_path / "missing") is None


def test_labelled_dataset_with_suggestions_is_a_dataset_not_a_collection(tmp_path: Path) -> None:
    ds = _labelled(tmp_path / "ds")
    assert is_dataset_dir(ds)
    assert not is_collection_dir(ds)
    assert iter_dataset_dirs(ds) == []
    assert classify_path(ds) == "dataset"


def test_depth_two_collection(tmp_path: Path) -> None:
    col = tmp_path / "col"
    a = _dataset(col / "night" / "a")
    b = _labelled(col / "day" / "b")
    _dataset(col / "to_delete" / "z")
    _dataset(col / ".git" / "y")
    _dataset(col / "results" / "x")
    assert iter_dataset_dirs(col) == [b, a]
    assert is_collection_dir(col)
    assert classify_path(col) == "collection"
    assert classify_path(col / "night") == "collection"


def test_dataset_with_children_classifies_as_collection(tmp_path: Path) -> None:
    parent = _labelled(tmp_path / "parent")
    child = _dataset(parent / "seq1")
    assert is_dataset_dir(parent)
    assert iter_dataset_dirs(parent) == [child]
    assert classify_path(parent) == "collection"
    # One rule everywhere: a dataset with child datasets is a collection, never listed itself.
    assert iter_dataset_dirs(tmp_path) == [child]
    deeper = _dataset(child / "part2")
    assert iter_dataset_dirs(tmp_path) == [deeper]
    assert iter_dataset_dirs(parent) == [deeper]
    assert classify_path(child) == "collection"


def test_walk_never_lists_a_datasets_channel_folders(tmp_path: Path, monkeypatch) -> None:
    col = tmp_path / "col"
    _labelled(col / "a")
    _dataset(col / "b", bases=[f"{i:06d}" for i in range(20)])
    listed = []
    original = os.scandir

    def counting_scandir(path):
        listed.append(Path(path))
        return original(path)

    monkeypatch.setattr(os, "scandir", counting_scandir)
    assert len(iter_dataset_dirs(col)) == 2
    assert classify_path(col / "a") == "dataset"
    assert listed
    assert not [p for p in listed if p.name in MANAGED_SUBDIRS], listed


def test_symlink_loop_terminates(tmp_path: Path) -> None:
    col = tmp_path / "col"
    a = _dataset(col / "a")
    (col / "a" / "loop").symlink_to(col, target_is_directory=True)
    (col / "self").symlink_to(col, target_is_directory=True)
    assert iter_dataset_dirs(col) == [a]
    assert is_collection_dir(col)


def test_symlinked_child_dataset_is_found(tmp_path: Path) -> None:
    elsewhere = _dataset(tmp_path / "storage" / "real_ds")
    col = tmp_path / "col"
    col.mkdir()
    (col / "linked").symlink_to(elsewhere, target_is_directory=True)
    assert iter_dataset_dirs(col) == [col / "linked"]
    assert classify_path(col) == "collection"


def test_empty_folder_cleanup_skips_reserved_names(tmp_path: Path) -> None:
    pytest.importorskip("PyQt6")
    from backend.services.workspace_inspector import find_removable_dataset_dirs

    empty = tmp_path / "empty"
    for root in (empty, tmp_path / "results" / "empty", tmp_path / "labels"):
        for channel in ("lwir", "visible"):
            (root / channel).mkdir(parents=True)
    assert [item.path for item in find_removable_dataset_dirs(tmp_path)] == [empty]


def test_system_names_are_a_subset_of_reserved_names() -> None:
    assert is_system_dir_name("Trash") and is_system_dir_name(".git")
    assert not is_system_dir_name("labels") and is_reserved_dir_name("labels")


def test_reserved_name_with_channels_is_reported_but_not_a_dataset(tmp_path: Path) -> None:
    folder = _dataset(tmp_path / "Results")
    assert not is_dataset_dir(folder)
    assert classify_path(folder) is None
    assert is_reserved_dataset_dir(folder)
    assert not is_reserved_dataset_dir(_dataset(tmp_path / "run1"))
