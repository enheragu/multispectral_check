"""'Clear empty dataset folders' deletes folders permanently, so it only offers a dataset folder
when deleting it loses nothing: everything in it is the app's (empty folders and cache files
that are rebuilt on open). A dataset whose pairs are all in the trash (to_delete/), a folder
with child datasets, images of any format, labels, corners, a note or any other file stays."""
from pathlib import Path

import pytest
import yaml

pytest.importorskip("PyQt6")

from backend.services.workspace_inspector import find_removable_dataset_dirs, removable_dataset_contents


def _find_empty(root: Path):
    return [item.path for item in find_removable_dataset_dirs(root)]


def _dataset(root: Path, name: str) -> Path:
    ds = root / name
    (ds / "lwir").mkdir(parents=True)
    (ds / "visible").mkdir(parents=True)
    return ds


def test_dataset_with_only_trashed_images_is_not_empty(tmp_path: Path):
    really_empty = _dataset(tmp_path, "empty")
    trashed = _dataset(tmp_path, "all_in_trash")
    (trashed / "to_delete" / "duplicate" / "lwir").mkdir(parents=True)
    (trashed / "to_delete" / "duplicate" / "lwir" / "0001.png").write_bytes(b"png")
    with_images = _dataset(tmp_path, "with_images")
    (with_images / "lwir" / "0001.png").write_bytes(b"png")
    (with_images / "visible" / "0001.png").write_bytes(b"png")

    assert _find_empty(tmp_path) == [really_empty]


def test_a_folder_with_child_datasets_is_kept_and_its_empty_children_offered(tmp_path: Path):
    col = _dataset(tmp_path, "col")  # lwir/ and visible/ left empty: the images went to its children
    full = _dataset(col, "seq1")
    (full / "lwir" / "b1.png").write_bytes(b"png")
    empty_child = _dataset(col, "seq2")
    nested_empty = _dataset(tmp_path / "other" / "sub", "deep")  # an empty dataset two levels down
    (tmp_path / "other" / "sub" / "lwir").mkdir()  # makes "sub" a dataset folder with a child

    assert _find_empty(tmp_path) == [empty_child, nested_empty]


@pytest.mark.parametrize("name", ["b1.tif", "b1.tiff", "b1.bmp", "b1.JPG", "b1.yaml", "notes.txt", ".DS_Store"])
def test_any_file_in_a_channel_folder_keeps_it(tmp_path: Path, name: str):
    ds = _dataset(tmp_path, "ds")
    (ds / "visible" / "sub").mkdir()
    (ds / "visible" / "sub" / name).write_bytes(b"data")

    assert _find_empty(tmp_path) == []


@pytest.mark.parametrize("relative", [
    "labels/lwir/b1.yaml",
    "labels/suggestions/b1.yaml",
    "calibration/b1.yaml",
    "to_delete/reasons/b1.yaml",
    "to_delete/lidar/b1.bin",
    "lidar/b1.bin",
    "calibration_intrinsic.yaml",
    "calibration_extrinsic.yaml",
    ".stereo_alignment.yaml",
    ".image_labels.yaml.conflict-20261210-120000",
    "README.txt",
])
def test_data_with_content_keeps_the_folder(tmp_path: Path, relative: str):
    ds = _dataset(tmp_path, "ds")
    target = ds / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("content")

    assert _find_empty(tmp_path) == []


def test_empty_folders_and_app_caches_are_offered_and_listed(tmp_path: Path):
    ds = _dataset(tmp_path, "ds")
    for empty in ("labels/lwir", "calibration", "to_delete/lwir/seq1", "lidar"):
        (ds / empty).mkdir(parents=True)
    for cache in (".summary_cache.yaml", ".labels_summary_cache.yaml", ".calibration_errors_cached.yaml",
                  ".calibration_report_cache.yaml", ".dataset.lock"):
        (ds / cache).write_text("")
    (ds / ".image_labels.yaml").write_text(yaml.safe_dump({"marks": {}, "note": ""}))

    assert removable_dataset_contents(ds) == (
        ".calibration_errors_cached.yaml", ".calibration_report_cache.yaml", ".dataset.lock",
        ".image_labels.yaml", ".labels_summary_cache.yaml", ".summary_cache.yaml",
        "calibration/", "labels/", "lidar/", "lwir/", "to_delete/", "visible/",
    )
    assert _find_empty(tmp_path) == [ds]


def test_a_dataset_note_keeps_the_folder(tmp_path: Path):
    ds = _dataset(tmp_path, "ds")
    (ds / ".image_labels.yaml").write_text(yaml.safe_dump({"marks": {}, "note": "camera fogged, retake"}))

    assert _find_empty(tmp_path) == []


def test_links_are_never_followed_nor_offered(tmp_path: Path):
    target = _dataset(tmp_path / "elsewhere", "real")
    linked = _dataset(tmp_path, "linked_inside")
    (linked / "lidar").symlink_to(target, target_is_directory=True)  # a link inside a dataset
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / "link").symlink_to(target, target_is_directory=True)  # a linked dataset

    assert _find_empty(tmp_path / "ws") == []
    assert removable_dataset_contents(linked) is None
