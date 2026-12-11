"""'Clear empty dataset folders' deletes folders permanently, so it only offers a dataset folder
when deleting it loses nothing: everything in it is the app's (empty folders and cache files
that are rebuilt on open) or the folder files of the file browsers (.DS_Store and Thumbs.db,
those two names only). A dataset whose pairs are all in the trash (to_delete/), a folder with
child datasets, images of any format, labels, corners, a note or any other file stays."""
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


@pytest.mark.parametrize("name", ["b1.tif", "b1.tiff", "b1.bmp", "b1.JPG", "b1.yaml", "notes.txt",
                                  "thumbs.db", ".DS_Store.bak", "._b1.png", "desktop.ini"])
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


_JUNK = (".DS_Store", "Thumbs.db")


def _junk(folder: Path) -> None:
    for name in _JUNK:
        (folder / name).write_bytes(b"\x00junk")


def test_a_dataset_with_only_app_files_and_file_browser_files_is_offered_with_them(tmp_path: Path):
    ds = _dataset(tmp_path, "ds")
    for folder in (ds, ds / "lwir", ds / "visible"):
        _junk(folder)
    (ds / "to_delete" / "lwir").mkdir(parents=True)
    (ds / "to_delete" / "lwir" / "Thumbs.db").write_bytes(b"junk")
    (ds / ".summary_cache.yaml").write_text("")
    (ds / ".image_labels.yaml").write_text(yaml.safe_dump({"marks": {}, "note": ""}))

    assert removable_dataset_contents(ds) == (
        ".DS_Store", ".image_labels.yaml", ".summary_cache.yaml", "Thumbs.db",
        "lwir/", "lwir/.DS_Store", "lwir/Thumbs.db", "to_delete/", "to_delete/lwir/Thumbs.db",
        "visible/", "visible/.DS_Store", "visible/Thumbs.db",
    )
    assert _find_empty(tmp_path) == [ds]


def test_a_recording_with_other_sensors_and_file_browser_files_is_kept(tmp_path: Path):
    """A real recording holds more than lwir/ and visible/: LiDAR, odometry, GPS, a README, the
    metadata of the run. With the file browsers' files everywhere, nothing of it is offered."""
    ds = _dataset(tmp_path, "recording")
    (ds / "lidar").mkdir()
    (ds / "lidar" / "000001.pcd").write_bytes(b"pcd")
    (ds / "odom").mkdir()
    (ds / "odom" / "odom.csv").write_text("t,x,y\n")
    (ds / "gps").mkdir()
    (ds / "gps" / "fix.csv").write_text("t,lat,lon\n")
    (ds / "README").write_text("night run, rain")
    (ds / "metadata.yaml").write_text(yaml.safe_dump({"robot": "husky"}))
    for folder in (ds, ds / "lwir", ds / "visible", ds / "lidar", ds / "odom", ds / "gps"):
        _junk(folder)

    assert removable_dataset_contents(ds) is None
    assert _find_empty(tmp_path) == []
    for keeps in ("lidar/000001.pcd", "odom/odom.csv", "gps/fix.csv", "README", "metadata.yaml"):
        # each one alone keeps the folder too
        alone = _dataset(tmp_path / keeps.replace("/", "_"), "ds")
        target = alone / keeps
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("data")
        _junk(alone)
        assert removable_dataset_contents(alone) is None, keeps


def test_a_link_named_like_a_file_browser_file_keeps_the_folder(tmp_path: Path):
    ds = _dataset(tmp_path, "ds")
    (tmp_path / "elsewhere.txt").write_text("data")
    (ds / "lwir" / "Thumbs.db").symlink_to(tmp_path / "elsewhere.txt")

    assert removable_dataset_contents(ds) is None


def test_clear_empty_deletes_the_offered_folder_with_its_file_browser_files_only(tmp_path: Path, monkeypatch):
    """The real command: only the folder whose other files are the app's goes, with its
    .DS_Store and Thumbs.db; the recording next to it is left exactly as it was."""
    import viewer_harness as vh
    from PyQt6.QtWidgets import QFileDialog

    vh.isolate_app_home(tmp_path, monkeypatch)
    root = tmp_path / "root"
    empty = _dataset(root, "empty")
    for folder in (empty, empty / "lwir", empty / "visible"):
        _junk(folder)
    recording = vh.make_dataset(root / "recording", ["b1"])
    (recording / "lidar").mkdir()
    (recording / "lidar" / "000001.pcd").write_bytes(b"pcd")
    (recording / "README").write_text("night run")
    for folder in (recording, recording / "lwir", recording / "lidar"):
        _junk(folder)
    before = sorted(p.relative_to(recording).as_posix() for p in recording.rglob("*"))
    workspace = tmp_path / "ws"
    workspace.mkdir()
    viewer = vh.open_viewer(monkeypatch, workspace)
    try:
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *args, **kwargs: str(root)))
        viewer.dataset_actions.clear_empty_datasets()
    finally:
        vh.close_viewer(viewer)

    assert not empty.exists()
    assert sorted(p.relative_to(recording).as_posix() for p in recording.rglob("*")) == before
