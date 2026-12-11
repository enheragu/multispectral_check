"""Characterization: DatasetLoader image listing, path resolution and trash moves.

The autolabel CLI and runner must list and resolve images through DatasetLoader (never
with their own glob), so this pins the rules they rely on:

- .png/.jpg/.jpeg in any case; lwir_/visible_ prefixes are stripped from the base.
- Subfolders of a channel give bases like "seq1/000003".
- Anything under a to_delete/ folder and non-image files are ignored.
- A base present in one channel only is listed and counted as missing the other.
- get_image_path finds the real file for each base and channel, or None.
- Deleting a base moves its images, their metadata YAML and companion files to to_delete/,
  never the labels/ or calibration/ folders; restoring puts them back in their subfolder.
"""
from pathlib import Path

from backend.dataset_loader import DatasetLoader


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return path


def _files(root: Path):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def _dataset(tmp_path: Path) -> Path:
    ds = tmp_path / "ds"
    _touch(ds / "lwir" / "lwir_000001.png")
    _touch(ds / "visible" / "visible_000001.jpg")
    _touch(ds / "visible" / "visible_000001.yaml")          # metadata next to the image
    _touch(ds / "lwir" / "000002.PNG")
    _touch(ds / "visible" / "000002.jpeg")
    _touch(ds / "lwir" / "seq1" / "000003.png")
    _touch(ds / "visible" / "seq1" / "visible_000003.png")
    _touch(ds / "lwir" / "000004.png")                       # LWIR only
    _touch(ds / "lwir" / "to_delete" / "000005.png")         # ignored
    _touch(ds / "visible" / "to_delete" / "000005.png")
    _touch(ds / "to_delete" / "lwir" / "000006.png")         # already in the trash
    _touch(ds / "lwir" / "notes.txt")                        # not an image
    _touch(ds / "labels" / "visible" / "000001.yaml")
    _touch(ds / "labels" / "suggestions" / "000001.yaml")
    _touch(ds / "calibration" / "000001.yaml")
    _touch(ds / "odom" / "000001.yaml")                      # companion data
    return ds


def test_listing_rules(tmp_path):
    ds = _dataset(tmp_path)
    loader = DatasetLoader(str(ds))

    assert loader.load_dataset()
    assert loader.image_bases == ["000001", "000002", "000004", "seq1/000003"]
    assert loader.channel_map["000004"] == {"lwir"}
    assert loader.channel_map["seq1/000003"] == {"lwir", "visible"}
    assert loader.missing_channel_counts() == {"lwir": 0, "visible": 1}
    assert loader.companion_dirs == ["odom"]  # labels/, calibration/ are managed, not companions


def test_path_resolution(tmp_path):
    ds = _dataset(tmp_path)
    loader = DatasetLoader(str(ds))
    loader.load_dataset()

    assert loader.get_image_path("000001", "lwir") == ds / "lwir" / "lwir_000001.png"
    assert loader.get_image_path("000001", "visible") == ds / "visible" / "visible_000001.jpg"
    assert loader.get_image_path("000002", "lwir") == ds / "lwir" / "000002.PNG"
    assert loader.get_image_path("000002", "visible") == ds / "visible" / "000002.jpeg"
    assert loader.get_image_path("seq1/000003", "lwir") == ds / "lwir" / "seq1" / "000003.png"
    assert loader.get_image_path("seq1/000003", "visible") == ds / "visible" / "seq1" / "visible_000003.png"
    assert loader.get_image_path("000004", "visible") is None
    assert loader.get_image_path("nope", "lwir") is None


def test_empty_or_missing_channels(tmp_path):
    assert not DatasetLoader(str(tmp_path / "missing")).load_dataset()
    empty = tmp_path / "empty"
    (empty / "lwir").mkdir(parents=True)
    (empty / "visible").mkdir()
    loader = DatasetLoader(str(empty))
    assert not loader.load_dataset()
    assert loader.image_bases == []


def test_delete_and_restore_moves_only_the_pair_and_its_companions(tmp_path):
    ds = _dataset(tmp_path)
    loader = DatasetLoader(str(ds))
    loader.load_dataset()

    assert loader.delete_entry("000001", {"reason": "blurry", "auto": False})
    assert loader.delete_entry("seq1/000003", {"reason": "motion", "auto": True})

    files = _files(ds)
    for moved in ("to_delete/lwir/lwir_000001.png", "to_delete/visible/visible_000001.jpg",
                  "to_delete/visible/visible_000001.yaml", "to_delete/odom/000001.yaml",
                  "to_delete/lwir/seq1/000003.png", "to_delete/visible/seq1/visible_000003.png"):
        assert moved in files
    for kept in ("labels/visible/000001.yaml", "labels/suggestions/000001.yaml", "calibration/000001.yaml"):
        assert kept in files
    assert loader.load_dataset()
    assert loader.image_bases == ["000002", "000004"]

    assert loader.restore_from_trash_by_reason("motion") == 1
    assert loader.image_bases == ["000002", "000004", "seq1/000003"]
    assert (ds / "lwir" / "seq1" / "000003.png").is_file()

    loader.restore_from_trash()  # everything, including 000006 that was trashed before
    assert loader.image_bases == ["000001", "000002", "000004", "000006", "seq1/000003"]
    files = _files(ds)
    for back in ("lwir/lwir_000001.png", "visible/visible_000001.jpg", "visible/visible_000001.yaml",
                 "odom/000001.yaml", "labels/visible/000001.yaml", "calibration/000001.yaml"):
        assert back in files


def test_deleting_a_base_moves_only_its_own_companion_files(tmp_path):
    """A companion file goes with the base whose whole name it carries: deleting ``100`` keeps
    the companions of ``100.5``, ``img[1]`` is a name and not a pattern, and a nested base
    takes the companions in its own subfolder, not those of a root base of the same name."""
    ds = tmp_path / "ds"
    for base in ("100", "100.5", "img[1]", "b2", "seq/b2"):
        _touch(ds / "lwir" / f"{base}.png")
        _touch(ds / "visible" / f"{base}.png")
        _touch(ds / "lidar_range" / f"{base}.npy")
    _touch(ds / "lidar_range" / "100.pcd.gz")   # a double extension is still 100's
    loader = DatasetLoader(str(ds))
    loader.load_dataset()

    for base in ("100", "img[1]", "seq/b2"):
        assert loader.delete_entry(base, {"reason": "blurry", "auto": False})

    files = _files(ds)
    for moved in ("to_delete/lidar_range/100.npy", "to_delete/lidar_range/100.pcd.gz",
                  "to_delete/lidar_range/img[1].npy", "to_delete/lidar_range/seq/b2.npy"):
        assert moved in files
    for kept in ("lidar_range/100.5.npy", "lidar_range/b2.npy"):
        assert kept in files
