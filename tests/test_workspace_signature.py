"""Regression: the workspace-table cache signature must track the dataset cache file.

Marks / sweep-flag / calibration changes rewrite .image_labels.yaml without moving any
image, so if the signature only watched folder mtimes the workspace table would serve a
stale row until an unrelated file move or an explicit invalidation.
"""
import os
from pathlib import Path

import pytest

from config import get_config
from backend.services.workspace_inspector import _dataset_signature
from common.yaml_utils import save_yaml


def test_dataset_signature_includes_cache_file(tmp_path):
    ds = tmp_path / "ds"
    (ds / "lwir").mkdir(parents=True)
    (ds / "visible").mkdir()
    cache = ds / get_config().dataset_cache_filename
    cache.write_text("marks: {}\n")

    # Set the cache mtime far in the future so it dominates max(mtimes): if the signature
    # includes the cache file, the result equals this value; if it ignored the cache file
    # (the old behaviour) it would be the much smaller directory mtime.
    future = 10_000_000_000.0  # ~year 2286
    os.utime(cache, (future, future))

    assert _dataset_signature(ds) == future


@pytest.mark.parametrize("folder", ["calibration", "labels/suggestions"])
def test_dataset_signature_sees_a_write_into_a_nested_subfolder(tmp_path, folder):
    """A nested local base ("seq1/IMG_001") writes its corner or suggestion file into an
    existing subfolder: only that subfolder's mtime changes, and the signature must see it."""
    ds = tmp_path / "ds"
    (ds / "lwir").mkdir(parents=True)
    (ds / "visible").mkdir()
    nested = ds / folder / "seq1"
    nested.mkdir(parents=True)
    save_yaml(nested / "IMG_000.yaml", {"x": 0})
    old = 1_000_000_000.0
    for path in [ds, *ds.rglob("*")]:
        os.utime(path, (old, old))
    before = _dataset_signature(ds)
    assert before == old

    save_yaml(nested / "IMG_001.yaml", {"x": 1})  # written to a temp file, renamed into seq1/

    assert _dataset_signature(ds) > before


def test_dataset_signature_stats_no_per_image_file(tmp_path, monkeypatch):
    """The suggestion and corner folders are listed for subfolders only: their per-image
    files cost no stat each, so the signature's stats do not grow with the images."""
    def dataset(name, images):
        ds = tmp_path / name
        (ds / "lwir").mkdir(parents=True)
        (ds / "visible").mkdir()
        for folder in ("calibration", "labels/suggestions"):
            (ds / folder / "seq1").mkdir(parents=True)
            for i in range(images):
                (ds / folder / f"IMG_{i:03d}.yaml").write_text("x: 0\n")
        return ds

    empty, full = dataset("empty", 0), dataset("full", 200)
    stats = []
    for name in ("stat", "lstat"):
        original = getattr(os, name)

        def counting(path, *args, _original=original, **kwargs):
            stats.append(Path(path))
            return _original(path, *args, **kwargs)

        monkeypatch.setattr(os, name, counting)

    _dataset_signature(empty)
    stats_empty, stats[:] = len(stats), []
    _dataset_signature(full)
    assert len(stats) == stats_empty
    assert not [path for path in stats if path.name.startswith("IMG_")]


def test_dataset_signature_does_not_follow_a_symlinked_folder(tmp_path):
    """A symlink loop under calibration/ ends the walk; only real subfolders are watched."""
    ds = tmp_path / "ds"
    (ds / "lwir").mkdir(parents=True)
    (ds / "visible").mkdir()
    (ds / "calibration").mkdir()
    (ds / "calibration" / "loop").symlink_to(ds, target_is_directory=True)
    old = 1_000_000_000.0
    for path in [ds, *ds.rglob("*")]:
        os.utime(path, (old, old), follow_symlinks=False)
    outside = tmp_path / "outside"
    outside.mkdir()
    (ds / "calibration" / "elsewhere").symlink_to(outside, target_is_directory=True)
    os.utime(ds / "calibration", (old, old))
    os.utime(outside, (2 * old, 2 * old))

    assert _dataset_signature(ds) == old
