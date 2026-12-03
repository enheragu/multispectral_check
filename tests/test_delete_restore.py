"""Flow test for the destructive delete/restore path (DatasetLoader level).

A safety net before the Level-2 layering move touches the delete/restore
orchestration: deleting a base must move its files to ``to_delete/`` (not erase
them), and restore must bring them back into the active channels.
"""
from pathlib import Path

import cv2
import numpy as np

from backend.dataset_loader import DatasetLoader


def _make_dataset(root: Path, bases):
    for channel in ("lwir", "visible"):
        (root / channel).mkdir(parents=True, exist_ok=True)
        for base in bases:
            cv2.imwrite(str(root / channel / f"{base}.png"), np.full((8, 8, 3), 128, np.uint8))


def test_delete_moves_to_trash_then_restore_brings_back(tmp_path):
    ds = tmp_path / "ds"
    _make_dataset(ds, ["b1", "b2", "b3"])
    loader = DatasetLoader(str(ds))
    assert loader.load_dataset()
    assert loader.image_bases == ["b1", "b2", "b3"]

    # Delete: files leave the active channels but are NOT erased (moved to to_delete/).
    assert loader.delete_entry("b2", {"reason": "blurry", "auto": False}) is True
    assert not (ds / "lwir" / "b2.png").exists()
    assert not (ds / "visible" / "b2.png").exists()
    assert (ds / "to_delete").is_dir()
    assert loader.load_dataset()
    assert loader.image_bases == ["b1", "b3"]

    # Restore: the trashed pair comes back into the active channels.
    assert loader.restore_from_trash() >= 1
    assert loader.load_dataset()
    assert loader.image_bases == ["b1", "b2", "b3"]
    assert (ds / "lwir" / "b2.png").exists()
    assert (ds / "visible" / "b2.png").exists()


def test_delete_unknown_base_is_a_noop(tmp_path):
    ds = tmp_path / "ds"
    _make_dataset(ds, ["b1"])
    loader = DatasetLoader(str(ds))
    assert loader.load_dataset()
    # No files for this base -> nothing to move; the active set is unchanged.
    loader.delete_entry("does_not_exist", {"reason": "blurry", "auto": False})
    assert loader.load_dataset()
    assert loader.image_bases == ["b1"]
