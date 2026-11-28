"""'Clear empty dataset folders' deletes folders permanently, so a dataset whose pairs are all in
the trash (to_delete/) must not count as empty: deleting it would destroy restorable images."""
from pathlib import Path

import pytest

pytest.importorskip("PyQt6")


def _find_empty(root: Path):
    from frontend.services.dataset_actions import DatasetActions
    # The search does not use the instance; call it unbound to avoid building the GUI.
    return DatasetActions._find_empty_dataset_dirs(None, root)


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
