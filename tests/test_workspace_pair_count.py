"""A dataset that was never opened has no caches yet; the workspace table must still show its
real pair count (it used to show 0 until the dataset was opened once)."""
from pathlib import Path

import pytest

pytest.importorskip("PyQt6")


_QAPP = None  # keep a reference: an unreferenced QApplication is collected at once


def _ensure_qt():
    global _QAPP
    from PyQt6.QtWidgets import QApplication
    if QApplication.instance() is None:
        try:
            _QAPP = QApplication([])
        except Exception:  # noqa: BLE001 - no Qt platform
            pytest.skip("No Qt platform available")


def test_never_opened_dataset_reports_its_pair_count(tmp_path: Path):
    _ensure_qt()
    from backend.services.dataset_handler import DatasetHandler

    ds = tmp_path / "ds"
    for channel in ("lwir", "visible"):
        (ds / channel).mkdir(parents=True)
        for base in ("0001", "0002", "0003"):
            (ds / channel / f"{base}.png").write_bytes(b"png")
    (ds / "visible" / "0004.png").write_bytes(b"png")  # single-channel frames count (union)
    assert not any(ds.glob(".*.yaml")), "the dataset must have no caches, as if never opened"

    summary = DatasetHandler(ds).load_summary(force_rebuild=True)

    stats = summary.to_stats()
    assert stats.total_pairs == 4
    assert stats.tagged_manual == 0 and stats.calibration_marked == 0


def _write(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"png")


def _pair_counts(ds: Path) -> tuple:
    """Return the pair count from the handler, the workspace inspector and the loader."""
    from backend.dataset_loader import DatasetLoader
    from backend.services.dataset_handler import DatasetHandler
    from backend.services.workspace_inspector import collect_dataset_info

    handler_count = DatasetHandler(ds).load_summary(force_rebuild=True).to_stats().total_pairs
    info = collect_dataset_info(ds)
    assert info is not None
    loader = DatasetLoader(str(ds))
    loader.load_dataset()
    return handler_count, info.stats.total_pairs, len(loader.image_bases)


def test_nested_bases_count_the_same_everywhere(tmp_path: Path):
    _ensure_qt()
    ds = tmp_path / "ds"
    for channel in ("lwir", "visible"):
        _write(ds / channel / "0001.png")
        _write(ds / channel / "seq_a" / "0001.png")  # same stem, other folder: another pair
        _write(ds / channel / "seq_b" / "deep" / "0002.png")
        _write(ds / channel / "to_delete" / "0009.png")  # trashed inside the channel: skipped
    _write(ds / "visible" / "seq_a" / "0003.jpg")  # single-channel frame counts (union)
    (ds / "lwir" / "seq_a" / "notes.txt").write_text("not an image")

    assert _pair_counts(ds) == (4, 4, 4)


def test_channel_prefix_is_stripped_only_for_its_own_channel(tmp_path: Path):
    _ensure_qt()
    from backend.dataset_loader import list_channel_bases

    ds = tmp_path / "ds"
    _write(ds / "lwir" / "lwir_0001.png")
    _write(ds / "visible" / "0001.jpg")
    assert _pair_counts(ds) == (1, 1, 1)

    # A file carrying the other channel's prefix keeps it: it is not the same frame.
    _write(ds / "lwir" / "visible_0002.png")
    assert list_channel_bases(ds, "lwir") == {"0001", "visible_0002"}
