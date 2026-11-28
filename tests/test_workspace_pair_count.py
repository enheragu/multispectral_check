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
