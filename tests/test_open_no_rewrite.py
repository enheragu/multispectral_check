"""Opening a dataset or a collection rewrites nothing unless loading changed the state.

DatasetSession.load marks the cache dirty only when it changed the state: a corner file
reconciled into a calibration entry, a missing pair marked, or entries of bases no longer on
disk dropped. The viewer, the summary cache (DatasetHandler) and the stereo alignment export
then rewrite their files only when the content changed, so just opening and browsing leaves
every file as it is (another machine may have the dataset open too).
"""
from pathlib import Path
from typing import Dict, Optional, Tuple

import pytest

pytest.importorskip("PyQt6")

import viewer_harness as vh
from backend.services.cache_writer import write_cache_payload
from backend.services.calibration.calibration_resolver import (CalibrationResolution, CalibrationSource,
                                                               LoadedCalibration)
from backend.services.calibration_corners_io import save_corners
from backend.services.dataset_handler import DatasetHandler
from backend.services.dataset_session import DatasetSession
from backend.services.stereo_alignment_export import PARALLAX_SOURCE_AUTO, export_stereo_alignment
from common.provenance import sweep_origin
from common.reasons import REASON_BLURRY, REASON_MISSING_PAIR
from common.yaml_utils import file_stamp, save_yaml
from config import get_config

LWIR_ONLY = {"lwir": [[1.0, 2.0], [3.0, 4.0]]}
CAMERA = {"camera_matrix": [[20.0, 0.0, 8.0], [0.0, 20.0, 8.0], [0.0, 0.0, 1.0]],
          "distortion": [0.0, 0.0, 0.0, 0.0, 0.0], "image_size": [16, 16]}
EXTRINSIC = {"rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
             "translation": [-0.05, 0.0, 0.0]}


def _labels_stamp(ds: Path) -> Optional[Tuple[int, int, int]]:
    return file_stamp(ds / get_config().dataset_cache_filename)


def _open(ds: Path) -> DatasetSession:
    session = DatasetSession()
    assert session.load(ds)
    return session


def _save(session: DatasetSession) -> None:
    payload = session.snapshot_cache_payload()
    assert payload is not None
    write_cache_payload(payload)


def _prepared(tmp_path: Path, marks: Dict[str, str]) -> Path:
    ds = vh.make_dataset(tmp_path / "ds", ["b1", "b2", "b3"])
    vh.prepare_dataset(ds, marks)
    return ds


# ----------------------------------------------------------------------
# DatasetSession
# ----------------------------------------------------------------------

def test_opening_an_unchanged_dataset_rewrites_nothing(tmp_path):
    ds = _prepared(tmp_path, {"b1": REASON_BLURRY})
    before = _labels_stamp(ds)

    session = _open(ds)

    assert not session.cache_dirty
    assert session.snapshot_cache_payload() is None
    assert _labels_stamp(ds) == before


def test_a_new_corner_file_is_written_once(tmp_path):
    ds = _prepared(tmp_path, {})
    save_corners(ds, "b1", LWIR_ONLY)  # e.g. the chessboard CLI ran meanwhile

    session = _open(ds)
    assert session.cache_dirty
    _save(session)
    written = _labels_stamp(ds)

    reopened = _open(ds)
    assert reopened.state.cache_data["calibration"]["b1"]["auto"] is True
    assert not reopened.cache_dirty  # already reconciled: the second open writes nothing
    assert _labels_stamp(ds) == written


def test_a_missing_pair_is_written(tmp_path):
    ds = _prepared(tmp_path, {})
    (ds / "visible" / "b2.png").unlink()

    session = _open(ds)
    assert session.cache_dirty
    _save(session)

    assert vh.saved_marks(ds) == {"b2": REASON_MISSING_PAIR}
    assert not _open(ds).cache_dirty


def test_entries_of_bases_gone_from_disk_are_dropped_and_written(tmp_path):
    ds = _prepared(tmp_path, {"b1": REASON_BLURRY, "b3": REASON_BLURRY})
    for channel in ("lwir", "visible"):
        (ds / channel / "b3.png").unlink()

    session = _open(ds)
    assert session.cache_dirty
    _save(session)

    assert vh.saved_marks(ds) == {"b1": REASON_BLURRY}
    assert not _open(ds).cache_dirty


# ----------------------------------------------------------------------
# Summary cache and stereo alignment export
# ----------------------------------------------------------------------

def test_an_unchanged_summary_is_not_rewritten(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    ds = _prepared(tmp_path, {"b1": REASON_BLURRY})
    summary_path = ds / get_config().summary_cache_filename
    handler = DatasetHandler(ds)
    handler.load_summary()
    handler.mark_dirty()
    handler.force_flush()
    written = file_stamp(summary_path)
    assert written is not None

    handler.mark_dirty()  # e.g. .image_labels.yaml was saved with the same tags
    handler.force_flush()
    assert file_stamp(summary_path) == written

    session = _open(ds)
    session.state.set_mark_reason("b2", REASON_BLURRY, REASON_BLURRY, origin=sweep_origin("quality"))
    session.mark_cache_dirty()
    _save(session)
    handler.mark_dirty()
    handler.force_flush()
    assert file_stamp(summary_path) != written


def _export(ds: Path, offset_h: float) -> bool:
    calibration = LoadedCalibration(
        resolution=CalibrationResolution(ds, CalibrationSource.OWN), matrices={"lwir": CAMERA, "visible": CAMERA},
        extrinsic=EXTRINSIC, pattern_size=None, square_size=None,
        image_size={"lwir": (16, 16), "visible": (16, 16)}, file_metadata={},
    )
    return export_stereo_alignment(
        ds, calibration, parallax_offset=(offset_h, 0.0), parallax_source=PARALLAX_SOURCE_AUTO,
        apply_parallax=True, reference_depth_m=10.0, square_size_mm=30.0,
    )


def test_an_unchanged_stereo_alignment_is_not_rewritten(tmp_path):
    ds = vh.make_dataset(tmp_path / "ds", ["b1"])
    target = ds / get_config().stereo_alignment_filename
    assert _export(ds, 2.0)
    written = file_stamp(target)
    assert written is not None

    assert _export(ds, 2.0)
    assert file_stamp(target) == written

    assert _export(ds, 3.0)
    assert file_stamp(target) != written


# ----------------------------------------------------------------------
# Viewer
# ----------------------------------------------------------------------

def _write_calibration(ds: Path) -> None:
    config = get_config()
    save_yaml(ds / config.calibration_intrinsic_filename, {"channels": {"lwir": CAMERA, "visible": CAMERA}})
    save_yaml(ds / config.calibration_extrinsic_filename, EXTRINSIC)


def _stamps(ws: Path) -> Dict[Path, Tuple[int, int, int]]:
    config = get_config()
    names = (config.dataset_cache_filename, config.summary_cache_filename, config.stereo_alignment_filename)
    return {path: file_stamp(path) for name in names for path in ws.rglob(name)}


def test_opening_an_unchanged_dataset_and_collection_in_the_viewer_rewrites_nothing(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    ds = vh.make_dataset(ws / "dsA", ["a1", "a2"])
    children = [vh.make_dataset(ws / "col" / name, ["c1", "c2"]) for name in ("child1", "child2")]
    _write_calibration(ds)
    for path in (ds, *children):
        vh.prepare_dataset(path, {"a1" if path == ds else "c1": REASON_BLURRY})
        handler = DatasetHandler(path)
        handler.load_summary()
        handler.mark_dirty()
        handler.force_flush()

    # A first visit writes the stereo alignment export: from then on the workspace is unchanged.
    viewer = vh.open_viewer(monkeypatch, ws)
    viewer._load_dataset(ds)
    vh.wait_for_workers()
    vh.close_viewer(viewer)
    before = _stamps(ws)
    assert ds / get_config().stereo_alignment_filename in before
    assert len(before) == 7  # labels + summary of 3 datasets, and the alignment export

    viewer = vh.open_viewer(monkeypatch, ws)
    try:
        viewer._load_dataset(ds)
        vh.wait_for_workers()
        viewer._load_collection(ws / "col")
        vh.wait_for_workers()
        viewer.cache_timer.timeout.emit()
        vh.wait_for_workers()
    finally:
        vh.close_viewer(viewer)

    assert _stamps(ws) == before


def test_the_viewer_saves_the_corner_files_a_collection_imports(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    child = vh.make_dataset(ws / "col" / "a", ["a1", "a2"])
    other = vh.make_dataset(ws / "col" / "b", ["b1"])
    for path in (child, other):
        vh.prepare_dataset(path, {})
    save_corners(child, "a1", LWIR_ONLY)  # e.g. the chessboard CLI ran on the collection
    unchanged = _labels_stamp(other)

    viewer = vh.open_viewer(monkeypatch, ws)
    try:
        viewer._load_collection(ws / "col")
        assert viewer.cache_timer.isActive(), "the imported entry is saved like any other change"
        viewer.cache_timer.timeout.emit()
        vh.wait_for_workers()
        assert set(_open(child).state.cache_data["calibration"]) == {"a1"}
        assert _labels_stamp(other) == unchanged  # only the child that changed is written

        viewer._load_collection(ws / "col")
        assert not viewer.cache_timer.isActive(), "already imported: reopening schedules no save"
    finally:
        vh.close_viewer(viewer)
