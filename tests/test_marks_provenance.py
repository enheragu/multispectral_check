"""Provenance of delete marks, delete records, calibration candidates, corner files and solves.

- A mark is {reason, auto, provenance}: a person's mark is stamped manual; every mark of one
  sweep run shares one stamp (origin sweep:<sweep>); a re-sweep keeps the stamp and promoting
  an automatic mark to manual stamps it again.
- The stamp is kept verbatim by a save and reload, a collection save, the trash and both
  restores (also by reason, in a later session).
- A delete record holds the whole mark and the ``deleted`` stamp; its timestamp sorts with
  the naive local timestamps of older records.
- Corner files carry the detection's stamp, and a corner file of the chessboard CLI opens as a
  candidate whose origin is cli. Solver rejections are stamped sweep:intrinsic, a person's
  exclusion manual.
- The solvers write tz-aware times and a stamp; the extrinsic names the intrinsic file it was
  solved with, and the resolver flags it as stale once that file changes.
"""
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import cv2
import numpy as np
import pytest
import yaml

pytest.importorskip("PyQt6")

import common.provenance as provenance_mod
import viewer_harness as vh
from backend.dataset_loader import DatasetLoader
from backend.services.cache_writer import write_cache_payload
from backend.services.calibration.calibration_entries import ORIGIN_CHESSBOARD, ORIGIN_SWEEP_INTRINSIC
from backend.services.calibration.calibration_resolver import resolve_calibration
from backend.services.calibration_corners_io import load_corners, save_corners
from backend.services.dataset_handler import SummaryCache
from backend.services.dataset_session import DatasetSession
from backend.services.viewer_state import ViewerState
from common.provenance import ORIGIN_CLI, ORIGIN_MANUAL, parse_iso, stamp, sweep_origin
from common.reasons import REASON_BLURRY, REASON_DUPLICATE, REASON_MOTION, REASON_USER
from common.yaml_utils import get_metadata_fields
from config import APP_VERSION, get_config

EARLY = "2026-01-01T10:00:00+01:00"
LATE = "2026-06-01T10:00:00+02:00"
BOTH = {"lwir": True, "visible": True}
CORNERS = {"lwir": [[1.0, 1.0], [6.0, 1.0], [6.0, 6.0], [1.0, 6.0]],
           "visible": [[1.5, 1.0], [6.5, 1.0], [6.5, 6.0], [1.5, 6.0]]}


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


def _at(monkeypatch, when: str) -> None:
    """New stamps are made at ``when``."""
    monkeypatch.setattr(provenance_mod, "now_iso", lambda: when)


def _load(path: Path) -> DatasetSession:
    session = DatasetSession()
    assert session.load(path)
    return session


def _save(session: DatasetSession) -> None:
    session.mark_cache_dirty()
    write_cache_payload(session.snapshot_cache_payload())


def _marks(session: DatasetSession) -> Dict[str, Dict[str, Any]]:
    return session.state.cache_data["marks"]


# --- marks ---------------------------------------------------------------------------

def test_a_manual_mark_is_stamped_manual_with_an_aware_time_and_the_app_version():
    state = ViewerState()
    assert state.set_mark_reason("b1", REASON_USER, REASON_USER)

    mark = state.cache_data["marks"]["b1"]
    assert mark["auto"] is False
    assert mark["provenance"]["origin"] == ORIGIN_MANUAL
    assert parse_iso(mark["provenance"]["at"]).tzinfo is not None
    assert mark["provenance"]["app_version"] == APP_VERSION
    assert mark["provenance"]["by"]


def test_a_stamp_of_another_origin_is_refused():
    state = ViewerState()
    with pytest.raises(ValueError):
        state.set_mark_reason("b1", REASON_BLURRY, REASON_BLURRY, origin=sweep_origin("quality"),
                              stamp=stamp(sweep_origin("duplicates")))
    with pytest.raises(ValueError):
        state.apply_auto_marks({"b1": REASON_BLURRY}, stamp(ORIGIN_MANUAL))
    assert state.cache_data["marks"] == {}


def test_a_quality_sweep_shares_one_stamp_and_a_re_sweep_keeps_it(workspace, monkeypatch):
    import backend.services.dataset_session as dataset_session_mod

    ds = vh.make_dataset(workspace / "ds", ["b1", "b2", "b3", "b4"])
    monkeypatch.setattr(dataset_session_mod, "classify_quality",
                        lambda records: {"b1": REASON_BLURRY, "b2": REASON_BLURRY, "b3": REASON_MOTION})
    session = _load(ds)
    _at(monkeypatch, EARLY)
    assert session.run_quality_sweep() == (2, 1)

    stamps = [_marks(session)[base]["provenance"] for base in ("b1", "b2", "b3")]
    assert stamps[0]["origin"] == sweep_origin("quality") and stamps[0]["at"] == EARLY
    assert stamps[1] == stamps[0] and stamps[2] == stamps[0]
    assert all(_marks(session)[base]["auto"] for base in ("b1", "b2", "b3"))

    _at(monkeypatch, LATE)
    assert session.run_quality_sweep() == (2, 1)  # the same candidates found again ...
    assert [_marks(session)[base]["provenance"] for base in ("b1", "b2", "b3")] == stamps  # ... not re-stamped


def test_the_gui_quality_sweep_marks_its_run_under_one_stamp(workspace, monkeypatch):
    import backend.services.dataset_session as dataset_session_mod
    from backend.services.quality.quality_controller import QualityController, QualityRecord
    from backend.services.quality.quality_scan_manager import QualityScanManager

    class _Stub:
        def __getattr__(self, _name):
            return lambda *args, **kwargs: None

    ds = vh.make_dataset(workspace / "ds", ["b1", "b2", "b3"])
    session = _load(ds)
    monkeypatch.setattr(dataset_session_mod, "classify_quality",
                        lambda records: {"b1": REASON_BLURRY, "b3": REASON_MOTION})
    manager = QualityScanManager(parent=None, session=session, controller=QualityController(),
                                 progress_tracker=_Stub(), cancel_controller=_Stub(),
                                 task_id="test", max_inflight=8, timer_interval_ms=10)
    manager._records = [QualityRecord(base, None, None) for base in ("b1", "b2", "b3")]
    manager._sweep_ended(None, [])

    assert set(_marks(session)) == {"b1", "b3"}
    assert _marks(session)["b1"]["provenance"] == _marks(session)["b3"]["provenance"]
    assert _marks(session)["b1"]["provenance"]["origin"] == sweep_origin("quality")


def test_promoting_an_automatic_mark_to_manual_stamps_it_again(monkeypatch):
    state = ViewerState()
    _at(monkeypatch, EARLY)
    assert state.apply_auto_marks({"b1": REASON_BLURRY}, stamp(sweep_origin("quality"))) == 1
    _at(monkeypatch, LATE)

    assert state.set_mark_reason("b1", REASON_BLURRY, REASON_BLURRY)

    mark = state.cache_data["marks"]["b1"]
    assert mark["auto"] is False
    assert mark["provenance"]["origin"] == ORIGIN_MANUAL and mark["provenance"]["at"] == LATE
    assert not state.set_mark_reason("b1", REASON_BLURRY, REASON_BLURRY)  # already manual: kept
    assert state.cache_data["marks"]["b1"]["provenance"]["at"] == LATE


def _run_gui_duplicate_sweep(viewer) -> None:
    import time
    completed = []
    viewer.signature_manager.sweepCompleted.connect(lambda: completed.append(True))
    viewer._handle_run_duplicate_scan_action()
    deadline = time.monotonic() + 30
    while not completed and time.monotonic() < deadline:
        vh.wait_for_workers()
    assert completed, "the duplicate sweep did not finish"


def test_a_gui_duplicate_sweep_shares_one_stamp_and_a_lone_scan_gets_its_own(workspace, monkeypatch):
    ds = vh.make_dataset(workspace / "ds", ["b1", "b2", "b3", "b4"])
    for source, target in (("b1", "b2"), ("b3", "b4")):
        for channel in ("lwir", "visible"):
            (ds / channel / f"{target}.png").write_bytes((ds / channel / f"{source}.png").read_bytes())
    vh.prepare_dataset(ds, {})  # no scan on open
    viewer = vh.open_viewer(monkeypatch, workspace)
    try:
        viewer._load_dataset(ds)
        _at(monkeypatch, EARLY)
        _run_gui_duplicate_sweep(viewer)

        marks = viewer.state.cache_data["marks"]
        assert set(marks) == {"b2", "b4"}  # the first copies, b1 and b3, are kept
        run_stamp = marks["b2"]["provenance"]
        assert run_stamp["origin"] == sweep_origin("duplicates") and run_stamp["at"] == EARLY
        assert marks["b4"]["provenance"] == run_stamp

        # Outside a sweep (an image scanned on navigation) each result gets a fresh stamp.
        _at(monkeypatch, LATE)
        lone = viewer.signature_manager.mark_stamp()
        assert lone["origin"] == sweep_origin("duplicates") and lone["at"] == LATE
    finally:
        vh.close_viewer(viewer)


# --- persistence, trash and restore -----------------------------------------------------

def test_provenance_survives_save_and_reload(workspace, monkeypatch):
    ds = vh.make_dataset(workspace / "ds", ["b1", "b2"])
    session = _load(ds)
    _at(monkeypatch, EARLY)
    session.state.set_mark_reason("b1", REASON_USER, REASON_USER)
    session.state.apply_auto_marks({"b2": REASON_BLURRY}, stamp(sweep_origin("quality")))
    expected = {base: dict(mark) for base, mark in _marks(session).items()}
    _save(session)
    _at(monkeypatch, LATE)

    assert _marks(_load(ds)) == expected


def test_provenance_survives_a_collection_save(workspace, monkeypatch):
    col = workspace / "col"
    vh.make_dataset(col / "a", ["a1", "a2"])
    vh.make_dataset(col / "b", ["b1"])
    session = DatasetSession()
    assert session.load_collection(col)
    _at(monkeypatch, EARLY)
    session.state.set_mark_reason("a/a1", REASON_USER, REASON_USER)
    session.state.apply_auto_marks({"b/b1": REASON_BLURRY}, stamp(sweep_origin("quality")))
    expected = {base: dict(mark) for base, mark in _marks(session).items()}
    session.mark_cache_dirty()
    session.distribute_to_children()
    _at(monkeypatch, LATE)

    assert _marks(_load(col / "a"))["a1"] == expected["a/a1"]
    assert _marks(_load(col / "b"))["b1"] == expected["b/b1"]
    reopened = DatasetSession()
    assert reopened.load_collection(col)
    assert _marks(reopened) == expected


def test_provenance_survives_the_trash_and_restore_from_trash(workspace, monkeypatch):
    ds = vh.make_dataset(workspace / "ds", ["b1", "b2", "b3"])
    save_corners(ds, "b2", CORNERS, provenance=stamp(ORIGIN_CLI))
    session = _load(ds)  # b2 becomes a candidate from its corner file
    _at(monkeypatch, EARLY)
    session.state.apply_auto_marks({"b2": REASON_BLURRY}, stamp(sweep_origin("quality")))
    mark = dict(_marks(session)["b2"])
    candidate = dict(session.state.cache_data["calibration"]["b2"])
    _at(monkeypatch, LATE)

    assert session.delete_marked_entries().moved == 1
    assert session.restore_from_trash() == 1
    _save(session)

    assert _marks(session)["b2"] == mark
    assert session.state.cache_data["calibration"]["b2"] == candidate
    assert load_corners(ds, "b2")["provenance"]["origin"] == ORIGIN_CLI
    assert _marks(_load(ds))["b2"] == mark


def test_provenance_survives_restore_by_reason_in_a_later_session(workspace, monkeypatch):
    ds = vh.make_dataset(workspace / "ds", ["b1", "b2", "b3"])
    session = _load(ds)
    _at(monkeypatch, EARLY)
    session.state.apply_auto_marks({"b1": REASON_BLURRY, "b2": REASON_DUPLICATE},
                                   stamp(sweep_origin("quality")))
    session.state.set_mark_reason("b3", REASON_USER, REASON_USER)
    marks = {base: dict(mark) for base, mark in _marks(session).items()}
    assert session.delete_marked_entries().moved == 3
    _save(session)
    _at(monkeypatch, LATE)

    later = _load(ds)
    assert later.restore_from_trash_by_reason(REASON_BLURRY) == 1
    assert _marks(later) == {"b1": marks["b1"]}
    _save(later)
    assert _marks(_load(ds)) == {"b1": marks["b1"]}


# --- delete records ------------------------------------------------------------------

def _record(ds: Path, base: str) -> Dict[str, Any]:
    return yaml.safe_load((ds / "to_delete" / "reasons" / f"{base}.yaml").read_text(encoding="utf-8"))


def test_the_delete_record_holds_the_mark_and_the_deleted_stamp(workspace, monkeypatch):
    ds = vh.make_dataset(workspace / "ds", ["b1", "b2", "b3"])
    session = _load(ds)
    _at(monkeypatch, EARLY)
    session.state.apply_auto_marks({"b1": REASON_BLURRY}, stamp(sweep_origin("quality")))
    session.state.set_mark_reason("b2", REASON_USER, REASON_USER)
    marks = {base: dict(mark) for base, mark in _marks(session).items()}
    _at(monkeypatch, LATE)

    assert session.delete_marked_entries().moved == 2

    for base, source in (("b1", "auto"), ("b2", "user")):
        record = _record(ds, base)
        assert record["mark"] == marks[base]
        assert record["deleted"]["origin"] == ORIGIN_MANUAL and record["deleted"]["at"] == LATE
        assert record["timestamp"] == LATE
        assert record["reason"] == marks[base]["reason"]
        assert record["source"] == source


@pytest.mark.parametrize("old_time, restored_by", [
    ("2020-01-01T10:00:00.123456", REASON_DUPLICATE),  # the old record is older: the new one wins
    ("2099-01-01T10:00:00.123456", REASON_BLURRY),     # an old-style record that is newer wins
])
def test_restore_by_reason_takes_the_newest_record_with_naive_and_aware_timestamps(
        workspace, old_time, restored_by):
    ds = vh.make_dataset(workspace / "ds", ["b1", "b2"])
    loader = DatasetLoader(str(ds))
    assert loader.load_dataset()
    assert loader.delete_entry("b1", {"reason": REASON_BLURRY, "auto": False})
    assert loader.restore_from_trash() == 1  # the record stays behind
    record_path = ds / "to_delete" / "reasons" / "b1.yaml"
    old = _record(ds, "b1")
    # As written by 0.11.2: naive local time, no mark or deleted stamp
    old = {key: value for key, value in old.items() if key not in ("mark", "deleted")}
    old["timestamp"] = old_time
    record_path.write_text(yaml.safe_dump(old), encoding="utf-8")
    assert loader.delete_entry("b1", {"reason": REASON_DUPLICATE, "auto": False})

    other = REASON_BLURRY if restored_by == REASON_DUPLICATE else REASON_DUPLICATE
    assert loader.restore_from_trash_by_reason(other) == 0
    assert loader.restore_from_trash_by_reason(restored_by) == 1
    assert (ds / "lwir" / "b1.png").exists()


# --- calibration -----------------------------------------------------------------------

def test_a_cli_corner_file_opens_as_a_candidate_from_the_cli(workspace):
    ds = vh.make_dataset(workspace / "ds", ["b1", "b2"])
    cli_stamp = stamp(ORIGIN_CLI)
    save_corners(ds, "b1", CORNERS, provenance=cli_stamp)
    assert load_corners(ds, "b1")["provenance"] == cli_stamp

    entry = _load(ds).state.cache_data["calibration"]["b1"]
    assert entry["auto"] is True and entry["results"] == BOTH
    assert entry["provenance"]["candidate"] == cli_stamp
    assert entry["provenance"]["detection"] == cli_stamp


def test_a_corner_file_without_provenance_gives_a_candidate_without_it(workspace):
    ds = vh.make_dataset(workspace / "ds", ["b1"])
    save_corners(ds, "b1", CORNERS)
    assert "provenance" not in load_corners(ds, "b1")
    assert "provenance" not in _load(ds).state.cache_data["calibration"]["b1"]


def test_a_corner_file_rewritten_without_a_detection_keeps_its_own_stamp(workspace, monkeypatch):
    """The entry was detected before (here by a person, at EARLY) and never takes the file's
    stamp; a corner file the CLI wrote later keeps its cli stamp when the trash and restore
    rewrite it, instead of taking the entry's."""
    ds = vh.make_dataset(workspace / "ds", ["b1", "b2"])
    session = _load(ds)
    _at(monkeypatch, EARLY)
    session.state.set_calibration_candidate("b2", True, origin=ORIGIN_MANUAL)
    session.state.record_calibration_detection("b2", BOTH, CORNERS, origin=ORIGIN_MANUAL)
    _save(session)
    _at(monkeypatch, LATE)
    cli_stamp = stamp(ORIGIN_CLI)
    save_corners(ds, "b2", CORNERS, provenance=cli_stamp)
    session = _load(ds)
    assert session.state.get_calibration_provenance("b2")["detection"]["origin"] == ORIGIN_MANUAL
    session.state.set_mark_reason("b2", REASON_USER, REASON_USER)

    assert session.delete_marked_entries().moved == 1
    assert session.restore_from_trash() == 1
    _save(session)

    assert load_corners(ds, "b2")["provenance"] == cli_stamp


def test_a_gui_detection_writes_its_stamp_to_the_corner_file(workspace, monkeypatch):
    ds = vh.make_dataset(workspace / "ds", ["b1", "b2"])
    vh.prepare_dataset(ds, {})
    viewer = vh.open_viewer(monkeypatch, workspace)
    try:
        viewer._load_dataset(ds)
        viewer.calibration_workflow.handle_calibration_ready("b1", BOTH, CORNERS)
        viewer.session.mark_cache_dirty()
        viewer._flush_cache(wait=True)
        detection = viewer.state.cache_data["calibration"]["b1"]["provenance"]["detection"]
    finally:
        vh.close_viewer(viewer)
    assert detection["origin"] == ORIGIN_CHESSBOARD
    assert load_corners(ds, "b1")["provenance"] == detection


def test_a_solver_rejection_and_a_manual_exclusion_keep_their_origins(workspace, monkeypatch):
    ds = vh.make_dataset(workspace / "ds", ["b1", "b2", "b3"])
    vh.prepare_dataset(ds, {})
    viewer = vh.open_viewer(monkeypatch, workspace)
    try:
        viewer._load_dataset(ds)
        for base in ("b1", "b2", "b3"):
            viewer.calibration_workflow.handle_calibration_ready(base, BOTH, CORNERS)
        viewer._handle_calibration_solved({"channels": {"lwir": {"rejected_views": ["b2"]}}})
        viewer._apply_outlier_selection({"lwir": set(), "visible": set(), "stereo": set()},
                                        {"lwir": set(), "visible": {"b3"}, "stereo": set()},
                                        show_status=False)
        viewer.session.mark_cache_dirty()
        viewer._flush_cache(wait=True)
    finally:
        vh.close_viewer(viewer)

    calibration = _load(ds).state.cache_data["calibration"]
    assert calibration["b2"]["provenance"]["outlier"]["lwir"]["origin"] == ORIGIN_SWEEP_INTRINSIC
    assert calibration["b3"]["provenance"]["outlier"]["visible"]["origin"] == ORIGIN_MANUAL


# --- solver files ----------------------------------------------------------------------

W, H = 640, 480
K = np.array([[600.0, 0, 320.0], [0, 600.0, 240.0], [0, 0, 1]], dtype=np.float64)
DIST = np.zeros(5)
TILTS = [(0.30, 0.0), (-0.30, 0.0), (0.0, 0.30), (0.0, -0.30), (0.25, 0.20), (-0.20, 0.25),
         (0.20, -0.25), (-0.25, -0.20), (0.15, 0.10), (-0.10, 0.15)]


def _object_points() -> np.ndarray:
    objp = np.zeros((49, 3), dtype=np.float64)
    objp[:, :2] = np.mgrid[0:7, 0:7].T.reshape(-1, 2)
    return objp


def _normalized(points: np.ndarray) -> List[List[float]]:
    return [[float(u) / W, float(v) / H] for u, v in points.reshape(-1, 2)]


def _solve_intrinsics(ds: Path) -> None:
    from backend.services.calibration.calibration_solver import CalibrationSample, _CalibrationSolverTask

    samples = []
    for i, (ax, ay) in enumerate(TILTS):
        points = cv2.projectPoints(_object_points(), np.array([ax, ay, 0.05]),
                                   np.array([-3.0, -3.0, 15.0]), K, DIST)[0]
        for channel in ("lwir", "visible"):
            samples.append(CalibrationSample(base=f"v{i:02d}", channel=channel,
                                             corners=_normalized(points), image_size=(W, H)))
    task = _CalibrationSolverTask(ds, (7, 7), samples)
    results = []
    task.signals.completed.connect(results.append)
    task.signals.failed.connect(lambda message: results.append({"failed": message}))
    task.run()
    assert results and "failed" not in results[0], results


def _stereo_samples():
    from backend.services.calibration.calibration_extrinsic_solver import CalibrationExtrinsicSample

    rotation, _ = cv2.Rodrigues(np.array([0.0, np.deg2rad(5.0), 0.0]))
    translation = np.array([[-4.0], [0.5], [0.5]])
    samples = []
    for i, (ax, ay) in enumerate(TILTS):
        rvec = np.array([ax, ay, 0.05])
        tvec = np.array([[-3.0], [-3.0], [15.0]])
        board, _ = cv2.Rodrigues(rvec)
        lwir = cv2.projectPoints(_object_points(), rvec, tvec, K, DIST)[0]
        visible = cv2.projectPoints(_object_points(), cv2.Rodrigues(rotation @ board)[0],
                                    rotation @ tvec + translation, K, DIST)[0]
        samples.append(CalibrationExtrinsicSample(base=f"p{i:02d}", lwir_corners=_normalized(lwir),
                                                  visible_corners=_normalized(visible),
                                                  lwir_size=(W, H), visible_size=(W, H)))
    return samples


def test_solver_files_carry_provenance_and_the_extrinsic_tells_when_its_intrinsics_change(workspace):
    from backend.services.calibration.calibration_extrinsic_solver import CalibrationExtrinsicSolver

    config = get_config()
    ds = vh.make_dataset(workspace / "ds", ["b1"])
    _solve_intrinsics(ds)
    intrinsic = yaml.safe_load((ds / config.calibration_intrinsic_filename).read_text(encoding="utf-8"))
    assert intrinsic["provenance"]["origin"] == sweep_origin("intrinsic")
    assert intrinsic["updated_at"] == intrinsic["provenance"]["at"]
    assert parse_iso(intrinsic["updated_at"]).tzinfo is not None

    session = _load(ds)
    resolution = session.loaded_calibration.resolution
    started = []
    solver = CalibrationExtrinsicSolver(session, (7, 7), thread_pool=SimpleNamespace(start=started.append))
    assert solver.solve(_stereo_samples())
    task = started[0]
    results = []
    task.signals.completed.connect(results.append)
    task.signals.failed.connect(lambda message: results.append({"failed": message}))
    task.run()
    assert results and "failed" not in results[0], results

    extrinsic_path = ds / config.calibration_extrinsic_filename
    extrinsic = yaml.safe_load(extrinsic_path.read_text(encoding="utf-8"))
    assert extrinsic["provenance"]["origin"] == sweep_origin("stereo")
    assert parse_iso(extrinsic["updated_at"]).tzinfo is not None
    assert extrinsic["intrinsic_ref"] == {
        "file": config.calibration_intrinsic_filename,
        "solved_at": resolution.intrinsic.record()["solved_at"],
        "sha256": resolution.intrinsic.sha256,
    }
    assert resolve_calibration(ds).extrinsic_stale is False

    # The intrinsics change afterwards: the extrinsic was solved with other ones.
    intrinsic["channels"]["lwir"]["reprojection_error"] = 9.9
    (ds / config.calibration_intrinsic_filename).write_text(yaml.safe_dump(intrinsic), encoding="utf-8")
    assert resolve_calibration(ds).extrinsic_stale is True

    # An extrinsic written before intrinsic_ref existed: unknown, never a guess.
    del extrinsic["intrinsic_ref"]
    extrinsic_path.write_text(yaml.safe_dump(extrinsic), encoding="utf-8")
    assert resolve_calibration(ds).extrinsic_stale is None


# --- other written times -------------------------------------------------------------

def test_the_stereo_alignment_records_a_generated_stamp(workspace):
    from backend.services.calibration.calibration_resolver import (CalibrationResolution, CalibrationSource,
                                                                   LoadedCalibration)
    from backend.services.stereo_alignment_export import PARALLAX_SOURCE_AUTO, export_stereo_alignment

    ds = vh.make_dataset(workspace / "ds", ["b1"])
    camera = {"camera_matrix": K.tolist(), "distortion": [0.0] * 5, "image_size": [W, H]}
    extrinsic = {"rotation": np.eye(3).tolist(), "translation": [-4.0, 0.0, 0.0]}
    calibration = LoadedCalibration(
        resolution=CalibrationResolution(ds, CalibrationSource.OWN), matrices={"lwir": camera, "visible": camera},
        extrinsic=extrinsic, pattern_size=None, square_size=None,
        image_size={"lwir": (W, H), "visible": (W, H)}, file_metadata={},
    )
    assert export_stereo_alignment(ds, calibration, parallax_offset=(0.0, 0.0),
                                   parallax_source=PARALLAX_SOURCE_AUTO, apply_parallax=True,
                                   reference_depth_m=10.0, square_size_mm=30.0)

    written = yaml.safe_load((ds / get_config().stereo_alignment_filename).read_text(encoding="utf-8"))
    assert written["generated"]["origin"] == provenance_mod.ORIGIN_GUI
    assert parse_iso(written["generated"]["at"]).tzinfo is not None
    assert not set(get_metadata_fields()) & set(written)


def test_the_summary_timestamp_is_the_metadata_of_the_write():
    summary = SummaryCache()
    summary.update_timestamp()
    assert set(get_metadata_fields()) <= set(summary.dataset_info)
