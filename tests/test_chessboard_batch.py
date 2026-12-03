"""run_chessboard_detection: headless chessboard detection over one dataset.

analyze_base is faked (no image is decoded) except in the last test, which runs the real
OpenCV detection on synthetic boards. The function writes corner files only; opening the
dataset afterwards (DatasetSession.load) turns them into automatic candidates with results.
"""
import threading
import time
from pathlib import Path

import cv2
import pytest

import backend.utils.cache as app_cache
from backend.dataset_loader import DatasetLoader
from backend.services.cache_writer import write_cache_payload
from backend.services.calibration import chessboard_batch
from backend.services.calibration.chessboard_batch import run_chessboard_detection
from backend.services.calibration_corners_io import get_corners_file, load_corners, save_corners
from backend.services.collection import DatasetRef
from backend.services.dataset_lock import LockRefusal
from backend.services.dataset_session import DatasetSession
from backend.services.progress_reporter import NullReporter
from common.provenance import ORIGIN_CLI, ORIGIN_MANUAL
from common.reasons import REASON_BLURRY
from config import get_config
from chessboard_helpers import make_chessboard
from lock_helpers import hold_in_subprocess
from viewer_harness import make_dataset, prepare_dataset

CORNERS = [[0.1, 0.2], [0.3, 0.4]]


def _found(lwir=True, visible=True):
    """A fake analyze_base outcome: (results, corners, errors)."""
    corners = {"lwir": CORNERS if lwir else None, "visible": CORNERS if visible else None,
               "image_size": {"lwir": (16, 16), "visible": (16, 16)}}
    return {"lwir": lwir, "visible": visible}, corners, {}


@pytest.fixture
def detections(monkeypatch):
    """Fake analyze_base: outcome per base from the dict (both channels found by default);
    the dict's ``calls`` list records the detected bases."""
    outcomes = {}
    calls = []

    def fake(source, base, pattern_size):
        calls.append(base)
        assert source.get_image_path(base, "lwir") and source.get_image_path(base, "visible")
        outcome = outcomes.get(base, _found())
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(chessboard_batch, "analyze_base", fake)
    outcomes["calls"] = calls
    return outcomes


def _ref(ds: Path) -> DatasetRef:
    loader = DatasetLoader(str(ds))
    loader.load_dataset()
    return DatasetRef("", ds, loader)


def _run(ds: Path, **kwargs):
    kwargs.setdefault("cancel", threading.Event())
    return run_chessboard_detection(_ref(ds), pattern_size=(7, 7), workers=kwargs.pop("workers", 2),
                                    reporter=NullReporter(), **kwargs)


def _corner_files(ds: Path):
    calib = ds / get_config().calibration_corners_dir
    return sorted(p.relative_to(calib).with_suffix("").as_posix() for p in calib.rglob("*.yaml")) \
        if calib.is_dir() else []


def _files(root: Path):
    """Every file under root (name -> mtime), the dataset lock file left out."""
    lock = get_config().dataset_lock_filename
    return {p.relative_to(root).as_posix(): p.stat().st_mtime_ns
            for p in root.rglob("*") if p.is_file() and p.name != lock}


def _file_state(path: Path):
    return (path.stat().st_mtime_ns, path.stat().st_size) if path.exists() else None


def test_detected_bases_get_corner_files_and_open_as_auto_candidates(tmp_path, detections):
    ds = make_dataset(tmp_path / "ds", ["b1", "b2", "b3"])
    prepare_dataset(ds, {})
    detections["b2"] = _found(lwir=True, visible=False)
    detections["b3"] = _found(lwir=False, visible=False)
    cache_file = ds / get_config().dataset_cache_filename
    before = _file_state(cache_file)
    global_before = _file_state(app_cache.CACHE_FILE)

    stats = _run(ds)

    assert (stats.targets, stats.saved, stats.both, stats.lwir_only, stats.none) == (3, 2, 1, 1, 1)
    assert _corner_files(ds) == ["b1", "b2"]  # no board found on a non-candidate: no file
    assert load_corners(ds, "b1")["provenance"]["origin"] == ORIGIN_CLI
    assert load_corners(ds, "b1")["image_size"] == {"lwir": (16, 16), "visible": (16, 16)}
    assert _file_state(cache_file) == before, ".image_labels.yaml is never written"
    assert _file_state(app_cache.CACHE_FILE) == global_before, "the global cache is never written"

    session = DatasetSession()
    assert session.load(ds)
    calibration = session.state.cache_data["calibration"]
    assert set(calibration) == {"b1", "b2"}
    assert calibration["b1"]["auto"] is True
    assert calibration["b1"]["results"] == {"lwir": True, "visible": True}
    assert calibration["b2"]["results"] == {"lwir": True, "visible": False}
    assert calibration["b1"]["provenance"]["candidate"]["origin"] == ORIGIN_CLI
    assert session.state.calibration_count_auto == 2
    assert session.state.calibration_count_manual == 0


def test_marked_and_single_channel_bases_are_skipped(tmp_path, detections):
    ds = make_dataset(tmp_path / "ds", ["b1", "b2"])
    prepare_dataset(ds, {"b2": REASON_BLURRY})
    # Added after the open, so the viewer has not tagged it missing_pair
    cv2.imwrite(str(ds / "lwir" / "solo.png"), cv2.imread(str(ds / "lwir" / "b1.png")))

    stats = _run(ds)

    assert detections["calls"] == ["b1"]
    assert (stats.total, stats.skipped_marked, stats.skipped_missing_pair, stats.targets) == (3, 1, 1, 1)
    assert _corner_files(ds) == ["b1"]


def test_candidates_with_results_and_pending_corner_files_are_not_redetected(tmp_path, detections):
    ds = make_dataset(tmp_path / "ds", ["done", "empty", "nofind", "pending", "new"])
    session = DatasetSession()
    assert session.load(ds)
    session.state.set_calibration_candidate("done", True, origin=ORIGIN_MANUAL)
    session.state.record_calibration_detection("done", {"lwir": True, "visible": False},
                                               {"lwir": CORNERS}, origin=ORIGIN_MANUAL)
    session.state.set_calibration_candidate("empty", True, origin=ORIGIN_MANUAL)
    session.state.set_calibration_candidate("nofind", True, origin=ORIGIN_MANUAL)
    session.mark_cache_dirty()
    write_cache_payload(session.snapshot_cache_payload())
    save_corners(ds, "pending", {"lwir": CORNERS})  # an earlier run's file, not opened yet
    detections["nofind"] = _found(lwir=False, visible=False)

    stats = _run(ds)

    assert sorted(detections["calls"]) == ["empty", "new", "nofind"]
    assert stats.skipped_done == 2
    # A candidate keeps its corner file even when nothing was found, as in the GUI.
    assert _corner_files(ds) == ["empty", "new", "nofind", "pending"]
    calibration = DatasetSession()
    assert calibration.load(ds)
    entries = calibration.state.cache_data["calibration"]
    assert entries["empty"]["auto"] is False  # the manual candidate stays manual
    assert entries["empty"]["results"] == {"lwir": True, "visible": True}
    assert entries["nofind"]["results"] == {"lwir": False, "visible": False}
    assert entries["done"]["results"] == {"lwir": True, "visible": False}


def test_limit_keeps_the_first_targets(tmp_path, detections):
    ds = make_dataset(tmp_path / "ds", ["b1", "b2", "b3"])

    stats = _run(ds, limit=2)

    assert stats.targets == 2
    assert _corner_files(ds) == ["b1", "b2"]


def test_a_detection_error_is_counted_and_the_others_saved(tmp_path, detections):
    ds = make_dataset(tmp_path / "ds", ["b1", "b2", "b3"])
    detections["b2"] = RuntimeError("cannot read")
    results, corners, _ = _found(visible=False)
    detections["b3"] = (results, corners, {"visible": "boom"})

    stats = _run(ds)

    assert stats.errors == 2
    assert _corner_files(ds) == ["b1", "b3"]


def test_a_candidate_whose_detection_fails_in_both_channels_gets_no_corner_file(tmp_path, detections):
    """A read error is not "no board": the candidate keeps no results, so a later run retries it."""
    ds = make_dataset(tmp_path / "ds", ["b1", "b2"])
    session = DatasetSession()
    assert session.load(ds)
    for base in ("b1", "b2"):
        session.state.set_calibration_candidate(base, True, origin=ORIGIN_MANUAL)
    session.mark_cache_dirty()
    write_cache_payload(session.snapshot_cache_payload())
    no_results = {"lwir": None, "visible": None}
    detections["b1"] = (no_results, {"lwir": None, "visible": None}, {"lwir": "boom", "visible": "boom"})
    detections["b2"] = ({"lwir": None, "visible": False}, {"lwir": None, "visible": None}, {"lwir": "boom"})

    stats = _run(ds)

    assert (stats.errors, stats.saved, stats.none) == (2, 1, 1)  # b2's visible channel was read
    assert _corner_files(ds) == ["b2"]
    reopened = DatasetSession()
    assert reopened.load(ds)
    assert reopened.state.cache_data["calibration"]["b1"]["results"] == {}
    detections["calls"].clear()
    _run(ds)
    assert detections["calls"] == ["b1"]


def test_cancel_drops_the_queued_detections_without_waiting_for_the_running_one(tmp_path, monkeypatch):
    ds = make_dataset(tmp_path / "ds", [f"b{i}" for i in range(4)])
    cancel, release = threading.Event(), threading.Event()
    calls = []

    def fake(source, base, pattern_size):
        calls.append(base)
        if len(calls) == 1:
            cancel.set()  # Ctrl+C while the only worker is busy
            release.wait(5)
        return _found()

    monkeypatch.setattr(chessboard_batch, "analyze_base", fake)
    # The running detection ends only well after the run has seen the cancel.
    timer = threading.Timer(5 * chessboard_batch._CANCEL_POLL_S, release.set)
    timer.start()
    try:
        stats = _run(ds, cancel=cancel, workers=1)
    finally:
        release.set()
        timer.cancel()

    assert stats.cancelled is True
    assert calls == ["b0"], "the queued detections were dropped before a worker took them"
    assert _corner_files(ds) == ["b0"], "the running detection is kept"


def test_cancel_midway_keeps_the_finished_bases_and_no_partial_file(tmp_path, monkeypatch):
    bases = [f"b{i}" for i in range(6)]
    ds = make_dataset(tmp_path / "ds", bases)
    cancel = threading.Event()
    calls = []

    def fake(source, base, pattern_size):
        calls.append(base)
        if len(calls) == 1:
            cancel.set()
        else:
            time.sleep(0.05)
        return _found()

    monkeypatch.setattr(chessboard_batch, "analyze_base", fake)

    stats = _run(ds, cancel=cancel, workers=1)

    assert stats.cancelled is True
    saved = _corner_files(ds)
    assert "b0" in saved and len(saved) == stats.saved < len(bases)
    assert len(calls) < len(bases), "pending detections are dropped"
    calib = ds / get_config().calibration_corners_dir
    assert not [p for p in calib.iterdir() if p.suffix != ".yaml"], "no temp or partial file"
    assert all(load_corners(ds, base)["lwir"] == CORNERS for base in saved)


def test_dry_run_counts_and_writes_nothing(tmp_path, detections):
    ds = make_dataset(tmp_path / "ds", ["b1", "b2"])
    prepare_dataset(ds, {"b2": REASON_BLURRY})
    before = {p.relative_to(ds).as_posix() for p in ds.rglob("*")}

    stats = _run(ds, dry_run=True)

    assert (stats.targets, stats.skipped_marked, stats.locked_out) == (1, 1, None)
    assert detections["calls"] == []
    assert {p.relative_to(ds).as_posix() for p in ds.rglob("*")} == before


def test_a_dataset_in_use_is_reported_and_left_alone(tmp_path, detections):
    ds = make_dataset(tmp_path / "ds", ["b1"])
    before = _files(ds)
    with hold_in_subprocess([ds]) as proc:
        stats = _run(ds)
        dry = _run(ds, dry_run=True)

    assert stats.locked_out.refusal is LockRefusal.IN_USE and stats.locked_out.holder.pid == proc.pid
    assert stats.saved == 0 and detections["calls"] == []
    assert _files(ds) == before
    assert dry.locked_out.refusal is LockRefusal.IN_USE and dry.targets == 1


def test_a_dataset_that_cannot_be_locked_is_reported_and_left_alone(tmp_path, detections):
    ds = make_dataset(tmp_path / "ds", ["b1"])
    before = _files(ds)
    ds.chmod(0o555)  # read-only: its lock file cannot be created
    try:
        stats = _run(ds)
    finally:
        ds.chmod(0o755)

    assert stats.locked_out.refusal is LockRefusal.UNAVAILABLE  # skipped, not raised
    assert stats.saved == 0 and detections["calls"] == []
    assert _files(ds) == before


def test_real_opencv_detection_on_two_synthetic_boards(tmp_path):
    ds = tmp_path / "ds"
    for base in ("b1", "b2"):
        make_chessboard(ds / "lwir" / f"{base}.png")
        make_chessboard(ds / "visible" / f"{base}.png", border=50)

    stats = _run(ds, workers=2)

    assert (stats.both, stats.saved, stats.errors) == (2, 2, 0)
    for base in ("b1", "b2"):
        corners = load_corners(ds, base)
        assert len(corners["lwir"]) == len(corners["visible"]) == 49
        assert corners["image_size"] == {"lwir": (400, 400), "visible": (420, 420)}
        assert get_corners_file(ds, base).is_file()
