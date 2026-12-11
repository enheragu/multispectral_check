"""scripts/detect_chessboards_cli.py: the chessboard command on real dataset layouts, through
cli.run as the script runs it; only the detection (chessboard_batch.analyze_base) is faked."""
import importlib.util
import signal
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

import backend.utils.cache as app_cache
from backend.services.calibration import chessboard_batch
from backend.services.calibration_corners_io import load_corners
from backend.services.dataset_session import DatasetSession
from backend.utils import cli
from common import log_utils
from common.provenance import ORIGIN_CLI
from common.reasons import REASON_BLURRY
from config import get_config
from lock_helpers import hold_in_subprocess
from viewer_harness import make_dataset, prepare_dataset

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "detect_chessboards_cli.py"
_spec = importlib.util.spec_from_file_location("detect_chessboards_cli", _SCRIPT)
detect_cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(detect_cli)

CORNERS = [[0.1, 0.2], [0.3, 0.4]]


@pytest.fixture(autouse=True)
def cli_state(monkeypatch, tmp_path):
    """Restore the log level and log file; the default CLI log goes under tmp_path/project
    instead of the repository's logs/."""
    monkeypatch.setattr(log_utils, "_LOG_LEVEL", log_utils._LOG_LEVEL)
    monkeypatch.setattr(log_utils, "_LOG_FILE", None)
    monkeypatch.setattr(cli, "_PROJECT_ROOT", tmp_path / "project")
    yield
    if log_utils._LOG_FILE is not None:
        log_utils._LOG_FILE.close()


def _image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((16, 16, 3), 128, np.uint8))


@pytest.fixture
def workspace(tmp_path):
    """ws/solo with every image layout, and the collection ws/col with ws/col/x and the
    nested child ws/col/grp/y.

    solo: a (jpg), b (lwir_/visible_ prefixes), seq1/c (subfolder), d (in to_delete),
    e (lwir only: tagged missing_pair on open), f (tagged blurry).
    """
    ws = tmp_path / "ws"
    solo = ws / "solo"
    for channel in ("lwir", "visible"):
        _image(solo / channel / "a.jpg")
        _image(solo / channel / f"{channel}_b.png")
        _image(solo / channel / "seq1" / "c.png")
        _image(solo / get_config().to_delete_dir / channel / "d.png")
        _image(solo / channel / "f.png")
    _image(solo / "lwir" / "e.png")
    prepare_dataset(solo, {"f": REASON_BLURRY})
    make_dataset(ws / "col" / "x", ["x1"])
    make_dataset(ws / "col" / "grp" / "y", ["y1", "y2"])
    return ws


@pytest.fixture
def detections(monkeypatch):
    """Fake analyze_base: both channels found, except the bases in ``fail`` (raises); records
    each detected (dataset, base) in ``calls``."""
    state = {"calls": [], "fail": set()}

    def fake(source, base, pattern_size):
        assert source.get_image_path(base, "lwir") and source.get_image_path(base, "visible")
        state["calls"].append((source.root_dir.name, base))
        if base in state["fail"]:
            raise RuntimeError("unreadable image")
        corners = {"lwir": CORNERS, "visible": CORNERS, "image_size": {"lwir": (16, 16), "visible": (16, 16)}}
        return {"lwir": True, "visible": True}, corners, {}

    monkeypatch.setattr(chessboard_batch, "analyze_base", fake)
    return state


def _run(*argv) -> int:
    return cli.run(lambda: detect_cli.main([str(a) for a in argv]))


def test_help_offers_limit_and_workers(capsys):
    with pytest.raises(SystemExit) as exc:
        detect_cli.main(["--help"])
    assert exc.value.code == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "--limit" in out and "--workers" in out


def _files(root: Path):
    return {p.relative_to(root).as_posix(): p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}


def _mtime(path: Path):
    return path.stat().st_mtime_ns if path.exists() else None


def _corner_files(root: Path):
    """Corner files under root, relative to it, without suffix."""
    return sorted(p.relative_to(root).with_suffix("").as_posix()
                  for p in root.rglob("*.yaml") if get_config().calibration_corners_dir in p.parts)


def test_a_workspace_run_writes_corner_files_only_for_the_eligible_images(workspace, detections, capsys):
    cache_file = workspace / "solo" / get_config().dataset_cache_filename
    cache_before = cache_file.stat().st_mtime_ns
    global_before = _mtime(app_cache.CACHE_FILE)

    code = _run(workspace, "-q", "--workers", "2")

    assert code == cli.EXIT_OK
    assert _corner_files(workspace) == [
        "col/grp/y/calibration/y1", "col/grp/y/calibration/y2", "col/x/calibration/x1",
        "solo/calibration/a", "solo/calibration/b", "solo/calibration/seq1/c",
    ]
    assert load_corners(workspace / "solo", "seq1/c")["provenance"]["origin"] == ORIGIN_CLI
    assert cache_file.stat().st_mtime_ns == cache_before, ".image_labels.yaml is never written"
    assert not (workspace / "col" / "x" / get_config().dataset_cache_filename).exists()
    assert _mtime(app_cache.CACHE_FILE) == global_before, "the global cache is never written"
    out = capsys.readouterr().out
    assert "6 corner file(s) from 6 image(s)" in out
    solo_line = next(line for line in out.splitlines() if line.startswith(f"{workspace / 'solo'}:"))
    assert "3 corner file(s) from 3 image(s)" in solo_line
    assert "skipped: 2 tagged for delete" in solo_line  # f, and e (tagged missing_pair on open)

    # Opening the datasets imports them as automatic candidates with results, origin cli.
    for ds, detected in ((workspace / "solo", {"a", "b", "seq1/c"}), (workspace / "col" / "grp" / "y", {"y1", "y2"})):
        session = DatasetSession()
        assert session.load(ds)
        calibration = session.state.cache_data["calibration"]
        assert set(calibration) == detected
        assert session.state.calibration_count_auto == len(detected)
        assert session.state.calibration_count_manual == 0
        for entry in calibration.values():
            assert entry["auto"] is True and entry["results"] == {"lwir": True, "visible": True}
            assert entry["provenance"]["candidate"]["origin"] == ORIGIN_CLI

    # A second run finds everything already detected.
    detections["calls"].clear()
    assert _run(workspace, "-q") == cli.EXIT_OK
    assert detections["calls"] == []


def test_a_nested_collection_child_is_selected_by_its_key(workspace, detections):
    assert _run(workspace, "--only", "col/grp/*", "-q") == cli.EXIT_OK
    assert _corner_files(workspace) == ["col/grp/y/calibration/y1", "col/grp/y/calibration/y2"]
    assert {dataset for dataset, _ in detections["calls"]} == {"y"}


def test_a_collection_run_shows_up_when_the_collection_is_opened(workspace, detections, capsys):
    col = workspace / "col"

    assert _run(col, "--workers", "2", "-q") == cli.EXIT_OK
    assert "Open the datasets (or their collection) in the viewer" in capsys.readouterr().out

    session = DatasetSession()
    assert session.load_collection(col)
    calibration = session.state.cache_data["calibration"]
    assert set(calibration) == {"x/x1", "grp/y/y1", "grp/y/y2"}
    for entry in calibration.values():
        assert entry["auto"] is True and entry["results"] == {"lwir": True, "visible": True}
        assert entry["provenance"]["detection"]["origin"] == ORIGIN_CLI
    session.distribute_to_children()
    child = DatasetSession()
    assert child.load(col / "grp" / "y")
    assert set(child.state.cache_data["calibration"]) == {"y1", "y2"}


def test_a_second_ctrl_c_aborts_without_running_the_queued_detections(workspace, monkeypatch):
    """The first Ctrl+C drops the queued detections and waits for the running one; the second
    one aborts. Neither runs the queued detections."""
    started, release = threading.Event(), threading.Event()
    calls = []

    def fake(source, base, pattern_size):
        calls.append(base)
        if len(calls) == 1:
            started.set()
            release.wait(5)
        corners = {"lwir": CORNERS, "visible": CORNERS}
        return {"lwir": True, "visible": True}, corners, {}

    monkeypatch.setattr(chessboard_batch, "analyze_base", fake)
    main_thread = threading.main_thread().ident

    def press_ctrl_c_twice():
        started.wait(5)
        signal.pthread_kill(main_thread, signal.SIGINT)
        deadline = time.monotonic() + 5
        while not (cli._cancel is not None and cli._cancel.is_set()) and time.monotonic() < deadline:
            time.sleep(0.01)
        signal.pthread_kill(main_thread, signal.SIGINT)
        time.sleep(0.3)
        release.set()  # the running detection ends; the run then exits

    presser = threading.Thread(target=press_ctrl_c_twice)
    presser.start()
    try:
        code = _run(workspace / "solo", "--workers", "1", "-q")
    finally:
        release.set()
        presser.join()

    assert code == cli.EXIT_INTERRUPTED
    assert len(calls) == 1, "the queued detections were dropped, not run"


def test_only_and_limit_restrict_the_targets(workspace, detections):
    assert _run(workspace, "--only", "solo", "--limit", "2", "-q") == cli.EXIT_OK
    assert _corner_files(workspace) == ["solo/calibration/a", "solo/calibration/b"]


def test_dry_run_lists_and_writes_nothing(workspace, detections, capsys):
    before = _files(workspace)

    assert _run(workspace, "--dry-run") == cli.EXIT_OK

    assert _files(workspace) == before
    assert detections["calls"] == []
    assert "Dry run: 6 image(s) would be detected" in capsys.readouterr().out


def test_a_failed_detection_exits_1_and_the_others_are_saved(workspace, detections, capsys):
    detections["fail"].add("b")

    assert _run(workspace / "solo", "-q") == cli.EXIT_FAILURES
    assert _corner_files(workspace) == ["solo/calibration/a", "solo/calibration/seq1/c"]
    assert "1 error(s)" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [
    ["--only", "nothing*"],
    ["--workers", "0"],
    ["--limit", "-1"],
    ["--overwrite"],
    ["--redetect"],
])
def test_usage_errors_exit_2_and_write_nothing(workspace, detections, argv):
    before = _files(workspace)
    with pytest.raises(SystemExit) as exc:
        _run(workspace, *argv)
    assert exc.value.code == cli.EXIT_USAGE
    assert _files(workspace) == before


def test_a_missing_path_exits_2(tmp_path, detections):
    with pytest.raises(SystemExit) as exc:
        _run(tmp_path / "nope")
    assert exc.value.code == cli.EXIT_USAGE


def test_a_held_dataset_is_skipped_the_others_written_and_exit_3(workspace, detections, capsys):
    held = workspace / "col" / "x"
    with hold_in_subprocess([held]) as proc:
        code = _run(workspace, "-q")

    assert code == cli.EXIT_LOCKED_OUT
    assert not (held / get_config().calibration_corners_dir).exists()
    assert "solo/calibration/a" in _corner_files(workspace)
    assert "col/grp/y/calibration/y1" in _corner_files(workspace)
    err = capsys.readouterr().err
    assert f"pid {proc.pid}" in err and "--only x" in err


def test_the_total_adds_every_counter_of_the_runs():
    runs = [chessboard_batch.ChessboardBatchStats(**{name: i + 1 for name in detect_cli._COUNTERS})
            for i in range(2)]
    total = detect_cli._total(runs)
    assert detect_cli._COUNTERS  # derived from the dataclass, not empty
    assert {name: getattr(total, name) for name in detect_cli._COUNTERS} == {
        name: 3 for name in detect_cli._COUNTERS}
    assert set(detect_cli._COUNTERS) >= {"targets", "saved", "errors", "skipped_done"}


def test_a_dataset_whose_cache_file_cannot_be_read_is_skipped_and_reported(workspace, detections, capsys):
    """Its marks and candidates are unknown: read as empty, images tagged for delete would be
    detected and their corner files would make them candidates at the next open."""
    solo = workspace / "solo"
    cache = solo / get_config().dataset_cache_filename
    cache.write_text("<<<<<<< HEAD\n" + cache.read_text(encoding="utf-8"), encoding="utf-8")

    code = _run(workspace, "-q")

    assert code == cli.EXIT_LOCKED_OUT  # skipped, as a dataset that could not be locked
    assert not [f for f in _corner_files(workspace) if f.startswith("solo/")]
    assert {dataset for dataset, _ in detections["calls"]} == {"x", "y"}
    out = capsys.readouterr().out
    solo_line = next(line for line in out.splitlines() if line.startswith(f"{solo}:"))
    assert "cannot be read" in solo_line and "skipped" in solo_line
    assert "3 corner file(s) from 3 image(s)" in out  # the other datasets only


def test_corner_files_that_could_not_be_written_are_not_reported_as_written(workspace, detections, monkeypatch, capsys):
    monkeypatch.setattr(chessboard_batch, "save_corners", lambda *args, **kwargs: False)  # a full disk

    code = _run(workspace / "col" / "x", "-q")

    assert code == cli.EXIT_FAILURES
    out = capsys.readouterr().out
    assert "0 corner file(s) from 1 image(s)" in out and "1 not written" in out
