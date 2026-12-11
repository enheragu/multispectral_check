"""Adversarial audit of the calibration solve: synthetic views of KNOWN cameras and stereo pose.

Two cameras of different resolution and lens (LWIR 640x480 with barrel distortion, visible
1600x1200) look at the 7x7 board from 12 (or more) poses; the visible camera sits at a known
(R, T) from the LWIR one, T given in metres and converted to squares with a 60 mm square, as
the solver works in unit squares. The corners get 0.1 px of Gaussian noise. Every solve runs
the real QRunnable tasks synchronously (``task.run()``) and writes into a temporary workspace.

The first tests pin paths no other test covers (full solve through the files and the resolver,
determinism, a pair whose corner order differs between the channels). The others reproduce
defects the audit found and the third round of fixes closed (each one failed before it).
"""
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pytest
import yaml

pytest.importorskip("PyQt6")

import viewer_harness as vh
from backend.services.calibration import calibration_report_cache
from backend.services.calibration.calibration_extrinsic_solver import (CalibrationExtrinsicSample,
                                                                       _CalibrationExtrinsicTask)
from backend.services.calibration.calibration_resolver import (SQUARE_SIZE_FROM_FILE, SolveSquareSize,
                                                               effective_square_size_mm, load_calibration,
                                                               resolve_calibration, square_size_for_solve)
from backend.services.calibration.calibration_solver import CalibrationSample, _CalibrationSolverTask
from backend.services.calibration.channel_projection import StereoGeometry
from backend.services.calibration_corners_io import delete_corners, load_corners, save_corners
from common.yaml_utils import save_yaml
from config import get_config

CONFIG = get_config()
PATTERN = (7, 7)
LWIR_SIZE = (640, 480)
VIS_SIZE = (1600, 1200)
K_LWIR = np.array([[550.0, 0.0, 318.0], [0.0, 552.0, 243.0], [0.0, 0.0, 1.0]])
D_LWIR = np.array([-0.25, 0.08, 0.001, -0.0005, 0.0])
K_VIS = np.array([[1400.0, 0.0, 805.0], [0.0, 1402.0, 596.0], [0.0, 0.0, 1.0]])
D_VIS = np.array([0.05, -0.10, 0.0, 0.0, 0.0])
R_TRUE, _ = cv2.Rodrigues(np.array([np.deg2rad(1.0), np.deg2rad(2.0), 0.0]))
SQUARE_MM = 60.0                                  # config.chessboard_square_size_mm
T_TRUE_M = np.array([-0.12, 0.01, 0.005])         # LWIR -> visible, metres
T_TRUE_SQ = T_TRUE_M / (SQUARE_MM / 1000.0)       # what the solver must find, in squares
NOISE_PX = 0.1

# Board poses: rotation vector (rad) and board centre (squares) in the LWIR frame. All seen
# whole by both cameras, spread over tilt, distance (18-32 squares = 1.1-1.9 m) and position.
POSES = [
    (0.35, 0.0, 0.05, -2, -1, 22), (-0.35, 0.0, -0.05, 2, 1, 24), (0.0, 0.35, 0.1, -3, 2, 20),
    (0.0, -0.35, 0.0, 3, -2, 26), (0.3, 0.25, 0.0, 0, 0, 18), (-0.25, 0.3, 0.05, -4, 3, 30),
    (0.25, -0.3, -0.1, 4, -3, 28), (-0.3, -0.25, 0.0, 0, 4, 21), (0.15, 0.1, 0.2, -5, 0, 32),
    (-0.1, 0.15, -0.2, 5, 0, 19), (0.4, 0.1, 0.0, 0, -4, 25), (-0.15, -0.4, 0.1, -2, -3, 23),
]

Pair = Tuple[np.ndarray, np.ndarray]  # (LWIR pixels, visible pixels), (49, 2) each


@pytest.fixture(autouse=True)
def qt_app(tmp_path, monkeypatch):
    """The solver tasks are QRunnables with QObject signals: a QApplication must exist."""
    cv2.setNumThreads(1)
    vh.isolate_app_home(tmp_path, monkeypatch)


def _object_points() -> np.ndarray:
    cols, rows = PATTERN
    grid = np.zeros((rows * cols, 3), np.float64)
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    return grid


def _project(pose: Sequence[float], rng: np.random.Generator, noise: float = NOISE_PX) -> Pair:
    """The board at ``pose`` seen by both cameras (raw pixels, with lens distortion and noise)."""
    rx, ry, rz, cx, cy, z = pose
    rvec = np.array([rx, ry, rz])
    rotation, _ = cv2.Rodrigues(rvec)
    tvec = (np.array([cx, cy, z]) - rotation @ np.array([3.0, 3.0, 0.0])).reshape(3, 1)
    lwir = cv2.projectPoints(_object_points(), rvec, tvec, K_LWIR, D_LWIR)[0].reshape(-1, 2)
    vis_rvec, _ = cv2.Rodrigues(R_TRUE @ rotation)
    vis_tvec = R_TRUE @ tvec + T_TRUE_SQ.reshape(3, 1)
    vis = cv2.projectPoints(_object_points(), vis_rvec, vis_tvec, K_VIS, D_VIS)[0].reshape(-1, 2)
    return lwir + rng.normal(0.0, noise, lwir.shape), vis + rng.normal(0.0, noise, vis.shape)


def _pairs(poses: Sequence[Sequence[float]] = POSES, seed: int = 1) -> List[Pair]:
    rng = np.random.default_rng(seed)
    return [_project(pose, rng) for pose in poses]


def _random_poses(count: int, seed: int) -> List[Tuple[float, ...]]:
    """``count`` extra poses fully inside both images (deterministic)."""
    rng = np.random.default_rng(seed)
    poses: List[Tuple[float, ...]] = []
    while len(poses) < count:
        pose = (rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), rng.uniform(-0.2, 0.2),
                rng.uniform(-5, 5), rng.uniform(-4, 4), rng.uniform(18, 32))
        lwir, vis = _project(pose, rng, noise=0.0)
        if all(((pts > 0) & (pts < size)).all() for pts, size in ((lwir, LWIR_SIZE), (vis, VIS_SIZE))):
            poses.append(pose)
    return poses


def _norm(pixels: np.ndarray, size: Tuple[int, int]) -> List[List[float]]:
    """Corners as the corner files store them: fractions of the image width and height."""
    return [[float(u) / size[0], float(v) / size[1]] for u, v in pixels]


def _intrinsic_samples(pairs: Sequence[Pair]) -> List[CalibrationSample]:
    samples = []
    for i, (lwir, vis) in enumerate(pairs):
        samples.append(CalibrationSample(f"b{i:02d}", "lwir", _norm(lwir, LWIR_SIZE), LWIR_SIZE))
        samples.append(CalibrationSample(f"b{i:02d}", "visible", _norm(vis, VIS_SIZE), VIS_SIZE))
    return samples


def _extrinsic_samples(pairs: Sequence[Pair]) -> List[CalibrationExtrinsicSample]:
    return [CalibrationExtrinsicSample(f"b{i:02d}", _norm(lwir, LWIR_SIZE), _norm(vis, VIS_SIZE), LWIR_SIZE, VIS_SIZE)
            for i, (lwir, vis) in enumerate(pairs)]


def _run(task) -> Tuple[str, object]:
    """Run a solver task on this thread: ("completed", payload) or ("failed", message)."""
    events: List[Tuple[str, object]] = []
    task.signals.completed.connect(lambda payload: events.append(("completed", payload)))
    task.signals.failed.connect(lambda message: events.append(("failed", message)))
    task.run()
    assert len(events) == 1, events
    return events[0]


def _dataset(tmp_path: Path, settings: Dict = None) -> Path:
    """An empty dataset folder in a workspace (the settings file bounds the resolver's walk)."""
    ws = tmp_path / "ws"
    ws.mkdir(parents=True)
    save_yaml(ws / CONFIG.workspace_settings_filename, {"version": 1, "calibration": settings or {}})
    ds = ws / "ds"
    ds.mkdir()
    return ds


def _solve_intrinsic(ds: Path, samples: List[CalibrationSample], *,
                     square_size_mm: Optional[float] = None) -> Tuple[str, object]:
    """``square_size_mm``: the square side confirmed in the Compute calibration dialog."""
    return _run(_CalibrationSolverTask(ds, PATTERN, samples, square_size_mm=square_size_mm))


def _solve_extrinsic(ds: Path, pairs: Sequence[Pair]) -> Tuple[str, object]:
    """Stereo solve on the dataset's own intrinsics, as CalibrationExtrinsicSolver.solve starts it."""
    resolution = resolve_calibration(ds)
    loaded = load_calibration(resolution)
    task = _CalibrationExtrinsicTask(ds, PATTERN, _extrinsic_samples(pairs), loaded.matrices["lwir"],
                                     loaded.matrices["visible"], intrinsic_ref=resolution.intrinsic.record())
    return _run(task)


def _intrinsic_file(ds: Path) -> Dict:
    path = ds / CONFIG.calibration_intrinsic_filename
    return yaml.safe_load(path.read_text()) if path.exists() else {}


def _rotation_error_deg(rotation) -> float:
    return float(np.rad2deg(np.linalg.norm(cv2.Rodrigues(np.asarray(rotation) @ R_TRUE.T)[0])))


# ---------------------------------------------------------------------------
# Accuracy, units and coherence of a full solve (passing)
# ---------------------------------------------------------------------------

def test_full_solve_recovers_both_cameras_and_the_stereo_pose_in_metres(tmp_path):
    """Intrinsic then stereo solve through the files, read back by the resolver.

    Tolerances: 12 views with 0.1 px noise pin fx/fy to ~0.3 % and the principal point to
    ~2 px (we allow 1 % and 4 px). The stereo rotation comes out within ~0.1 deg and the
    baseline within a few mm (we allow 0.3 deg and 3 % of |T|). End to end, an LWIR pixel of a
    point at 10 m, sent through the saved calibration and the 10 m plane homography, lands
    within ~1 px of where the true visible camera sees it (we allow 2.5 px on a 1600 px image).
    """
    ds = _dataset(tmp_path)
    pairs = _pairs()

    kind, _ = _solve_intrinsic(ds, _intrinsic_samples(pairs))
    assert kind == "completed"
    kind, _ = _solve_extrinsic(ds, pairs)
    assert kind == "completed"

    loaded = load_calibration(resolve_calibration(ds))
    assert loaded.resolution.extrinsic_stale is False
    for channel, true_k, size in (("lwir", K_LWIR, LWIR_SIZE), ("visible", K_VIS, VIS_SIZE)):
        section = loaded.matrices[channel]
        k = np.asarray(section["camera_matrix"])
        assert section["image_size"] == list(size)
        assert section["samples"] == len(pairs) and section["reliable"] is True
        assert abs(k[0, 0] - true_k[0, 0]) / true_k[0, 0] < 0.01
        assert abs(k[1, 1] - true_k[1, 1]) / true_k[1, 1] < 0.01
        assert np.hypot(k[0, 2] - true_k[0, 2], k[1, 2] - true_k[1, 2]) < 4.0

    extrinsic = loaded.extrinsic
    assert _rotation_error_deg(extrinsic["rotation"]) < 0.3
    translation = np.asarray(extrinsic["translation"])  # stored in squares
    assert np.linalg.norm(translation - T_TRUE_SQ) < 0.03 * np.linalg.norm(T_TRUE_SQ)
    assert extrinsic["baseline"] == pytest.approx(float(np.linalg.norm(translation)))

    square_mm, _origin = effective_square_size_mm(loaded)
    assert square_mm == SQUARE_MM
    geometry = StereoGeometry.from_calibration(loaded, square_mm)
    assert np.linalg.norm(geometry.translation_m - T_TRUE_M) < 0.03 * np.linalg.norm(T_TRUE_M)

    xs, ys = np.meshgrid(np.linspace(-3, 3, 7), np.linspace(-2, 2, 5))
    points = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, 10.0)])  # metres, LWIR frame
    lwir_px = cv2.projectPoints(points, np.zeros(3), np.zeros(3), K_LWIR, D_LWIR)[0].reshape(-1, 2)
    vis_true = cv2.projectPoints(points @ R_TRUE.T + T_TRUE_M, np.zeros(3), np.zeros(3), K_VIS, D_VIS)[0].reshape(-1, 2)
    mapped = cv2.perspectiveTransform(geometry.undistort("lwir", lwir_px).reshape(-1, 1, 2),
                                      geometry.homography("lwir", depth_m=10.0)).reshape(-1, 2)
    vis_got = geometry.distort("visible", mapped, VIS_SIZE)
    inside = np.all((vis_true > 0) & (vis_true < VIS_SIZE), axis=1) & np.all((lwir_px > 0) & (lwir_px < LWIR_SIZE), axis=1)
    assert inside.sum() > 20
    assert np.linalg.norm(vis_got - vis_true, axis=1)[inside].max() < 2.5

    # What is saved agrees with itself: the extrinsic error is the RMS of the kept per-pair
    # errors of the errors cache, and every view has its intrinsic error there.
    errors = yaml.safe_load((ds / CONFIG.calibration_errors_filename).read_text())
    kept = [e["stereo_reproj_error"] for e in errors["stereo"]["per_pair_errors"] if not e["rejected"]]
    assert extrinsic["reprojection_error"] == pytest.approx(float(np.sqrt(np.mean(np.square(kept)))))
    for channel in ("lwir", "visible"):
        assert set(errors["channels"][channel]["per_view_errors"]) == {f"b{i:02d}" for i in range(len(pairs))}


def test_two_solves_of_the_same_views_save_the_same_calibration(tmp_path):
    """Determinism: same corners in, same matrices and pose out (the two channels solve in parallel)."""
    pairs = _pairs()
    saved = []
    for name in ("a", "b"):
        ds = _dataset(tmp_path / name)
        assert _solve_intrinsic(ds, _intrinsic_samples(pairs))[0] == "completed"
        assert _solve_extrinsic(ds, pairs)[0] == "completed"
        loaded = load_calibration(resolve_calibration(ds))
        saved.append(({ch: (s["camera_matrix"], s["distortion"]) for ch, s in loaded.matrices.items()},
                      loaded.extrinsic["rotation"], loaded.extrinsic["translation"]))
    assert saved[0] == saved[1]


def test_a_pair_whose_corner_order_is_turned_in_one_channel_is_rejected(tmp_path):
    """The detector orders the corners of the square 7x7 board by image geometry: a board
    turned close to 45 deg in the image can come out with its grid turned 90 deg in one
    channel only. With enough pairs the robust loop drops that pair and the pose stays right.
    (With 12 pairs the same pair keeps every pair, since 10 must stay, and the result is
    flagged unreliable: see the report.)"""
    ds = _dataset(tmp_path)
    pairs = _pairs(POSES + _random_poses(8, seed=3))
    assert _solve_intrinsic(ds, _intrinsic_samples(pairs))[0] == "completed"
    turned = list(pairs)
    lwir, vis = turned[3]
    turned[3] = (lwir, np.rot90(vis.reshape(7, 7, 2)).reshape(-1, 2))

    kind, payload = _solve_extrinsic(ds, turned)

    assert kind == "completed"
    rejected = {e["base"] for e in payload["per_pair_errors"] if e["rejected"]}
    assert "b03" in rejected
    assert _rotation_error_deg(payload["rotation"]) < 0.3
    assert np.linalg.norm(np.asarray(payload["translation"]) - T_TRUE_SQ) < 0.03 * np.linalg.norm(T_TRUE_SQ)
    assert payload["reliable"] is True


# ---------------------------------------------------------------------------
# Defects found by the audit (fixed)
# ---------------------------------------------------------------------------

def test_a_solve_left_with_fewer_than_three_usable_views_is_not_saved_as_reliable(tmp_path):
    """Three LWIR views reach the solver (it needs 3); one has 48 corners, one another image size."""
    ds = _dataset(tmp_path)
    (l0, _), (l1, _), (l2, _) = _pairs()[:3]
    samples = [
        CalibrationSample("b00", "lwir", _norm(l0, LWIR_SIZE), LWIR_SIZE),
        CalibrationSample("b01", "lwir", _norm(l1, LWIR_SIZE)[:-1], LWIR_SIZE),   # 48 corners
        CalibrationSample("b02", "lwir", _norm(l2, (320, 240)), (320, 240)),     # other image size
    ]

    kind, message = _solve_intrinsic(ds, samples)

    lwir = _intrinsic_file(ds).get("channels", {}).get("lwir")
    assert not (lwir and lwir["reliable"] and lwir["samples"] < 3), lwir
    # Nothing is solved or saved, and the failure says why
    assert kind == "failed" and not (ds / CONFIG.calibration_intrinsic_filename).exists()
    assert "only 1 usable view(s), 3 needed" in message
    assert "1 with another number of corners than the 7x7 pattern" in message
    assert "1 of another image size than 640x480" in message


def test_one_view_of_another_image_size_does_not_decide_the_calibration(tmp_path):
    """11 LWIR views at 640x480 and, first in base order, one at 320x240 (a resized frame, or
    a child dataset with another capture size in a collection)."""
    ds = _dataset(tmp_path)
    pairs = _pairs()
    samples = [CalibrationSample("a_odd", "lwir", _norm(pairs[0][0], LWIR_SIZE), (320, 240))]
    samples += [CalibrationSample(f"b{i:02d}", "lwir", _norm(lwir, LWIR_SIZE), LWIR_SIZE)
                for i, (lwir, _vis) in enumerate(pairs[1:], start=1)]

    kind, payload = _solve_intrinsic(ds, samples)

    # Refusing the mixed sizes would do too; solving the odd frame alone would not.
    lwir = _intrinsic_file(ds).get("channels", {}).get("lwir")
    assert lwir is None or (lwir["image_size"] == list(LWIR_SIZE) and lwir["samples"] >= len(pairs) - 1), lwir
    assert kind == "completed"
    assert payload["left_out"] == {"lwir": "1 view(s) left out: 1 of another image size than 640x480"}


@pytest.mark.parametrize("stage", ["intrinsic", "extrinsic"])
def test_a_corrupt_corner_never_gives_a_calibration_saved_as_reliable(tmp_path, stage):
    """One value of one corner file is NaN (a damaged file)."""
    ds = _dataset(tmp_path)
    pairs = _pairs()
    corrupt = _norm(pairs[0][0], LWIR_SIZE)
    corrupt[5] = [float("nan"), 0.5]
    save_corners(ds, "b00", {"lwir": corrupt, "visible": _norm(pairs[0][1], VIS_SIZE)})
    # The corner IO leaves the damaged channel out (it reads as not detected)...
    loaded = load_corners(ds, "b00")
    assert "lwir" not in loaded and len(loaded["visible"]) == 49

    # ...and a solve handed the damaged corners anyway leaves that view out.
    samples = _intrinsic_samples(pairs)
    if stage == "intrinsic":
        samples[0] = CalibrationSample("b00", "lwir", corrupt, LWIR_SIZE)
        kind, payload = _solve_intrinsic(ds, samples)
        saved = _intrinsic_file(ds).get("channels", {}).get("lwir")
        keys = ("camera_matrix", "distortion", "reprojection_error")
        assert payload["left_out"]["lwir"] == "1 view(s) left out: 1 with corner values that are not finite numbers"
    else:
        assert _solve_intrinsic(ds, samples)[0] == "completed"
        stereo_pairs = list(pairs)
        stereo_pairs[0] = (np.asarray(corrupt) * LWIR_SIZE, pairs[0][1])
        kind, payload = _solve_extrinsic(ds, stereo_pairs)
        path = ds / CONFIG.calibration_extrinsic_filename
        saved = yaml.safe_load(path.read_text()) if path.exists() else None
        keys = ("rotation", "translation", "reprojection_error")
        assert payload["left_out"] == {"stereo": "1 pair(s) left out: 1 with corner values that are not finite numbers"}

    assert kind == "completed" and saved["reliable"] and saved["samples"] == len(pairs) - 1
    values = np.hstack([np.ravel(np.asarray(saved[key], dtype=float)) for key in keys])
    assert np.isfinite(values).all(), saved


def test_a_cancelled_intrinsic_solve_leaves_the_previous_calibration(tmp_path, monkeypatch):
    """The cancel arrives while the solver pre-computes the report cache (it reads every corner
    file and runs solvePnP per view: the slowest step after the solve on a large dataset)."""
    ds = _dataset(tmp_path)
    pairs = _pairs()
    assert _solve_intrinsic(ds, _intrinsic_samples(pairs[:8]))[0] == "completed"
    before = (ds / CONFIG.calibration_intrinsic_filename).read_bytes()
    errors_before = (ds / CONFIG.calibration_errors_filename).read_bytes()

    task = _CalibrationSolverTask(ds, PATTERN, _intrinsic_samples(pairs))
    monkeypatch.setattr(calibration_report_cache, "compute_report_data", lambda *_args, **_kwargs: task.cancel())
    kind, message = _run(task)
    assert kind == "failed"  # the cancel is checked after the report data, before any write

    if kind == "failed":  # reported as not done: nothing of it may stay
        assert "cancelled" in str(message)
        assert (ds / CONFIG.calibration_errors_filename).read_bytes() == errors_before
        assert (ds / CONFIG.calibration_intrinsic_filename).read_bytes() == before
    else:  # finished anyway: the errors cache must be this solve's
        errors = yaml.safe_load((ds / CONFIG.calibration_errors_filename).read_text())
        assert len(errors["channels"]["lwir"]["per_view_errors"]) == len(pairs)


def test_a_solved_calibration_keeps_the_square_size_of_its_workspace(tmp_path):
    """The workspace says the board has 30 mm squares; the solve itself is in unit squares."""
    ds = _dataset(tmp_path, settings={"square_size_mm": 30.0})
    loaded_before = load_calibration(resolve_calibration(ds))
    assert effective_square_size_mm(loaded_before)[0] == 30.0  # what the chain gives before a solve

    assert _solve_intrinsic(ds, _intrinsic_samples(_pairs()))[0] == "completed"

    assert effective_square_size_mm(load_calibration(resolve_calibration(ds)))[0] == 30.0
    assert _intrinsic_file(ds)["square_size"] == {"value": 30.0, "unit": "mm"}  # what it was solved with


def test_the_cached_report_follows_the_corner_files(tmp_path):
    ds = _dataset(tmp_path)
    pairs = _pairs()[:6]
    bases = [f"b{i:02d}" for i in range(len(pairs))]
    vh.make_dataset(ds, bases)
    for base, (lwir, vis) in zip(bases, pairs):
        save_corners(ds, base, {"lwir": _norm(lwir, LWIR_SIZE), "visible": _norm(vis, VIS_SIZE)},
                     image_sizes={"lwir": LWIR_SIZE, "visible": VIS_SIZE})
    assert _solve_intrinsic(ds, _intrinsic_samples(pairs))[0] == "completed"  # builds the cache
    loaded = load_calibration(resolve_calibration(ds))
    assert len(calibration_report_cache.report_data(loaded)["lwir_quads"]) == len(bases)

    delete_corners(ds, "b00")  # as a pair moved to the trash
    delete_corners(ds, "b01")

    fresh = calibration_report_cache.compute_report_data(ds, loaded.matrices, loaded.file_metadata)
    assert len(fresh["lwir_quads"]) == len(bases) - 2
    shown = calibration_report_cache.report_data(load_calibration(resolve_calibration(ds)))
    assert len(shown["lwir_quads"]) == len(fresh["lwir_quads"])


# ---------------------------------------------------------------------------
# Through the viewer
# ---------------------------------------------------------------------------

BOTH = {"lwir": True, "visible": True}


@pytest.fixture
def viewer(tmp_path, monkeypatch):
    """Viewer on b1..b5, candidates in both channels with the 7x7 corners of 5 synthetic poses."""
    ws = tmp_path / "vws"
    ws.mkdir()
    bases = ["b1", "b2", "b3", "b4", "b5"]
    ds = vh.make_dataset(ws / "ds", bases)
    vh.prepare_dataset(ds, {})
    view = vh.open_viewer(monkeypatch, ws)
    view._load_dataset(ds)
    pairs = _pairs()
    for base, (lwir, vis) in zip(bases, pairs):
        view.calibration_workflow.handle_calibration_ready(base, BOTH, {
            "lwir": _norm(lwir, LWIR_SIZE), "visible": _norm(vis, VIS_SIZE),
            "image_size": {"lwir": LWIR_SIZE, "visible": VIS_SIZE}})
    yield view
    vh.close_viewer(view)


@pytest.mark.parametrize("how", ["fails_in_its_task", "is_refused_before_it_starts"])
def test_a_failed_intrinsic_solve_keeps_the_outlier_flags_of_the_saved_calibration(viewer, monkeypatch, how):
    """The automatic flags were cleared when a solve STARTED, so a failed or cancelled one lost
    which views the saved calibration excluded; now they change only with a saved result."""
    # The calibration on disk was solved without b2 in LWIR (the solver rejected it).
    viewer._handle_calibration_solved({"channels": {"lwir": {"rejected_views": ["b2"]}}})
    assert viewer.state.calibration_outliers_intrinsic["lwir"] == {"b2"}
    monkeypatch.setattr(viewer, "_ask_calibration_view_cap", lambda views: (True, None, None))
    failures = []
    viewer.calibration_solver.calibrationFailed.connect(failures.append)
    if how == "fails_in_its_task":
        def broken(_task, _samples):
            raise RuntimeError("simulated solve failure")
        monkeypatch.setattr(_CalibrationSolverTask, "_channel_payload", broken)
    else:  # the board size changed: no view has 9x6 corners, the GUI refuses to start
        viewer.calibration_solver.pattern_size = (9, 6)

    viewer._handle_compute_calibration_action()
    if how == "fails_in_its_task":
        vh.wait_until(lambda: bool(failures))
        assert "simulated solve failure" in failures[0]
    else:
        assert not failures and "another number of corners than the 9x6 pattern" in viewer.test_messages[-1][1]

    assert viewer.state.calibration_outliers_intrinsic["lwir"] == {"b2"}


# ---------------------------------------------------------------------------
# Saving a solve: one operation (calibration_store) and one view rule (calibration_views)
# ---------------------------------------------------------------------------

def _lwir_only(pairs: Sequence[Pair]) -> List[CalibrationSample]:
    return [s for s in _intrinsic_samples(pairs) if s.channel == "lwir"]


def _visible_only(pairs: Sequence[Pair]) -> List[CalibrationSample]:
    return [s for s in _intrinsic_samples(pairs) if s.channel == "visible"]


def _errors_file(ds: Path) -> Dict:
    return yaml.safe_load((ds / CONFIG.calibration_errors_filename).read_text())


def test_a_solve_of_one_channel_keeps_the_other_channel_and_the_stereo_errors(tmp_path):
    """Merged by channel in the intrinsic file and by section in the errors cache; the channels
    are written in CHANNEL_DIR_NAMES order whichever was solved first."""
    ds = _dataset(tmp_path)
    pairs = _pairs()
    assert _solve_intrinsic(ds, _lwir_only(pairs))[0] == "completed"
    assert _solve_intrinsic(ds, _visible_only(pairs))[0] == "completed"
    assert _solve_extrinsic(ds, pairs)[0] == "completed"
    lwir_before = _intrinsic_file(ds)["channels"]["lwir"]

    kind, payload = _solve_intrinsic(ds, _visible_only(pairs[:8]))  # visible again, alone

    assert kind == "completed" and list(payload["channels"]) == ["visible"]
    channels = _intrinsic_file(ds)["channels"]
    assert list(channels) == ["visible", "lwir"] and channels["lwir"] == lwir_before
    assert channels["visible"]["samples"] == 8
    errors = _errors_file(ds)
    assert set(errors["channels"]) == {"lwir", "visible"} and len(errors["stereo"]["per_pair_errors"]) == len(pairs)
    assert len(errors["channels"]["visible"]["per_view_errors"]) == 8

    assert _solve_extrinsic(ds, pairs[:10])[0] == "completed"  # the stereo solve keeps the channels
    errors = _errors_file(ds)
    assert len(errors["channels"]["lwir"]["per_view_errors"]) == len(pairs)
    assert len(errors["stereo"]["per_pair_errors"]) == 10


def test_a_channel_with_too_few_views_is_not_solved_and_keeps_its_calibration(tmp_path):
    ds = _dataset(tmp_path)
    pairs = _pairs()
    assert _solve_intrinsic(ds, _intrinsic_samples(pairs))[0] == "completed"
    visible_before = _intrinsic_file(ds)["channels"]["visible"]

    kind, payload = _solve_intrinsic(ds, _lwir_only(pairs) + _visible_only(pairs)[:2])

    assert kind == "completed" and list(payload["channels"]) == ["lwir"]
    assert payload["skipped"] == {"visible": "only 2 usable view(s), 3 needed"}
    assert _intrinsic_file(ds)["channels"]["visible"] == visible_before


@pytest.mark.parametrize("stage", ["intrinsic", "extrinsic"])
def test_a_save_that_cannot_write_every_file_leaves_the_previous_ones(tmp_path, monkeypatch, stage):
    """The calibration file is written, then the errors cache fails: the calibration file gets
    its previous bytes back, the solve fails and says nothing was saved."""
    from backend.services.calibration import calibration_store

    ds = _dataset(tmp_path)
    pairs = _pairs()
    assert _solve_intrinsic(ds, _intrinsic_samples(pairs[:8]))[0] == "completed"
    assert _solve_extrinsic(ds, pairs[:8])[0] == "completed"
    files = [ds / name for name in (CONFIG.calibration_intrinsic_filename, CONFIG.calibration_extrinsic_filename,
                                    CONFIG.calibration_errors_filename)]
    before = [path.read_bytes() for path in files]
    real_save = calibration_store.save_yaml
    monkeypatch.setattr(calibration_store, "save_yaml", lambda path, data, **kw: (
        False if Path(path).name == CONFIG.calibration_errors_filename else real_save(path, data, **kw)))

    kind, message = _solve_intrinsic(ds, _intrinsic_samples(pairs)) if stage == "intrinsic" else _solve_extrinsic(ds, pairs)

    assert kind == "failed"
    assert CONFIG.calibration_errors_filename in message and "nothing was saved" in message
    assert [path.read_bytes() for path in files] == before
    assert sorted(p.name for p in ds.iterdir() if p.name.endswith(".bak")) == []


def test_a_first_solve_that_cannot_write_its_errors_leaves_no_calibration_file(tmp_path, monkeypatch):
    from backend.services.calibration import calibration_store

    ds = _dataset(tmp_path)
    monkeypatch.setattr(calibration_store, "save_yaml", lambda path, data, **kw: (
        False if Path(path).name == CONFIG.calibration_errors_filename else save_yaml(path, data, **kw)))

    kind, _message = _solve_intrinsic(ds, _intrinsic_samples(_pairs()))

    assert kind == "failed" and not (ds / CONFIG.calibration_intrinsic_filename).exists()


def test_the_stereo_solve_leaves_out_pairs_of_another_size_than_its_intrinsics(tmp_path):
    """The stereo solve scaled every pair by the intrinsics' image size whatever the size of its
    corners; a pair of another size is left out, and said."""
    ds = _dataset(tmp_path)
    pairs = _pairs()
    assert _solve_intrinsic(ds, _intrinsic_samples(pairs))[0] == "completed"
    loaded = load_calibration(resolve_calibration(ds))
    samples = _extrinsic_samples(pairs)
    odd = samples[0]
    samples[0] = CalibrationExtrinsicSample(odd.base, odd.lwir_corners, odd.visible_corners, LWIR_SIZE, (800, 600))
    task = _CalibrationExtrinsicTask(ds, PATTERN, samples, loaded.matrices["lwir"], loaded.matrices["visible"],
                                     intrinsic_ref=loaded.resolution.intrinsic.record())

    kind, payload = _run(task)

    assert kind == "completed" and payload["samples"] == len(pairs) - 1
    assert payload["left_out"] == {"stereo": "1 pair(s) left out: 1 of another image size than the calibration's"}
    assert "b00" not in {e["base"] for e in payload["per_pair_errors"]}


def test_a_result_that_is_not_finite_is_never_saved(tmp_path, monkeypatch):
    import backend.services.calibration.calibration_solver as solver_module

    ds = _dataset(tmp_path)
    real = solver_module.cv2.calibrateCamera

    def nan_k(*args, **kwargs):
        retval, k, d, rvecs, tvecs = real(*args, **kwargs)
        k[0, 0] = np.nan
        return retval, k, d, rvecs, tvecs

    monkeypatch.setattr(solver_module.cv2, "calibrateCamera", nan_k)
    kind, message = _solve_intrinsic(ds, _intrinsic_samples(_pairs()))

    assert kind == "failed" and "not finite numbers" in message
    assert not (ds / CONFIG.calibration_intrinsic_filename).exists()


def test_the_stereo_solve_never_saves_a_pose_that_is_not_finite(tmp_path, monkeypatch):
    ds = _dataset(tmp_path)
    pairs = _pairs()
    assert _solve_intrinsic(ds, _intrinsic_samples(pairs))[0] == "completed"
    real = _CalibrationExtrinsicTask._stereo_calibrate

    def nan_t(self, *args):
        retval, rotation, translation, essential, fundamental = real(self, *args)
        return retval, rotation, translation * np.nan, essential, fundamental

    monkeypatch.setattr(_CalibrationExtrinsicTask, "_stereo_calibrate", nan_t)
    kind, message = _solve_extrinsic(ds, pairs)

    assert kind == "failed" and "not finite numbers" in message
    assert not (ds / CONFIG.calibration_extrinsic_filename).exists()


@pytest.mark.parametrize("which", ["intrinsic", "extrinsic"])
def test_the_resolver_takes_a_calibration_with_values_that_are_not_finite_as_broken(tmp_path, which):
    ds = _dataset(tmp_path)
    pairs = _pairs()
    assert _solve_intrinsic(ds, _intrinsic_samples(pairs))[0] == "completed"
    assert _solve_extrinsic(ds, pairs)[0] == "completed"
    name = CONFIG.calibration_intrinsic_filename if which == "intrinsic" else CONFIG.calibration_extrinsic_filename
    data = yaml.safe_load((ds / name).read_text())
    if which == "intrinsic":
        data["channels"]["lwir"]["distortion"][1] = float("nan")
    else:
        data["translation"][0] = float("inf")
    save_yaml(ds / name, data)

    resolution = resolve_calibration(ds)

    assert resolution.broken and "not finite numbers" in resolution.problem


def test_a_corner_file_with_a_malformed_point_is_left_out_with_its_name(tmp_path, monkeypatch):
    import backend.services.calibration_corners_io as corners_io

    ds = _dataset(tmp_path)
    lwir, vis = _pairs()[0]
    save_corners(ds, "b00", {"lwir": _norm(lwir, LWIR_SIZE), "visible": _norm(vis, VIS_SIZE)},
                 image_sizes={"lwir": LWIR_SIZE, "visible": VIS_SIZE})
    path = ds / CONFIG.calibration_corners_dir / "b00.yaml"
    data = yaml.safe_load(path.read_text())
    data["visible"][3] = [0.1, 0.2, 0.3]  # a point of three values: was dropped silently (48 corners)
    save_yaml(path, data)
    warnings = []
    monkeypatch.setattr(corners_io, "log_warning", lambda message, *_: warnings.append(message))

    loaded = load_corners(ds, "b00")

    assert "visible" not in loaded and len(loaded["lwir"]) == 49
    assert loaded["image_size"] == {"lwir": LWIR_SIZE, "visible": VIS_SIZE}
    assert any(str(path) in w and "visible" in w for w in warnings)


@pytest.mark.parametrize("confirmed", [None, 25.0], ids=["no_value", "the_same_value_confirmed"])
def test_a_solve_keeps_the_square_size_written_in_its_own_file(tmp_path, confirmed):
    ds = _dataset(tmp_path, settings={"square_size_mm": 30.0})
    assert _solve_intrinsic(ds, _intrinsic_samples(_pairs()))[0] == "completed"
    data = _intrinsic_file(ds)
    data["square_size"] = {"value": 2.5, "unit": "cm"}  # set by hand
    save_yaml(ds / CONFIG.calibration_intrinsic_filename, data)

    assert _solve_intrinsic(ds, _intrinsic_samples(_pairs()[:8]), square_size_mm=confirmed)[0] == "completed"

    assert _intrinsic_file(ds)["square_size"] == {"value": 2.5, "unit": "cm"}


def test_a_solve_records_the_square_size_confirmed_when_it_started(tmp_path):
    """0.12.2 always wrote the app default (60 mm) in the file, which comes first, so the
    workspace's 30 mm was ignored even by a new solve: the value confirmed in the Compute
    calibration dialog is the one written."""
    ds = _dataset(tmp_path, settings={"square_size_mm": 30.0})
    assert _solve_intrinsic(ds, _intrinsic_samples(_pairs()))[0] == "completed"
    data = _intrinsic_file(ds)
    data["square_size"] = {"value": 60.0, "unit": "mm"}  # as 0.12.2 wrote it
    save_yaml(ds / CONFIG.calibration_intrinsic_filename, data)
    assert square_size_for_solve(ds) == SolveSquareSize((60.0, "mm"), SQUARE_SIZE_FROM_FILE)

    assert _solve_intrinsic(ds, _intrinsic_samples(_pairs()[:8]), square_size_mm=30.0)[0] == "completed"

    assert _intrinsic_file(ds)["square_size"] == {"value": 30.0, "unit": "mm"}
    assert effective_square_size_mm(load_calibration(resolve_calibration(ds))) == (30.0, SQUARE_SIZE_FROM_FILE)


def test_the_cached_report_follows_a_corner_file_added_after_the_solve(tmp_path):
    ds = _dataset(tmp_path)
    pairs = _pairs()[:6]
    vh.make_dataset(ds, [f"b{i:02d}" for i in range(7)])
    for i, (lwir, vis) in enumerate(pairs):
        save_corners(ds, f"b{i:02d}", {"lwir": _norm(lwir, LWIR_SIZE), "visible": _norm(vis, VIS_SIZE)},
                     image_sizes={"lwir": LWIR_SIZE, "visible": VIS_SIZE})
    assert _solve_intrinsic(ds, _intrinsic_samples(pairs))[0] == "completed"
    lwir, vis = _pairs()[6]
    save_corners(ds, "b06", {"lwir": _norm(lwir, LWIR_SIZE), "visible": _norm(vis, VIS_SIZE)},
                 image_sizes={"lwir": LWIR_SIZE, "visible": VIS_SIZE})

    shown = calibration_report_cache.report_data(load_calibration(resolve_calibration(ds)))

    assert len(shown["lwir_quads"]) == 7


def test_the_gui_offers_the_views_the_solve_takes(viewer):
    """One rule counts and collects: a view without a known image size is left out and said
    (it was counted, then silently skipped; a pair without one was given 640x480)."""
    from backend.services.calibration.calibration_views import intrinsic_views, stereo_pairs

    lwir, vis = _pairs()[5]
    viewer.calibration_workflow.handle_calibration_ready("b5", BOTH, {
        "lwir": _norm(lwir, LWIR_SIZE), "visible": _norm(vis, VIS_SIZE), "image_size": {"visible": VIS_SIZE}})

    views = intrinsic_views(viewer.session, PATTERN)
    pairs = stereo_pairs(viewer.session, PATTERN)

    assert len(views["lwir"].views) == 4 and views["lwir"].left_out == {"no_image_size": 1}
    assert len(views["visible"].views) == 5 and views["visible"].image_sizes == {"visible": VIS_SIZE}
    assert len(pairs.views) == 4 and pairs.left_out == {"no_image_size": 1}


def test_the_compute_calibration_dialog_asks_the_square_size_the_solve_records(viewer, monkeypatch):
    """The square size had no place in the GUI: the dialog shows the size the solve would
    record and where it comes from, and the value confirmed there is the one written."""
    from PyQt6.QtWidgets import QDialog, QDoubleSpinBox, QLabel

    shown = {}

    def answer(dialog):
        spin = dialog.findChild(QDoubleSpinBox)
        shown["value"] = spin.value()
        shown["labels"] = [label.text() for label in dialog.findChildren(QLabel)]
        spin.setValue(25.0)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QDialog, "exec", answer)
    done = []
    viewer.calibration_solver.calibrationSolved.connect(done.append)
    viewer.calibration_solver.calibrationFailed.connect(done.append)

    viewer._handle_compute_calibration_action()
    vh.wait_until(lambda: bool(done))

    assert shown["value"] == SQUARE_MM  # nothing set in the file or the workspace: the app default
    assert any("app default" in text for text in shown["labels"])
    ds = Path(viewer.session.dataset_path)
    assert _intrinsic_file(ds)["square_size"] == {"value": 25.0, "unit": "mm"}


def test_a_failed_save_never_clears_the_children_nor_says_saved(viewer, monkeypatch):
    """The viewer clears a collection's child calibration files and says "saved" only for a
    solve whose files were all written."""
    from backend.services.calibration import calibration_store

    cleared, statuses, done = [], [], []
    monkeypatch.setattr(viewer.session, "clear_child_calibration_files", lambda: cleared.append(1) or 0)
    monkeypatch.setattr(viewer, "_safe_status_message", lambda text, *_: statuses.append(text))
    monkeypatch.setattr(viewer, "_ask_calibration_view_cap", lambda views: (True, None, None))
    viewer.calibration_solver.calibrationFailed.connect(done.append)
    viewer.calibration_solver.calibrationSolved.connect(done.append)
    errors_name = CONFIG.calibration_errors_filename
    monkeypatch.setattr(calibration_store, "save_yaml", lambda path, data, **kw: (
        False if Path(path).name == errors_name else save_yaml(path, data, **kw)))

    viewer._handle_compute_calibration_action()
    vh.wait_until(lambda: bool(done))

    assert not cleared and not any(text.startswith("Calibration saved to") for text in statuses)
    assert any(text.startswith("Calibration solve failed:") and "nothing was saved" in text for text in statuses)
    assert not (Path(viewer.session.dataset_path) / CONFIG.calibration_intrinsic_filename).exists()

    monkeypatch.setattr(calibration_store, "save_yaml", save_yaml)
    done.clear()
    viewer._handle_compute_calibration_action()
    vh.wait_until(lambda: bool(done))

    assert cleared == [1] and any(text.startswith("Calibration saved to") for text in statuses)


def test_the_viewer_does_not_undistort_an_image_of_another_size(viewer, monkeypatch):
    """The viewer applied the intrinsics to any image; like the export, it now needs the size
    they were solved for (the synthetic dataset's images are 16x16, the calibration 640x480)."""
    import backend.services.dataset_session as session_module
    from backend.services.calibration.calibration_views import intrinsics_for_image

    ds = Path(viewer.session.dataset_path)
    assert _solve_intrinsic(ds, _intrinsic_samples(_pairs()))[0] == "completed"
    viewer.session.reload_calibration()
    calls = []
    monkeypatch.setattr(session_module, "undistort_pixmap", lambda pixmap, *_args: calls.append(1) or pixmap)

    lwir, visible = viewer.session.prepare_display_pair("b1", view_rectified=True)

    assert lwir is not None and visible is not None and calls == []
    loaded = viewer.session.loaded_calibration
    assert intrinsics_for_image(loaded, "lwir", (16, 16)) is None
    assert intrinsics_for_image(loaded, "lwir", LWIR_SIZE) is loaded.matrices["lwir"]


def test_debug_overlays_go_to_the_dataset_and_never_to_the_working_directory(tmp_path, monkeypatch):
    """Export calibration debug overlays writes into the open dataset's _calibration_debug/
    folder; with no dataset open there is nowhere to write, and nothing lands in the working
    directory."""
    from PyQt6.QtGui import QPixmap

    from backend.services.calibration.calibration_debugger import CalibrationDebugger
    from backend.services.dataset_session import DatasetSession

    vh.isolate_app_home(tmp_path, monkeypatch)
    pixmap = QPixmap(8, 8)
    pixmap.fill()
    bundle = {"lwir": {"detected": True, "corners_found": 49, "expected_corners": 49, "pixmap": pixmap},
              "visible": None}
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)

    saved, _lines = CalibrationDebugger(DatasetSession(), (7, 7)).save_debug_bundle("b1", bundle)
    assert saved is None
    assert list(cwd.iterdir()) == []

    ds = vh.make_dataset(tmp_path / "ds", ["b1"])
    session = DatasetSession()
    assert session.load(ds)
    saved, _lines = CalibrationDebugger(session, (7, 7)).save_debug_bundle("b1", bundle)
    assert saved == ds / get_config().calibration_debug_dir / "b1_lwir_debug.png" and saved.is_file()
