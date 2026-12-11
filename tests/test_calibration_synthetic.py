"""Synthetic-chessboard tests for the calibration detection pipeline.

A clean, programmatically generated board has 100%-known geometry, so it both
exercises the real detection code (backend.utils.calibration) and acts as a
ground-truth reference: an 8x8 square board has exactly 7x7 inner corners (the
project's configured ``chessboard_size``).
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.utils.calibration import detect_chessboard_in_image
from chessboard_helpers import make_chessboard


# The intrinsic file a synthetic extrinsic solve names (_CalibrationExtrinsicTask intrinsic_ref)
INTRINSIC_REF = {"file": "calibration_intrinsic.yaml", "solved_at": None, "sha256": "0" * 64}


def test_detects_synthetic_7x7_board(tmp_path):
    path = tmp_path / "board.png"
    make_chessboard(path, squares=8)  # 8x8 squares -> 7x7 inner corners

    found, corners, _meta, image_size = detect_chessboard_in_image(cv2.imread(str(path)), (7, 7))

    assert found is True
    assert corners is not None and len(corners) == 49  # 7 * 7 inner corners
    # image_size is (width, height): 8*40 + 2*40 = 400 on each side
    assert image_size == (400, 400)


def test_wrong_pattern_size_is_not_detected(tmp_path):
    path = tmp_path / "board.png"
    make_chessboard(path, squares=8)  # 7x7 inner corners
    # Asking for a 9x9 inner-corner grid on a 7x7 board must NOT spuriously match.
    found, corners, _meta, _size = detect_chessboard_in_image(cv2.imread(str(path)), (9, 9))
    assert not found or not corners


# --- Intrinsic solve: feed projections of a known K, expect K back ---

_QAPP = None


def _ensure_qt():
    global _QAPP
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication
    if QApplication.instance() is None:
        try:
            _QAPP = QApplication([])
        except Exception:  # noqa: BLE001 - no Qt platform
            pytest.skip("No Qt platform available")


def _solver_task(pattern_size=(7, 7)):
    _ensure_qt()
    from backend.services.calibration.calibration_solver import _CalibrationSolverTask
    return _CalibrationSolverTask(Path("/tmp/synthetic"), pattern_size, [])


def test_solver_recovers_known_intrinsics():
    """Ground-truth check: project a known camera matrix onto multiple tilted
    board poses, feed the (noise-free) corners to the real solver, and require
    it to recover the same K. Doubles as a calibration sanity/debug harness."""
    from backend.services.calibration.calibration_solver import CalibrationSample

    task = _solver_task((7, 7))
    objp = task._object_points().astype(np.float64)  # the project's own 3D grid

    W, H = 640, 480
    fx, fy, cx, cy = 600.0, 600.0, 320.0, 240.0
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    dist = np.zeros(5)

    # Varied tilts so calibrateCamera can separate focal length from depth.
    tilts = [
        (0.30, 0.0), (-0.30, 0.0), (0.0, 0.30), (0.0, -0.30),
        (0.25, 0.20), (-0.20, 0.25), (0.20, -0.25), (-0.25, -0.20),
        (0.15, 0.10), (-0.10, 0.15), (0.35, 0.15), (-0.15, -0.30),
    ]
    samples = []
    for i, (ax, ay) in enumerate(tilts):
        rvec = np.array([ax, ay, 0.05], dtype=np.float64)
        tvec = np.array([-3.0, -3.0, 15.0], dtype=np.float64)  # centre the board
        img_pts, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
        img_pts = img_pts.reshape(-1, 2)
        corners = [[float(u) / W, float(v) / H] for (u, v) in img_pts]  # normalized
        samples.append(CalibrationSample(base=f"v{i:02d}", channel="lwir", corners=corners, image_size=(W, H)))

    payload = task._channel_payload(samples)
    assert payload is not None
    Krec = np.array(payload["calibration"]["camera_matrix"], dtype=np.float64)

    assert abs(Krec[0, 0] - fx) / fx < 0.02, f"fx off: {Krec[0,0]}"
    assert abs(Krec[1, 1] - fy) / fy < 0.02, f"fy off: {Krec[1,1]}"
    assert abs(Krec[0, 2] - cx) < 5, f"cx off: {Krec[0,2]}"
    assert abs(Krec[1, 2] - cy) < 5, f"cy off: {Krec[1,2]}"
    # Noise-free data -> sub-pixel reprojection and no views rejected.
    assert payload["calibration"]["reprojection_error"] < 0.5
    assert payload["calibration"]["samples"] == len(samples)


def test_extrinsic_solver_recovers_known_stereo_pose():
    """Ground-truth stereo: place the visible camera at a known (R, T) offset from
    the LWIR camera, project the board into both, and require the real extrinsic
    solver to recover that exact offset. This is the '100%-known desfase' harness."""
    _ensure_qt()
    from backend.services.calibration.calibration_extrinsic_solver import (
        CalibrationExtrinsicSample,
        _CalibrationExtrinsicTask,
    )

    W, H = 640, 480
    K = np.array([[600.0, 0, 320.0], [0, 600.0, 240.0], [0, 0, 1]], dtype=np.float64)
    dist = np.zeros(5)
    intr = {"camera_matrix": K.tolist(), "distortion": [0.0] * 5, "image_size": [W, H]}

    # Known LWIR->visible offset to recover: 5deg about Y + a 3D baseline.
    rvec_gt = np.array([0.0, np.deg2rad(5.0), 0.0], dtype=np.float64)
    R_gt, _ = cv2.Rodrigues(rvec_gt)
    T_gt = np.array([[-4.0], [0.5], [0.5]], dtype=np.float64)

    task = _CalibrationExtrinsicTask(Path("/tmp/synthetic"), (7, 7), [], intr, intr, intrinsic_ref=INTRINSIC_REF)
    objp = task._object_points().astype(np.float64)

    tilts = [
        (0.30, 0.0), (-0.30, 0.0), (0.0, 0.30), (0.0, -0.30),
        (0.25, 0.20), (-0.20, 0.25), (0.20, -0.25), (-0.25, -0.20),
        (0.15, 0.10), (-0.10, 0.15),
    ]
    samples = []
    for i, (ax, ay) in enumerate(tilts):
        rvec = np.array([ax, ay, 0.05], dtype=np.float64)
        tvec = np.array([[-3.0], [-3.0], [15.0]], dtype=np.float64)
        R_i, _ = cv2.Rodrigues(rvec)

        lwir_px, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
        # Board pose in the visible frame: X_vis = R_gt @ X_lwir + T_gt.
        rvec_vis, _ = cv2.Rodrigues(R_gt @ R_i)
        tvec_vis = R_gt @ tvec + T_gt
        vis_px, _ = cv2.projectPoints(objp, rvec_vis, tvec_vis, K, dist)

        lwir_c = [[float(u) / W, float(v) / H] for (u, v) in lwir_px.reshape(-1, 2)]
        vis_c = [[float(u) / W, float(v) / H] for (u, v) in vis_px.reshape(-1, 2)]
        samples.append(CalibrationExtrinsicSample(
            base=f"p{i:02d}", lwir_corners=lwir_c, visible_corners=vis_c, lwir_size=(W, H), visible_size=(W, H),
        ))

    task.samples = samples
    obj_pts, lwir_pts, vis_pts, _valid, image_size = task._prepare_samples()
    K_l, d_l = task._convert_intrinsics(intr)
    K_v, d_v = task._convert_intrinsics(intr)
    rms, R, T, _E, _F = task._stereo_calibrate(obj_pts, lwir_pts, vis_pts, K_l, d_l, K_v, d_v, image_size)

    rvec_rec, _ = cv2.Rodrigues(R)
    assert np.linalg.norm(rvec_rec.reshape(-1) - rvec_gt) < 0.01, f"R off: {rvec_rec.reshape(-1)}"
    assert np.linalg.norm(np.asarray(T).reshape(-1) - T_gt.reshape(-1)) < 0.05, f"T off: {np.asarray(T).reshape(-1)}"
    assert rms < 0.5


def test_outlier_rejection_drops_corrupted_view_and_keeps_K():
    """A single corrupted view (large per-corner noise, i.e. not explainable by any
    pose) must be rejected by the iterative robust loop, and the intrinsics must
    still come out accurate from the surviving clean views."""
    from backend.services.calibration.calibration_solver import CalibrationSample

    task = _solver_task((7, 7))
    objp = task._object_points().astype(np.float64)
    W, H = 640, 480
    fx = fy = 600.0
    K = np.array([[fx, 0, 320.0], [0, fy, 240.0], [0, 0, 1]], dtype=np.float64)
    dist = np.zeros(5)

    tilts = [
        (0.30, 0.0), (-0.30, 0.0), (0.0, 0.30), (0.0, -0.30),
        (0.25, 0.20), (-0.20, 0.25), (0.20, -0.25), (-0.25, -0.20),
        (0.15, 0.10), (-0.10, 0.15), (0.35, 0.15), (-0.15, -0.30),
    ]
    samples = []
    for i, (ax, ay) in enumerate(tilts):
        rvec = np.array([ax, ay, 0.05], dtype=np.float64)
        tvec = np.array([-3.0, -3.0, 15.0], dtype=np.float64)
        px = cv2.projectPoints(objp, rvec, tvec, K, dist)[0].reshape(-1, 2)
        corners = [[float(u) / W, float(v) / H] for (u, v) in px]
        samples.append(CalibrationSample(base=f"v{i:02d}", channel="lwir", corners=corners, image_size=(W, H)))

    # Corrupted view: project, then scramble each corner (non-rigid -> high residual).
    rng = np.random.default_rng(42)
    px = cv2.projectPoints(objp, np.array([0.1, 0.1, 0.0]), np.array([-3.0, -3.0, 15.0]), K, dist)[0].reshape(-1, 2)
    px = px + rng.normal(0.0, 12.0, size=px.shape)
    bad = [[float(u) / W, float(v) / H] for (u, v) in px]
    samples.append(CalibrationSample(base="vbad", channel="lwir", corners=bad, image_size=(W, H)))

    payload = task._channel_payload(samples)
    assert payload is not None
    assert "vbad" in payload["rejected_views"], payload["rejected_views"]
    assert payload["calibration"]["samples"] == len(tilts)  # the 12 clean views survive

    Krec = np.array(payload["calibration"]["camera_matrix"], dtype=np.float64)
    assert abs(Krec[0, 0] - fx) / fx < 0.02
    assert abs(Krec[1, 1] - fy) / fy < 0.02


def test_intrinsic_solve_with_fewer_views_than_the_rejection_needs_is_unreliable():
    """3 views are enough to solve, but the outlier rejection needs intrinsic_reject_min_views:
    a solve with fewer is saved, flagged unreliable for its few views."""
    from backend.services.calibration.calibration_solver import CalibrationSample
    from config import get_config

    task = _solver_task((7, 7))
    objp = task._object_points().astype(np.float64)
    W, H = 640, 480
    K = np.array([[600.0, 0, 320.0], [0, 600.0, 240.0], [0, 0, 1]], dtype=np.float64)
    tilts = [(0.30, 0.0), (-0.30, 0.0), (0.0, 0.30), (0.0, -0.30), (0.25, 0.20)]
    assert len(tilts) < get_config().intrinsic_reject_min_views
    samples = []
    for i, (ax, ay) in enumerate(tilts):
        px = cv2.projectPoints(objp, np.array([ax, ay, 0.05]), np.array([-3.0, -3.0, 15.0]), K, np.zeros(5))[0]
        samples.append(CalibrationSample(base=f"v{i}", channel="lwir", image_size=(W, H),
                                         corners=[[float(u) / W, float(v) / H] for (u, v) in px.reshape(-1, 2)]))

    calibration = task._channel_payload(samples)["calibration"]
    assert calibration["samples"] == len(tilts) and calibration["reprojection_error"] < 0.5
    assert calibration["reliable"] is False
    assert "Few views" in calibration["unreliable_reason"]


# --- OpenCV 4.x / 5.x compatibility ---
# OpenCV 5 changed the chessboard corner layout from (N, 1, 2) to (N, 2), which broke every
# successful detection. These tests run each detection path on whatever OpenCV is installed and
# check the corners against the board's known geometry, so an API change fails loudly here.

from backend.utils import calibration as calib_mod  # noqa: E402


def _rgb(path: Path) -> np.ndarray:
    """The RGB array the detection works on (detect_chessboard_in_image converts BGR to RGB)."""
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def _gt_inner_corners(squares: int = 8, sq_px: int = 40, border: int = 40) -> np.ndarray:
    """Pixel positions of the inner corners drawn by `make_chessboard` (same defaults)."""
    ks = [border + k * sq_px for k in range(1, squares)]
    return np.array([[x, y] for y in ks for x in ks], dtype=np.float64)


def _assert_matches_ground_truth(norm_corners, size, gt: np.ndarray, tol_px: float = 1.0) -> None:
    w, h = size
    pts = np.asarray(norm_corners, dtype=np.float64) * np.array([w, h], dtype=np.float64)
    dist = np.linalg.norm(pts[:, None, :] - gt[None, :, :], axis=2)
    assert dist.min(axis=1).max() < tol_px, "a detected corner is not on a true corner"
    assert dist.min(axis=0).max() < tol_px, "a true corner was not detected"


def test_normalize_corners_is_layout_agnostic():
    pts = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
    expected = [[15 / 100, 27 / 200], [35 / 100, 47 / 200]]
    for layout in (pts.reshape(-1, 2), pts.reshape(-1, 1, 2)):  # OpenCV 5.x, 4.x
        result = calib_mod._normalize_corners(layout, 100, 200, (5, 7))
        np.testing.assert_allclose(np.asarray(result), np.asarray(expected), rtol=1e-6)


@pytest.mark.parametrize("stage", ["base_sb", "roi_sb", "withmeta_refine", "withmeta_interp"])
def test_every_detection_path_returns_true_corners(tmp_path, monkeypatch, stage):
    path = tmp_path / "board.png"
    make_chessboard(path)
    array = _rgb(path)
    h, w = array.shape[:2]
    cache = calib_mod._ColorSpaceCache(array)

    if stage == "base_sb":
        found, corners, meta = calib_mod._run_chessboard_detection(array, (7, 7))
    elif stage == "roi_sb":
        found, corners, meta = calib_mod._try_roi_based_sb(array, (7, 7), cache)
    elif stage == "withmeta_refine":
        found, corners, meta = calib_mod._try_with_meta(array, (7, 7), cache)
    else:
        # Make the ROI-refinement SB fail so _try_with_meta returns the WithMeta corners themselves.
        monkeypatch.setattr(calib_mod.cv2, "findChessboardCornersSB", lambda *a, **k: (False, None))
        found, corners, meta = calib_mod._try_with_meta(array, (7, 7), cache)
        assert meta is not None and len(meta) == 49

    assert found is True
    assert corners is not None and len(corners) == 49
    _assert_matches_ground_truth(corners, (w, h), _gt_inner_corners())


def test_channel_error_is_isolated_and_logged(tmp_path, monkeypatch):
    """An exception in one channel must be logged and must not discard the other channel."""
    lwir, vis = tmp_path / "lwir.png", tmp_path / "visible.png"
    make_chessboard(lwir)
    make_chessboard(vis)
    lwir_image, vis_image = cv2.imread(str(lwir)), cv2.imread(str(vis))
    real_detect = calib_mod.detect_chessboard_in_image

    def flaky_detect(image, pattern_size, *, cancel=None):
        if image is lwir_image:
            raise IndexError("simulated OpenCV API change")
        return real_detect(image, pattern_size, cancel=cancel)

    warnings = []
    monkeypatch.setattr(calib_mod, "detect_chessboard_in_image", flaky_detect)
    monkeypatch.setattr(calib_mod, "log_warning", lambda msg, prefix="": warnings.append(msg))

    results, corners, errors = calib_mod.analyze_pair_images("b0", lwir_image, vis_image, (7, 7))

    assert results == {"lwir": None, "visible": True}
    assert corners["lwir"] is None and len(corners["visible"]) == 49
    assert set(errors) == {"lwir"} and "IndexError" in errors["lwir"]
    assert any("b0" in w and "lwir" in w and "Traceback" in w for w in warnings)


def test_detection_task_reports_channel_errors_before_completion(tmp_path, monkeypatch):
    """The GUI counts errors per auto-search: channel_errors must precede completed."""
    _ensure_qt()
    from backend.services.calibration import calibration_controller as ctrl_mod

    from backend.dataset_loader import DatasetLoader

    (tmp_path / "lwir").mkdir()
    (tmp_path / "visible").mkdir()
    make_chessboard(tmp_path / "lwir" / "b0.png", border=50)  # 420x420: told apart by its size
    make_chessboard(tmp_path / "visible" / "b0.png")  # 400x400
    loader = DatasetLoader(str(tmp_path))
    assert loader.load_dataset()

    real_detect = calib_mod.detect_chessboard_in_image
    monkeypatch.setattr(
        calib_mod,
        "detect_chessboard_in_image",
        lambda img, s, cancel=None: (_ for _ in ()).throw(IndexError("boom")) if img.shape[0] == 420 else real_detect(img, s, cancel=cancel),
    )
    monkeypatch.setattr(calib_mod, "log_warning", lambda *a, **k: None)

    events = []
    task = ctrl_mod.CalibrationTask(0, "b0", loader, (7, 7))
    task.signals.channel_errors.connect(lambda e, b, errs: events.append(("errors", b, dict(errs))))
    task.signals.completed.connect(lambda e, b, res, cor: events.append(("completed", b, dict(res))))
    task.signals.failed.connect(lambda e, b, msg: events.append(("failed", b, msg)))
    task.run()

    assert [kind for kind, *_ in events] == ["errors", "completed"]
    assert "lwir" in events[0][2]
    assert events[1][2] == {"lwir": None, "visible": True}


@pytest.mark.parametrize("noise_px, pairs, expect_reason", [(0.0, 12, None), (40.0, 12, "ceiling"),
                                                            (0.0, 5, "Few pairs")])
def test_extrinsic_solve_flags_unreliable_result(tmp_path, noise_px, pairs, expect_reason):
    """A stereo solve whose pairs are all inconsistent cannot reject them (it keeps a minimum
    number), so its error stays above the ceiling; one solved with fewer pairs than the rejection
    needs could keep a bad one. Either is still saved, but flagged unreliable."""
    _ensure_qt()
    from backend.services.calibration.calibration_extrinsic_solver import (
        CalibrationExtrinsicSample,
        _CalibrationExtrinsicTask,
    )

    W, H = 640, 480
    K = np.array([[600.0, 0, 320.0], [0, 600.0, 240.0], [0, 0, 1]], dtype=np.float64)
    dist = np.zeros(5)
    intr = {"camera_matrix": K.tolist(), "distortion": [0.0] * 5, "image_size": [W, H]}
    R_gt, _ = cv2.Rodrigues(np.array([0.0, np.deg2rad(5.0), 0.0]))
    T_gt = np.array([[-4.0], [0.5], [0.5]])
    task = _CalibrationExtrinsicTask(tmp_path, (7, 7), [], intr, intr, intrinsic_ref=INTRINSIC_REF)
    objp = task._object_points().astype(np.float64)
    rng = np.random.default_rng(0)
    samples = []
    for i, (ax, ay) in enumerate([(0.3, 0.0), (-0.3, 0.0), (0.0, 0.3), (0.0, -0.3), (0.25, 0.2),
                                  (-0.2, 0.25), (0.2, -0.25), (-0.25, -0.2), (0.15, 0.1), (-0.1, 0.15),
                                  (0.35, 0.15), (-0.15, -0.3)][:pairs]):
        rvec = np.array([ax, ay, 0.05]); tvec = np.array([[-3.0], [-3.0], [15.0]])
        R_i, _ = cv2.Rodrigues(rvec)
        lwir_px = cv2.projectPoints(objp, rvec, tvec, K, dist)[0].reshape(-1, 2)
        vis_px = cv2.projectPoints(objp, cv2.Rodrigues(R_gt @ R_i)[0], R_gt @ tvec + T_gt, K, dist)[0].reshape(-1, 2)
        vis_px = vis_px + rng.normal(0.0, noise_px, size=vis_px.shape) if noise_px else vis_px
        samples.append(CalibrationExtrinsicSample(
            base=f"p{i:02d}", lwir_size=(W, H), visible_size=(W, H),
            lwir_corners=[[float(u) / W, float(v) / H] for u, v in lwir_px],
            visible_corners=[[float(u) / W, float(v) / H] for u, v in vis_px],
        ))
    task.samples = samples
    results = []
    task.signals.completed.connect(results.append)
    task.signals.failed.connect(lambda msg: results.append({"failed": msg}))
    task.run()

    assert results and "failed" not in results[0], results
    payload = results[0]
    assert payload["reliable"] is (expect_reason is None)
    assert expect_reason in payload["unreliable_reason"] if expect_reason else "unreliable_reason" not in payload


def test_detection_passes_flags_by_keyword(tmp_path, monkeypatch):
    """In findChessboardCorners/SB the third positional argument is `corners`, not `flags`: passing
    flags there made OpenCV silently ignore them (no exhaustive search, no accuracy refinement)."""
    path = tmp_path / "board.png"
    make_chessboard(path)
    array = _rgb(path)
    calls = []

    def spy(name):
        real = getattr(calib_mod.cv2, name)

        def wrapper(*args, **kwargs):
            calls.append((name, len(args), kwargs.get("flags")))
            return real(*args, **kwargs)
        return wrapper

    for name in ("findChessboardCorners", "findChessboardCornersSB", "findChessboardCornersSBWithMeta"):
        monkeypatch.setattr(calib_mod.cv2, name, spy(name))
    cache = calib_mod._ColorSpaceCache(array)
    calib_mod._run_chessboard_detection(array, (7, 7))
    calib_mod._fast_pattern_present(array, (7, 7))
    calib_mod._try_roi_based_sb(array, (7, 7), cache)
    calib_mod._try_with_meta(array, (7, 7), cache)

    assert {name for name, _, _ in calls} == {
        "findChessboardCorners", "findChessboardCornersSB", "findChessboardCornersSBWithMeta"
    }
    for name, n_positional, flags in calls:
        assert n_positional == 2 and flags is not None, f"{name} got flags positionally or none"
    sb_flags = {flags for name, _, flags in calls if name == "findChessboardCornersSB"}
    assert sb_flags == {cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY}


def test_every_sb_call_is_seeded_for_reproducibility(tmp_path, monkeypatch):
    """The exhaustive SB search samples at random: without re-seeding OpenCV's RNG right before each
    call, the same image could be found in one run and missed in the next."""
    path = tmp_path / "board.png"
    make_chessboard(path)
    array = _rgb(path)
    events = []
    real_seed = calib_mod.cv2.setRNGSeed
    monkeypatch.setattr(calib_mod.cv2, "setRNGSeed", lambda s: (events.append(("seed", s)), real_seed(s))[1])
    for name in ("findChessboardCornersSB", "findChessboardCornersSBWithMeta"):
        real = getattr(calib_mod.cv2, name)
        monkeypatch.setattr(calib_mod.cv2, name,
                            lambda *a, _n=name, _r=real, **k: (events.append((_n, None)), _r(*a, **k))[1])
    cache = calib_mod._ColorSpaceCache(array)
    calib_mod._run_chessboard_detection(array, (7, 7))
    calib_mod._try_roi_based_sb(array, (7, 7), cache)
    calib_mod._try_with_meta(array, (7, 7), cache)

    sb_positions = [i for i, (kind, _) in enumerate(events) if kind.startswith("findChessboard")]
    assert sb_positions, "no SB call was made"
    for i in sb_positions:
        assert i > 0 and events[i - 1] == ("seed", calib_mod._SB_RNG_SEED), events[max(0, i - 2):i + 1]
