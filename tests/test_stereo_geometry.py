"""Ground-truth tests for the pure stereo-alignment geometry helpers.

These are closed-form (no images, no Qt), so the expected values are computed by
hand from the same formulas — a sanity/reference net for the FOV and auto-parallax
math used by the alignment pipeline.
"""
import math

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from backend.utils.stereo_alignment import (
    calculate_fov,
    compute_alignment_homography,
    compute_auto_parallax,
)


_W, _H = 640, 480
_K = np.array([[600.0, 0, 320.0], [0, 600.0, 240.0], [0, 0, 1]])


def _stereo_inputs(parallax_h=0.0, parallax_v=0.0):
    R, _ = cv2.Rodrigues(np.array([0.0, 0.03, 0.0]))
    T = np.array([[-4.0], [0.5], [0.2]])
    cam = {"camera_matrix": _K.tolist(), "image_size": [_W, _H], "distortion": [0.0] * 5}
    return dict(
        source_matrix=cam, target_matrix=cam,
        rotation={"data": R.tolist()}, translation={"data": T.flatten().tolist()},
        image_size=(_W, _H), source_is_lwir=True,
        parallax_h=parallax_h, parallax_v=parallax_v,
    ), R, T


def test_calculate_fov_matches_closed_form():
    # fx=640 with width=640 -> FOV_h = 2*atan(640/(2*640)) = 2*atan(0.5) ~ 53.13 deg
    # fy=240 with height=480 -> FOV_v = 2*atan(480/(2*240)) = 2*atan(1)   = 90 deg
    K = {"camera_matrix": [[640, 0, 320], [0, 240, 240], [0, 0, 1]], "image_size": [640, 480]}
    fov_h, fov_v = calculate_fov(K)
    assert fov_h == pytest.approx(2 * math.degrees(math.atan(0.5)), abs=1e-6)
    assert fov_v == pytest.approx(90.0, abs=1e-6)


def test_calculate_fov_missing_data_is_zero():
    assert calculate_fov({}) == (0.0, 0.0)


def test_auto_parallax_known_value_and_inverse_depth():
    K2 = {"camera_matrix": [[600, 0, 320], [0, 600, 240], [0, 0, 1]]}
    T = {"data": [-4.0, 0.0, 0.0]}  # pure horizontal baseline, tz=0

    # epipole_x = 600*(-4) = -2400; scale = (60/1000)/10 = 0.006; h = -14.4 px
    h, v = compute_auto_parallax(K2, T, square_size_mm=60.0, depth_m=10.0)
    assert h == pytest.approx(-14.4, abs=1e-6)
    assert v == pytest.approx(0.0, abs=1e-6)

    # Parallax scales inversely with depth: 2x depth -> half the shift.
    h2, _ = compute_auto_parallax(K2, T, square_size_mm=60.0, depth_m=20.0)
    assert h2 == pytest.approx(-7.2, abs=1e-6)


def test_auto_parallax_vertical_component():
    K2 = {"camera_matrix": [[600, 0, 320], [0, 600, 240], [0, 0, 1]]}
    T = {"data": [0.0, 2.0, 0.0]}  # pure vertical baseline
    # epipole_y = 600*2 = 1200; h: epipole_x = 0; scale 0.006 -> v = 7.2, h = 0
    h, v = compute_auto_parallax(K2, T, square_size_mm=60.0, depth_m=10.0)
    assert h == pytest.approx(0.0, abs=1e-6)
    assert v == pytest.approx(7.2, abs=1e-6)


def test_auto_parallax_degenerate_inputs():
    K2 = {"camera_matrix": [[600, 0, 320], [0, 600, 240], [0, 0, 1]]}
    T = {"data": [-4.0, 0.0, 0.0]}
    assert compute_auto_parallax(K2, T, square_size_mm=60.0, depth_m=0.0) == (0.0, 0.0)
    assert compute_auto_parallax(K2, T, square_size_mm=0.0, depth_m=10.0) == (0.0, 0.0)


def test_homography_aligns_points_at_infinity():
    kwargs, R, T = _stereo_inputs()
    Hh = compute_alignment_homography(**kwargs)
    assert Hh is not None
    Hh = np.asarray(Hh)
    assert abs(np.linalg.det(Hh)) > 1e-9  # non-singular

    # A very distant point has no parallax, so the infinite-plane homography must
    # map its source projection onto its target projection.
    X1 = np.array([3.0, -2.0, 100000.0])
    p1 = _K @ X1
    p1 = p1[:2] / p1[2]
    X2 = R @ X1 + T.flatten()
    p2 = _K @ X2
    p2 = p2[:2] / p2[2]
    mapped = Hh @ np.array([p1[0], p1[1], 1.0])
    mapped = mapped[:2] / mapped[2]
    assert np.linalg.norm(mapped - p2) < 0.5


def test_homography_parallax_is_a_pure_pixel_shift():
    base, _, _ = _stereo_inputs()
    H0 = np.asarray(compute_alignment_homography(**base))
    shifted_kwargs, _, _ = _stereo_inputs(parallax_h=7.0, parallax_v=-3.0)
    Hp = np.asarray(compute_alignment_homography(**shifted_kwargs))

    T_shift = np.array([[1.0, 0.0, 7.0], [0.0, 1.0, -3.0], [0.0, 0.0, 1.0]])
    assert np.allclose(Hp, T_shift @ H0, atol=1e-9)


def test_homography_none_on_missing_extrinsics():
    kwargs, _, _ = _stereo_inputs()
    kwargs["rotation"] = {}  # no rotation data
    assert compute_alignment_homography(**kwargs) is None
