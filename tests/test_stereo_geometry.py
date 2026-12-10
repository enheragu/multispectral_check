"""Ground-truth tests for the visible<->LWIR geometry (channel_projection.StereoGeometry).

Closed-form, no images and no Qt: points in 3D are projected with each camera's pinhole model
and the homography of a plane must carry one projection onto the other for points on that
plane, in both directions, as the module docstring states.
"""
import cv2
import pytest

np = pytest.importorskip("numpy")

from backend.services.calibration.calibration_resolver import (CalibrationResolution, CalibrationSource,
                                                               LoadedCalibration)
from backend.services.calibration.channel_projection import StereoGeometry, channel_homography

_K_LWIR = np.array([[530.0, 0, 318.0], [0, 531.0, 244.0], [0, 0, 1]])
_K_VIS = np.array([[1410.0, 0, 802.0], [0, 1412.0, 596.0], [0, 0, 1]])
_R, _ = cv2.Rodrigues(np.array([0.004, -0.012, 0.002]))
_T_SQUARES = np.array([0.45, 0.01, 2.2])   # as stereoCalibrate stores it, in chessboard squares
_SQUARE_MM = 60.0
_T_M = _T_SQUARES * _SQUARE_MM / 1000.0


def _calibration(extrinsic=None):
    def camera(k, size):
        return {"camera_matrix": k.tolist(), "distortion": [0.0] * 5, "image_size": list(size)}
    return LoadedCalibration(
        resolution=CalibrationResolution(None, CalibrationSource.OWN),
        matrices={"lwir": camera(_K_LWIR, (640, 480)), "visible": camera(_K_VIS, (1600, 1200))},
        extrinsic=extrinsic if extrinsic is not None else {"rotation": _R.tolist(), "translation": _T_SQUARES.tolist()},
        pattern_size=None, square_size=None, image_size={"lwir": (640, 480), "visible": (1600, 1200)}, file_metadata={},
    )


def _project(k, point):
    p = k @ point
    return p[:2] / p[2]


def _apply(h, pixel):
    p = h @ np.array([pixel[0], pixel[1], 1.0])
    return p[:2] / p[2]


def _lwir_points(depth):
    """Points of the LWIR image (a 5x5 grid) at ``depth`` metres: (LWIR pixel, visible pixel)."""
    out = []
    for u in np.linspace(40, 600, 5):
        for v in np.linspace(40, 440, 5):
            x_lwir = depth * np.linalg.inv(_K_LWIR) @ np.array([u, v, 1.0])
            out.append(((u, v), _project(_K_VIS, _R @ x_lwir + _T_M)))
    return out


@pytest.fixture
def geometry():
    return StereoGeometry.from_calibration(_calibration(), _SQUARE_MM)


@pytest.mark.parametrize("depth", [2.0, 10.0, 35.0])
def test_lwir_to_visible_is_exact_on_the_plane(geometry, depth):
    h = geometry.homography("lwir", depth_m=depth)
    for lwir_px, vis_px in _lwir_points(depth):
        assert np.linalg.norm(_apply(h, lwir_px) - vis_px) < 1e-6


@pytest.mark.parametrize("depth", [2.0, 10.0, 35.0])
def test_visible_to_lwir_is_exact_on_the_plane(geometry, depth):
    # A plane facing the visible camera at `depth`: visible pixel -> point -> LWIR pixel.
    h = geometry.homography("visible", depth_m=depth)
    r_inv, t_inv = _R.T, -_R.T @ _T_M
    for u in np.linspace(80, 1520, 5):
        for v in np.linspace(80, 1120, 5):
            x_vis = depth * np.linalg.inv(_K_VIS) @ np.array([u, v, 1.0])
            expected = _project(_K_LWIR, r_inv @ x_vis + t_inv)
            assert np.linalg.norm(_apply(h, (u, v)) - expected) < 1e-6


def test_the_two_directions_are_inverse_with_the_offset(geometry):
    forward = geometry.homography("lwir", depth_m=10.0, offset=(7.0, -3.0))
    backward = geometry.homography("visible", depth_m=10.0, offset=(7.0, -3.0))
    for lwir_px, _ in _lwir_points(10.0):
        # The plane is the same up to the cameras' small relative motion: well under a pixel.
        assert np.linalg.norm(_apply(backward, _apply(forward, lwir_px)) - lwir_px) < 0.5


def test_the_offset_is_a_visible_pixel_shift(geometry):
    base = geometry.homography("lwir", depth_m=10.0)
    shifted = geometry.homography("lwir", depth_m=10.0, offset=(7.0, -3.0))
    for lwir_px, _ in _lwir_points(10.0):
        assert np.allclose(_apply(shifted, lwir_px) - _apply(base, lwir_px), (7.0, -3.0))


def test_without_depth_or_square_size_the_plane_is_at_infinity(geometry):
    infinite = _K_VIS @ _R @ np.linalg.inv(_K_LWIR)
    assert np.allclose(geometry.homography("lwir"), infinite)
    unscaled = StereoGeometry.from_calibration(_calibration(), None)
    assert not unscaled.metric
    assert np.allclose(unscaled.homography("lwir", depth_m=10.0), infinite)
    # A very distant point lands where the plane at infinity puts it.
    for lwir_px, vis_px in _lwir_points(1e6):
        assert np.linalg.norm(_apply(infinite, lwir_px) - vis_px) < 0.01


def test_parallax_shrinks_with_depth(geometry):
    centre = (318.0, 244.0)
    infinite = _apply(geometry.homography("lwir"), centre)
    near = np.linalg.norm(_apply(geometry.homography("lwir", depth_m=5.0), centre) - infinite)
    far = np.linalg.norm(_apply(geometry.homography("lwir", depth_m=20.0), centre) - infinite)
    assert near == pytest.approx(4 * far, rel=0.05)


def test_incomplete_calibration_gives_no_geometry():
    assert StereoGeometry.from_calibration(_calibration({"rotation": np.eye(3).tolist()}), _SQUARE_MM) is None
    assert channel_homography(None, source="lwir") is None
    with pytest.raises(ValueError):
        StereoGeometry.from_calibration(_calibration(), _SQUARE_MM).homography("thermal")
