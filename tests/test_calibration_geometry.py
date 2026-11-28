"""Ground-truth tests for the extracted calibration geometry helpers."""
import math

import pytest

from backend.utils.calibration_geometry import (
    apply_brown_conrady,
    euler_from_rotation,
    fov_degrees,
)


def test_euler_identity_is_zero():
    R = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    roll, pitch, yaw = euler_from_rotation(R)
    assert (roll, pitch, yaw) == pytest.approx((0.0, 0.0, 0.0), abs=1e-9)


def test_euler_yaw_90_about_z():
    # Rz(90deg) = [[0,-1,0],[1,0,0],[0,0,1]] -> yaw 90, roll/pitch 0.
    R = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    roll, pitch, yaw = euler_from_rotation(R)
    assert roll == pytest.approx(0.0, abs=1e-9)
    assert pitch == pytest.approx(0.0, abs=1e-9)
    assert yaw == pytest.approx(90.0, abs=1e-9)


def test_euler_pitch_about_y():
    a = math.radians(30.0)
    R = [[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]
    roll, pitch, yaw = euler_from_rotation(R)
    assert pitch == pytest.approx(30.0, abs=1e-6)
    assert roll == pytest.approx(0.0, abs=1e-6)
    assert yaw == pytest.approx(0.0, abs=1e-6)


def test_fov_degrees_known():
    assert fov_degrees(320, 240, 640, 480) == pytest.approx((90.0, 90.0), abs=1e-9)
    # fx=640,w=640 -> 2*atan(0.5)
    hfov, _ = fov_degrees(640, 640, 640, 480)
    assert hfov == pytest.approx(2 * math.degrees(math.atan(0.5)), abs=1e-9)


def test_fov_non_positive_focal_is_zero():
    assert fov_degrees(0, 0, 640, 480) == (0.0, 0.0)


def test_brown_conrady_zero_distortion_is_identity():
    px, py = apply_brown_conrady(123.0, 77.0, fx=600, fy=600, cx=320, cy=240, dist=[0, 0, 0, 0, 0])
    assert (px, py) == pytest.approx((123.0, 77.0))


def test_brown_conrady_center_is_fixed_point():
    px, py = apply_brown_conrady(320.0, 240.0, fx=600, fy=600, cx=320, cy=240, dist=[0.3, -0.1, 0, 0, 0.05])
    assert (px, py) == pytest.approx((320.0, 240.0))


def test_brown_conrady_positive_k1_pushes_outward():
    # A point one focal-length right of centre, with k1>0, distorts further out.
    px, _ = apply_brown_conrady(920.0, 240.0, fx=600, fy=600, cx=320, cy=240, dist=[0.1, 0, 0, 0, 0])
    assert px > 920.0
