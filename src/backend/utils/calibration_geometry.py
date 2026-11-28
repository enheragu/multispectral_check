"""Pure calibration geometry helpers (no Qt, no image I/O).

Extracted from the calibration check dialog so the math is reusable and unit-
testable: Euler decomposition of a rotation matrix, field-of-view from focal
lengths, and the forward Brown-Conrady distortion of a pixel.
"""
from __future__ import annotations

import math
from typing import Sequence, Tuple


def euler_from_rotation(rotation: Sequence[Sequence[float]]) -> Tuple[float, float, float]:
    """Return (roll, pitch, yaw) in degrees from a 3x3 rotation matrix.

    Tait-Bryan decomposition with gimbal-lock handling (|cos(pitch)| ~ 0).
    """
    pitch = -math.asin(max(-1.0, min(1.0, rotation[2][0])))
    cos_p = math.cos(pitch)
    if abs(cos_p) > 1e-6:
        roll = math.atan2(rotation[2][1] / cos_p, rotation[2][2] / cos_p)
        yaw = math.atan2(rotation[1][0] / cos_p, rotation[0][0] / cos_p)
    else:  # gimbal lock: yaw is indeterminate, fold it into roll
        roll = math.atan2(-rotation[1][2], rotation[1][1])
        yaw = 0.0
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def fov_degrees(fx: float, fy: float, width: float, height: float) -> Tuple[float, float]:
    """Horizontal/vertical field of view in degrees: 2·atan(size / (2·focal))."""
    hfov = math.degrees(2 * math.atan(width / (2 * fx))) if fx > 0 else 0.0
    vfov = math.degrees(2 * math.atan(height / (2 * fy))) if fy > 0 else 0.0
    return hfov, vfov


def apply_brown_conrady(
    px: float,
    py: float,
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    dist: Sequence[float],
) -> Tuple[float, float]:
    """Forward Brown-Conrady distortion of a pixel.

    ``dist`` is ``[k1, k2, p1, p2, k3]`` (missing trailing terms default to 0).
    With all-zero coefficients this is the identity.
    """
    k1 = float(dist[0]) if len(dist) > 0 else 0.0
    k2 = float(dist[1]) if len(dist) > 1 else 0.0
    p1 = float(dist[2]) if len(dist) > 2 else 0.0
    p2 = float(dist[3]) if len(dist) > 3 else 0.0
    k3 = float(dist[4]) if len(dist) > 4 else 0.0

    xn = (px - cx) / fx
    yn = (py - cy) / fy
    r2 = xn * xn + yn * yn
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
    yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
    return xd * fx + cx, yd * fy + cy
