"""The pixel mapping between the two channels of a calibration, built in one place.

The viewer (image alignment and the projected "[P]" labels), the dataset export (images and
labels) and the ``.stereo_alignment.yaml`` snapshot all take their homography from here, so the
GUI and the exported dataset cannot drift apart.

The mapping is the homography induced by a plane facing the source camera at a depth ``d``:

    H = K_target (R + T n^T / d) K_source^-1,    n = (0, 0, 1)

with the extrinsic (R, T) from source to target, T in metres (the calibration stores it in
chessboard squares, so the square size converts it). It is exact for any point at that depth,
in both directions; without a depth (or without a square size) it is the plane at infinity,
K_target R K_source^-1. The GUI uses the reference depth (``default_parallax_depth_m``,
10 m) and a fine-tuning offset (Shift+WASD): pixels added in the visible image after the
LWIR->visible mapping, and removed before the visible->LWIR one, so the two directions stay
each other's inverse.

The homography relates undistorted pixels (an ideal pinhole camera with each channel's camera
matrix). Labels are stored on the raw images, so ``ChannelProjection`` maps a box by undistorting
its outline, applying the homography and distorting it again with the target's lens. The viewer's
projected labels and the export's take it from here. ``undistort_pixels`` is the point
undistortion matching the export's undistorted images (the same camera matrix kept).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from backend.services.calibration.calibration_resolver import (CalibrationReadError, LoadedCalibration,
                                                               effective_square_size_mm)
from backend.services.labels.bbox_transform import BBox, map_box
from config import get_config

CHANNELS = ("lwir", "visible")
_PLANE_NORMAL = np.array([[0.0, 0.0, 1.0]])
# Undistorting a point inverts the lens model iteratively: enough steps for the LWIR's strong
# barrel distortion in the image corners.
_UNDISTORT_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-9)
# Points along each side of an image whose undistorted extent bounds StereoGeometry.distort
_EXTENT_SIDE_POINTS = 33


def maps_between_channels(calib: Optional[LoadedCalibration]) -> bool:
    """Whether the calibration relates the two channels' pixels: it has both channels'
    intrinsics and the extrinsic, as the homography needs."""
    return (calib is not None and "lwir" in calib.matrices and "visible" in calib.matrices
            and calib.extrinsic is not None)


def other_channel(channel: str) -> str:
    """The channel a projection from ``channel`` lands on."""
    if channel not in CHANNELS:
        raise ValueError(f"Unknown channel {channel!r}")
    return CHANNELS[1 - CHANNELS.index(channel)]


def reference_depth_m() -> float:
    """The depth the projection assumes when nothing measures it (app config, 10 m)."""
    return float(get_config().default_parallax_depth_m)


def calibration_square_size_mm(calib: Optional[LoadedCalibration]) -> Optional[float]:
    """The calibration's effective chessboard square size in mm (``effective_square_size_mm``),
    or None when it has none or the workspace settings it needs do not read."""
    if calib is None:
        return None
    try:
        return effective_square_size_mm(calib)[0]
    except CalibrationReadError:
        return None


def channel_intrinsics(calib: Optional[LoadedCalibration], channel: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """(3x3 camera matrix, distortion coefficients) of ``channel`` in ``calib``; None when the
    calibration has none for it or they do not read."""
    matrices = calib.matrices.get(channel) if calib is not None else None
    if not matrices:
        return None
    try:
        return (np.asarray(matrices["camera_matrix"], dtype=np.float64).reshape(3, 3),
                np.asarray(matrices.get("distortion") or [], dtype=np.float64).ravel())
    except (KeyError, TypeError, ValueError):
        return None


def undistort_pixels(camera_matrix: np.ndarray, distortion: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """(N, 2) raw-image pixels -> the same points in the undistorted image that keeps the camera
    matrix (``cv2.undistort`` with it as the new camera matrix, as the export writes it)."""
    pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    if not np.any(distortion):
        return pixels.copy()
    return cv2.undistortPointsIter(pixels.reshape(-1, 1, 2), camera_matrix, distortion, None, camera_matrix,
                                   _UNDISTORT_CRITERIA).reshape(-1, 2)


def undistort_box(calib: LoadedCalibration, channel: str, bbox: BBox, image_size: Tuple[int, int]) -> Optional[BBox]:
    """A normalized box of ``channel``'s raw image in its undistorted image (``undistort_pixels``);
    None when it falls outside. Raises ValueError when the calibration has no intrinsics for it."""
    intrinsics = channel_intrinsics(calib, channel)
    if intrinsics is None:
        raise ValueError(f"the calibration has no {channel} intrinsics to undistort a box with")
    return map_box(tuple(bbox), lambda pixels: undistort_pixels(*intrinsics, pixels), image_size, image_size)


def _shift(offset: Tuple[float, float]) -> np.ndarray:
    matrix = np.eye(3)
    matrix[0, 2], matrix[1, 2] = float(offset[0]), float(offset[1])
    return matrix


@dataclass(frozen=True)
class StereoGeometry:
    """The two cameras of a calibration and the pose between them.

    ``rotation`` and ``translation_m`` map LWIR camera coordinates to visible ones
    (X_vis = R X_lwir + T); ``translation_m`` is None when the square size is unknown, and then
    only the plane at infinity can be used.
    """

    camera_matrix: Dict[str, np.ndarray]
    distortion: Dict[str, np.ndarray]
    image_size: Dict[str, Tuple[int, int]]
    rotation: np.ndarray
    translation_m: Optional[np.ndarray]
    _inverse_k: Dict[str, np.ndarray] = field(init=False, repr=False, compare=False)
    _extents: Dict[Tuple[str, Tuple[int, int]], Tuple[np.ndarray, np.ndarray]] = field(
        init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_inverse_k", {ch: np.linalg.inv(k) for ch, k in self.camera_matrix.items()})
        object.__setattr__(self, "_extents", {})

    @classmethod
    def from_calibration(cls, calib: Optional[LoadedCalibration],
                         square_size_mm: Optional[float]) -> Optional["StereoGeometry"]:
        """The geometry of ``calib`` (None when it does not relate the channels or its
        extrinsic is incomplete); ``square_size_mm`` converts its translation to metres."""
        if not maps_between_channels(calib):
            return None
        assert calib is not None and calib.extrinsic is not None
        intrinsics = {ch: channel_intrinsics(calib, ch) for ch in CHANNELS}
        if any(value is None for value in intrinsics.values()):
            return None
        camera = {ch: value[0] for ch, value in intrinsics.items()}
        distortion = {ch: value[1] for ch, value in intrinsics.items()}
        try:
            rotation = np.asarray(calib.extrinsic["rotation"], dtype=np.float64).reshape(3, 3)
            translation = np.asarray(calib.extrinsic["translation"], dtype=np.float64).reshape(3)
        except (KeyError, TypeError, ValueError):
            return None
        sizes = {ch: calib.image_size[ch] for ch in CHANNELS if ch in calib.image_size}
        metres = translation * (square_size_mm / 1000.0) if square_size_mm and square_size_mm > 0 else None
        return cls(camera, distortion, sizes, rotation, metres)

    def project(self, channel: str, points: np.ndarray) -> np.ndarray:
        """(N, 2) raw-image pixels of ``channel`` for (N, 3) points in its camera frame (z > 0):
        pinhole plus the Brown-Conrady lens distortion (k1, k2, p1, p2, k3), as cv2.projectPoints
        computes it, without its Jacobians."""
        coefficients = self.distortion[channel]
        if len(coefficients) > 5:
            pixels, _ = cv2.projectPoints(np.asarray(points, dtype=np.float64), np.zeros(3), np.zeros(3),
                                          self.camera_matrix[channel], coefficients)
            return pixels.reshape(-1, 2)
        k1, k2, p1, p2, k3 = np.pad(coefficients, (0, 5 - len(coefficients)))
        x = points[:, 0] / points[:, 2]
        y = points[:, 1] / points[:, 2]
        r2 = x * x + y * y
        radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        k = self.camera_matrix[channel]
        return np.column_stack([k[0, 0] * xd + k[0, 1] * yd + k[0, 2], k[1, 1] * yd + k[1, 2]])

    def undistort(self, channel: str, pixels: np.ndarray) -> np.ndarray:
        """(N, 2) raw-image pixels of ``channel`` -> undistorted pixels (``undistort_pixels``)."""
        return undistort_pixels(self.camera_matrix[channel], self.distortion[channel], pixels)

    def distort(self, channel: str, pixels: np.ndarray, image_size: Tuple[int, int]) -> np.ndarray:
        """(N, 2) undistorted pixels of ``channel`` -> raw-image pixels (``project`` of their rays).
        The points are first clamped to the undistorted extent of a raw image of ``image_size``:
        far beyond it the distortion polynomial folds back into the image."""
        low, high = self._undistorted_extent(channel, (int(image_size[0]), int(image_size[1])))
        clamped = np.clip(np.asarray(pixels, dtype=np.float64).reshape(-1, 2), low, high)
        rays = np.column_stack([clamped, np.ones(len(clamped))]) @ self._inverse_k[channel].T
        return self.project(channel, rays)

    def _undistorted_extent(self, channel: str, image_size: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
        key = (channel, image_size)
        if key not in self._extents:
            width, height = image_size
            steps = np.linspace(0.0, 1.0, _EXTENT_SIDE_POINTS)
            zeros, ones = np.zeros_like(steps), np.ones_like(steps)
            outline = np.concatenate([np.column_stack([steps * width, zeros]),
                                      np.column_stack([steps * width, ones * height]),
                                      np.column_stack([zeros, steps * height]),
                                      np.column_stack([ones * width, steps * height])])
            undistorted = self.undistort(channel, outline)
            self._extents[key] = (undistorted.min(axis=0), undistorted.max(axis=0))
        return self._extents[key]

    @property
    def metric(self) -> bool:
        """Whether the translation is known in metres (finite depths can be used)."""
        return self.translation_m is not None

    def pose(self, source: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """(R, T in metres or None) mapping ``source`` camera coordinates to the other's."""
        other_channel(source)
        if source == "lwir":
            return self.rotation, self.translation_m
        inverse = self.rotation.T
        return inverse, (None if self.translation_m is None else -inverse @ self.translation_m)

    def homography(
        self,
        source: str,
        *,
        depth_m: Optional[float] = None,
        offset: Tuple[float, float] = (0.0, 0.0),
    ) -> np.ndarray:
        """The 3x3 homography mapping ``source`` pixels to the other channel's for a plane at
        ``depth_m`` metres along the source camera's axis (None, or no metric translation:
        the plane at infinity), with the fine-tuning ``offset`` (visible pixels)."""
        target = other_channel(source)
        rotation, translation = self.pose(source)
        motion = rotation
        if depth_m is not None and translation is not None:
            if depth_m <= 0:
                raise ValueError(f"depth must be positive, not {depth_m}")
            motion = rotation + translation.reshape(3, 1) @ _PLANE_NORMAL / depth_m
        matrix = self.camera_matrix[target] @ motion @ self._inverse_k[source]
        if offset[0] or offset[1]:
            matrix = _shift(offset) @ matrix if source == "lwir" else matrix @ _shift((-offset[0], -offset[1]))
        return matrix


@dataclass(frozen=True, eq=False)
class ChannelProjection:
    """How the boxes of one frame map between the channels.

    ``depth_m`` is the plane depth (the reference depth; None: the plane at infinity);
    ``offset`` the fine-tuning (visible pixels).
    """

    geometry: StereoGeometry
    depth_m: Optional[float]
    offset: Tuple[float, float] = (0.0, 0.0)

    def homography(self, source: str) -> np.ndarray:
        """The homography from ``source`` to the other channel through the plane."""
        return self.geometry.homography(source, depth_m=self.depth_m, offset=self.offset)

    def project_box(self, source: str, bbox: BBox, source_size: Tuple[int, int], target_size: Tuple[int, int],
                    *, undistorted_target: bool = False) -> Optional[BBox]:
        """A normalized box of ``source``'s raw image in the other channel's raw image: points
        along its sides are undistorted, mapped through the homography (exact for the plane)
        and distorted by the target's lens (``map_box``). With
        ``undistorted_target`` the box is given in the target's undistorted image instead (the
        export's undistortion). None when it falls outside."""
        target = other_channel(source)
        bbox = tuple(bbox)
        homography = self.homography(source)

        def mapping(pixels: np.ndarray) -> np.ndarray:
            undistorted = self.geometry.undistort(source, pixels)
            mapped = cv2.perspectiveTransform(undistorted.reshape(-1, 1, 2), homography).reshape(-1, 2)
            return mapped if undistorted_target else self.geometry.distort(target, mapped, target_size)

        return map_box(bbox, mapping, source_size, target_size)


def channel_homography(
    calib: Optional[LoadedCalibration],
    *,
    source: str,
    square_size_mm: Optional[float] = None,
    depth_m: Optional[float] = None,
    offset: Tuple[float, float] = (0.0, 0.0),
) -> Optional[np.ndarray]:
    """``StereoGeometry.homography`` of ``calib``; None when the calibration does not relate
    the channels."""
    geometry = StereoGeometry.from_calibration(calib, square_size_mm)
    if geometry is None:
        return None
    return geometry.homography(source, depth_m=depth_m, offset=offset)


__all__ = [
    "CHANNELS",
    "ChannelProjection",
    "StereoGeometry",
    "calibration_square_size_mm",
    "channel_homography",
    "channel_intrinsics",
    "maps_between_channels",
    "other_channel",
    "reference_depth_m",
    "undistort_box",
    "undistort_pixels",
]
