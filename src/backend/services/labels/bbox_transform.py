"""Bounding box geometry, display mapping and cross-channel projection.

Every box helper works on normalised centre-format boxes ``(cx, cy, w, h)`` with
values in [0, 1], the format stored in label files. This is the single place
for box IoU, containment, area, corners and edge tests; callers must not
re-implement them.

``DisplayMapping`` maps boxes between the stored frame (the original image) and
the frame the viewer shows (undistorted and/or stereo-aligned), both ways. It is
the single implementation used to draw, hit-test and edit labels.

``project_bbox_with_homography`` projects a box to the other camera through a
precomputed homography. Projected labels are COMPUTED, not stored: only source
labels are saved and projections are recalculated on display and export, so
they follow calibration improvements automatically.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable, Optional, Tuple

import cv2
import numpy as np

from common.log_utils import log_debug, log_warning
from config import get_config

if TYPE_CHECKING:
    from backend.utils.stereo_alignment import AlignmentTransform

BBox = Tuple[float, float, float, float]
Point = Tuple[float, float]


# =============================================================================
# Box geometry (normalised centre format)
# =============================================================================

def bbox_to_xyxy(bbox: BBox) -> BBox:
    """Convert ``(cx, cy, w, h)`` to corner format ``(x1, y1, x2, y2)``."""
    cx, cy, w, h = bbox
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def bbox_area(bbox: BBox) -> float:
    """Area of a box (normalised units)."""
    return bbox[2] * bbox[3]


def bbox_iou(a: BBox, b: BBox) -> float:
    """Intersection-over-Union of two boxes; 0.0 when the union is empty."""
    ax1, ay1, ax2, ay2 = bbox_to_xyxy(a)
    bx1, by1, bx2, by2 = bbox_to_xyxy(b)
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    union = bbox_area(a) + bbox_area(b) - inter
    return inter / union if union > 0 else 0.0


def bbox_contains(bbox: BBox, x: float, y: float) -> bool:
    """True when the normalised point ``(x, y)`` lies inside the box (border included)."""
    x1, y1, x2, y2 = bbox_to_xyxy(bbox)
    return x1 <= x <= x2 and y1 <= y <= y2


def bbox_corners(bbox: BBox) -> Tuple[Point, Point, Point, Point]:
    """Corner points in order: top-left, top-right, bottom-right, bottom-left."""
    x1, y1, x2, y2 = bbox_to_xyxy(bbox)
    return ((x1, y1), (x2, y1), (x2, y2), (x1, y2))


def bbox_from_corners(points: Iterable[Point]) -> BBox:
    """Axis-aligned box enclosing *points*, as ``(cx, cy, w, h)``."""
    xs, ys = zip(*points)
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    return ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)


def bbox_touches_edge(bbox: BBox) -> bool:
    """True when the box is within the truncation margin of any image edge."""
    margin = get_config().label_edge_truncation_margin
    x1, y1, x2, y2 = bbox_to_xyxy(bbox)
    return x1 <= margin or y1 <= margin or x2 >= 1.0 - margin or y2 >= 1.0 - margin


# =============================================================================
# Display mapping (stored frame <-> displayed frame)
# =============================================================================

@dataclass(frozen=True)
class DisplayMapping:
    """Maps boxes between the stored frame and the frame the viewer shows.

    Labels are stored normalised to the ORIGINAL image file. The viewer may show
    the image undistorted (``rectified``) and/or stereo-aligned (``alignment``),
    so boxes are drawn, hit-tested and edited in display coordinates. A box is
    mapped through its four corners; the result is the enclosing box clamped to
    the target frame.

    Attributes:
        channel: 'lwir' or 'visible' (selects the alignment transform).
        original_size: (width, height) of the original image; None maps nothing.
        rectified: The view shows the undistorted image.
        camera_matrix, distortion: Intrinsics of the channel (undistortion).
        alignment: Stereo alignment applied to the view, or None.
    """

    channel: str
    original_size: Optional[Tuple[int, int]] = None
    rectified: bool = False
    camera_matrix: Optional[Any] = None
    distortion: Optional[Any] = None
    alignment: Optional["AlignmentTransform"] = None

    @property
    def _undistorts(self) -> bool:
        return self.rectified and self.camera_matrix is not None and self.distortion is not None

    @property
    def is_identity(self) -> bool:
        """True when the view shows the stored frame as it is."""
        return self.original_size is None or (self.alignment is None and not self._undistorts)

    @property
    def display_size(self) -> Optional[Tuple[int, int]]:
        """(width, height) of the displayed image in pixels."""
        if self.alignment is not None:
            return self.alignment.output_size
        return self.original_size

    def to_display(self, bbox: BBox) -> Optional[BBox]:
        """Stored box -> displayed box; None when no part of it is in view."""
        if self.is_identity:
            return bbox
        points = self.points_to_display(bbox_corners(bbox))
        return _enclosing_box(points, self.display_size)  # type: ignore[arg-type]

    def points_to_display(self, points: Iterable[Point]) -> Any:
        """Stored normalised points -> display pixel coordinates (Nx2 array).

        Needs ``original_size``; used for box corners and calibration corners. The
        points are undistorted here (the single point undistortion, float64), then
        placed in the aligned view by the alignment.
        """
        orig_w, orig_h = self.original_size  # type: ignore[misc]
        norm = np.asarray(list(points), dtype=np.float64).reshape(-1, 2)
        pixels = self._undistort(norm * (orig_w, orig_h))
        if self.alignment is None:
            return pixels
        if self.channel == "visible":
            return self.alignment.transform_vis_points(pixels)
        return self.alignment.transform_lwir_points_from_original(pixels)

    def to_original(self, bbox: BBox) -> Optional[BBox]:
        """Displayed box -> stored box; None when it lies outside the image."""
        if self.is_identity:
            return bbox
        disp_w, disp_h = self.display_size  # type: ignore[misc]
        points = np.array(bbox_corners(bbox), dtype=np.float64) * (disp_w, disp_h)
        if self.alignment is not None:
            inverse = (
                self.alignment.transform_vis_points_inverse
                if self.channel == "visible"
                else self.alignment.transform_lwir_points_inverse
            )
            points = inverse(points)
        if self._undistorts:
            points = self._distort(points)
        return _enclosing_box(points, self.original_size)  # type: ignore[arg-type]

    def touches_edge(self, bbox: BBox) -> bool:
        """True when a displayed box is at the edge of the IMAGE (not of the view).

        The box is mapped to the stored frame first, so the padding of an aligned
        view is not taken for the image edge.
        """
        stored = self.to_original(bbox)
        return stored is not None and bbox_touches_edge(stored)

    def _new_camera_matrix(self) -> Tuple[Any, Any, Any]:
        """(camera, distortion, new camera) as undistort_pixmap uses them."""
        cam = np.array(self.camera_matrix, dtype=np.float64)
        dist = np.array(self.distortion, dtype=np.float64).reshape(-1)
        size = tuple(self.original_size)  # type: ignore[arg-type]
        new_cam, _ = cv2.getOptimalNewCameraMatrix(cam, dist, size, 1, size)
        return cam, dist, new_cam

    def _undistort(self, points: Any) -> Any:
        """Original pixels -> undistorted pixels (no-op unless the view is rectified)."""
        if not self._undistorts:
            return points
        cam, dist, new_cam = self._new_camera_matrix()
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.undistortPoints(pts, cam, dist, P=new_cam).reshape(-1, 2)

    def _distort(self, points: Any) -> Any:
        """Undistorted pixels -> original pixels (the inverse of _undistort)."""
        cam, dist, new_cam = self._new_camera_matrix()
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        rays = np.column_stack([
            (pts[:, 0] - new_cam[0, 2]) / new_cam[0, 0],
            (pts[:, 1] - new_cam[1, 2]) / new_cam[1, 1],
            np.ones(len(pts)),
        ])
        projected, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), cam, dist)
        return projected.reshape(-1, 2)


def _enclosing_box(points: Any, size: Tuple[int, int]) -> Optional[BBox]:
    """Box enclosing pixel *points*, clamped to an image of *size* and normalised to it."""
    width, height = size
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    xs = np.clip(pts[:, 0], 0.0, float(width)) / width
    ys = np.clip(pts[:, 1], 0.0, float(height)) / height
    box = bbox_from_corners(zip(xs.tolist(), ys.tolist()))
    return box if box[2] > 0 and box[3] > 0 else None


# =============================================================================
# Cross-channel projection
# =============================================================================

def project_bbox_with_homography(
    bbox: BBox,
    homography: Any,
    source_image_size: Tuple[int, int],
    target_image_size: Tuple[int, int],
) -> Optional[BBox]:
    """Project a bounding box using a precomputed homography.

    The four box corners go through cv2.perspectiveTransform (the same call
    stereo_alignment uses for corner transformation); the result is the
    enclosing box clamped to the target image.

    Args:
        bbox: Source bbox as (x_center, y_center, width, height) normalized [0,1]
        homography: 3x3 homography matrix (from compute_alignment_homography)
        source_image_size: (width, height) of source image
        target_image_size: (width, height) of target image

    Returns:
        Projected bbox as (x_center, y_center, width, height) normalized [0,1]
        or None if projection fails or the box falls outside the target image
    """
    if homography is None:
        return None

    src_w, src_h = source_image_size

    # Normalised corners -> source pixels
    corners_px = np.array(
        [[x * src_w, y * src_h] for x, y in bbox_corners(bbox)], dtype=np.float32
    ).reshape(-1, 1, 2)

    try:
        projected = cv2.perspectiveTransform(corners_px, homography.astype(np.float32))
    except Exception as e:
        log_warning(f"perspectiveTransform failed: {e}", "LABELS")
        return None

    result = _enclosing_box(projected, target_image_size)
    if result is None:
        return None

    log_debug(
        f"Projected bbox: ({bbox[0]:.3f},{bbox[1]:.3f},{bbox[2]:.3f},{bbox[3]:.3f}) -> "
        f"({result[0]:.3f},{result[1]:.3f},{result[2]:.3f},{result[3]:.3f})",
        "LABELS"
    )
    return result
