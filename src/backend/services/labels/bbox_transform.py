"""Bounding box geometry, display mapping and cross-channel projection.

Every box helper works on normalised centre-format boxes ``(cx, cy, w, h)`` with
values in [0, 1], the format stored in label files. This is the single place
for box IoU, containment, area, corners and edge tests; callers must not
re-implement them.

``DisplayMapping`` maps boxes between the stored frame (the original image) and
the frame the viewer shows (undistorted and/or stereo-aligned), both ways. It is
the single implementation used to draw, hit-test and edit labels.

``map_box`` maps a box through any pixel mapping (points along its sides, so a
lens distortion that bends its edges is bounded); ``channel_projection`` uses it to
project a box to the other camera. Projected labels are COMPUTED, not stored: only
source labels are saved and projections are recalculated on display and export, so
they follow calibration improvements automatically. In the rectified view they are
projected straight into the undistorted image, as the export does, and
``DisplayMapping.to_display(..., undistorted=True)`` places them in the view.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional, Tuple

import cv2
import numpy as np

from config import get_config

if TYPE_CHECKING:
    from backend.utils.stereo_alignment import AlignmentTransform

BBox = Tuple[float, float, float, float]
Point = Tuple[float, float]


class BoxMappingError(ValueError):
    """A box could not be mapped: the pixel mapping failed (OpenCV) or gave non-finite points.
    Unlike a box that falls outside the target image (None), this is an error to report."""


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
    def shows_undistorted(self) -> bool:
        """True when the view shows the undistorted image (rectified, with the intrinsics)."""
        return self.rectified and self.camera_matrix is not None and self.distortion is not None

    @property
    def is_identity(self) -> bool:
        """True when the view shows the stored frame as it is."""
        return self.original_size is None or (self.alignment is None and not self.shows_undistorted)

    @property
    def display_size(self) -> Optional[Tuple[int, int]]:
        """(width, height) of the displayed image in pixels."""
        if self.alignment is not None:
            return self.alignment.output_size
        return self.original_size

    def to_display(self, bbox: BBox, *, undistorted: bool = False) -> Optional[BBox]:
        """Stored box -> displayed box; None when no part of it is in view.

        With ``undistorted`` the box is given in the undistorted image that keeps the
        camera matrix (the export's, ``channel_projection.undistort_pixels``) instead of
        the stored raw one, for a view that shows the undistorted image: both are pinhole
        images of the same rays, so its corners map exactly.
        """
        if self.is_identity and not undistorted:
            return bbox
        points = self.points_to_display(bbox_corners(bbox), undistorted=undistorted)
        return _enclosing_box(points, self.display_size)  # type: ignore[arg-type]

    def points_to_display(self, points: Iterable[Point], *, undistorted: bool = False) -> Any:
        """Stored normalised points -> display pixel coordinates (Nx2 array).

        Needs ``original_size``; used for box corners and calibration corners. The
        points are undistorted here (the single point undistortion, float64), then
        placed in the aligned view by the alignment. With ``undistorted`` the points are
        given in the export's undistorted image (see to_display), which only a view
        showing the undistorted image can place (ValueError otherwise).
        """
        orig_w, orig_h = self.original_size  # type: ignore[misc]
        norm = np.asarray(list(points), dtype=np.float64).reshape(-1, 2)
        if undistorted:
            if not self.shows_undistorted:
                raise ValueError("points of the undistorted image need a view that shows it")
            pixels = undistorted_to_rectified_view(self.camera_matrix, self.distortion, (orig_w, orig_h),
                                                   norm * (orig_w, orig_h))
        else:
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
        if self.shows_undistorted:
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
        return cam, dist, rectified_view_camera(cam, dist, self.original_size)  # type: ignore[arg-type]

    def _undistort(self, points: Any) -> Any:
        """Original pixels -> undistorted pixels (no-op unless the view is rectified)."""
        if not self.shows_undistorted:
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


def rectified_view_camera(camera_matrix: Any, distortion: Any, image_size: Tuple[int, int]) -> Any:
    """The camera matrix of the rectified view of an image of ``image_size`` (width, height):
    the one that keeps the whole raw image (cv2.getOptimalNewCameraMatrix, alpha 1), as
    undistort_pixmap draws it (it calls this)."""
    camera = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    size = (int(image_size[0]), int(image_size[1]))
    new_camera, _ = cv2.getOptimalNewCameraMatrix(
        camera, np.asarray(distortion, dtype=np.float64).reshape(-1), size, 1, size)
    return new_camera


def undistorted_to_rectified_view(camera_matrix: Any, distortion: Any, image_size: Tuple[int, int],
                                  pixels: Any) -> Any:
    """(N, 2) pixels of the undistorted image that keeps the camera matrix (the export's) ->
    the same points in the rectified view (rectified_view_camera). Both are pinhole images of
    the same rays, so the map is K_view K^-1, exact."""
    camera = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    affine = (rectified_view_camera(camera, distortion, image_size) @ np.linalg.inv(camera))[:2]
    points = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    return points @ affine[:, :2].T + affine[:, 2]


def _enclosing_box(points: Any, size: Tuple[int, int]) -> Optional[BBox]:
    """Box enclosing pixel *points*, clamped to an image of *size* and normalised to it."""
    width, height = size
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    xs = np.clip(pts[:, 0], 0.0, float(width)) / width
    ys = np.clip(pts[:, 1], 0.0, float(height)) / height
    box = bbox_from_corners(zip(xs.tolist(), ys.tolist()))
    return box if box[2] > 0 and box[3] > 0 else None


# =============================================================================
# Mapping a box through a pixel mapping
# =============================================================================

# Points along each side of a box that map_box maps: a lens distortion bends straight edges, so
# the corners alone do not bound the mapped box.
_BOX_SIDE_POINTS = 9


def map_box(
    bbox: BBox,
    mapping: Callable[[np.ndarray], np.ndarray],
    source_image_size: Tuple[int, int],
    target_image_size: Tuple[int, int],
) -> Optional[BBox]:
    """A normalized (x_center, y_center, width, height) box mapped to another image.

    Points along the box's sides go through ``mapping`` ((N, 2) source pixels -> (N, 2) target
    pixels); the result is the enclosing box clamped to the target image, normalized to it.
    None when it falls outside. Raises BoxMappingError when the mapping fails (cv2.error) or
    gives non-finite points: the caller reports the box it could not map.
    """
    src_w, src_h = source_image_size
    x1, y1, x2, y2 = bbox_to_xyxy(bbox)
    steps = np.linspace(0.0, 1.0, _BOX_SIDE_POINTS)
    xs = (x1 + steps * (x2 - x1)) * src_w
    ys = (y1 + steps * (y2 - y1)) * src_h
    outline = np.concatenate([
        np.column_stack([xs, np.full_like(xs, y1 * src_h)]),
        np.column_stack([xs, np.full_like(xs, y2 * src_h)]),
        np.column_stack([np.full_like(ys, x1 * src_w), ys]),
        np.column_stack([np.full_like(ys, x2 * src_w), ys]),
    ])
    try:
        mapped = np.asarray(mapping(outline), dtype=np.float64).reshape(-1, 2)
    except cv2.error as exc:
        raise BoxMappingError(f"box {tuple(bbox)} could not be mapped: {exc}") from exc
    if not np.all(np.isfinite(mapped)):
        raise BoxMappingError(f"box {tuple(bbox)} maps to non-finite points")
    return _enclosing_box(mapped, target_image_size)
