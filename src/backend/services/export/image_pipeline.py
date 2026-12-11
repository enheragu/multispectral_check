"""Headless image transformation pipeline for dataset export.

FOV alignment crops the pair to its max overlap (``max_overlap_crop``, the one crop
the viewer's Max overlap view shows too): the LWIR FOV is projected into visible
coords through the homography (at the reference depth with parallax on), its
bounding box intersected with the visible valid area is the visible crop, and the
same axis-aligned crop fractions are applied to the LWIR's valid area. The two
cropped images are then resized to a common output size depending on
``resolution_mode``.

Three independent toggles, all default ON:
- undistort:  cv2.undistort with K, D (an image that cannot be undistorted raises
  ExportImageError: it is never exported distorted)
- align_fov:  do the FOV crop / resize described above
- parallax:   maps through the plane at the reference depth (10 m) instead of the
  plane at infinity (``channel_projection``)

Resolution modes (only meaningful when both channels are exported):
- ``upsample_to_largest``: output size = visible-cropped size; LWIR
  cropped patch is upsampled to match.
- ``downsample_to_smallest``: output size = LWIR-cropped size; visible
  cropped patch is downsampled to match.

The pipeline is **affine** in LWIR coords (no projective warp on the
image), matching the GUI's behaviour. Labels follow the same affine
projection so they stay coherent with what the user sees in the GUI;
with undistortion on they are undistorted first, as the images are
(``label_pipeline``).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Optional, Tuple

import cv2
import numpy as np

from backend.dataset_layout import CHANNEL_DIR_NAMES
from backend.services.calibration.calibration_resolver import LoadedCalibration
# The one rule for the image size a calibration applies to (re-exported for the exporter).
from backend.services.calibration.calibration_views import calibration_size_mismatch
from backend.services.calibration.channel_projection import (ChannelProjection, StereoGeometry, channel_intrinsics,
                                                              reference_depth_m)
from common.log_utils import log_debug


RESOLUTION_UPSAMPLE = "upsample_to_largest"
RESOLUTION_DOWNSAMPLE = "downsample_to_smallest"


@dataclass
class TransformParams:
    """Knobs for the export image pipeline."""
    undistort: bool = True
    align_fov: bool = True
    parallax: bool = True
    resolution_mode: str = RESOLUTION_UPSAMPLE
    # The dataset's chessboard square size (mm), which turns the reference depth into the
    # calibration's units; filled per dataset by the exporter. None: no parallax possible.
    square_size_mm: Optional[float] = None


class ExportImageError(Exception):
    """One image cannot be exported as requested: the calibration lacks what a requested
    transform needs, its size is not the calibrated one, or its undistortion failed."""


@dataclass
class AlignedPair:
    """Result of running ``transform_aligned_pair``.

    Carries enough metadata to re-normalize bboxes from each channel's
    native frame into the cropped, possibly resized output.
    """
    lwir_image: Optional["np.ndarray"]
    vis_image: Optional["np.ndarray"]
    output_size: Tuple[int, int]                      # (w, h) of saved images
    # (x, y, w, h) of each channel's image (undistorted when params.undistort) that was kept
    lwir_crop_in_native: Tuple[int, int, int, int]
    vis_crop_in_native: Tuple[int, int, int, int]


@dataclass
class TransformResult:
    """Result of ``transform_image_single`` (single-channel export, no alignment)."""
    image: "np.ndarray"
    output_size: Tuple[int, int]
    # (x, y, w, h) of the image (undistorted when params.undistort) that was kept
    crop_in_native: Tuple[int, int, int, int]


def export_projection(
    calib: Optional[LoadedCalibration],
    params: TransformParams,
) -> Optional[ChannelProjection]:
    """How the export maps between the channels: the plane at the reference depth when the
    parallax toggle is on and the square size is known, otherwise the plane at infinity
    (``ChannelProjection``). No GUI fine-tuning. None when the calibration lacks either channel's intrinsics or the extrinsic."""
    geometry = StereoGeometry.from_calibration(calib, params.square_size_mm)
    if geometry is None:
        return None
    return ChannelProjection(geometry, export_parallax_depth_m(params))


def compute_export_homography(
    calib: LoadedCalibration,
    params: TransformParams,
    *,
    source_is_lwir: bool,
) -> Optional[Any]:
    """The homography the export maps SOURCE pixels to TARGET pixels with (LWIR->Visible if
    source_is_lwir, otherwise Visible->LWIR) for the image crop: ``export_projection``'s plane;
    None when the calibration lacks either channel's intrinsics or the extrinsic.
    """
    projection = export_projection(calib, params)
    return projection.homography("lwir" if source_is_lwir else "visible") if projection is not None else None


def export_parallax_depth_m(params: TransformParams) -> Optional[float]:
    """The plane depth the export maps through: the reference depth with the parallax toggle
    on and a known square size, otherwise None (the plane at infinity)."""
    return reference_depth_m() if params.parallax and params.square_size_mm else None


def transform_image_single(
    image: "np.ndarray",
    *,
    channel: str,
    calib: Optional[LoadedCalibration],
    params: TransformParams,
) -> TransformResult:
    """Transform a single channel without inter-channel alignment.

    Used when only one channel is being exported (no FOV alignment to
    do). Applies undistort if requested and crops the result to its valid
    area (undistorted_valid_rect), so no undistortion border remains.
    Raises ExportImageError when the requested undistortion cannot be applied.
    """
    out, rect = _maybe_undistort_and_crop(image, channel, calib, params)
    return TransformResult(image=out, output_size=(out.shape[1], out.shape[0]), crop_in_native=rect)


@dataclass(frozen=True)
class OverlapCrop:
    """The max-overlap crop of a pair: the (x, y, w, h) each channel's frame keeps, in whole
    pixels of the frame the homography maps (the raw image, or the undistorted image that
    keeps the camera matrix)."""
    lwir: Tuple[int, int, int, int]
    visible: Tuple[int, int, int, int]

    def output_size(self, resolution_mode: str) -> Tuple[int, int]:
        """(w, h) both crops are resized to: the visible crop's when upsampling, the LWIR
        crop's when downsampling."""
        rect = self.visible if resolution_mode == RESOLUTION_UPSAMPLE else self.lwir
        return rect[2], rect[3]


def max_overlap_crop(
    lwir_valid: Tuple[int, int, int, int],
    vis_valid: Tuple[int, int, int, int],
    homography: "np.ndarray",
) -> Optional[OverlapCrop]:
    """The crop of each channel that FOV alignment keeps: the export's and the viewer's Max overlap.

    The corners of the LWIR valid area (x, y, w, h) go through ``homography`` (LWIR ->
    visible, in the frame both areas are given in) and their axis-aligned box bounds the LWIR
    field of view in the visible frame. That box intersected with the visible valid area is
    the visible crop, and the fraction of the box cut on each side is cut from the LWIR valid
    area too. Both crops are rounded to whole pixels. None when the views do not overlap.
    """
    lvx, lvy, lvw, lvh = lwir_valid
    vvx, vvy, vvw, vvh = vis_valid
    if lvw <= 0 or lvh <= 0 or vvw <= 0 or vvh <= 0:
        return None

    corners = np.array([[lvx, lvy], [lvx + lvw, lvy], [lvx + lvw, lvy + lvh], [lvx, lvy + lvh]],
                       dtype=np.float64).reshape(-1, 1, 2)
    fov = cv2.perspectiveTransform(corners, np.asarray(homography, dtype=np.float64)).reshape(-1, 2)
    fov_x1, fov_y1 = (float(value) for value in fov.min(axis=0))
    fov_x2, fov_y2 = (float(value) for value in fov.max(axis=0))
    fov_w, fov_h = fov_x2 - fov_x1, fov_y2 - fov_y1
    if fov_w <= 0 or fov_h <= 0:
        return None

    # Visible crop: the FOV box within the visible valid area
    crop_x1, crop_y1 = max(float(vvx), fov_x1), max(float(vvy), fov_y1)
    crop_x2, crop_y2 = min(float(vvx + vvw), fov_x2), min(float(vvy + vvh), fov_y2)
    if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
        return None

    # LWIR crop: the same fractions cut from each side of its valid area
    lwir_x1 = lvx + max(0, int(round((crop_x1 - fov_x1) / fov_w * lvw)))
    lwir_y1 = lvy + max(0, int(round((crop_y1 - fov_y1) / fov_h * lvh)))
    lwir_x2 = lvx + min(lvw, int(round(lvw - (fov_x2 - crop_x2) / fov_w * lvw)))
    lwir_y2 = lvy + min(lvh, int(round(lvh - (fov_y2 - crop_y2) / fov_h * lvh)))
    vis_x1, vis_y1 = int(round(crop_x1)), int(round(crop_y1))
    vis_x2, vis_y2 = int(round(crop_x2)), int(round(crop_y2))
    if lwir_x2 <= lwir_x1 or lwir_y2 <= lwir_y1 or vis_x2 <= vis_x1 or vis_y2 <= vis_y1:
        return None
    return OverlapCrop(lwir=(lwir_x1, lwir_y1, lwir_x2 - lwir_x1, lwir_y2 - lwir_y1),
                       visible=(vis_x1, vis_y1, vis_x2 - vis_x1, vis_y2 - vis_y1))


def transform_aligned_pair(
    lwir_image: "np.ndarray",
    vis_image: "np.ndarray",
    *,
    calib: LoadedCalibration,
    params: TransformParams,
    keep_lwir: bool = True,
    keep_vis: bool = True,
) -> AlignedPair:
    """Crop + resize a pair so both end up at the same size, FOV-aligned.

    1. Undistort each channel (if ``params.undistort``) and keep its valid area.
    2. ``max_overlap_crop`` with the export homography: the crop of each channel, the one
       the viewer's Max overlap view shows.
    3. Resize both crops to ``OverlapCrop.output_size(params.resolution_mode)``.

    ``keep_lwir`` / ``keep_vis`` control which channel arrays are returned (both images are
    needed for the crop). Raises ExportImageError when the calibration lacks a channel's
    intrinsics or the extrinsic, an undistortion fails, or the channels' views do not overlap.
    """
    missing = [f"{channel} intrinsics" for channel in CHANNEL_DIR_NAMES if channel not in calib.matrices]
    if calib.extrinsic is None:
        missing.append("extrinsic")
    if missing:
        raise ExportImageError(f"FOV alignment needs the {' and '.join(missing)}, which the calibration lacks")

    # Each image cropped to its valid area, and that area in its (undistorted) frame: the
    # frame the homography maps and the labels are brought to.
    lwir_proc, lwir_valid = _maybe_undistort_and_crop(lwir_image, "lwir", calib, params)
    vis_proc, vis_valid = _maybe_undistort_and_crop(vis_image, "visible", calib, params)

    H = compute_export_homography(calib, params, source_is_lwir=True)
    if H is None:
        raise ExportImageError("the alignment homography cannot be computed from the calibration")
    crop = max_overlap_crop(lwir_valid, vis_valid, H)
    if crop is None:
        raise ExportImageError("the two channels' views do not overlap through the calibration")
    out_size = crop.output_size(params.resolution_mode)
    log_debug(f"[export] aligned_pair: lwir_valid={lwir_valid}; vis_valid={vis_valid}; "
              f"lwir_crop={crop.lwir}; vis_crop={crop.visible}; out={out_size} mode={params.resolution_mode}",
              "EXPORT")

    def _patch(image: "np.ndarray", valid: Tuple[int, int, int, int],
               rect: Tuple[int, int, int, int]) -> "np.ndarray":
        x, y, w, h = rect[0] - valid[0], rect[1] - valid[1], rect[2], rect[3]
        return resize_patch(image[y:y + h, x:x + w], out_size)

    return AlignedPair(
        lwir_image=_patch(lwir_proc, lwir_valid, crop.lwir) if keep_lwir else None,
        vis_image=_patch(vis_proc, vis_valid, crop.visible) if keep_vis else None,
        output_size=out_size,
        lwir_crop_in_native=crop.lwir,
        vis_crop_in_native=crop.visible,
    )


# ── helpers ──────────────────────────────────────────────────────────────


def undistorted_valid_rect(
    camera_matrix: "np.ndarray",
    distortion: "np.ndarray",
    image_size: Tuple[int, int],
) -> Tuple[int, int, int, int]:
    """(x, y, w, h) the export keeps of the undistorted image (camera matrix kept) of a raw
    image of ``image_size`` (w, h): its valid area, shared by the viewer's Max overlap view.

    A uniform mask is remapped like the image, so the area is known whatever the pixel values
    (LWIR data may span the full intensity range, so no fill colour can mark the border); the
    rectangle is shrunk until every border row and column is at least 95 % valid. It depends
    on the calibration only, so it is computed once per camera and size. Raises cv2.error when
    OpenCV cannot undistort with these intrinsics.
    """
    camera = np.ascontiguousarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    coefficients = np.ascontiguousarray(distortion, dtype=np.float64).ravel()
    return _undistorted_valid_rect(camera.tobytes(), coefficients.tobytes(),
                                   (int(image_size[0]), int(image_size[1])))


@lru_cache(maxsize=16)
def _undistorted_valid_rect(camera: bytes, coefficients: bytes,
                            image_size: Tuple[int, int]) -> Tuple[int, int, int, int]:
    width, height = image_size
    camera_matrix = np.frombuffer(camera, dtype=np.float64).reshape(3, 3)
    distortion = np.frombuffer(coefficients, dtype=np.float64)
    map1, map2 = cv2.initUndistortRectifyMap(camera_matrix, distortion, None, camera_matrix, image_size,
                                             cv2.CV_32FC1)
    mask = cv2.remap(np.ones((height, width), dtype=np.uint8), map1, map2, interpolation=cv2.INTER_NEAREST,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return _valid_rect(mask)


def _maybe_undistort_and_crop(
    image: "np.ndarray",
    channel: str,
    calib: Optional[LoadedCalibration],
    params: TransformParams,
) -> Tuple["np.ndarray", Tuple[int, int, int, int]]:
    """Undistort + crop to the valid (in-frame) area (``undistorted_valid_rect``).

    Returns ``(processed_image, valid_rect_in_native)`` where
    ``valid_rect_in_native`` is ``(x, y, w, h)`` in the **post-undistort
    native pixel grid** (the camera matrix is kept, so these are the
    coords the homography is exact for; labels are undistorted into
    them, ``channel_projection.undistort_box``). When ``params.undistort``
    is False this is just the full image rect.

    Raises ExportImageError when undistortion is requested but the
    calibration has no intrinsics for ``channel``, or OpenCV fails on it:
    the image is never returned distorted.
    """
    h, w = image.shape[:2]
    if not params.undistort:
        return image, (0, 0, w, h)
    intrinsics = channel_intrinsics(calib, channel)
    if intrinsics is None:
        raise ExportImageError(f"undistortion requested but the calibration has no {channel} intrinsics")
    K, D = intrinsics
    try:
        map1, map2 = cv2.initUndistortRectifyMap(K, D, None, K, (w, h), cv2.CV_32FC1)
        undistorted = cv2.remap(image, map1, map2, interpolation=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        x, y, rw, rh = undistorted_valid_rect(K, D, (w, h))
    except cv2.error as exc:
        raise ExportImageError(f"undistortion of {channel} failed: {exc}") from exc
    log_debug(f"[export] undistorted {channel} {w}x{h} -> valid rect={(x, y, rw, rh)}", "EXPORT")
    return undistorted[y:y + rh, x:x + rw], (x, y, rw, rh)


def _valid_rect(mask: "np.ndarray", threshold: float = 0.95) -> Tuple[int, int, int, int]:
    """The largest AABB (x, y, w, h) whose border rows/cols are mostly inside ``mask``.

    Shrinks the four sides until each border row/column has at least
    ``threshold`` fraction of valid pixels.
    """
    h, w = mask.shape[:2]
    top, bottom, left, right = 0, h, 0, w

    # Shrink top
    for row in range(h):
        if np.sum(mask[row, :]) >= threshold * w:
            top = row
            break

    # Shrink bottom
    for row in range(h - 1, top, -1):
        if np.sum(mask[row, :]) >= threshold * w:
            bottom = row + 1
            break

    height = bottom - top
    if height <= 0:
        return (0, 0, w, h)

    # Shrink left
    for col in range(w):
        if np.sum(mask[top:bottom, col]) >= threshold * height:
            left = col
            break

    # Shrink right
    for col in range(w - 1, left, -1):
        if np.sum(mask[top:bottom, col]) >= threshold * height:
            right = col + 1
            break

    return (left, top, right - left, bottom - top)


def resize_patch(patch: "np.ndarray", target_size: Tuple[int, int]) -> "np.ndarray":
    """Resize ``patch`` to ``target_size`` (w, h) if needed; INTER_AREA when shrinking, as the
    aligned pair (export and the viewer's Max overlap) is resized."""
    h, w = patch.shape[:2]
    tw, th = target_size
    if (w, h) == (tw, th):
        return patch
    interp = cv2.INTER_AREA if (tw < w or th < h) else cv2.INTER_LINEAR
    return cv2.resize(patch, (tw, th), interpolation=interp)


__all__ = [
    "RESOLUTION_UPSAMPLE",
    "RESOLUTION_DOWNSAMPLE",
    "TransformParams",
    "ExportImageError",
    "AlignedPair",
    "OverlapCrop",
    "TransformResult",
    "calibration_size_mismatch",
    "compute_export_homography",
    "export_parallax_depth_m",
    "export_projection",
    "max_overlap_crop",
    "resize_patch",
    "transform_image_single",
    "transform_aligned_pair",
    "undistorted_valid_rect",
]
