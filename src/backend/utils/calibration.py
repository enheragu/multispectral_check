"""Utilities for calibration tagging, chessboard detection, and rectification."""
from __future__ import annotations

import atexit
import math
import os
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Dict, List, Optional, Tuple

from PyQt6.QtGui import QImage, QPixmap

from config import get_config
from common.log_utils import log_debug, log_warning

try:  # pragma: no cover - optional dependency
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore
    np = None  # type: ignore


CalibrationResult = Dict[str, Optional[bool]]
CalibrationCorners = Dict[str, Optional[List[List[float]]]]
CalibrationMeta = Optional[List[float]]
CalibrationDebugPayload = Dict[str, Any]
CalibrationDebugBundle = Dict[str, Optional[CalibrationDebugPayload]]

# Chessboard pattern detection thresholds and configuration
_META_DIRECT_THRESH = 0.5
_META_MIN_DIRECT_RATIO = 0.73

EnhancerFunc = Callable[[Any, Optional["_ColorSpaceCache"]], Optional[Any]]


def _default_enhancement_worker_cap() -> int:
    cpu_count = os.cpu_count() or 2
    # Image-level threads mostly wait on the enhancer futures, so enhancement workers can
    # use most available cores. Leave 2 for UI + OS; cap at 8 on high-core machines.
    return max(2, min(8, cpu_count - 2))


def _resolve_enhancement_worker_cap() -> int:
    override = os.environ.get("CALIBRATION_ENHANCEMENT_MAX_WORKERS")
    if override:
        try:
            value = int(override)
            if value > 0:
                return value
        except ValueError:
            pass
    return _default_enhancement_worker_cap()


CALIBRATION_ENHANCEMENT_MAX_WORKERS = _resolve_enhancement_worker_cap()

_ENHANCEMENT_EXECUTOR: Optional[ThreadPoolExecutor] = None
_ENHANCEMENT_EXECUTOR_LOCK = Lock()


def _get_enhancement_executor() -> Optional[ThreadPoolExecutor]:
    global _ENHANCEMENT_EXECUTOR
    if CALIBRATION_ENHANCEMENT_MAX_WORKERS <= 0:
        return None
    if _ENHANCEMENT_EXECUTOR is None:
        with _ENHANCEMENT_EXECUTOR_LOCK:
            if _ENHANCEMENT_EXECUTOR is None:
                _ENHANCEMENT_EXECUTOR = ThreadPoolExecutor(
                    max_workers=CALIBRATION_ENHANCEMENT_MAX_WORKERS,
                    thread_name_prefix="calib-enh",
                )
                atexit.register(_ENHANCEMENT_EXECUTOR.shutdown, wait=False)
    return _ENHANCEMENT_EXECUTOR


class _ColorSpaceCache:
    """Thread-safe lazy cache for derived color spaces."""

    def __init__(self, array: Any) -> None:
        self._array = array
        self._gray: Optional[Any] = None
        self._lab: Optional[Any] = None
        self._hsv: Optional[Any] = None
        self._lock = Lock()

    def rgb(self) -> Any:
        return self._array

    def _compute(self, attr: str, converter: Callable[[Any], Any]) -> Optional[Any]:
        value = getattr(self, attr)
        if value is not None:
            return value
        with self._lock:
            value = getattr(self, attr)
            if value is None:
                try:
                    value = converter(self._array)
                except Exception:  # noqa: BLE001
                    value = None
                setattr(self, attr, value)
        return value

    def gray(self) -> Optional[Any]:
        if cv2 is None:
            return None
        return self._compute("_gray", lambda arr: cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY))

    def lab(self) -> Optional[Any]:
        if cv2 is None:
            return None
        return self._compute("_lab", lambda arr: cv2.cvtColor(arr, cv2.COLOR_RGB2LAB))

    def hsv(self) -> Optional[Any]:
        if cv2 is None:
            return None
        return self._compute("_hsv", lambda arr: cv2.cvtColor(arr, cv2.COLOR_RGB2HSV))


def _run_enhanced_detection(
    label: str,
    enhancer: EnhancerFunc,
    cache: _ColorSpaceCache,
    pattern_size: Tuple[int, int],
    debug: bool,
) -> Tuple[str, Tuple[Optional[bool], Optional[List[List[float]]], CalibrationMeta, Optional[CalibrationDebugPayload]]]:
    source = cache.rgb()
    try:
        enhanced = enhancer(source, cache)
    except TypeError:
        enhanced = enhancer(source, None)
    except Exception:  # noqa: BLE001
        return label, (False, None, None, None)
    if enhanced is None:
        return label, (False, None, None, None)
    return label, _run_chessboard_detection(enhanced, pattern_size, debug)


def _monotonic_increasing(values: List[float], tolerance: float) -> bool:
    if not values:
        return True
    prev = values[0]
    for current in values[1:]:
        if current + tolerance <= prev:
            return False
        prev = max(prev, current)
    return True


def _span(values: List[float]) -> float:
    if not values:
        return 0.0
    return float(max(values) - min(values))


def _stddev(values: List[float]) -> float:
    count = len(values)
    if count < 2:
        return 0.0
    mean = sum(values) / count
    variance = sum((value - mean) ** 2 for value in values) / (count - 1)
    return float(max(0.0, variance) ** 0.5)


def _pixmap_to_rgb_array(pixmap: Optional[QPixmap]) -> Optional[Any]:
    if not cv2 or not np or not pixmap or pixmap.isNull():
        return None
    image = pixmap.toImage().convertToFormat(QImage.Format.Format_RGB888)
    width = image.width()
    height = image.height()
    buffer = image.constBits()
    if buffer is None:
        return None
    buffer.setsize(image.sizeInBytes())
    try:
        array = np.frombuffer(buffer, dtype=np.uint8).reshape((height, width, 3))
    except ValueError:
        return None
    return array.copy()


def _array_to_pixmap(array: Any) -> Optional[QPixmap]:
    if array.ndim != 3 or array.shape[2] not in (1, 3):
        return None
    if array.shape[2] == 1:
        array = np.repeat(array, 3, axis=2)
    height, width, _ = array.shape
    bytes_per_line = width * 3
    image = QImage(array.data, width, height, bytes_per_line, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(image.copy())


def _downscale_for_detection(array: Any, max_edge: int) -> Any:
    if cv2 is None or max_edge <= 0:
        return array
    height, width = array.shape[:2]
    longest = max(height, width)
    if longest <= max_edge:
        return array
    scale = max_edge / float(longest)
    new_size = (
        max(1, int(width * scale)),
        max(1, int(height * scale)),
    )
    return cv2.resize(array, new_size, interpolation=cv2.INTER_AREA)


# The exhaustive search of findChessboardCornersSB samples at random (OpenCV's thread-local RNG),
# so the same image could give a different result from one run to the next, even single-threaded.
# Re-seeding right before each call makes every detection reproducible for a given OpenCV version.
_SB_RNG_SEED = 20240611


def _find_chessboard_sb(gray: Any, pattern_size: Tuple[int, int], flags: int) -> Tuple[bool, Any]:
    """findChessboardCornersSB with a fixed RNG seed (see _SB_RNG_SEED). Flags go by keyword:
    the third positional argument of the OpenCV function is the output corners array."""
    cv2.setRNGSeed(_SB_RNG_SEED)
    return cv2.findChessboardCornersSB(gray, pattern_size, flags=flags)


def _find_chessboard_sb_meta(gray: Any, pattern_size: Tuple[int, int], flags: int) -> Tuple[bool, Any, Any]:
    """findChessboardCornersSBWithMeta with the same fixed RNG seed."""
    cv2.setRNGSeed(_SB_RNG_SEED)
    return cv2.findChessboardCornersSBWithMeta(gray, pattern_size, flags=flags)


def _corners_px(corners: Any) -> Any:
    """Return OpenCV chessboard corners as an (N, 2) float32 pixel array.

    The corner array layout differs between OpenCV versions: 4.x returns (N, 1, 2) and 5.x
    returns (N, 2). Every chessboard result goes through here (or `_normalize_corners`) so the
    rest of the pipeline never depends on the layout.
    """
    return np.asarray(corners, dtype=np.float32).reshape(-1, 2)


def _normalize_corners(
    corners: Any,
    width: int,
    height: int,
    offset: Tuple[float, float] = (0.0, 0.0),
) -> List[List[float]]:
    """Map OpenCV corners (any layout) to normalized [0, 1] coordinates.

    `offset` shifts ROI-crop coordinates back to full-image pixels before normalizing.
    """
    dx, dy = offset
    return [[(float(x) + dx) / width, (float(y) + dy) / height] for x, y in _corners_px(corners)]


def _min_direct_corners(pattern_size: Tuple[int, int]) -> int:
    cols, rows = pattern_size
    return max(1, math.ceil(cols * rows * _META_MIN_DIRECT_RATIO))


def _has_bad_interpolation_structure(
    meta_flat: Any, cols: int, rows: int
) -> bool:
    """Return True if the interpolation pattern is structurally unsafe.

    Allowed: up to one fully-interpolated boundary row + one boundary column
    (a corner-block). This covers the common case where the outermost edges
    of the physical board fall outside SB's detection range.

    Rejected:
    - Any interior row or column fully interpolated (no direct observations
      in the middle of the pattern — grid model bridge is unreliable).
    - More than one fully-interpolated row or column of any kind.
    """
    interp = np.asarray(meta_flat) <= _META_DIRECT_THRESH
    grid = interp.reshape(rows, cols)
    full_rows = [r for r in range(rows) if grid[r].all()]
    full_cols = [c for c in range(cols) if grid[:, c].all()]
    if len(full_rows) > 1 or len(full_cols) > 1:
        return True
    boundary_rows = {0, rows - 1}
    boundary_cols = {0, cols - 1}
    if any(r not in boundary_rows for r in full_rows):
        return True
    if any(c not in boundary_cols for c in full_cols):
        return True
    return False



def _try_roi_based_sb(
    array: Any,
    pattern_size: Tuple[int, int],
    fallback_debug: Optional[CalibrationDebugPayload],
    cache: Optional[_ColorSpaceCache] = None,
) -> Tuple[Optional[bool], Optional[List[List[float]]], CalibrationMeta, Optional[CalibrationDebugPayload]]:
    """Use old findChessboardCorners to locate the board ROI, then re-run SB on the crop.

    SB can fail on high-resolution images with complex backgrounds (e.g., glass facades)
    because it tries to build a saddle-point connectivity graph over the entire image, gets
    confused by background structure, and can't isolate the correct grid.
    The classic algorithm is robust to backgrounds and can locate the board reliably.
    Once we have the ROI, SB succeeds and returns full subpixel accuracy with no interpolation.
    """
    if cv2 is None:
        return False, None, None, fallback_debug
    _cache = cache or _ColorSpaceCache(array)
    raw_gray = _cache.gray()
    if raw_gray is None:
        return False, None, None, fallback_debug
    # Apply CLAHE directly to gray (not via LAB) — consistent with what test enhancers use.
    try:
        gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(raw_gray)
    except Exception:  # noqa: BLE001
        gray = raw_gray
    full_h, full_w = gray.shape[:2]

    old_flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    ret_old, corners_old = cv2.findChessboardCorners(gray, pattern_size, flags=old_flags)
    if not ret_old or corners_old is None:
        return False, None, None, fallback_debug

    cols, rows = pattern_size
    pts = _corners_px(corners_old)
    x1f, y1f = pts.min(axis=0)
    x2f, y2f = pts.max(axis=0)
    board_w, board_h = x2f - x1f, y2f - y1f
    if board_w < 1 or board_h < 1:
        return False, None, None, fallback_debug

    # Margin = 1.5× one estimated square side, floored at a small minimum.
    # Larger margins include background structure that confuses SB;
    # smaller margins risk clipping a corner when old-algo bounds are tight.
    sq_w = board_w / max(1, cols - 1) if cols > 1 else board_w
    sq_h = board_h / max(1, rows - 1) if rows > 1 else board_h
    sq_size = max(1.0, (sq_w + sq_h) / 2.0)
    margin_x = max(15, int(sq_size * 1.5))
    margin_y = max(15, int(sq_size * 1.5))
    rx1 = max(0, int(x1f) - margin_x)
    ry1 = max(0, int(y1f) - margin_y)
    rx2 = min(full_w, int(x2f) + margin_x)
    ry2 = min(full_h, int(y2f) + margin_y)
    sb_flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    roi_base = gray[ry1:ry2, rx1:rx2]

    # Try SB on several ROI variants: base CLAHE, stronger CLAHE, and histogram equalization.
    # Stronger contrast helps detect outer-edge corners whose saddle-point response is weaker.
    roi_variants = [roi_base]
    try:
        roi_variants.append(cv2.createCLAHE(clipLimit=5.0, tileGridSize=(4, 4)).apply(roi_base))
        roi_variants.append(cv2.equalizeHist(roi_base))
    except Exception:  # noqa: BLE001
        pass

    corners_sb = None
    for roi_variant in roi_variants:
        ret_sb, corners_sb = _find_chessboard_sb(roi_variant, pattern_size, sb_flags)
        if ret_sb and corners_sb is not None:
            break
    if not ret_sb or corners_sb is None:
        return False, None, None, fallback_debug

    # Map corners back to full-image coordinates and normalize
    normalized = _normalize_corners(corners_sb, full_w, full_h, (rx1, ry1))
    return True, normalized, None, fallback_debug


def _try_with_meta(
    array: Any,
    pattern_size: Tuple[int, int],
    fallback_debug: Optional[CalibrationDebugPayload],
    cache: Optional[_ColorSpaceCache] = None,
) -> Tuple[Optional[bool], Optional[List[List[float]]], CalibrationMeta, Optional[CalibrationDebugPayload]]:
    """Final fallback: allow OpenCV to interpolate missing corners via findChessboardCornersSBWithMeta.

    Called only after all findChessboardCornersSB attempts (base + all enhancers) have failed.
    WithMeta is slower on no-pattern images, so it is deliberately kept out of the hot path.
    """
    if cv2 is None or not hasattr(cv2, "findChessboardCornersSBWithMeta"):
        return False, None, None, fallback_debug
    flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    cols, rows = pattern_size
    _cache = cache or _ColorSpaceCache(array)
    min_direct = _min_direct_corners(pattern_size)
    # Build candidate images. Third candidate: bilateral on gray + CLAHE rescues cases where
    # bilateral on RGB followed by gray conversion is not enough (different frequency response).
    def _bilateral_clahe_gray(arr: Any) -> Optional[Any]:
        try:
            g = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            bl = cv2.bilateralFilter(g, d=9, sigmaColor=75, sigmaSpace=75)
            cl = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(bl)
            return cv2.cvtColor(cl, cv2.COLOR_GRAY2RGB)
        except Exception:  # noqa: BLE001
            return None

    candidates = [
        _apply_clahe(array, _cache),
        _apply_bilateral(array, _cache),
        _bilateral_clahe_gray(array),
    ]
    for arr in candidates:
        if arr is None:
            continue
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape[:2]
        ret, corners, meta_arr = _find_chessboard_sb_meta(gray, pattern_size, flags)
        if not ret or corners is None or meta_arr is None:
            continue
        m = meta_arr.ravel()
        n_direct = int((m > _META_DIRECT_THRESH).sum())
        if n_direct < min_direct:
            log_debug(f"stage=withmeta result=discard_lowdirect direct={n_direct}/{cols * rows} min={min_direct}", "DETECT")
            continue
        if _has_bad_interpolation_structure(m, cols, rows):
            log_debug("stage=withmeta result=discard_badstruct", "DETECT")
            continue
        # Before returning the interpolated result, attempt SB on the tight ROI.
        # WithMeta corners give precise board bounds — SB on that crop may detect
        # all corners directly, avoiding interpolation entirely.
        # Use raw-gray CLAHE as the refinement base (more contrast than LAB-CLAHE).
        raw_g = _cache.gray()
        try:
            refine_gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(raw_g) if raw_g is not None else gray
        except Exception:  # noqa: BLE001
            refine_gray = gray
        all_pts = _corners_px(corners)
        x1c, y1c = all_pts.min(axis=0)
        x2c, y2c = all_pts.max(axis=0)
        bw, bh = x2c - x1c, y2c - y1c
        sq_est = max(1.0, (bw / max(1, cols - 1) + bh / max(1, rows - 1)) / 2.0)
        margin = max(15, int(sq_est))
        rx1 = max(0, int(x1c) - margin)
        ry1 = max(0, int(y1c) - margin)
        rx2 = min(w, int(x2c) + margin)
        ry2 = min(h, int(y2c) + margin)
        roi_g = refine_gray[ry1:ry2, rx1:rx2]
        sb_flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
        # A degenerate ROI (corners clamped to an empty region) would make CLAHE/SB
        # raise; skip the zoomed refinement and fall through to the interpolated
        # WithMeta result below. Every other CLAHE site in this file is likewise guarded.
        roi_variants: List[Any] = []
        if roi_g.size > 0:
            try:
                roi_variants = [
                    roi_g,
                    cv2.createCLAHE(clipLimit=5.0, tileGridSize=(4, 4)).apply(roi_g),
                    cv2.equalizeHist(roi_g),
                ]
            except Exception:  # noqa: BLE001
                roi_variants = [roi_g]
        for roi_variant in roi_variants:
            ret_sb, corners_sb = _find_chessboard_sb(roi_variant, pattern_size, sb_flags)
            if ret_sb and corners_sb is not None:
                # Remap and normalize to full-image coordinates
                norm_sb = _normalize_corners(corners_sb, w, h, (rx1, ry1))
                log_debug("stage=withmeta_refine result=found_direct", "DETECT")
                return True, norm_sb, None, fallback_debug
        normalized = _normalize_corners(all_pts, w, h)
        meta: List[float] = m.tolist()
        log_debug(f"stage=withmeta result=found_interp direct={n_direct}/{cols * rows}", "DETECT")
        return True, normalized, meta, fallback_debug
    log_debug("stage=none result=not_found", "DETECT")
    return False, None, None, fallback_debug


def _fast_pattern_present(array: Any, pattern_size: Tuple[int, int]) -> bool:
    """Two-level pre-check on a downscaled image to avoid expensive processing.

    Level 1 (FAST_CHECK): cheap gradient scan — passes most board images and rejects most empties.
    Level 2 (ADAPTIVE_THRESH): catches boards that FAST_CHECK misses (e.g., poor contrast, tilt).

    Running both on 640px costs ~30ms total, much cheaper than the enhancer pipeline.
    Returns False only when both fail → image is treated as having no board.
    """
    if cv2 is None:
        return True
    gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    max_edge = 640
    if max(h, w) > max_edge:
        scale = max_edge / max(h, w)
        small = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        small = gray
    # Apply CLAHE before checking: improves detection of low-contrast / edge-corner boards
    # without adding significant cost at this scale.
    try:
        small = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(small)
    except Exception:  # noqa: BLE001
        pass
    # Level 1: fast gradient check
    ret, _ = cv2.findChessboardCorners(small, pattern_size, flags=cv2.CALIB_CB_FAST_CHECK)
    if ret:
        return True
    # Level 2: adaptive threshold check (catches tilted/low-contrast boards)
    ret, _ = cv2.findChessboardCorners(
        small, pattern_size, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    return bool(ret)


def _detect_chessboard_from_array(
    array: Any,
    pattern_size: Tuple[int, int],
    debug: bool = False,
) -> Tuple[Optional[bool], Optional[List[List[float]]], CalibrationMeta, Optional[CalibrationDebugPayload]]:
    found, corners, _, debug_payload = _run_chessboard_detection(array, pattern_size, debug)
    if found:
        log_debug("stage=base_sb result=found", "DETECT")
        return found, corners, None, debug_payload
    fallback_debug: Optional[CalibrationDebugPayload] = debug_payload
    cache = _ColorSpaceCache(array)
    # Fast reject: skip the expensive pipeline for images with no grid structure. If both levels
    # of the fast check fail, we still attempt a single cheap WithMeta call as a last resort — it
    # rescues boards too small or too tilted for the old algorithm at low resolution but visible to
    # SBWithMeta at full resolution (e.g., tilted boards far away).
    if not _fast_pattern_present(array, pattern_size):
        log_debug("stage=fast_precheck result=rejected", "DETECT")
        return _try_with_meta(array, pattern_size, fallback_debug, cache)
    # ROI-first: locate the board with the classic detector and run SB on the tight crop BEFORE the
    # global enhancer pipeline. On success this skips the whole 9-transform pass; and because the
    # global enhancers can wash out a locally-faint board, the localized path is tried first.
    roi_found, roi_corners, roi_meta, roi_debug = _try_roi_based_sb(
        array, pattern_size, fallback_debug, cache
    )
    if roi_found:
        log_debug("stage=roi_sb result=found", "DETECT")
        return roi_found, roi_corners, roi_meta, roi_debug
    if not _ENHANCEMENT_PIPELINE:
        return _try_with_meta(array, pattern_size, fallback_debug, cache)
    executor = _get_enhancement_executor()
    if executor is None:
        return _try_with_meta(array, pattern_size, fallback_debug, cache)
    futures = [
        executor.submit(_run_enhanced_detection, name, enh, cache, pattern_size, debug)
        for name, enh in _ENHANCEMENT_PIPELINE
    ]
    result: Optional[Tuple[bool, Any, CalibrationMeta, Any, str]] = None
    # The transforms run in parallel, but the result is read in pipeline order: the first
    # transform in the list that finds the board wins, whichever finishes first. This keeps the
    # corners identical from run to run (taking the first to finish made them depend on thread
    # timing). Lower-priority transforms still pending are cancelled once a winner is known.
    for future in futures:
        enh_label, enh_result = future.result()
        enh_found, enh_corners, enh_meta, enh_debug = enh_result
        if enh_found:
            for pending in futures:
                pending.cancel()  # no effect on the ones already done or running
            result = (enh_found, enh_corners, enh_meta, enh_debug, enh_label)
            break
        if debug and fallback_debug is None and enh_debug is not None:
            fallback_debug = enh_debug
    if result:
        r_found, r_corners, r_meta, r_debug, r_label = result
        log_debug(f"stage=enhancer:{r_label} result=found", "DETECT")
        if debug and r_debug is not None and r_label != "base":
            r_debug.setdefault("notes", []).append(f"Enhanced via {r_label}")
        return r_found, r_corners, r_meta, r_debug
    return _try_with_meta(array, pattern_size, fallback_debug, cache)


def _run_chessboard_detection(
    array: Any,
    pattern_size: Tuple[int, int],
    debug: bool = False,
) -> Tuple[Optional[bool], Optional[List[List[float]]], CalibrationMeta, Optional[CalibrationDebugPayload]]:
    gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape[:2]
    flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    corners = None
    meta: CalibrationMeta = None

    # findChessboardCornersSB fails fast on no-pattern images; use it as the primary path.
    # WithMeta is reserved for the final fallback phase (_try_with_meta) after all SB
    # attempts have failed — it is slower on negative cases because it attempts grid fitting.
    if hasattr(cv2, "findChessboardCornersSB"):
        found, corners = _find_chessboard_sb(gray, pattern_size, flags)
    else:
        legacy_flags = (
            cv2.CALIB_CB_ADAPTIVE_THRESH
            | cv2.CALIB_CB_NORMALIZE_IMAGE
            | cv2.CALIB_CB_FAST_CHECK
        )
        found, corners = cv2.findChessboardCorners(gray, pattern_size, flags=legacy_flags)

    normalized: Optional[List[List[float]]] = None
    if found and corners is not None:
        normalized = _normalize_corners(corners, width, height)
    debug_payload: Optional[CalibrationDebugPayload] = None
    if debug:
        expected = pattern_size[0] * pattern_size[1]
        overlay = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
        text_color = (0, 180, 0) if found else (40, 40, 255)
        if corners is not None:
            cv2.drawChessboardCorners(overlay, pattern_size, corners, bool(found))
        message = "detected" if found else "missing"
        cv2.putText(
            overlay,
            f"{message} ({len(corners) if corners is not None else 0}/{expected})",
            (16, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            text_color,
            2,
            cv2.LINE_AA,
        )
        debug_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        debug_payload = {
            "detected": bool(found) if found is not None else None,
            "corners_found": len(corners) if corners is not None else 0,
            "expected_corners": expected,
            "pixmap": _array_to_pixmap(debug_rgb),
        }
    # meta is always None here: findChessboardCornersSB only returns full detections.
    return bool(found), normalized, None, debug_payload


def detect_chessboard(
    pixmap: Optional[QPixmap],
    pattern_size: Tuple[int, int],
    debug: bool = False,
) -> Tuple[Optional[bool], Optional[List[List[float]]], CalibrationMeta, Optional[CalibrationDebugPayload]]:
    """Return detection result, normalized corners, optional meta, and optional debug payload."""
    array = _pixmap_to_rgb_array(pixmap)
    if array is None:
        return None, None, None, None
    return _detect_chessboard_from_array(array, pattern_size, debug)


def _array_from_path(image_path: Optional[Path]) -> Optional[Any]:
    if not cv2 or not np or not image_path:
        return None
    if not image_path.exists():
        return None
    data = cv2.imread(str(image_path))
    if data is None:
        return None
    return cv2.cvtColor(data, cv2.COLOR_BGR2RGB)


def detect_chessboard_from_path(
    image_path: Optional[Path],
    pattern_size: Tuple[int, int],
) -> Tuple[Optional[bool], Optional[List[List[float]]], CalibrationMeta, Optional[Tuple[int, int]]]:
    """Detect chessboard corners loading the image directly from disk.

    Returns:
        Tuple of (found, corners, meta, image_size) where image_size is (width, height)
        and meta is None when all corners are directly detected.
    """
    array = _array_from_path(image_path)
    if array is None:
        return None, None, None, None
    h, w = array.shape[:2]
    image_size = (w, h)  # (width, height)
    config = get_config()
    array = _downscale_for_detection(array, config.calibration_detection_max_edge)
    found, corners, meta, _ = _detect_chessboard_from_array(array, pattern_size, debug=False)
    return found, corners, meta, image_size


def _apply_clahe(array: Any, cache: Optional[_ColorSpaceCache] = None) -> Optional[Any]:
    if cv2 is None:
        return None
    try:
        lab = cache.lab() if cache else cv2.cvtColor(array, cv2.COLOR_RGB2LAB)
        if lab is None:
            return None
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        merged = cv2.merge((cl, a, b))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    except Exception:  # noqa: BLE001
        return None


def _apply_bilateral(array: Any, cache: Optional[_ColorSpaceCache] = None) -> Optional[Any]:
    if cv2 is None:
        return None
    try:
        filtered = cv2.bilateralFilter(array, d=5, sigmaColor=75, sigmaSpace=75)
        return filtered
    except Exception:  # noqa: BLE001
        return None


def _apply_unsharp_mask(array: Any, cache: Optional[_ColorSpaceCache] = None) -> Optional[Any]:
    if cv2 is None or np is None:
        return None
    try:
        blurred = cv2.GaussianBlur(array, (0, 0), sigmaX=1.2)
        sharpened = cv2.addWeighted(array, 1.6, blurred, -0.6, 0)
        return np.clip(sharpened, 0, 255).astype(np.uint8)
    except Exception:  # noqa: BLE001
        return None


def _apply_visible_boost(array: Any, cache: Optional[_ColorSpaceCache] = None) -> Optional[Any]:
    if cv2 is None:
        return None
    try:
        hsv = cache.hsv() if cache else cv2.cvtColor(array, cv2.COLOR_RGB2HSV)
        if hsv is None:
            return None
        h, s, v = cv2.split(hsv)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(6, 6))
        v = clahe.apply(v)
        # Saturation left untouched: equalizeHist(s) is global and does not help a B/W board.
        boosted = cv2.merge((h, s, v))
        return cv2.cvtColor(boosted, cv2.COLOR_HSV2RGB)
    except Exception:  # noqa: BLE001
        return None


def _apply_local_norm(array: Any, cache: Optional[_ColorSpaceCache] = None) -> Optional[Any]:
    """Local contrast normalization: (x - local_mean) / (local_std + floor).

    Adaptive replacement for global equalizeHist. Reveals the board's local checker contrast
    regardless of global brightness, so a dim board against a bright background is no longer
    compressed into a narrow band. The std floor (8) is a contrast limit that prevents noise
    blow-up in flat regions (which would otherwise create false saddle points for SB).
    """
    if cv2 is None or np is None:
        return None
    try:
        gray = cache.gray() if cache else cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
        if gray is None:
            return None
        f = gray.astype(np.float32)
        local_mean = cv2.GaussianBlur(f, (0, 0), sigmaX=11.0)
        local_sq = cv2.GaussianBlur(f * f, (0, 0), sigmaX=11.0)
        local_std = np.sqrt(np.maximum(local_sq - local_mean * local_mean, 0.0))
        norm = (f - local_mean) / (local_std + 8.0)
        out = np.clip(norm * 40.0 + 128.0, 0, 255).astype(np.uint8)
        return cv2.cvtColor(out, cv2.COLOR_GRAY2RGB)
    except Exception:  # noqa: BLE001
        return None


def _apply_illumination_flatten(array: Any, cache: Optional[_ColorSpaceCache] = None) -> Optional[Any]:
    """Homomorphic illumination flattening: divide by a large-sigma blur to remove slow lighting
    gradients, then a final CLAHE. Adaptive replacement for the global LAB min-max stretch, which a
    single bright pixel (sky, window, reflection) could dominate, leaving the board flat.
    """
    if cv2 is None or np is None:
        return None
    try:
        gray = cache.gray() if cache else cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
        if gray is None:
            return None
        f = gray.astype(np.float32) + 1.0
        illum = cv2.GaussianBlur(f, (0, 0), sigmaX=25.0) + 1.0
        flat = np.clip(f / illum * 128.0, 0, 255).astype(np.uint8)
        out = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(flat)
        return cv2.cvtColor(out, cv2.COLOR_GRAY2RGB)
    except Exception:  # noqa: BLE001
        return None


def _apply_adaptive_gamma(array: Any, cache: Optional[_ColorSpaceCache] = None) -> Optional[Any]:
    """Per-image auto gamma: choose gamma so the image mean maps to mid-gray. Adapts to each
    frame's exposure (over/under-exposed boards) instead of a fixed gamma. Being monotonic, unlike
    histogram equalization it cannot compress the board's local contrast.
    """
    if cv2 is None or np is None:
        return None
    try:
        gray = cache.gray() if cache else cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
        if gray is None:
            return None
        mean = min(max(float(np.mean(gray)) / 255.0, 0.02), 0.98)
        gamma = min(max(math.log(0.5) / math.log(mean), 0.3), 3.0)
        inv_gamma = 1.0 / gamma
        table = np.array([(i / 255.0) ** inv_gamma * 255 for i in range(256)], dtype=np.uint8)
        return cv2.LUT(array, table)
    except Exception:  # noqa: BLE001
        return None


def _apply_invert(array: Any, cache: Optional[_ColorSpaceCache] = None) -> Optional[Any]:
    if cv2 is None:
        return None
    try:
        return cv2.bitwise_not(array)
    except Exception:  # noqa: BLE001
        return None


def _apply_adaptive_binary(array: Any, cache: Optional[_ColorSpaceCache] = None) -> Optional[Any]:
    if cv2 is None:
        return None
    try:
        gray = cache.gray() if cache else cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
        if gray is None:
            return None
        norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        binary = cv2.adaptiveThreshold(
            norm,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11,
            5,
        )
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
    except Exception:  # noqa: BLE001
        return None


_ENHANCEMENT_PIPELINE = (
    ("clahe", _apply_clahe),
    ("local_norm", _apply_local_norm),
    ("illum_flatten", _apply_illumination_flatten),
    ("adaptive_gamma", _apply_adaptive_gamma),
    ("bilateral", _apply_bilateral),
    ("unsharp", _apply_unsharp_mask),
    ("visible_boost", _apply_visible_boost),
    ("adaptive_binary", _apply_adaptive_binary),
    ("invert", _apply_invert),
)


# Note: corners from findChessboardCornersSB are already subpixel-accurate, so no
# additional cornerSubPix refinement is applied (it degraded low-contrast LWIR corners).


def evaluate_corner_layout(
    points: Optional[List[List[float]]],
    pattern_size: Tuple[int, int],
    *,
    min_span: float = 0.05,
    tolerance: float = 1e-3,
    jitter_tolerance: float = 0.012,
    min_cell_ratio: float = 0.6,
    max_step_ratio: float = 2.5,
) -> Tuple[bool, str]:
    """Validate ordering, span, and shape of detected chessboard corners."""
    if not points:
        return True, ""
    cols, rows = pattern_size
    expected = cols * rows
    if len(points) != expected:
        return False, f"Corner count mismatch ({len(points)}/{expected})"
    xs = [float(pt[0]) for pt in points]
    ys = [float(pt[1]) for pt in points]
    width_span = _span(xs)
    height_span = _span(ys)
    if width_span < min_span or height_span < min_span:
        return False, "Corner spread too small"
    if width_span * height_span < min_span * min_span:
        return False, "Corner coverage too small"
    ordered_rows = [points[idx * cols : (idx + 1) * cols] for idx in range(rows)]
    min_horizontal_step = (width_span / max(1, cols - 1)) * min_cell_ratio
    for row_idx, row_points in enumerate(ordered_rows):
        row_xs = [pt[0] for pt in row_points]
        if not _monotonic_increasing(row_xs, tolerance):
            return False, f"Row {row_idx + 1} has reversed points"
        row_jitter = _stddev([pt[1] for pt in row_points])
        if row_jitter > jitter_tolerance:
            return False, f"Row {row_idx + 1} is too wavy"
        row_steps = [abs(a - b) for a, b in zip(row_xs, row_xs[1:])]
        if row_steps:
            min_step = min(row_steps)
            max_step = max(row_steps)
            if min_step < max(1e-6, min_horizontal_step):
                return False, f"Row {row_idx + 1} has collapsed spacing"
            if max_step / max(min_step, 1e-6) > max_step_ratio:
                return False, f"Row {row_idx + 1} spacing skewed"
    row_centers = [sum(pt[1] for pt in row) / cols for row in ordered_rows]
    if not _monotonic_increasing(row_centers, tolerance):
        return False, "Rows overlap vertically"
    column_blocks = [[ordered_rows[row_idx][col_idx] for row_idx in range(rows)] for col_idx in range(cols)]
    min_vertical_step = (height_span / max(1, rows - 1)) * min_cell_ratio
    for col_idx, column_points in enumerate(column_blocks):
        column_ys = [pt[1] for pt in column_points]
        if not _monotonic_increasing(column_ys, tolerance):
            return False, f"Column {col_idx + 1} has reversed points"
        column_jitter = _stddev([pt[0] for pt in column_points])
        if column_jitter > jitter_tolerance:
            return False, f"Column {col_idx + 1} is too wavy"
        column_steps = [abs(a - b) for a, b in zip(column_ys, column_ys[1:])]
        if column_steps:
            min_step = min(column_steps)
            max_step = max(column_steps)
            if min_step < max(1e-6, min_vertical_step):
                return False, f"Column {col_idx + 1} has collapsed spacing"
            if max_step / max(min_step, 1e-6) > max_step_ratio:
                return False, f"Column {col_idx + 1} spacing skewed"
    return True, ""


def _detect_channel_safely(
    detect: Callable[..., Tuple[Any, ...]],
    *args: Any,
    base: str,
    channel: str,
    **kwargs: Any,
) -> Tuple[Tuple[Any, Any, Any, Any], Optional[str]]:
    """Run one channel's detection so that an exception never sinks the other channel.

    On error the channel reports (None, None, None, None), meaning "not evaluated", and the full
    traceback is logged together with the OpenCV version, since the most likely cause of an
    unexpected error here is an OpenCV API change. The pair is detected again automatically only
    when neither channel has a result; otherwise a forced re-detection (the auto-search re-detect
    option) retries it.
    Returns (detection_tuple, error_message_or_None).
    """
    try:
        return detect(*args, **kwargs), None
    except Exception as exc:  # noqa: BLE001 - isolate the failure to this channel
        message = f"{type(exc).__name__}: {exc}"
        cv_version = getattr(cv2, "__version__", "unavailable")
        log_warning(
            f"Chessboard detection error for {base} [{channel}] (OpenCV {cv_version}): {message}\n"
            f"{traceback.format_exc().rstrip()}",
            "DETECT",
        )
        return (None, None, None, None), message


def analyze_pair(
    base: str,
    lwir_pixmap: Optional[QPixmap],
    vis_pixmap: Optional[QPixmap],
    pattern_size: Tuple[int, int],
    debug: bool = False,
) -> Tuple[CalibrationResult, CalibrationCorners, str, CalibrationDebugBundle]:
    """Return calibration detection results, status summary, and optional debug data."""
    (lwir_result, lwir_corners, lwir_meta, lwir_debug), lwir_error = _detect_channel_safely(
        detect_chessboard, lwir_pixmap, pattern_size, debug=debug, base=base, channel="lwir"
    )
    (vis_result, vis_corners, vis_meta, vis_debug), vis_error = _detect_channel_safely(
        detect_chessboard, vis_pixmap, pattern_size, debug=debug, base=base, channel="visible"
    )
    status_parts: List[str] = []
    expected = pattern_size[0] * pattern_size[1]
    if cv2 is None or np is None:
        status_parts.append("Install opencv-python to enable chessboard detection")
    else:
        specs = (
            ("LWIR", lwir_result, lwir_corners, lwir_meta, lwir_error),
            ("Visible", vis_result, vis_corners, vis_meta, vis_error),
        )
        for label, result, corner_list, meta, error in specs:
            if error is not None:
                status_parts.append(f"{label}: detection error ({error}), see log")
                continue
            if result is True:
                entry = f"{label}: detected"
                if meta is not None:
                    n_interp = sum(1 for v in meta if v <= _META_DIRECT_THRESH)
                    entry += f" ({n_interp}/{expected} interpolated)"
            elif result is False:
                entry = f"{label}: not found"
            else:
                continue
            if debug:
                count = len(corner_list or [])
                entry += f" [{count}/{expected} corners]"
            status_parts.append(entry)
        if not status_parts:
            status_parts.append("Chessboard detection skipped")
    status_msg = f"Calibration tagged for {base} ({'; '.join(status_parts)})"

    # Build corners dict with image sizes and meta for calibration solver
    corners: CalibrationCorners = {"lwir": lwir_corners, "visible": vis_corners}
    if lwir_meta is not None:
        corners["lwir_meta"] = lwir_meta
    if vis_meta is not None:
        corners["visible_meta"] = vis_meta

    # Add image sizes from pixmaps (needed for calibration solver)
    image_sizes: Dict[str, Tuple[int, int]] = {}
    if lwir_pixmap and not lwir_pixmap.isNull():
        image_sizes["lwir"] = (lwir_pixmap.width(), lwir_pixmap.height())
    if vis_pixmap and not vis_pixmap.isNull():
        image_sizes["visible"] = (vis_pixmap.width(), vis_pixmap.height())
    if image_sizes:
        corners["image_size"] = image_sizes

    debug_bundle: CalibrationDebugBundle = {"lwir": lwir_debug, "visible": vis_debug}
    return {"lwir": lwir_result, "visible": vis_result}, corners, status_msg, debug_bundle


def analyze_pair_from_paths(
    base: str,
    lwir_path: Optional[Path],
    vis_path: Optional[Path],
    pattern_size: Tuple[int, int],
) -> Tuple[CalibrationResult, CalibrationCorners, Dict[str, str]]:
    """Detect chessboards directly from image files (no QPixmap dependency).

    Returns (results, corners, errors). Each channel is detected independently: an exception in
    one channel is logged, reported in `errors` ({channel: message}) and leaves that channel as
    None, while the other channel's result is kept.
    """
    errors: Dict[str, str] = {}
    (lwir_result, lwir_corners, lwir_meta, lwir_size), lwir_error = _detect_channel_safely(
        detect_chessboard_from_path, lwir_path, pattern_size, base=base, channel="lwir"
    )
    (vis_result, vis_corners, vis_meta, vis_size), vis_error = _detect_channel_safely(
        detect_chessboard_from_path, vis_path, pattern_size, base=base, channel="visible"
    )
    if lwir_error is not None:
        errors["lwir"] = lwir_error
    if vis_error is not None:
        errors["visible"] = vis_error

    # Build corners dict with image sizes and meta
    corners: CalibrationCorners = {"lwir": lwir_corners, "visible": vis_corners}
    if lwir_meta is not None:
        corners["lwir_meta"] = lwir_meta
    if vis_meta is not None:
        corners["visible_meta"] = vis_meta

    # Add image sizes (needed for calibration solver to avoid imread)
    image_sizes: Dict[str, Tuple[int, int]] = {}
    if lwir_size:
        image_sizes["lwir"] = lwir_size
    if vis_size:
        image_sizes["visible"] = vis_size
    if image_sizes:
        corners["image_size"] = image_sizes

    return (
        {"lwir": lwir_result, "visible": vis_result},
        corners,
        errors,
    )


def undistort_pixmap(
    pixmap: Optional[QPixmap],
    camera_matrix: Optional[Any],
    distortion: Optional[Any],
    border_color: Tuple[int, int, int] = (255, 0, 255),  # Magenta - easy to detect
) -> Optional[QPixmap]:
    """Return an undistorted pixmap using the provided calibration parameters.

    Args:
        pixmap: Input pixmap to undistort
        camera_matrix: 3x3 camera matrix
        distortion: Distortion coefficients
        border_color: RGB color to use for areas outside the original image.
                     Default is magenta (255, 0, 255) which is easy to detect
                     and unlikely to appear in real thermal/visible images.
    """
    if not pixmap or pixmap.isNull() or camera_matrix is None or distortion is None:
        return pixmap
    if cv2 is None or np is None:
        return pixmap
    array = _pixmap_to_rgb_array(pixmap)
    if array is None:
        return pixmap
    camera = np.array(camera_matrix, dtype=np.float32)
    dist = np.array(distortion, dtype=np.float32).reshape(-1)

    # Use initUndistortRectifyMap + remap instead of undistort
    # This allows us to specify a custom border color
    h, w = array.shape[:2]
    new_camera, roi = cv2.getOptimalNewCameraMatrix(camera, dist, (w, h), 1, (w, h))
    map1, map2 = cv2.initUndistortRectifyMap(camera, dist, None, new_camera, (w, h), cv2.CV_32FC1)

    # Convert RGB border_color to BGR for cv2
    border_bgr = (border_color[2], border_color[1], border_color[0])

    # Remap with custom border color
    corrected = cv2.remap(
        array, map1, map2,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_bgr,
    )

    result = _array_to_pixmap(corrected)
    return result or pixmap


def undistort_points(
    points: List[Tuple[float, float]],
    camera_matrix: Optional[Any],
    distortion: Optional[Any],
    image_size: Tuple[int, int],
) -> List[Tuple[float, float]]:
    """Transform points from distorted (raw) to undistorted coordinates.

    This function takes points detected in the raw (distorted) image and
    transforms them to the coordinates they would have in the undistorted image.

    Args:
        points: List of (x, y) points in raw image coordinates
        camera_matrix: 3x3 camera matrix
        distortion: Distortion coefficients
        image_size: (width, height) of the image

    Returns:
        List of (x, y) points in undistorted image coordinates
    """
    if cv2 is None or np is None:
        return points
    if camera_matrix is None or distortion is None:
        return points
    if not points:
        return points

    camera = np.array(camera_matrix, dtype=np.float32)
    dist = np.array(distortion, dtype=np.float32).reshape(-1)

    # Get new camera matrix (same as used in undistort_pixmap)
    w, h = image_size
    new_camera, _ = cv2.getOptimalNewCameraMatrix(camera, dist, (w, h), 1, (w, h))

    # Convert points to the format expected by undistortPoints
    # Shape: (N, 1, 2) for cv2.undistortPoints
    pts = np.array(points, dtype=np.float32).reshape(-1, 1, 2)

    # undistortPoints returns normalized coordinates
    # We need to project back to pixel coordinates using new_camera
    undistorted = cv2.undistortPoints(pts, camera, dist, P=new_camera)

    # Convert back to list of tuples
    result = [(float(p[0, 0]), float(p[0, 1])) for p in undistorted]
    return result
