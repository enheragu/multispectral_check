"""Calibration report data: the chessboard quads and poses the Calibration Report charts.

compute_report_data reads the corner files under a calibration's source folder and writes
nothing. The cache file (calibration_report_cache_filename in that folder) keeps the result
between opens, keyed by everything it is computed from (cache_key): the sha256 of the
calibration files and a digest of the corner files (corner_files_digest: their names, inodes,
sizes and modification times). A new solve, or a corner file added, re-detected, deleted or
moved to the trash, makes it stale. The outlier flags are not part of the key: the charts
show every corner file. report_data decides which one a report uses: only a calibration of the
dataset's own (OWN) builds and saves the cache; an inherited one uses its source's cache
when it is fresh and otherwise computes in memory, so a report never writes into another
dataset.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.dataset_layout import namespaced_base
from backend.services.calibration.calibration_resolver import (CalibrationResolution, CalibrationSource,
                                                               LoadedCalibration, resolve_calibration)
from backend.services.calibration_corners_io import (get_corners_file, list_images_with_corners,
                                                     load_corners_for_dataset)
from backend.services.collection import open_datasets
from common.log_utils import log_info, log_warning
from common.yaml_utils import file_stamp, load_yaml, save_yaml
from config import get_config

# (intrinsic sha256, extrinsic sha256, corner files digest) of what a report charts; None for a
# missing calibration file, or for corner files that cannot be listed.
CacheKey = Tuple[Optional[str], Optional[str], Optional[str]]


@dataclass(frozen=True)
class PreparedReport:
    """Report data computed for a calibration not written yet, and the corner files it read."""

    corners_digest: Optional[str]
    data: Dict[str, Any]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def corner_files_digest(source_dir: Path) -> Optional[str]:
    """A digest of the corner files compute_report_data reads under ``source_dir``: their
    names, inodes, sizes and modification times (a stat each, no file is read). Any corner file
    added, rewritten or removed changes it; None when the folder cannot be listed."""
    entries: List[str] = []
    try:
        for ref in open_datasets(source_dir):
            for base in list_images_with_corners(ref.path):
                stamp = file_stamp(get_corners_file(ref.path, base))
                if stamp is not None:
                    entries.append(f"{ref.key}\t{base}\t{stamp}")
    except Exception as exc:  # noqa: BLE001
        log_warning(f"Calibration report: cannot list the corner files under {source_dir}: {exc}", "CALIB")
        return None
    return hashlib.sha256("\n".join(sorted(entries)).encode("utf-8")).hexdigest()


def cache_key(resolution: CalibrationResolution, corners_digest: Optional[str] = None) -> CacheKey:
    """The cache key of a resolution: the sha256 of its intrinsic and extrinsic files and the
    digest of its source's corner files (``corners_digest`` when taken already, else now)."""
    if corners_digest is None and resolution.source_dir is not None:
        corners_digest = corner_files_digest(resolution.source_dir)
    return (resolution.intrinsic.sha256 if resolution.intrinsic else None,
            resolution.extrinsic.sha256 if resolution.extrinsic else None,
            corners_digest)


def compute_report_data(
    source_dir: Path,
    matrices: Dict[str, Any],
    file_metadata: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Quads and poses of the chessboards under ``source_dir``; None when it has no corner files.

    ``source_dir`` is the folder the calibration was solved for: a dataset, or a collection
    whose child datasets hold the corner files (open_datasets). ``matrices`` maps channel
    names to their intrinsic section (``camera_matrix``, ``distortion``, ``image_size``);
    ``file_metadata`` gives the ``pattern_size``. Pose distances are in pattern squares (the
    report converts them with the square size). Writes nothing; a folder whose corner files
    cannot be read is logged and gives None.

    Keys: ``lwir_quads``, ``vis_quads``, ``lwir_poses``, ``vis_poses`` (tilt_x_deg, tilt_y_deg,
    distance) and ``datasets`` (keys of the child datasets with corner files; empty for a dataset).
    """
    all_corners: Dict[str, Dict[str, Any]] = {}
    datasets: List[str] = []
    try:
        for ref in open_datasets(source_dir):
            corners_of = load_corners_for_dataset(ref.path)
            if corners_of and ref.key:
                datasets.append(ref.key)
            for base, corners in corners_of.items():
                all_corners[namespaced_base(ref.key, base)] = corners
    except Exception as exc:  # noqa: BLE001
        log_warning(f"Calibration report: cannot read corner files under {source_dir}: {exc}", "CALIB")
        return None

    if not all_corners:
        log_info(f"Calibration report: no corner files under {source_dir}", "CALIB")
        return None

    pattern_size = file_metadata.get("pattern_size")
    lwir_poses: List[Tuple[float, float, float]] = []
    vis_poses: List[Tuple[float, float, float]] = []
    if pattern_size:
        lwir_poses = _compute_poses(all_corners, "lwir", matrices.get("lwir") or {}, pattern_size)
        vis_poses = _compute_poses(all_corners, "visible", matrices.get("visible") or {}, pattern_size)
    return {
        "lwir_quads": _extract_chessboard_quads(all_corners, "lwir", pattern_size),
        "vis_quads": _extract_chessboard_quads(all_corners, "visible", pattern_size),
        "lwir_poses": [list(p) for p in lwir_poses],
        "vis_poses": [list(p) for p in vis_poses],
        "datasets": sorted(datasets),
    }


def save_report_cache(source_dir: Path, key: CacheKey, data: Dict[str, Any]) -> None:
    """Write ``data`` as the report cache of ``source_dir`` under ``key``; a failure is logged."""
    cache = {"intrinsic_sha256": key[0], "extrinsic_sha256": key[1], "corner_files_digest": key[2], **data}
    if not save_yaml(source_dir / get_config().calibration_report_cache_filename, cache, sort_keys=False):
        log_warning(f"Calibration report cache: cannot write it in {source_dir}", "CALIB")


def load_report_cache(source_dir: Path, key: CacheKey) -> Optional[Dict[str, Any]]:
    """The report cache of ``source_dir`` if it was saved under ``key``.

    Returns ``None`` if the cache file is missing, unreadable, or stale.
    """
    cache_path = source_dir / get_config().calibration_report_cache_filename
    if not cache_path.exists():
        return None
    data = load_yaml(cache_path)
    if not data or key[2] is None:
        return None
    if (data.get("intrinsic_sha256"), data.get("extrinsic_sha256"), data.get("corner_files_digest")) != key:
        return None
    return data


def report_data(loaded: LoadedCalibration) -> Optional[Dict[str, Any]]:
    """The chart data of the report on ``loaded`` (compute_report_data's keys), or None.

    - OWN: the cache in the dataset, built and saved when it is missing or stale.
    - COLLECTION / WORKSPACE_DEFAULT: the source's cache when it is fresh, else computed in
      memory; nothing is ever written into the source.
    - IMPORTED / NONE: the open dataset's chessboards, computed in memory.
    A broken resolution has no chart data.
    """
    resolution = loaded.resolution
    if resolution.broken:
        return None
    if resolution.source in (CalibrationSource.IMPORTED, CalibrationSource.NONE):
        return compute_report_data(resolution.dataset_dir, loaded.matrices, loaded.file_metadata)
    key = cache_key(resolution)
    cached = load_report_cache(resolution.source_dir, key)
    if cached is not None:
        return cached
    data = compute_report_data(resolution.source_dir, loaded.matrices, loaded.file_metadata)
    if data is not None and resolution.source is CalibrationSource.OWN:
        save_report_cache(resolution.source_dir, key, data)
    return data


def prepare_report_cache(
    dataset_path: Path,
    matrices: Dict[str, Any],
    file_metadata: Dict[str, Any],
) -> Optional[PreparedReport]:
    """The report data of a calibration about to be written in ``dataset_path`` (the slow part,
    so a solve does it before it writes anything); None without corner files. Writes nothing.

    ``matrices`` and ``file_metadata`` are what the solve will write. The corner files are
    digested before they are read, so a change while computing leaves the cache stale.
    """
    digest = corner_files_digest(dataset_path)
    data = compute_report_data(dataset_path, matrices, file_metadata)
    return PreparedReport(digest, data) if data is not None else None


def save_prepared_report(dataset_path: Path, prepared: PreparedReport,
                         workspace_root: Optional[Path] = None) -> None:
    """Save ``prepared`` as the report cache of ``dataset_path``, keyed by the calibration files
    now in it; a folder without its own usable calibration is logged and gets no cache."""
    resolution = resolve_calibration(dataset_path, workspace_root)
    if resolution.source is not CalibrationSource.OWN or resolution.broken:
        log_warning(f"Calibration report cache: {dataset_path} has no usable calibration of its own "
                    f"({resolution.problem or resolution.source.value})", "CALIB")
        return
    save_report_cache(dataset_path, cache_key(resolution, prepared.corners_digest), prepared.data)


def build_report_cache(
    dataset_path: Path,
    matrices: Dict[str, Any],
    file_metadata: Dict[str, Any],
) -> None:
    """Compute and save the report cache of the calibration written in ``dataset_path``
    (prepare_report_cache, then save_prepared_report). Never raises for a missing or
    unreadable corner file.
    """
    prepared = prepare_report_cache(dataset_path, matrices, file_metadata)
    if prepared is not None:
        save_prepared_report(dataset_path, prepared)


# ---------------------------------------------------------------------------
# Compute helpers
# ---------------------------------------------------------------------------

def _extract_chessboard_quads(
    all_corners: Dict[str, Dict[str, Any]],
    channel: str,
    pattern_size: Any,
) -> List[List[List[float]]]:
    """Extract the 4 outer corners of each chessboard detection as a quad."""
    cols: Optional[int] = None
    rows: Optional[int] = None
    if isinstance(pattern_size, (list, tuple)) and len(pattern_size) == 2:
        cols, rows = int(pattern_size[0]), int(pattern_size[1])

    quads: List[List[List[float]]] = []
    for _base, data in all_corners.items():
        corners = data.get(channel)
        if not corners or len(corners) < 4:
            continue
        if cols and rows and len(corners) == cols * rows:
            quad = [corners[0], corners[cols - 1], corners[-1], corners[-cols]]
        else:
            n = len(corners)
            quad = [corners[0], corners[n // 2 - 1], corners[-1], corners[n // 2]]
        quads.append(quad)
    return quads


def _compute_poses(
    all_corners: Dict[str, Dict[str, Any]],
    channel: str,
    channel_payload: Dict[str, Any],
    pattern_size: Any,
) -> List[Tuple[float, float, float]]:
    """Compute (tilt_x_deg, tilt_y_deg, distance) for each calibration image via solvePnP."""
    if not channel_payload:
        return []

    cam_matrix = channel_payload.get("camera_matrix")
    dist_coeffs = channel_payload.get("distortion")
    image_size = channel_payload.get("image_size")
    if not cam_matrix or not dist_coeffs or not image_size or len(image_size) < 2:
        return []
    if not isinstance(pattern_size, (list, tuple)) or len(pattern_size) < 2:
        return []

    cols, rows = int(pattern_size[0]), int(pattern_size[1])
    expected = cols * rows
    obj_pts = np.zeros((expected, 3), dtype=np.float32)
    obj_pts[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    cam_mat = np.array(cam_matrix, dtype=np.float64)
    dist = np.array(dist_coeffs, dtype=np.float64)
    img_w, img_h = float(image_size[0]), float(image_size[1])

    poses: List[Tuple[float, float, float]] = []
    for _base, data in all_corners.items():
        corners = data.get(channel)
        if not corners or len(corners) != expected:
            continue
        img_pts = np.array(
            [[c[0] * img_w, c[1] * img_h] for c in corners], dtype=np.float32
        ).reshape(-1, 1, 2)
        ok, rvec, tvec = cv2.solvePnP(
            obj_pts, img_pts, cam_mat, dist, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            continue
        R, _ = cv2.Rodrigues(rvec)
        nx, ny, nz = float(R[0, 2]), float(R[1, 2]), float(R[2, 2])
        nz_safe = nz if abs(nz) > 1e-6 else 1e-6
        tilt_x = math.degrees(math.atan2(nx, nz_safe))
        tilt_y = math.degrees(math.atan2(ny, nz_safe))
        distance = float(np.linalg.norm(tvec))
        poses.append((tilt_x, tilt_y, distance))
    return poses
