"""I/O functions for storing/loading calibration corners in individual files.

A corner file may carry the ``provenance`` stamp of the detection that wrote it (GUI
auto-search: sweep:chessboard; the chessboard CLI: cli); files written before provenance
existed have none.

Every function works on ONE dataset: corner files live in
<dataset>/calibration/<local base>.yaml, where the local base is the image base inside that
dataset (it keeps the image subfolder, e.g. "seq1/IMG_001"). Collection bases are resolved to
their child dataset by the caller (Collection.resolve) before reaching this module.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from backend.dataset_layout import CHANNEL_DIR_NAMES
from backend.services.worker_limits import WorkerLimits
from common.log_utils import log_debug, log_warning
from common.yaml_utils import load_yaml, save_yaml
from config import get_config


def get_calibration_dir(dataset_dir: Path) -> Path:
    """Get the corner-file directory of a dataset."""
    return dataset_dir / get_config().calibration_corners_dir


def get_corners_file(dataset_dir: Path, local_base: str) -> Path:
    """Get the corner file of an image: <dataset_dir>/calibration/<local_base>.yaml.

    A nested base ("seq1/IMG_001") keeps its subfolder under calibration/.
    """
    return get_calibration_dir(dataset_dir) / f"{local_base}.yaml"



def serialize_corners(
    corners: Mapping[str, Any],
    image_sizes: Optional[Mapping[str, Tuple[int, int]]] = None,
    provenance: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """The content of an image's corner file (what save_corners writes, load_corners reads).

    Args:
        corners: Dict with corner keys:
            - "lwir": LWIR corners (list of [x, y])
            - "visible": Visible corners
            - "<channel>_meta": per-corner interpolation data, when some were interpolated
        image_sizes: Optional dict with image sizes per channel:
            - "lwir": (width, height) of LWIR image
            - "visible": (width, height) of visible image
        provenance: Stamp of the detection that found the corners (common.provenance.stamp);
            None writes none (load_corners returns it under "provenance")
    """
    serialized: Dict[str, Any] = {}
    for channel in CHANNEL_DIR_NAMES:
        corner_list = corners.get(channel)
        if corner_list is not None:
            serialized[channel] = [[float(x), float(y)] for x, y in corner_list]
        meta = corners.get(f"{channel}_meta")
        if meta is not None:
            serialized[f"{channel}_meta"] = [float(v) for v in meta]

    # Add image sizes if provided
    if image_sizes:
        sizes_dict: Dict[str, List[int]] = {}
        for ch in CHANNEL_DIR_NAMES:
            if ch in image_sizes and image_sizes[ch]:
                sizes_dict[ch] = list(image_sizes[ch])
        if sizes_dict:
            serialized["image_size"] = sizes_dict
    if provenance:
        serialized["provenance"] = dict(provenance)
    return serialized


def save_corners(
    dataset_dir: Path,
    local_base: str,
    corners: Dict[str, Optional[List[List[float]]]],
    image_sizes: Optional[Dict[str, Tuple[int, int]]] = None,
    provenance: Optional[Dict[str, str]] = None,
) -> bool:
    """Save corners for a specific image to its individual file (serialize_corners).

    Returns whether the file was written: False when it could not be (logged), so the
    caller keeps the corners to write again.
    """
    corners_file = get_corners_file(dataset_dir, local_base)
    serialized = serialize_corners(corners, image_sizes, provenance)

    log_debug(f"💾 Saving corners for {local_base} in {dataset_dir.name} → {corners_file.relative_to(dataset_dir)}", "CORNERS")
    lwir_count = len(serialized.get('lwir', []) or [])
    vis_count = len(serialized.get('visible', []) or [])
    log_debug(f"   LWIR: {lwir_count} corners, VIS: {vis_count} corners", "CORNERS")

    try:
        # Create parent directory (including calibration dir)
        corners_file.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        log_warning(f"Cannot create {corners_file.parent}: {exc}", "CORNERS")
        return False
    return save_yaml(corners_file, serialized)


def conflict_corners_file(conflict_copy: Path) -> Path:
    """The file that keeps, next to a dataset cache conflict copy, the corner files its holder
    could not write into the dataset: ``<conflict copy name><dataset_conflict_corners_suffix>``."""
    return conflict_copy.with_name(conflict_copy.name + get_config().dataset_conflict_corners_suffix)


def save_conflict_corners(conflict_copy: Path, corners: Mapping[str, Mapping[str, Any]]) -> Optional[Path]:
    """Keep corners that were not written into a dataset next to its cache conflict copy.

    ``corners``: local base -> corners as the session holds them ("image_size" and
    "provenance" included). The file (conflict_corners_file) is one YAML mapping, local base
    -> the content of that image's corner file (serialize_corners): copying a value to
    calibration/<local base>.yaml restores it. Hidden and without a .yaml suffix, like the
    copy, so nothing that reads the dataset picks it up. Each call rewrites it whole.
    Returns its path, None when it could not be written (logged).
    """
    target = conflict_corners_file(conflict_copy)
    content = {base: serialize_corners(data, data.get("image_size"), data.get("provenance"))
               for base, data in sorted(corners.items())}
    if save_yaml(target, content):
        log_warning(f"{len(content)} corner file(s) not written into the dataset were kept in {target}", "CORNERS")
        return target
    return None


def _corner_points(value: Any) -> Optional[List[List[float]]]:
    """A channel's corners as ``[[x, y], ...]`` of finite floats, or None when any point is
    not two finite numbers."""
    if not isinstance(value, list):
        return None
    points: List[List[float]] = []
    for point in value:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            return None
        try:
            x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        points.append([x, y])
    return points


def load_corners(dataset_dir: Path, local_base: str) -> Optional[Dict[str, Any]]:
    """Load corners for a specific image from its individual file.

    A channel whose corners are not all pairs of finite numbers (a damaged file) is left out
    with a warning that names the file, as is its interpolation data: it reads as not
    detected, so no solve takes it. An image size that is not two positive integers is left
    out the same way. A file that cannot be read gives None, with a warning.

    Args:
        dataset_dir: Path to the dataset
        local_base: Image base inside that dataset (e.g., "IMG_001" or "seq1/IMG_001")

    Returns:
        Dict with corner keys ("lwir", "visible", etc.) and optionally "image_size" and
        "provenance" (the stamp save_corners wrote). Returns None if file doesn't exist.
    """
    corners_file = get_corners_file(dataset_dir, local_base)

    if not corners_file.exists():
        log_debug(f"📂 No corners file for {local_base} in {dataset_dir.name}", "CORNERS")
        return None

    try:
        data = load_yaml(corners_file, strict=True)

        if not data:
            return None

        # Deserialize corners (convert lists back to tuples)
        corners: Dict[str, Any] = {}
        for channel in CHANNEL_DIR_NAMES:
            corner_data = data.get(channel)
            if corner_data is None:
                continue  # Skip None/missing channels
            points = _corner_points(corner_data)
            if points is None:
                log_warning(f"{corners_file}: the {channel} corners are not all pairs of finite numbers; "
                            "they are ignored (detect the chessboard again)", "CORNERS")
                continue
            corners[channel] = points
            meta_data = data.get(f"{channel}_meta")
            if isinstance(meta_data, list):
                corners[f"{channel}_meta"] = [float(v) for v in meta_data]

        # Load image sizes if present
        image_size_data = data.get("image_size")
        if isinstance(image_size_data, dict):
            image_sizes: Dict[str, Tuple[int, int]] = {}
            for ch in CHANNEL_DIR_NAMES:
                ch_size = image_size_data.get(ch)
                if ch_size is None:
                    continue
                if (isinstance(ch_size, (list, tuple)) and len(ch_size) == 2
                        and all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0
                                and float(v).is_integer() for v in ch_size)):
                    image_sizes[ch] = (int(ch_size[0]), int(ch_size[1]))
                else:
                    log_warning(f"{corners_file}: the {ch} image size {ch_size!r} is not two positive "
                                "integers; it is ignored", "CORNERS")
            if image_sizes:
                corners["image_size"] = image_sizes

        provenance = data.get("provenance")
        if isinstance(provenance, dict):
            corners["provenance"] = dict(provenance)

        log_debug(f"📖 Loaded corners for {local_base} from {dataset_dir.name}", "CORNERS")
        lwir_count = len(corners.get('lwir', []) or [])
        vis_count = len(corners.get('visible', []) or [])
        log_debug(f"   LWIR: {lwir_count} corners, VIS: {vis_count} corners", "CORNERS")
        return corners

    except Exception as e:
        log_warning(f"Cannot read the corners of {local_base} in {corners_file}: {e}", "CORNERS")
        return None


def load_corners_for_dataset(dataset_dir: Path) -> Dict[str, Dict[str, Optional[List[List[float]]]]]:
    """Load the corners of every image of one dataset.

    Uses parallel I/O to speed up loading when many corner files exist.

    Args:
        dataset_dir: Path to the dataset

    Returns:
        Dict mapping local bases to corner dicts {"lwir": [...], "visible": [...]}
    """
    result: Dict[str, Dict[str, Optional[List[List[float]]]]] = {}
    bases = list_images_with_corners(dataset_dir)
    if not bases:
        return result

    def _load_one(base: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        return base, load_corners(dataset_dir, base)

    # File reads are I/O bound: use the lightweight in-flight limit
    workers = min(WorkerLimits.calculate().signature_scan_inflight, len(bases))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_load_one, b): b for b in bases}
        for future in as_completed(futures):
            try:
                base, corners = future.result()
            except Exception as exc:  # noqa: BLE001
                log_warning(f"Failed to load corners for {futures[future]} in {dataset_dir.name}: {exc}", "CORNERS")
                continue
            if corners:
                result[base] = corners

    return result


def delete_corners(dataset_dir: Path, local_base: str) -> None:
    """Delete the corners file for a specific image."""
    corners_file = get_corners_file(dataset_dir, local_base)
    if corners_file.exists():
        log_debug(f"🗑️  Deleting corners file for {local_base} in {dataset_dir.name}", "CORNERS")
        corners_file.unlink()


def apply_corner_change(dataset_dir: Path, local_base: str, corners: Optional[Dict[str, Any]]) -> bool:
    """Write an image's corner file with ``corners`` as the session holds them ("image_size"
    and "provenance" included), or delete it when None; whether it was done. False when it
    could not be (logged), so the caller keeps the change to make again."""
    if corners is not None:
        return save_corners(dataset_dir, local_base, corners, image_sizes=corners.get("image_size"),
                            provenance=corners.get("provenance"))
    try:
        delete_corners(dataset_dir, local_base)
    except OSError as exc:
        log_warning(f"Cannot delete the corner file of {local_base} in {dataset_dir}: {exc}", "CORNERS")
        return False
    return True


def list_images_with_corners(dataset_dir: Path) -> List[str]:
    """List the local bases of one dataset that have a corner file.

    Nested bases come back with their subfolder in posix form ("seq1/IMG_001").
    """
    calib_dir = get_calibration_dir(dataset_dir)
    if not calib_dir.is_dir():
        return []
    return sorted(
        file.relative_to(calib_dir).with_suffix("").as_posix()
        for file in calib_dir.rglob("*.yaml")
        if file.is_file()
    )
