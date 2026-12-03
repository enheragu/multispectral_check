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

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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



def save_corners(
    dataset_dir: Path,
    local_base: str,
    corners: Dict[str, Optional[List[List[float]]]],
    image_sizes: Optional[Dict[str, Tuple[int, int]]] = None,
    provenance: Optional[Dict[str, str]] = None,
) -> None:
    """Save corners for a specific image to its individual file.

    Args:
        dataset_dir: Path to the dataset
        local_base: Image base inside that dataset (e.g., "IMG_001" or "seq1/IMG_001")
        corners: Dict with corner keys:
            - "lwir": LWIR corners (list of [x, y])
            - "visible": Visible corners
        image_sizes: Optional dict with image sizes per channel:
            - "lwir": (width, height) of LWIR image
            - "visible": (width, height) of visible image
        provenance: Stamp of the detection that found the corners (common.provenance.stamp);
            None writes none (load_corners returns it under "provenance")
    """
    corners_file = get_corners_file(dataset_dir, local_base)

    # Create parent directory (including calibration dir)
    corners_file.parent.mkdir(parents=True, exist_ok=True)

    # Serialize corners (convert tuples to lists for YAML)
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

    log_debug(f"💾 Saving corners for {local_base} in {dataset_dir.name} → {corners_file.relative_to(dataset_dir)}", "CORNERS")
    lwir_count = len(serialized.get('lwir', []) or [])
    vis_count = len(serialized.get('visible', []) or [])
    log_debug(f"   LWIR: {lwir_count} corners, VIS: {vis_count} corners", "CORNERS")

    save_yaml(corners_file, serialized)


def load_corners(dataset_dir: Path, local_base: str) -> Optional[Dict[str, Any]]:
    """Load corners for a specific image from its individual file.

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
        data = load_yaml(corners_file)

        if not data:
            return None

        # Deserialize corners (convert lists back to tuples)
        corners: Dict[str, Any] = {}
        for channel in CHANNEL_DIR_NAMES:
            corner_data = data.get(channel)
            if corner_data is None:
                continue  # Skip None/missing channels
            elif isinstance(corner_data, list):
                corners[channel] = [[float(pt[0]), float(pt[1])] for pt in corner_data if len(pt) == 2]
            meta_data = data.get(f"{channel}_meta")
            if isinstance(meta_data, list):
                corners[f"{channel}_meta"] = [float(v) for v in meta_data]

        # Load image sizes if present
        image_size_data = data.get("image_size")
        if isinstance(image_size_data, dict):
            image_sizes: Dict[str, Tuple[int, int]] = {}
            for ch in CHANNEL_DIR_NAMES:
                ch_size = image_size_data.get(ch)
                if isinstance(ch_size, (list, tuple)) and len(ch_size) >= 2:
                    image_sizes[ch] = (int(ch_size[0]), int(ch_size[1]))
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
        log_debug(f"❌ Failed to load corners for {local_base}: {e}", "CORNERS")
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
