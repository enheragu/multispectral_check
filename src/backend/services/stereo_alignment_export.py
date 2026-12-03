"""Write-only export of the active stereo alignment for external consumers.

This module dumps the current LWIR→Visible homography (including parallax
correction) and its parameters to ``.stereo_alignment.yaml`` at dataset
level. The GUI never reads this file back — runtime state lives in the
global cache and the calibration YAMLs. The file exists purely so external
tools can apply the same alignment without re-running the GUI.

The file records when, where and by which app version it was written (``generated``, a
provenance stamp; the GUI is its only writer), the calibration applied
(``CalibrationResolution.record()``) and where the parallax came from (``parallax_source``). At a collection root it is written only when every
child resolves to that same calibration, since the file speaks for the images below it; a
root file left from before (an older version, or children that agreed then) is removed.
A calibration imported in the GUI is session-only: while it is applied the file is neither
written nor removed, so what is on disk keeps describing the calibration files.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

from backend.services.calibration.calibration_resolver import (CalibrationResolution, CalibrationSource,
                                                               LoadedCalibration, resolve_calibration)
from backend.utils.stereo_alignment import compute_alignment_homography
from common.log_utils import log_debug, log_info, log_warning
from common.provenance import ORIGIN_GUI, stamp
from common.ui_messages import calibration_source_text
from common.yaml_utils import load_yaml, save_yaml, without_metadata
from config import get_config

# Values of ``parallax_source``: the automatic value for the reference depth, or a value
# fine-tuned in the GUI (Shift+WASD).
PARALLAX_SOURCE_AUTO = "auto"
PARALLAX_SOURCE_GUI_FINETUNED = "gui_finetuned"

# The key of the file's provenance stamp: the write, not the alignment it describes.
GENERATED_KEY = "generated"


def export_stereo_alignment(
    dataset_path: Path,
    calibration: LoadedCalibration,
    *,
    parallax_h: float,
    parallax_v: float,
    parallax_source: str,
    apply_parallax: bool,
    reference_depth_m: float,
    square_size_mm: Optional[float],
    child_dirs: Iterable[Path] = (),
) -> bool:
    """Dump the active stereo alignment to ``.stereo_alignment.yaml``.

    ``calibration`` is the calibration applied (its matrices and its resolution);
    ``parallax_source`` a PARALLAX_SOURCE_* value; ``child_dirs`` the children of a
    collection root (empty for a dataset). The file is rewritten only when the alignment
    differs from the one it holds (its ``generated`` stamp aside), so refreshing an
    unchanged alignment leaves it untouched. Skips silently if calibration is not available
    (homography cannot be computed without K_lwir, K_vis, R, T).

    The "apply_parallax" flag mirrors the GUI's "Apply Parallax Correction"
    toggle: when False, the dumped homography uses parallax=0 so it matches
    what the GUI is actually showing.

    An imported calibration (``CalibrationSource.IMPORTED``) applies to the session only, so
    the file on disk is left as it is (neither rewritten nor removed).

    Returns True when the file holds the alignment (written or already up to date),
    False otherwise.
    """
    if calibration.resolution.source is CalibrationSource.IMPORTED:
        log_info(f"Not touching {get_config().stereo_alignment_filename} in {dataset_path}: "
                 "the imported calibration applies to this session only", "ALIGN_EXPORT")
        return False
    lwir_matrices = calibration.matrices.get("lwir")
    vis_matrices = calibration.matrices.get("visible")
    extrinsic = calibration.extrinsic
    if not dataset_path or not lwir_matrices or not vis_matrices or not extrinsic:
        return False

    lwir_size = _read_image_size(lwir_matrices)
    vis_size = _read_image_size(vis_matrices)
    if lwir_size is None or vis_size is None:
        return False

    target = dataset_path / get_config().stereo_alignment_filename
    mismatch = _child_using_other_calibration(calibration.resolution, child_dirs)
    if mismatch is not None:
        log_info(f"Not writing {target}: {mismatch}", "ALIGN_EXPORT")
        _remove_stale(target, mismatch)
        return False

    effective_h = parallax_h if apply_parallax else 0.0
    effective_v = parallax_v if apply_parallax else 0.0

    homography = compute_alignment_homography(
        source_matrix=lwir_matrices,
        target_matrix=vis_matrices,
        rotation=extrinsic["rotation"],
        translation=extrinsic["translation"],
        image_size=lwir_size,
        source_is_lwir=True,
        parallax_h=effective_h,
        parallax_v=effective_v,
    )

    if homography is None:
        log_debug("Skipping stereo alignment export: homography unavailable", "ALIGN_EXPORT")
        return False

    payload: Dict[str, Any] = {
        "version": 2,
        GENERATED_KEY: stamp(ORIGIN_GUI),
        "calibration": calibration.resolution.record(),
        "parallax_source": parallax_source,
        "parallax_correction": {
            "h_px": float(parallax_h),
            "v_px": float(parallax_v),
            "apply": bool(apply_parallax),
            "reference_depth_m": float(reference_depth_m),
            "square_size_mm": float(square_size_mm) if square_size_mm else None,
        },
        # 3x3 homography mapping LWIR pixels to Visible pixels (cv2.warpPerspective).
        # Includes parallax shift when apply=True; row-major.
        "homography_lwir_to_visible": [
            [float(homography[i, j]) for j in range(3)] for i in range(3)
        ],
        "calibration_size": {
            "lwir": [int(lwir_size[0]), int(lwir_size[1])],
            "visible": [int(vis_size[0]), int(vis_size[1])],
        },
    }

    if without_metadata(load_yaml(target), keys=(GENERATED_KEY,)) == without_metadata(payload, keys=(GENERATED_KEY,)):
        log_debug(f"{target.name} already up to date", "ALIGN_EXPORT")
        return True
    if not save_yaml(target, payload, sort_keys=False):
        log_warning(f"Failed to write {target.name}", "ALIGN_EXPORT")
        return False

    log_debug(f"Wrote stereo alignment export to {target.name}", "ALIGN_EXPORT")
    return True


def _files_identity(resolution: CalibrationResolution) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """What makes two resolutions the same calibration: their files' content (and problem, if broken)."""
    return (
        resolution.intrinsic.sha256 if resolution.intrinsic else None,
        resolution.extrinsic.sha256 if resolution.extrinsic else None,
        resolution.problem,
    )


def _child_using_other_calibration(applied: CalibrationResolution, child_dirs: Iterable[Path]) -> Optional[str]:
    """Why a collection root cannot hold the alignment (a child resolves to another calibration), or None.

    Each child resolves against the workspace root the applied calibration was resolved in; a
    child the resolver cannot place in it (a symlink pointing outside) counts as another one.
    """
    identity = _files_identity(applied)
    for child in child_dirs:
        try:
            resolution = resolve_calibration(child, applied.workspace_root)
        except ValueError as exc:
            return f"child '{child.name}' cannot resolve its calibration: {exc}"
        if _files_identity(resolution) != identity:
            other = calibration_source_text(resolution.source.value, resolution.source_dataset,
                                            source_dir=resolution.source_dir, broken=resolution.broken)
            used = calibration_source_text(applied.source.value, applied.source_dataset,
                                           source_dir=applied.source_dir, broken=applied.broken)
            return f"child '{child.name}' uses another calibration ({other}) than the one applied ({used})"
    return None


def _remove_stale(target: Path, reason: str) -> None:
    """Delete a collection root's file that no longer speaks for its children (written by an
    older version, or while they still agreed), so external tools do not read it."""
    if not target.is_file():
        return
    try:
        target.unlink()
    except OSError as exc:
        log_warning(f"{target} is stale ({reason}) and could not be removed: {exc}", "ALIGN_EXPORT")
        return
    log_warning(f"Removed stale {target}: {reason}", "ALIGN_EXPORT")


def _read_image_size(matrix: Dict[str, Any]) -> Optional[Tuple[int, int]]:
    raw = matrix.get("image_size")
    if isinstance(raw, list) and len(raw) >= 2:
        return (int(raw[0]), int(raw[1]))
    return None


__all__ = ["PARALLAX_SOURCE_AUTO", "PARALLAX_SOURCE_GUI_FINETUNED", "export_stereo_alignment"]
