"""Saving the result of a calibration solve: the one place that writes a solve's files.

The intrinsic and the stereo solvers save through save_intrinsic_solve and save_stereo_solve,
and the GUI applies a saved result with apply_saved_solve. A save:

- merges by channel: an intrinsic solve of some channels keeps the other channels of
  calibration_intrinsic.yaml, and the keys of the file it does not set (a square size written
  by hand, for one);
- merges by section in .calibration_errors_cached.yaml: the intrinsic solve replaces only the
  errors of the channels it solved, the stereo solve only the ``stereo`` section;
- records the square size the person confirmed when starting the solve, else the one of the
  chain (calibration_resolver.square_size_for_solve), as it is written there, instead of the
  app default;
- computes everything first, the report cache data included, and checks the cancel request
  only before it writes: a cancelled solve leaves the files as they were;
- writes the calibration file and the errors cache together (_write_together): when one
  cannot be written, the other gets its previous content back and the save raises
  CalibrationSaveError, so the solve reports a failure and nothing of it stays. The report
  cache comes last and is only logged when it cannot be written (it is rebuilt when stale).

Channels are written in CHANNEL_DIR_NAMES order, whichever solved first. Only after a save
returned (every file written) does the GUI clear the calibration files of a collection's
children and apply the views the solve rejected as automatic outliers (apply_saved_solve).
"""
from __future__ import annotations

import math
import os
import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from backend.dataset_layout import CHANNEL_DIR_NAMES
from backend.services.calibration import calibration_report_cache
from backend.services.calibration.calibration_entries import (INTRINSIC_OUTLIER_CHANNELS,
                                                              ORIGIN_SWEEP_INTRINSIC, ORIGIN_SWEEP_STEREO,
                                                              STEREO_OUTLIER_CHANNELS)
from backend.services.calibration.calibration_resolver import (CalibrationReadError, SolveSquareSize,
                                                               square_size_for_solve)
from common.log_utils import log_info, log_warning
from common.yaml_utils import YamlReadError, file_lock, load_yaml, save_yaml
from config import get_config

if TYPE_CHECKING:
    from backend.services.dataset_session import DatasetSession

# Keys of a solve's result (the payload the solvers emit) that are for the GUI only.
RESULT_FILE_PATH = "file_path"        # the calibration file written
RESULT_DATASET_PATH = "dataset_path"  # the folder solved
RESULT_SKIPPED = "skipped"            # channel -> why it was not solved (its previous calibration stays)
RESULT_LEFT_OUT = "left_out"          # channel (or "stereo") -> the views left out, in words


class CalibrationSaveError(Exception):
    """A solve's files could not be written; the message says what is on disk now."""


class SolveCancelled(RuntimeError):
    """A solve was cancelled before it wrote anything (the solvers' cancel checks raise it)."""


def ordered_channels(channels: Mapping[str, Any]) -> Dict[str, Any]:
    """``channels`` in CHANNEL_DIR_NAMES order, other names after them sorted."""
    names = [ch for ch in CHANNEL_DIR_NAMES if ch in channels]
    names += sorted(ch for ch in channels if ch not in CHANNEL_DIR_NAMES)
    return {ch: channels[ch] for ch in names}


# ---------------------------------------------------------------------------
# Writing several files as one
# ---------------------------------------------------------------------------

def _keep_previous(path: Path) -> Optional[Path]:
    """A hidden copy of ``path`` as it is now (a hard link, or a copy where links are not
    supported); None when there is no file. save_yaml replaces the file, so the copy keeps
    the previous bytes."""
    if not path.exists():
        return None
    backup = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.bak")
    backup.unlink(missing_ok=True)
    try:
        os.link(path, backup)
    except OSError:
        shutil.copy2(path, backup)
    return backup


def _write_together(files: Sequence[Tuple[Path, Dict[str, Any]]]) -> None:
    """Write ``files`` in order, all or none.

    When one cannot be written, the ones already written get their previous content back (a
    file that did not exist is removed) and CalibrationSaveError says which file failed.
    """
    written: List[Tuple[Path, Optional[Path]]] = []
    backups: List[Path] = []
    try:
        for path, data in ((Path(path).resolve(), data) for path, data in files):
            backup = _keep_previous(path)
            if backup is not None:
                backups.append(backup)
            if not save_yaml(path, data, sort_keys=False):
                raise CalibrationSaveError(f"could not write {path} (see the log)")
            written.append((path, backup))
    except (CalibrationSaveError, OSError) as exc:
        problem = str(exc) if isinstance(exc, CalibrationSaveError) else f"could not keep a copy to undo: {exc}"
        not_restored = []
        for path, backup in reversed(written):
            try:
                if backup is not None:
                    os.replace(backup, path)
                else:
                    path.unlink(missing_ok=True)
            except OSError as undo_exc:
                log_warning(f"Could not put back the previous {path}: {undo_exc}", "CALIB")
                not_restored.append(path.name)
        for backup in backups:
            _drop(backup)
        if not_restored:
            raise CalibrationSaveError(f"{problem}; {', '.join(not_restored)} could not be put back as it "
                                       "was (see the log)") from exc
        raise CalibrationSaveError(f"{problem}; nothing was saved") from exc
    for backup in backups:
        _drop(backup)


def _drop(backup: Path) -> None:
    """Remove a copy _keep_previous made (a failure is only logged: the copy is hidden)."""
    try:
        backup.unlink(missing_ok=True)
    except OSError as exc:
        log_warning(f"Could not remove {backup}: {exc}", "CALIB")


def _read_errors_cache(folder: Path) -> Dict[str, Any]:
    """The errors cache of ``folder`` to merge into; empty when absent or unreadable (logged)."""
    path = folder / get_config().calibration_errors_filename
    try:
        return load_yaml(path, strict=True)
    except FileNotFoundError:
        return {}
    except YamlReadError as exc:
        log_warning(f"{exc}: it is replaced by this solve's errors only", "CALIB")
        return {}


# ---------------------------------------------------------------------------
# Intrinsic
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ChannelSolve:
    """One channel solved by the intrinsic solver: its file section and its errors."""

    calibration: Dict[str, Any]        # the channel's section of calibration_intrinsic.yaml
    per_view_errors: Dict[str, float]  # base -> RMS reprojection error (px)
    rejected_views: List[str]          # bases the robust loop dropped


def _existing_intrinsic(path: Path, solved: Sequence[str]) -> Dict[str, Any]:
    """The intrinsic file to merge into ({} when there is none).

    An unreadable file is replaced only by a solve of every channel; a solve of fewer
    channels could not keep the others, so it raises CalibrationSaveError.
    """
    try:
        return load_yaml(path, strict=True)
    except FileNotFoundError:
        return {}
    except YamlReadError as exc:
        if set(CHANNEL_DIR_NAMES) <= set(solved):
            log_warning(f"{exc}: it is replaced by this solve", "CALIB")
            return {}
        raise CalibrationSaveError(f"{exc}: the channels this solve did not solve cannot be kept; fix or "
                                   "remove the file, or solve every channel; nothing was saved") from exc


def _square_size_entry(folder: Path, workspace_root: Optional[Path],
                       chosen_mm: Optional[float]) -> Optional[Dict[str, Any]]:
    """The square_size entry the solve records: ``chosen_mm``, the side in mm the person
    confirmed when starting it, unless it is the size of the chain (square_size_for_solve),
    which is then kept as written (its unit included); None when neither is known."""
    try:
        default = square_size_for_solve(folder, workspace_root)
    except CalibrationReadError as exc:
        if not chosen_mm:
            log_warning(f"The square size of {folder} cannot be resolved ({exc}): the solve records none", "CALIB")
            return None
        default = SolveSquareSize(None, None)
    if chosen_mm and chosen_mm > 0 and not (default.mm is not None and math.isclose(default.mm, chosen_mm)):
        return {"value": float(chosen_mm), "unit": "mm"}
    return {"value": default.size[0], "unit": default.size[1]} if default.size is not None else None


def save_intrinsic_solve(
    folder: Path,
    *,
    pattern_size: Tuple[int, int],
    solved: Mapping[str, ChannelSolve],
    solve_stamp: Dict[str, Any],
    workspace_root: Optional[Path] = None,
    square_size_mm: Optional[float] = None,
    check_cancel: Callable[[], None] = lambda: None,
) -> Dict[str, Any]:
    """Save an intrinsic solve of the channels in ``solved`` into ``folder`` (module docstring).

    ``square_size_mm``: the chessboard square side the person confirmed when starting the
    solve, recorded in the file; None records the size of the chain (_square_size_entry).

    ``check_cancel`` raises to stop the save; it is called before anything is written, after
    the report cache data is computed. Returns the result for the GUI: the file path, the
    folder, and ``channels`` with each solved channel's section, ``per_view_errors`` and
    ``rejected_views`` (bases). Raises CalibrationSaveError when the files cannot be written.
    """
    config = get_config()
    intrinsic_path = folder / config.calibration_intrinsic_filename
    errors_path = folder / config.calibration_errors_filename

    intrinsic = _existing_intrinsic(intrinsic_path, list(solved))
    kept = intrinsic.get("channels") if isinstance(intrinsic.get("channels"), dict) else {}
    intrinsic["channels"] = ordered_channels({**kept, **{ch: s.calibration for ch, s in solved.items()}})
    intrinsic["pattern_size"] = list(pattern_size)
    intrinsic["updated_at"] = solve_stamp["at"]
    intrinsic["provenance"] = solve_stamp
    square_size = _square_size_entry(folder, workspace_root, square_size_mm)
    if square_size is not None:
        intrinsic["square_size"] = square_size

    check_cancel()
    try:
        report = calibration_report_cache.prepare_report_cache(folder, dict(intrinsic["channels"]), intrinsic)
    except Exception as exc:  # noqa: BLE001
        # The charts are rebuilt when the report opens: never a reason to lose the solve.
        log_warning(f"Report cache pre-compute failed (it is rebuilt when the report opens): {exc}", "CALIB")
        report = None
    check_cancel()

    # The stereo solve merges into the same errors cache: read, merge and write under its lock.
    with file_lock(errors_path):
        errors = _read_errors_cache(folder)
        errors["# source"] = f"Calibration errors cache for {folder.name}"
        errors["dataset"] = folder.name
        errors["updated_at"] = solve_stamp["at"]
        kept_errors = errors.get("channels") if isinstance(errors.get("channels"), dict) else {}
        errors["channels"] = ordered_channels({**kept_errors, **{
            ch: {"per_view_errors": s.per_view_errors,
                 "reprojection_error": s.calibration["reprojection_error"],
                 "rejected_views": list(s.rejected_views)}
            for ch, s in solved.items()}})
        _write_together([(intrinsic_path, intrinsic), (errors_path, errors)])
    log_info(f"Intrinsic calibration of {', '.join(solved)} saved to {intrinsic_path}", "CALIB")
    if report is not None:
        calibration_report_cache.save_prepared_report(folder, report, workspace_root)

    return {
        RESULT_FILE_PATH: str(intrinsic_path),
        RESULT_DATASET_PATH: str(folder),
        "pattern_size": list(pattern_size),
        "updated_at": solve_stamp["at"],
        "channels": {ch: {**s.calibration, "per_view_errors": dict(s.per_view_errors),
                          "rejected_views": list(s.rejected_views)}
                     for ch, s in ordered_channels(solved).items()},
    }


# ---------------------------------------------------------------------------
# Stereo
# ---------------------------------------------------------------------------

def save_stereo_solve(
    folder: Path,
    *,
    extrinsic: Dict[str, Any],
    per_pair_errors: List[Dict[str, Any]],
    check_cancel: Callable[[], None] = lambda: None,
) -> Dict[str, Any]:
    """Save a stereo solve into ``folder``: calibration_extrinsic.yaml and the ``stereo``
    section of the errors cache, together (module docstring).

    ``check_cancel`` raises to stop the save before anything is written. Returns the result
    for the GUI: the extrinsic, its file path, the folder and ``per_pair_errors``. Raises
    CalibrationSaveError when the files cannot be written.
    """
    config = get_config()
    extrinsic_path = folder / config.calibration_extrinsic_filename
    errors_path = folder / config.calibration_errors_filename
    check_cancel()
    # The intrinsic solve merges into the same errors cache: read, merge and write under its lock.
    with file_lock(errors_path):
        errors = _read_errors_cache(folder)
        errors["stereo"] = {
            "per_pair_errors": per_pair_errors,
            "reprojection_error": extrinsic["reprojection_error"],
            "rejected_pairs": extrinsic["rejected_pairs"],
            "updated_at": extrinsic["updated_at"],
        }
        _write_together([(extrinsic_path, extrinsic), (errors_path, errors)])
    log_info(f"Stereo calibration saved to {extrinsic_path}", "CALIB")
    return {**extrinsic, RESULT_FILE_PATH: str(extrinsic_path), RESULT_DATASET_PATH: str(folder),
            "per_pair_errors": per_pair_errors}


# ---------------------------------------------------------------------------
# Applying a saved result to the open dataset
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AppliedSolve:
    """What apply_saved_solve changed in the open dataset."""

    children_cleared: int = 0
    rejected: Dict[str, Set[str]] = field(default_factory=dict)  # outlier channel -> bases now flagged
    applied: bool = True  # False when the result is of another folder than the open one


def apply_saved_solve(session: "DatasetSession", result: Mapping[str, Any], *, stereo: bool) -> AppliedSolve:
    """Make the open dataset follow a solve whose files were all written (a solver's result).

    In order: the calibration files of a collection's children are removed (the collection's
    root holds the calibration now), the calibration is reloaded from disk, and the automatic
    outlier flags of the channels solved (``stereo`` for a stereo solve) are replaced by the
    views or pairs the solve rejected (origin sweep:intrinsic or sweep:stereo); a person's
    exclusions stay. A result of another folder than the open one (the dataset changed while
    it was solving) changes nothing. The caller marks the cache dirty and refreshes the view.
    """
    folder = result.get(RESULT_DATASET_PATH)
    if folder and (session.dataset_path is None
                   or Path(folder).resolve() != Path(session.dataset_path).resolve()):
        log_info(f"A calibration of {folder} was saved; it is not the open dataset, so nothing else changes",
                 "CALIB")
        return AppliedSolve(applied=False)
    cleared = session.clear_child_calibration_files()
    session.reload_calibration()
    source = session.image_source
    valid = set(source.image_bases) if source is not None else set()
    if stereo:
        channels: Sequence[str] = STEREO_OUTLIER_CHANNELS
        per_pair = result.get("per_pair_errors")
        rejected = {"stereo": {entry["base"] for entry in per_pair or []
                               if isinstance(entry, dict) and isinstance(entry.get("base"), str)
                               and entry.get("rejected")}}
        origin = ORIGIN_SWEEP_STEREO
    else:
        solved = result.get("channels") if isinstance(result.get("channels"), dict) else {}
        channels = [ch for ch in INTRINSIC_OUTLIER_CHANNELS if isinstance(solved.get(ch), dict)]
        rejected = {ch: {b for b in solved[ch].get("rejected_views") or [] if isinstance(b, str)}
                    for ch in channels}
        origin = ORIGIN_SWEEP_INTRINSIC
    rejected = {ch: bases & valid for ch, bases in rejected.items()}
    session.state.reset_auto_outliers(channels)
    session.state.set_calibration_outliers({ch: dict.fromkeys(bases, True) for ch, bases in rejected.items()},
                                           origin=origin)
    return AppliedSolve(children_cleared=cleared, rejected=rejected)
