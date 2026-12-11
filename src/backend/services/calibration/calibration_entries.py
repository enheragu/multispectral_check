"""Calibration candidate entries: the one place that builds and changes them (pure, no Qt).

The functions work on the plain calibration dict ``{base: entry}``: the same object as
ViewerState.cache_data["calibration"] and as the "calibration" of a loaded
.image_labels.yaml. ViewerState (the GUI's single writer) delegates to them, and so can a CLI.

An entry is present only for a calibration candidate::

    {auto: bool,                               # set by a detection/sweep, not by a person
     outlier: {lwir: bool, visible: bool, stereo: bool},
     results: {lwir: bool, visible: bool},     # chessboard found per channel
     has_interp: bool,                         # some corners were interpolated
     provenance: {candidate: stamp, detection: stamp, outlier: {channel: stamp}}}

The corners themselves are not part of an entry: they live in the calibration/ corner
files (and, at runtime, in ViewerState.cache_data["_corners"]). A corner file carries the
stamp of the detection that wrote it; an entry built from the file takes that stamp as its
candidate and detection provenance (origin cli for the chessboard CLI).

Origins: manual (a person), sweep:chessboard (GUI auto-search and detection), cli (corner
files of the CLI), sweep:intrinsic and sweep:stereo (views and pairs the solvers rejected).
Entries written before provenance existed have none and keep none.

An outlier flag stamped ``manual`` was set by a person (excluded_by_person): the solves never
take that view and reset_outliers keeps it. A flag with any other origin, or with no stamp
(data written before provenance existed), is automatic: each solve takes its view again, and
the flag is cleared when the solve's result is saved (calibration_store.apply_saved_solve).
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from backend.dataset_layout import CHANNEL_DIR_NAMES
from common.provenance import is_manual, stamp, sweep_origin

OUTLIER_CHANNELS = (*CHANNEL_DIR_NAMES, "stereo")
INTRINSIC_OUTLIER_CHANNELS = CHANNEL_DIR_NAMES
STEREO_OUTLIER_CHANNELS = ("stereo",)

# Origins of calibration values (see common.provenance).
ORIGIN_CHESSBOARD = sweep_origin("chessboard")      # chessboard detection (auto-search or re-run)
ORIGIN_SWEEP_INTRINSIC = sweep_origin("intrinsic")  # views rejected by the intrinsic solver
ORIGIN_SWEEP_STEREO = sweep_origin("stereo")        # pairs rejected by the stereo solver

Calibration = Dict[str, Dict[str, Any]]
Corners = Mapping[str, Any]


def empty_calibration_entry(auto: bool) -> Dict[str, Any]:
    """A new candidate entry: no outlier flag, no detection result yet."""
    return {
        "auto": bool(auto),
        "outlier": {channel: False for channel in OUTLIER_CHANNELS},
        "results": {},
    }


def corners_have_interp(corners: Optional[Corners]) -> bool:
    """True when some channel's corners were interpolated (they carry ``<channel>_meta``)."""
    if not corners:
        return False
    return any(corners.get(f"{channel}_meta") is not None for channel in CHANNEL_DIR_NAMES)


def add_candidate(calibration: Calibration, base: str, *, origin: str) -> bool:
    """Make ``base`` a candidate (automatic unless ``origin`` is manual); return whether it is new.

    An existing entry is left exactly as it is (auto flag, results, outliers, has_interp).
    """
    if base in calibration:
        return False
    candidate_stamp = stamp(origin)
    entry = empty_calibration_entry(auto=not is_manual(candidate_stamp))
    entry["provenance"] = {"candidate": candidate_stamp}
    calibration[base] = entry
    return True


def apply_chessboard_detection(
    calibration: Calibration,
    base: str,
    results: Mapping[str, Optional[bool]],
    corners: Optional[Corners],
    *,
    origin: str,
) -> bool:
    """Record a chessboard detection of ``base``; return whether it was recorded.

    A base that is not a candidate becomes an automatic one only when some channel found
    the board; otherwise nothing is stored and False is returned. A candidate gets the
    results and has_interp (from ``corners``). On True the caller persists the corners.
    """
    if base not in calibration:
        if not any(value is True for value in results.values()):
            return False
        add_candidate(calibration, base, origin=origin)
        calibration[base]["auto"] = True
    entry = calibration[base]
    entry["results"] = dict(results)
    entry["has_interp"] = corners_have_interp(corners)
    entry.setdefault("provenance", {})["detection"] = stamp(origin)
    return True


def set_outliers(calibration: Calibration, flags: Mapping[str, Mapping[str, bool]], *, origin: str) -> int:
    """Set outlier flags ``{channel: {base: excluded}}`` of existing candidates; return how many changed.

    Bases that are not candidates are skipped (no entry is created). Only a flag that
    actually changes gets a new ``provenance.outlier.<channel>`` stamp, so sending back an
    unchanged flag keeps its origin.
    """
    unknown = set(flags) - set(OUTLIER_CHANNELS)
    if unknown:
        raise ValueError(f"set_outliers: unknown outlier channel(s) {sorted(unknown)}")
    flag_stamp = stamp(origin)
    changed = 0
    for channel, per_base in flags.items():
        for base, excluded in per_base.items():
            entry = calibration.get(base)
            if entry is None:
                continue
            outlier = entry.setdefault("outlier", {ch: False for ch in OUTLIER_CHANNELS})
            if bool(outlier.get(channel, False)) == bool(excluded):
                continue
            outlier[channel] = bool(excluded)
            entry.setdefault("provenance", {}).setdefault("outlier", {})[channel] = dict(flag_stamp)
            changed += 1
    return changed


def excluded_by_person(entry: Mapping[str, Any], channel: str) -> bool:
    """Whether a person excluded this candidate's ``channel`` view (outlier flag stamped manual)."""
    outlier = entry.get("outlier") or {}
    stamps = (entry.get("provenance") or {}).get("outlier") or {}
    return bool(outlier.get(channel)) and is_manual(stamps.get(channel))


def reset_outliers(
    calibration: Calibration,
    bases: Optional[Iterable[str]] = None,
    channels: Sequence[str] = OUTLIER_CHANNELS,
) -> int:
    """Clear the automatic outlier flags of ``channels`` (every candidate when ``bases`` is None).

    A flag stamped manual is kept; a cleared flag loses its stamp. Returns how many flags
    were cleared.
    """
    cleared = 0
    for base in (calibration if bases is None else bases):
        entry = calibration.get(base)
        if entry is None:
            continue
        outlier = entry.get("outlier") or {}
        stamps = (entry.get("provenance") or {}).get("outlier") or {}
        for channel in channels:
            if not outlier.get(channel) or excluded_by_person(entry, channel):
                continue
            outlier[channel] = False
            stamps.pop(channel, None)
            cleared += 1
    return cleared


def chessboard_search_targets(
    bases: Iterable[str],
    marks: Mapping[str, Any],
    calibration: Mapping[str, Any],
    channel_map: Mapping[str, Set[str]],
) -> Tuple[List[str], List[str]]:
    """Split the bases a chessboard search may scan into (new, already candidates).

    Bases tagged for delete and bases without both channels are skipped.
    """
    new: List[str] = []
    already: List[str] = []
    for base in bases:
        if base in marks or not set(CHANNEL_DIR_NAMES) <= channel_map.get(base, set()):
            continue
        (already if base in calibration else new).append(base)
    return new, already


def entry_from_corner_file(corners: Corners) -> Dict[str, Any]:
    """The entry of a base known only by its corner file: an automatic candidate whose
    results say which channels have corners.

    The file's stamp, when it has one, becomes the candidate and detection provenance.
    """
    entry = empty_calibration_entry(auto=True)
    entry["results"] = {channel: bool(corners.get(channel)) for channel in CHANNEL_DIR_NAMES}
    entry["has_interp"] = corners_have_interp(corners)
    file_stamp = corners.get("provenance")
    if file_stamp:
        entry["provenance"] = {"candidate": dict(file_stamp), "detection": dict(file_stamp)}
    return entry

