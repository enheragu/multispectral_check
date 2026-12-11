"""Mutable state container for per-dataset viewer data."""
from __future__ import annotations

import os
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set

from PyQt6.QtGui import QPixmap

from backend.dataset_layout import CHANNEL_DIR_NAMES
from backend.services.calibration.calibration_entries import (add_candidate,
                                                              apply_chessboard_detection,
                                                              corners_have_interp,
                                                              entry_from_corner_file,
                                                              reset_outliers,
                                                              set_outliers)
from backend.utils.cache import overrides_from_yaml
from backend.utils.duplicates import SignatureCache
from common.log_utils import log_debug, log_info
from common.provenance import ORIGIN_MANUAL
from common.provenance import stamp as new_stamp
from common.reasons import reason_matches


def _empty_cache_data() -> Dict[str, Any]:
    """Create empty cache data structure matching YAML schema.

    Marks format (unified): marks[base] = {reason: str, auto: bool, provenance: stamp}
    """
    return {
        "marks": {},  # {base: {reason: str, auto: bool, provenance: stamp}}
        "reason_counts": {},
        "calibration": {},
        "reproj_errors": {"lwir": {}, "visible": {}},
        "extrinsic_errors": {},
        "overrides": set(),  # Set[str] in memory, List[str] in YAML
        "archived": {},
        "sweep_flags": {
            "duplicates": False,
            "missing": False,
            "quality": False,
            "patterns": False,
        },
        # Runtime-only fields (not persisted to YAML)
        "_detection_bins": {},
        "_detection_counts": {"both": 0, "partial": 0, "missing": 0},
        "_corners": {},  # base -> corners loaded from (or waiting for) calibration/<base>.yaml
    }


@dataclass
class ViewerState:
    """State container with dict as single source of truth.

    - cache_data: Dict is the ONLY storage (matches YAML structure)
    - Properties provide typed access for compatibility
    - ViewerState is the only writer of cache_data["marks"], cache_data["overrides"] and
      cache_data["calibration"] (with backend/utils/cache.py at the YAML boundary; calibration
      entries change through calibration_entries); tests/test_single_write_point.py enforces it.
    """
    # SINGLE SOURCE OF TRUTH: Dict matching YAML structure
    cache_data: Dict[str, Any] = field(default_factory=_empty_cache_data)

    # Cache only (not persisted)
    pixmap_cache: Dict[str, Dict[str, Optional[QPixmap]]] = field(default_factory=dict)
    signatures: SignatureCache = field(default_factory=dict)

    # Runtime-only data (derived, not persisted)
    missing_counts: Dict[str, int] = field(default_factory=dict)

    # PROPERTIES: Only for complex conversions (Set↔List, derived data)
    # Simple dict access: Use cache_data["key"] directly!
    # Path access: index keys explicitly; a dotted get_dict_path breaks on bases containing "."

    # Properties ELIMINADOS - acceso directo:
    # - calibration_detection_bins → cache_data["_detection_bins"]
    # - calibration_detection_counts → cache_data["_detection_counts"]
    # - auto_override → cache_data["overrides"]
    # - calibration_reproj_errors → cache_data["reproj_errors"]
    # - extrinsic_pair_errors → cache_data["extrinsic_errors"]
    # - calibration_matrices → DatasetSession.loaded_calibration
    #
    # UNIFIED MARKS FORMAT (new):
    # - marks[base] = {reason: str, auto: bool, provenance: stamp} (no provenance: written
    #   before provenance existed)
    # - Use get_mark_reason(), is_mark_auto(), get_auto_marks_for_reason()

    # ===================================================================
    # MARKS DATA HELPERS
    # New unified format: marks[base] = {reason: str, auto: bool, provenance: stamp}
    # ===================================================================

    def get_mark_reason(self, base: str) -> Optional[str]:
        """Get mark reason for a base, or None if not marked."""
        entry = self.cache_data["marks"].get(base)
        if isinstance(entry, dict):
            return entry.get("reason")
        return None

    def is_mark_auto(self, base: str) -> bool:
        """Check if mark was set automatically."""
        entry = self.cache_data["marks"].get(base)
        if isinstance(entry, dict):
            return bool(entry.get("auto", False))
        return False

    def get_auto_marks_for_reason(self, reason: str) -> Set[str]:
        """Get all bases with auto marks for a given reason."""
        return {
            base for base, entry in self.cache_data["marks"].items()
            if isinstance(entry, dict) and entry.get("reason") == reason and entry.get("auto", False)
        }

    def marked_bases(self, reason: Optional[str] = None) -> List[str]:
        """Bases whose mark matches ``reason`` (see reason_matches); every marked base when None."""
        return [
            base for base, entry in self.cache_data["marks"].items()
            if reason is None or reason_matches(entry.get("reason"), reason)
        ]

    # ===================================================================
    # CALIBRATION DATA HELPERS
    # Direct access to cache_data["calibration"] with clear semantics
    # ===================================================================

    def is_calibration_marked(self, base: str) -> bool:
        """Check if base is marked for calibration (presence in dict = marked)."""
        calib_entry = self.cache_data.get("calibration", {}).get(base)
        return isinstance(calib_entry, dict)

    @property
    def reason_counts(self) -> Dict[str, int]:
        """Reason counts for marked images. Direct access to cache_data."""
        counts = self.cache_data["reason_counts"]
        return counts if isinstance(counts, dict) else {}

    @property
    def calibration_marked(self) -> Set[str]:
        """Bases that are marked for calibration (presence in dict = marked)."""
        calib = self.cache_data.get("calibration", {})
        return {base for base, data in calib.items() if isinstance(data, dict)}

    @property
    def calibration_count_auto(self) -> int:
        """Count of auto-detected calibration images."""
        calib = self.cache_data.get("calibration", {})
        return sum(
            1 for base, data in calib.items()
            if isinstance(data, dict) and data.get("auto", False)
        )

    @property
    def calibration_count_manual(self) -> int:
        """Count of manually-marked calibration images."""
        calib = self.cache_data.get("calibration", {})
        return sum(
            1 for base, data in calib.items()
            if isinstance(data, dict) and not data.get("auto", False)
        )

    def get_calibration_results(self, base: str) -> Dict[str, Optional[bool]]:
        """Detection results of one candidate ({} when it has none or is not a candidate)."""
        entry = self.cache_data["calibration"].get(base)
        return entry.get("results", {}) if isinstance(entry, dict) else {}

    def get_calibration_provenance(self, base: str) -> Dict[str, Any]:
        """Provenance of one candidate ({candidate, detection, outlier}; {} when it has none)."""
        entry = self.cache_data["calibration"].get(base)
        return entry.get("provenance", {}) if isinstance(entry, dict) else {}

    @property
    def calibration_outliers_intrinsic(self) -> Dict[str, Set[str]]:
        """Intrinsic outliers per channel."""
        calib = self.cache_data.get("calibration", {})
        outliers: Dict[str, Set[str]] = {"lwir": set(), "visible": set()}
        for base, data in calib.items():
            if not isinstance(data, dict):
                continue
            outlier_dict = data.get("outlier", {})
            if isinstance(outlier_dict, dict):
                if outlier_dict.get("lwir"):
                    outliers["lwir"].add(base)
                if outlier_dict.get("visible"):
                    outliers["visible"].add(base)
        return outliers

    @property
    def calibration_outliers_extrinsic(self) -> Set[str]:
        """Extrinsic (stereo) outliers."""
        calib = self.cache_data.get("calibration", {})
        result: Set[str] = set()
        for base, data in calib.items():
            if not isinstance(data, dict):
                continue
            outlier_dict = data.get("outlier", {})
            if isinstance(outlier_dict, dict) and outlier_dict.get("stereo"):
                result.add(base)
        return result

    # All removed - use cache_data["key"] directly instead
    # Sweep flags removed - use cache_data["sweep_flags"][key] directly

    def reset(self) -> None:
        """Reset state to empty (reinitialize cache_data)."""
        self.cache_data = _empty_cache_data()
        self.pixmap_cache.clear()
        self.signatures.clear()

    def hydrate(self, entry: Dict[str, Any]) -> None:
        """Replace the persisted state with ``entry`` (a dataset entry as loaded by utils/cache).

        The runtime fields start empty, missing sweep flags stay False, and the derived
        counts are rebuilt. The entry is copied: the state never shares it with its source.
        """
        data = _empty_cache_data()
        for key, value in deepcopy(entry).items():
            if key == "sweep_flags" and isinstance(value, dict):
                data[key].update(value)
            elif key == "overrides":
                data[key] = overrides_from_yaml(value)
            else:
                data[key] = value
        self.cache_data = data
        self.rebuild_reason_counts()
        self.rebuild_calibration_summary()

    def retain_bases(self, valid: Iterable[str]) -> None:
        """Drop the state of every base not in ``valid``: marks, overrides, calibration entries,
        runtime corners, reprojection errors and signatures.

        Corner files on disk are kept.
        """
        keep = set(valid)
        cd = self.cache_data
        for mapping in (
            cd["marks"],
            cd["calibration"],
            cd["_corners"],
            *cd["reproj_errors"].values(),
            cd["extrinsic_errors"],
            self.signatures,
        ):
            for base in [b for b in mapping if b not in keep]:
                del mapping[base]
        cd["overrides"].intersection_update(keep)
        self.rebuild_reason_counts()
        self.rebuild_calibration_summary()

    def archive_base(self, base: str) -> Dict[str, Any]:
        """Snapshot of ``base`` for the trash archive, independent of the live state.

        {"mark_reason": mark dict or None, "auto_override": bool, "calibration": entry}; the
        calibration entry is present only for a candidate and carries its runtime corners, when
        loaded, under "corners". restore_base brings it back verbatim. The "mark_reason" key is
        what summary_derivation reads.
        """
        cd = self.cache_data
        archived: Dict[str, Any] = {
            "mark_reason": deepcopy(cd["marks"].get(base)),
            "auto_override": base in cd["overrides"],
        }
        calibration = cd["calibration"].get(base)
        if isinstance(calibration, dict):
            archived["calibration"] = deepcopy(calibration)
            corners = cd["_corners"].get(base)
            if corners is not None:
                archived["calibration"]["corners"] = deepcopy(corners)
        return archived

    def forget_base(self, base: str) -> None:
        """Drop every live trace of ``base`` (moved to the trash; archive it first)."""
        cd = self.cache_data
        mark = cd["marks"].pop(base, None)
        if mark is not None:
            self._adjust_reason_count(mark.get("reason"), -1)
        cd["overrides"].discard(base)
        self.remove_calibration(base)
        cd["_corners"].pop(base, None)
        for bucket in cd["reproj_errors"].values():
            bucket.pop(base, None)
        cd["extrinsic_errors"].pop(base, None)
        self.signatures.pop(base, None)

    def restore_base(self, base: str, archived: Dict[str, Any]) -> None:
        """Bring back verbatim the state archive_base took of ``base``."""
        cd = self.cache_data
        mark = archived.get("mark_reason")
        if isinstance(mark, dict) and mark.get("reason"):
            previous = cd["marks"].get(base)
            if previous is not None:
                self._adjust_reason_count(previous.get("reason"), -1)
            cd["marks"][base] = deepcopy(mark)
            self._adjust_reason_count(mark["reason"], 1)
        if archived.get("auto_override"):
            cd["overrides"].add(base)
        calibration = archived.get("calibration")
        if isinstance(calibration, dict):
            entry = deepcopy(calibration)
            corners = entry.pop("corners", None)
            cd["calibration"][base] = entry
            if corners is not None:
                cd["_corners"][base] = corners
            self._refresh_detection_bin(base)

    # ===================================================================
    # CALIBRATION WRITES (the only writer of cache_data["calibration"])
    # Each one delegates the entry change to calibration_entries and keeps
    # the detection summary (_detection_bins/_detection_counts) in step.
    # ===================================================================

    def set_calibration_candidate(self, base: str, enabled: bool, *, origin: str) -> bool:
        """Make ``base`` a calibration candidate, or stop it being one; return whether it changed.

        A new candidate is automatic unless ``origin`` is manual and is stamped with it; an
        existing one is kept as it is (results, outliers, has_interp). Removing drops the
        entry (``origin`` is not used); the corner file is the caller's business.
        """
        if not enabled:
            return self.remove_calibration(base)
        if not add_candidate(self.cache_data["calibration"], base, origin=origin):
            return False
        self._refresh_detection_bin(base)
        return True

    def record_calibration_detection(
        self,
        base: str,
        results: Dict[str, Optional[bool]],
        corners: Optional[Dict[str, Any]],
        *,
        origin: str,
    ) -> bool:
        """Store a chessboard detection of ``base``; return whether it was stored.

        A base that is not a candidate becomes an automatic one only when a board was
        found (calibration_entries.apply_chessboard_detection); has_interp comes from
        ``corners``. Callers go through DatasetSession.record_calibration_detection, which
        stores the corners with the detection's provenance stamp when this returns True.
        """
        if not apply_chessboard_detection(self.cache_data["calibration"], base, results, corners, origin=origin):
            return False
        self._refresh_detection_bin(base)
        return True

    def reconcile_calibration_with_corner_file(self, base: str, corners: Dict[str, Any]) -> bool:
        """Bring the entry of ``base`` in line with its corner file; return whether it changed.

        No entry: an automatic candidate whose results say which channels have corners
        (calibration_entries.entry_from_corner_file), stamped with the file's provenance. An
        entry without results gets those results, and the file's stamp as its detection
        provenance, only; its auto flag, outliers and other keys stay. An entry with results
        is never touched: human or GUI state wins over the file.
        """
        calibration = self.cache_data["calibration"]
        from_file = entry_from_corner_file(corners)
        entry = calibration.get(base)
        if entry is None:
            calibration[base] = from_file
        elif isinstance(entry, dict) and not entry.get("results"):
            entry["results"] = from_file["results"]
            detection = from_file.get("provenance", {}).get("detection")
            if detection:
                entry.setdefault("provenance", {})["detection"] = detection
        else:
            return False
        self._refresh_detection_bin(base)
        return True

    def set_calibration_outliers(self, flags: Dict[str, Dict[str, bool]], *, origin: str) -> int:
        """Set outlier flags ``{channel: {base: excluded}}``; return how many changed.

        Only existing candidates are touched (never creates one), and only a flag that
        changes is stamped with ``origin`` (calibration_entries.set_outliers).
        """
        return set_outliers(self.cache_data["calibration"], flags, origin=origin)

    def reset_auto_outliers(self, channels: Iterable[str], bases: Optional[Iterable[str]] = None) -> int:
        """Clear the automatic outlier flags of ``channels`` when a solve's result is saved
        (calibration_store.apply_saved_solve) or before a re-detection.

        Flags a person set (origin manual) are kept; a flag without provenance is automatic.
        ``bases`` limits the reset (every candidate when None). Returns how many were cleared.
        """
        return reset_outliers(self.cache_data["calibration"], bases, tuple(channels))

    def remove_calibration(self, base: str) -> bool:
        """Drop the calibration entry of ``base``; return whether it was a candidate."""
        if self.cache_data["calibration"].pop(base, None) is None:
            return False
        self._drop_detection_bin(base)
        return True

    def refresh_has_interp(self, base: str, corners: Optional[Dict[str, Any]]) -> None:
        """Update the has_interp of a candidate from its corners (non-candidates are ignored)."""
        entry = self.cache_data["calibration"].get(base)
        if isinstance(entry, dict):
            entry["has_interp"] = corners_have_interp(corners)

    def is_calibration_auto(self, base: str) -> bool:
        """Check if calibration mark was auto-detected."""
        calib_entry = self.cache_data.get("calibration", {}).get(base)
        return isinstance(calib_entry, dict) and calib_entry.get("auto", False)

    def rebuild_reason_counts(self) -> None:
        """Rebuild reason counts from marks (new unified format)."""
        self.cache_data["reason_counts"].clear()
        for base, entry in self.cache_data["marks"].items():
            if isinstance(entry, dict):
                reason = entry.get("reason")
                if reason:
                    self._adjust_reason_count(reason, 1)

    def mark_sweep_done(self, sweep_type: str) -> None:
        """Mark a sweep as completed. Sweep types: duplicates, missing, quality, patterns."""
        if "sweep_flags" not in self.cache_data:
            self.cache_data["sweep_flags"] = {}
        self.cache_data["sweep_flags"][sweep_type] = True

    def is_sweep_done(self, sweep_type: str) -> bool:
        """Check if a sweep has been completed. Sweep types: duplicates, missing, quality, patterns."""
        sweep_flags = self.cache_data.get("sweep_flags", {})
        return bool(sweep_flags.get(sweep_type, False))

    def rebuild_calibration_summary(self) -> None:
        self.cache_data["_detection_bins"].clear()
        self.cache_data["_detection_counts"] = {"both": 0, "partial": 0, "missing": 0}
        for base in self.calibration_marked:
            self._apply_calibration_summary_delta(base)

    def breakdown_marks(self) -> Dict[str, int]:
        """Compute manual/auto breakdown using new unified marks format."""
        marks = self.cache_data["marks"]
        reason_counts = self.cache_data["reason_counts"]

        # Count by reason and auto status
        auto_by_reason: Dict[str, int] = {}
        for entry in marks.values():
            if isinstance(entry, dict):
                reason = entry.get("reason", "")
                if entry.get("auto", False) and reason:
                    auto_by_reason[reason] = auto_by_reason.get(reason, 0) + 1

        total_marked = sum(reason_counts.values())
        duplicate_marked = reason_counts.get("duplicate", 0)
        missing_pair_marked = reason_counts.get("missing_pair", 0)
        manual_delete = reason_counts.get("user_marked", 0)
        blurry_marked = reason_counts.get("blurry", 0)
        motion_marked = reason_counts.get("motion", 0)

        auto_blurry = auto_by_reason.get("blurry", 0)
        auto_motion = auto_by_reason.get("motion", 0)
        manual_blurry = max(0, blurry_marked - auto_blurry)
        manual_motion = max(0, motion_marked - auto_motion)
        manual_marked = max(0, total_marked - duplicate_marked - missing_pair_marked - auto_blurry - auto_motion)
        sync_marked = reason_counts.get("sync_error", 0)

        pattern_marked = sum(count for reason, count in reason_counts.items() if isinstance(reason, str) and reason.startswith("pattern"))
        auto_pattern = sum(count for reason, count in auto_by_reason.items() if isinstance(reason, str) and reason.startswith("pattern"))
        manual_patterns = max(0, pattern_marked - auto_pattern)

        return {
            "manual_total": manual_marked,
            "manual_delete": manual_delete,
            "manual_blurry": manual_blurry,
            "auto_blurry": auto_blurry,
            "manual_motion": manual_motion,
            "auto_motion": auto_motion,
            "sync": sync_marked,
            "detected_blurry": auto_blurry,
            "detected_motion": auto_motion,
            "detected_duplicates": duplicate_marked,
            "detected_missing": missing_pair_marked,
            "detected_patterns": auto_pattern,
            "manual_patterns": manual_patterns,
        }

    def _adjust_reason_count(self, reason: Optional[str], delta: int) -> None:
        if not reason:
            return
        reason_counts = self.cache_data["reason_counts"]
        next_value = reason_counts.get(reason, 0) + delta
        if next_value <= 0:
            reason_counts.pop(reason, None)
        else:
            reason_counts[reason] = next_value

    def _refresh_detection_bin(self, base: str) -> None:
        if not self.is_calibration_marked(base):
            self._drop_detection_bin(base)
            return
        self._apply_calibration_summary_delta(base)

    def _drop_detection_bin(self, base: str) -> None:
        bins = self.cache_data["_detection_bins"]
        counts = self.cache_data["_detection_counts"]
        detected = bins.pop(base, None)
        if detected:
            counts[detected] = max(0, counts.get(detected, 0) - 1)

    def _apply_calibration_summary_delta(self, base: str) -> None:
        bins = self.cache_data["_detection_bins"]
        counts = self.cache_data["_detection_counts"]
        classification = self._classify_calibration_detection(base)
        previous = bins.get(base)
        if previous == classification:
            pass
        else:
            if previous:
                counts[previous] = max(
                    0,
                    counts.get(previous, 0) - 1,
                )
            bins[base] = classification
            counts[classification] = counts.get(classification, 0) + 1

    def _classify_calibration_detection(self, base: str) -> str:
        results = self.get_calibration_results(base)
        positives = sum(1 for cam in CHANNEL_DIR_NAMES if results.get(cam) is True)
        if positives >= 2:
            return "both"
        if positives == 1:
            return "partial"
        return "missing"

    @staticmethod
    def _new_mark(reason: str, mark_stamp: Dict[str, str]) -> Dict[str, Any]:
        """The one place that builds a marks[base] entry: automatic unless the stamp is manual."""
        return {"reason": reason, "auto": mark_stamp["origin"] != ORIGIN_MANUAL, "provenance": dict(mark_stamp)}

    def set_mark_reason(
        self,
        base: str,
        reason: Optional[str],
        manual_reason: str,
        *,
        origin: str = ORIGIN_MANUAL,
        stamp: Optional[Dict[str, str]] = None,
    ) -> bool:
        """Assign or clear a delete reason; return whether the mark changed.

        marks[base] = {reason: str, auto: bool, provenance: stamp}. The mark is automatic
        when ``origin`` is not manual (a sweep). ``stamp`` is the provenance to store (a sweep
        run shares one among its marks, see apply_auto_marks); None stamps the mark now with
        ``origin``. Rules:
        - An automatic mark is skipped when the base has an override (a person removed an
          earlier mark), when it already has a manual mark, or when it has an automatic mark
          (the first automatic mark wins, and a re-sweep keeps its stamp).
        - The same reason again is a no-op, and never turns a manual mark into an automatic one.
        - A manual mark replaces any mark (an automatic mark promoted to manual is stamped
          again). Replacing an automatic mark records an override, and an existing override
          is kept: a person overrode a sweep there, so once the manual mark is removed too
          (say an automatic mark turned into "Manual delete", then untagged), no later sweep
          marks the base again.
        - Removing a mark whose reason is not ``manual_reason`` records an override, so a
          later sweep does not mark the base again (a single image untagged by a person; a
          bulk untag is a reset instead, see remove_marks).
        """
        if stamp is not None and stamp["origin"] != origin:
            raise ValueError(f"set_mark_reason: stamp origin {stamp['origin']!r} is not {origin!r}")
        debug = os.environ.get("DEBUG_MARKS", "").lower() in {"1", "true", "on"}
        marks = self.cache_data["marks"]

        if reason is None:
            # Removing mark
            previous_entry = marks.pop(base, None)
            if previous_entry is None:
                return False
            previous_reason = previous_entry.get("reason")
            self._adjust_reason_count(previous_reason, -1)
            if previous_reason != manual_reason:
                self.cache_data["overrides"].add(base)
            if debug:
                log_debug(f"Removed mark from {base} (was: {previous_reason})", "MARK")
            return True

        existing_entry = marks.get(base)
        existing_reason = existing_entry.get("reason") if existing_entry else None
        existing_auto = bool(existing_entry.get("auto", False)) if existing_entry else False

        if origin != ORIGIN_MANUAL:
            if base in self.cache_data["overrides"] or existing_entry:
                if debug:
                    log_debug(f"Skipping AUTO mark for {base} -> {reason} (existing={existing_entry}, "
                              f"override={base in self.cache_data['overrides']})", "MARK")
                return False
            if debug:
                log_debug(f"AUTO mark set: {base} -> {reason} ({origin})", "MARK")
        else:
            if existing_reason == reason and not existing_auto:
                return False  # No change
            log_info(f"MANUAL mark set: {base} -> {reason} (manual_reason={manual_reason})", "MARK")

        self._adjust_reason_count(existing_reason, -1)
        if existing_auto:  # only a manual mark gets here over an automatic one
            self.cache_data["overrides"].add(base)
        marks[base] = self._new_mark(reason, stamp if stamp is not None else new_stamp(origin))
        self._adjust_reason_count(reason, 1)
        return True

    def apply_auto_marks(self, base_to_reason: Dict[str, str], stamp: Dict[str, str]) -> int:
        """Set automatic marks under set_mark_reason's rules; return how many changed.

        ``stamp`` is the provenance of the sweep run (one per run, shared by all its marks);
        a manual stamp is refused.
        """
        origin = stamp["origin"]
        if origin == ORIGIN_MANUAL:
            raise ValueError("apply_auto_marks needs the stamp of a sweep, not a manual one")
        return sum(
            1 for base, reason in base_to_reason.items()
            if self.set_mark_reason(base, reason, reason, origin=origin, stamp=stamp)
        )

    def remove_marks(self, reason: Optional[str]) -> List[str]:
        """Remove the marks matching ``reason`` (every mark when None); return their bases.

        A bulk untag is a reset: it records no override and leaves the existing ones as they
        are, so a later sweep may mark these images again (unlike a single image untagged
        through set_mark_reason).
        """
        bases = self.marked_bases(reason)
        for base in bases:
            self._adjust_reason_count(self.cache_data["marks"].pop(base)["reason"], -1)
        return bases
