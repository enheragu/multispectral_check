"""Statistics manager for dataset/collection stats.

Centralizes all statistics tracking and formatting logic.
Uses dict-based internal storage.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, Iterable

from common.dict_helpers import get_dict_path, merge_stats_dicts
from common.reasons import reason_text


def empty_stats_dict() -> Dict[str, Any]:
    """Return empty stats dict with proper structure.

    Structure (simplified - no redundant totals):
        img:
            total: 0
            removed: 0
        tagged:
            user: {}  # reason -> count (no wrapper, no total)
            auto: {}  # reason -> count (includes pattern:xxx)
        removed:
            user: {}  # reason -> count
            auto: {}  # reason -> count
        calibration:
            user: {both: 0, partial: 0, none: 0, interp: 0}  # no total, sum both/partial/none
            auto: {both: 0, partial: 0, none: 0, interp: 0}
            outlier: {lwir: 0, visible: 0, stereo: 0}
        sweep:
            duplicates: False
            quality: False
            patterns: False
    """
    return {
        "img": {
            "total": 0,
            "removed": 0,
        },
        "tagged": {
            "user": {},  # reason -> count directly
            "auto": {},  # reason -> count directly
        },
        "removed": {
            "user": {},  # reason -> count directly
            "auto": {},  # reason -> count directly
        },
        "calibration": {
            "user": {
                "both": 0,
                "partial": 0,
                "none": 0,
                "interp": 0,
            },
            "auto": {
                "both": 0,
                "partial": 0,
                "none": 0,
                "interp": 0,
            },
            "outlier": {
                "lwir": 0,
                "visible": 0,
                "stereo": 0,
            },
        },
        "sweep": {
            "duplicates": False,
            "quality": False,
            "patterns": False,
        },
    }


class DatasetStats:
    """Statistics for a single dataset or collection.

    Uses dict-based internal storage (summary_derivation.derive_stats builds it). Access data via:
    - self.data["path"]["to"]["value"] for direct access
    - get_dict_path(self.data, "path.to.value") for safe access
    The properties are the totals summed from it, and the format_* methods the text the
    workspace table and the viewer's stats panel show.
    """

    def __init__(self, data: Dict[str, Any] | None = None) -> None:
        """Initialize from dict or empty."""
        if data is None:
            self._data = empty_stats_dict()
        else:
            self._data = deepcopy(data)

    @property
    def data(self) -> Dict[str, Any]:
        """Get internal data dict."""
        return self._data

    def to_dict(self) -> Dict[str, Any]:
        """Return a copy of internal dict for serialization."""
        return deepcopy(self._data)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DatasetStats":
        """Create from dict."""
        return cls(data)

    @classmethod
    def combine(cls, parts: Iterable["DatasetStats"]) -> "DatasetStats":
        """The stats of a collection, or of the workspace total, from those of its datasets.

        Counts are summed (merge_stats_dicts). A sweep is done only when every dataset with
        pairs did it, as in an open collection (Collection.sweep_flags): a dataset without
        pairs is not counted, and with none left no sweep is done.
        """
        combined = cls()
        swept: Dict[str, bool] = {}
        any_pairs = False
        for part in parts:
            merge_stats_dicts(combined._data, part._data)
            if part.total_pairs > 0:
                any_pairs = True
                for sweep, done in (part.get("sweep", {}) or {}).items():
                    swept[sweep] = swept.get(sweep, True) and bool(done)
        combined._data["sweep"] = {sweep: any_pairs and swept.get(sweep, False)
                                   for sweep in combined._data.get("sweep", {})}
        return combined

    # ============================================================================
    # GETTERS: Convenience accessors for common paths (read-only)
    # ============================================================================

    def get(self, path: str, default: Any = 0) -> Any:
        """Get value at path with default."""
        return get_dict_path(self._data, path, default)

    # Image counts
    @property
    def total_pairs(self) -> int:
        return self.get("img.total", 0) or 0

    @property
    def removed_total(self) -> int:
        return self.get("img.removed", 0) or 0

    # Tagged counts (calculated from reasons dict)
    @property
    def tagged_manual(self) -> int:
        user_reasons = self.get("tagged.user", {}) or {}
        return sum(user_reasons.values()) if isinstance(user_reasons, dict) else 0

    @property
    def tagged_auto(self) -> int:
        auto_reasons = self.get("tagged.auto", {}) or {}
        return sum(auto_reasons.values()) if isinstance(auto_reasons, dict) else 0

    # Calibration counts (calculated from breakdown)
    @property
    def calibration_marked(self) -> int:
        """Total calibration marked = user + auto (each = both + partial + none)."""
        user = self.get("calibration.user", {}) or {}
        auto = self.get("calibration.auto", {}) or {}
        user_total = sum(user.get(k, 0) for k in ("both", "partial", "none"))
        auto_total = sum(auto.get(k, 0) for k in ("both", "partial", "none"))
        return user_total + auto_total

    @property
    def calibration_both(self) -> int:
        user = self.get("calibration.user.both", 0) or 0
        auto = self.get("calibration.auto.both", 0) or 0
        return user + auto

    # Sweep flags
    @property
    def sweep_duplicates_done(self) -> bool:
        return self.get("sweep.duplicates", False) or False

    @property
    def sweep_quality_done(self) -> bool:
        return self.get("sweep.quality", False) or False

    @property
    def sweep_patterns_done(self) -> bool:
        return self.get("sweep.patterns", False) or False

    # ============================================================================
    # FORMATTING: Use get_dict_path directly - NO intermediate properties
    # ============================================================================

    def format_removed_count(self, *, compact: bool = True) -> str:
        """Format removed/deleted count."""
        removed = get_dict_path(self._data, "img.removed", 0, int) or 0
        if removed == 0:
            return "" if compact else "0"
        return str(removed)

    def format_removed_reasons(self, *, compact: bool = True) -> str:
        """Format breakdown of deleted items by reason."""
        removed = get_dict_path(self._data, "img.removed", 0, int) or 0
        if removed == 0:
            return "" if compact else "None"

        # Combine user + auto removed reasons (now directly at removed.user/auto)
        user_reasons = get_dict_path(self._data, "removed.user", {}, dict) or {}
        auto_reasons = get_dict_path(self._data, "removed.auto", {}, dict) or {}
        combined: Dict[str, int] = {}
        for reason, count in user_reasons.items():
            combined[reason] = combined.get(reason, 0) + count
        for reason, count in auto_reasons.items():
            combined[reason] = combined.get(reason, 0) + count

        if not combined:
            return str(removed)

        parts = [
            f"{reason_text(k)}: {v}"
            for k, v in combined.items()
            if not compact or v > 0
        ]
        return ", ".join(parts) if parts else (str(removed) if compact else "None")

    def format_tagged_line(self, source: str, *, compact: bool = True) -> str:
        """'N (reason: n, ...)': the marks of ``source`` ('user': set by hand, 'auto': by a
        sweep), broken down by reason. The workspace table and the viewer's stats panel
        show this line."""
        reasons = get_dict_path(self._data, f"tagged.{source}", {}, dict) or {}
        return f"{sum(reasons.values())}{self._format_reason_breakdown(reasons, compact=compact)}"

    def format_tagged_summary(self, *, compact: bool = True, multiline: bool = True) -> str:
        """Format tagged (marked for deletion) summary with Auto/Manual breakdown."""
        manual_total, auto_total = self.tagged_manual, self.tagged_auto
        if manual_total + auto_total == 0:
            return "" if compact else "None"

        lines = []
        if manual_total > 0 or not compact:
            lines.append(f"Manual: {self.format_tagged_line('user', compact=compact)}")
        if auto_total > 0 or not compact:
            lines.append(f"Auto: {self.format_tagged_line('auto', compact=compact)}")

        separator = "\n" if multiline else " | "
        return separator.join(lines)

    def _format_reason_breakdown(self, reasons: Dict[str, int], *, compact: bool) -> str:
        """Format reason dict as ' (reason1: count1, reason2: count2)' or empty string."""
        if not reasons:
            return ""

        parts = [
            f"{reason_text(k)}: {v}"
            for k, v in reasons.items()
            if not compact or v > 0
        ]
        return f" ({', '.join(parts)})" if parts else ""

    def format_calibration_line(self, source: str, *, compact: bool = True) -> str:
        """'N (both a, partial b, none c, k interp)': the calibration candidates of ``source``
        ('user': marked by hand, 'auto': by a detection). compact leaves out the zero counts.
        The workspace table and the viewer's stats panel show this line."""
        counts = get_dict_path(self._data, f"calibration.{source}", {}, dict) or {}
        both, partial, none, interp = (counts.get(key, 0) or 0 for key in ("both", "partial", "none", "interp"))
        parts = [f"{name} {count}" for name, count in (("both", both), ("partial", partial), ("none", none))
                 if count > 0 or not compact]
        if interp > 0:
            parts.append(f"{interp} interp")
        breakdown = f" ({', '.join(parts)})" if parts else ""
        return f"{both + partial + none}{breakdown}"

    def format_calibration(self, *, compact: bool = True) -> str:
        """Format calibration statistics as two lines (manual/auto)."""
        if self.calibration_marked == 0:
            return "" if compact else "Manual: 0\nAuto: 0"
        return (f"Manual: {self.format_calibration_line('user', compact=compact)}\n"
                f"Auto: {self.format_calibration_line('auto', compact=compact)}")


__all__ = ["DatasetStats", "empty_stats_dict"]
