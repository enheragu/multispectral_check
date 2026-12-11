"""Statistics and summary derived from a dataset cache entry (image_labels.yaml).

derive_stats is the one derivation of the mark, trash and calibration counts: the viewer's
stats panel (from the open dataset's or collection's state), the workspace table (a
collection's row sums its children's) and the .summary_cache.yaml file all take their numbers
from it, so they never disagree.

Principle: Summary is DERIVED, not independent. It's a cache for fast workspace
scanning, not a source of truth.
"""
from typing import Any, Dict, Mapping

from backend.dataset_layout import CHANNEL_DIR_NAMES
from backend.services.calibration.calibration_entries import OUTLIER_CHANNELS
from backend.services.stats_manager import empty_stats_dict
from backend.utils.cache import DatasetCache
from common.yaml_utils import get_metadata_fields


def derive_stats(entry: Mapping[str, Any]) -> Dict[str, Any]:
    """The stats of a dataset entry (stats_manager.empty_stats_dict's structure).

    ``entry`` is a dataset entry as loaded (utils/cache) or a ViewerState's cache_data (a
    collection's carries every child's marks and candidates under namespaced bases):
        img: {total: total_pairs, removed: archived pairs}
        tagged / removed: {user: {reason: n}, auto: {reason: n}}, each mark by its own auto flag
        calibration: {user / auto: {both, partial, none, interp}, outlier: {lwir, visible, stereo}}
            both / partial / none: the channels where a chessboard was found; interp: the
            candidates whose corners were interpolated, whatever their detections
        sweep: {duplicates, quality, patterns}
    """
    stats = empty_stats_dict()
    archived = entry.get("archived") or {}
    sweep_flags = entry.get("sweep_flags") or {}
    stats["img"]["total"] = int(entry.get("total_pairs", 0) or 0)
    stats["img"]["removed"] = len(archived)

    for mark in (entry.get("marks") or {}).values():
        if isinstance(mark, dict) and mark.get("reason"):
            _count(stats["tagged"], mark)
    for archived_entry in archived.values():
        if isinstance(archived_entry, dict):
            # The archive stores the unified mark {reason, auto} under "mark_reason".
            mark = archived_entry.get("mark_reason")
            mark = mark if isinstance(mark, dict) else {}
            _count(stats["removed"], {"reason": mark.get("reason") or "unknown", "auto": mark.get("auto")})

    calibration = stats["calibration"]
    for candidate in (entry.get("calibration") or {}).values():
        if not isinstance(candidate, dict):
            continue
        counts = calibration["auto" if candidate.get("auto", False) else "user"]
        results = candidate.get("results")
        results = results if isinstance(results, dict) else {}
        found = sum(1 for channel in CHANNEL_DIR_NAMES if results.get(channel) is True)
        counts["both" if found == len(CHANNEL_DIR_NAMES) else "partial" if found else "none"] += 1
        if candidate.get("has_interp"):
            counts["interp"] += 1
        outlier = candidate.get("outlier")
        if isinstance(outlier, dict):
            for channel in OUTLIER_CHANNELS:
                if outlier.get(channel):
                    calibration["outlier"][channel] += 1

    for sweep in stats["sweep"]:
        stats["sweep"][sweep] = bool(sweep_flags.get(sweep, False))
    return stats


def _count(by_source: Dict[str, Dict[str, int]], mark: Mapping[str, Any]) -> None:
    """Count one mark under its reason, in by_source["auto"] or by_source["user"]."""
    reasons = by_source["auto" if mark.get("auto", False) else "user"]
    reasons[mark["reason"]] = reasons.get(mark["reason"], 0) + 1


def derive_summary_from_entry(entry: DatasetCache) -> Dict[str, Any]:
    """The .summary_cache.yaml content of a dataset entry: its stats (derive_stats) and its
    note, with the metadata of this derivation.

    This is the ONLY way summary should be created. It derives all data from
    the authoritative image_labels.yaml, ensuring consistency.
    """
    return {
        "dataset_info": {
            "note": entry.get("note", ""),
            **get_metadata_fields(),
        },
        "stats": derive_stats(entry),
    }


__all__ = [
    "derive_stats",
    "derive_summary_from_entry",
]
