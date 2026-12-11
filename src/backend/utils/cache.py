"""Persistent YAML cache helpers for viewer state."""
from __future__ import annotations

import shutil
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from backend.services.calibration.calibration_entries import (OUTLIER_CHANNELS,
                                                              empty_calibration_entry)
from common.log_utils import log_warning
from common.yaml_utils import get_metadata_fields, load_yaml, save_yaml
from config import get_config

CACHE_DIR = Path.home() / ".config" / "multispectral_viewer"
# Folder used before the project was renamed (misspelled); its contents are copied over once.
_LEGACY_CACHE_DIR = Path.home() / ".config" / "multiespectral_viewer"
CACHE_FILE = CACHE_DIR / "cache.yaml"
# Keys older versions wrote and nothing reads any more: _normalize_cache drops them, so they leave
# cache.yaml with the first save after the upgrade.
_DEAD_CACHE_KEYS = ("dataset_kinds", "last_updated_str")
# parallax_h/v: the absolute pixel shift of the parallax model of 0.12 and earlier (now a plane at the
# reference depth plus parallax_offset_h/v).
_DEAD_PREFERENCE_KEYS = ("recent_collections", "last_collection", "parallax_h", "parallax_v")
# Dataset-file keys that are never persisted: derived ones (rebuilt or counted at load time),
# runtime ones, obsolete ones from old files, and the file metadata (regenerated on each save).
# '_'-prefixed keys are runtime-only as well.
_NOT_PERSISTED_DATASET_KEYS = frozenset({
    "reason_counts", "total_pairs", "extrinsic_errors", "reproj_errors",
    "workspace_sig", "signatures", "matrices", "extrinsic", "last_updated_str",
    *get_metadata_fields(),
})
# Keys of the archived (trashed) entries written by 0.11.2 and earlier: the calibration entry
# flattened into separate keys, plus the reprojection errors (now regenerated on load).
_LEGACY_ARCHIVE_KEYS = ("calibration_marked", "outliers", "calibration_results", "calibration_corners",
                        "reproj_errors")

CacheData = Dict[str, Any]
DatasetCache = Dict[str, Any]

# The sweeps whose completion a dataset records in its sweep_flags (each False until it ran).
SWEEP_TYPES = ("duplicates", "missing", "quality", "patterns")


def overrides_from_yaml(value: Any) -> Set[str]:
    """List→Set for the `overrides` field when loading (YAML has no sets)."""
    return set(value) if isinstance(value, (list, set)) else set()


def overrides_to_yaml(value: Any) -> List[str]:
    """Set→sorted List for the `overrides` field when saving (YAML has no sets)."""
    return sorted(value) if isinstance(value, (set, list)) else []


def _default_cache() -> CacheData:
    config = get_config()
    return {
        "version": config.cache_version,
        "last_dataset": None,
        "datasets": {},
        "preferences": {},
    }


def _is_runtime_key(key: Any) -> bool:
    """True for a dataset-file key that is never persisted (see _NOT_PERSISTED_DATASET_KEYS)."""
    return key in _NOT_PERSISTED_DATASET_KEYS or (isinstance(key, str) and key.startswith("_"))


def _archived_entry_from_yaml(raw: Dict[str, Any]) -> Dict[str, Any]:
    """An archived entry in its current form: {mark_reason, auto_override, calibration}.

    Archives written by 0.11.2 and earlier (recognised by "calibration_marked") stored the
    calibration entry flattened; it is rebuilt here, the one conversion of that format. Their
    auto flag was not archived, so the rebuilt entry is manual. Other keys pass through.
    """
    if "calibration_marked" not in raw:
        return raw
    entry = {key: value for key, value in raw.items() if key not in _LEGACY_ARCHIVE_KEYS}
    if raw.get("calibration_marked"):
        outliers = raw.get("outliers")
        outliers = outliers if isinstance(outliers, dict) else {}
        results = raw.get("calibration_results")
        calibration = empty_calibration_entry(auto=False)
        calibration["outlier"] = {ch: bool(outliers.get(ch, False)) for ch in OUTLIER_CHANNELS}
        calibration["results"] = dict(results) if isinstance(results, dict) else {}
        corners = raw.get("calibration_corners")
        if isinstance(corners, dict) and corners:
            calibration["corners"] = corners
        entry["calibration"] = calibration
    return entry


# The sections of a dataset file and the YAML types each may hold; absent or empty (null) is
# always fine. normalize_dataset_entry would turn any other type into an empty section.
_DATASET_SECTION_TYPES: Dict[str, Tuple[type, ...]] = {
    "marks": (dict,),
    "calibration": (dict,),
    "overrides": (list, set),
    "archived": (dict,),
    "sweep_flags": (dict,),
    "note": (str,),
}


def dataset_entry_problem(raw: Dict[str, Any]) -> Optional[str]:
    """Why a parsed dataset file (a mapping) cannot be used as a dataset entry; None when it can.

    The one place that decides it, for every reader of .image_labels.yaml
    (cache_service.load_dataset_cache_file). A section of the wrong type (``marks: [..]``,
    ``calibration: 3``: a hand edit or a merge gone wrong) would be read as empty by
    normalize_dataset_entry, and the next save would replace whatever the person meant to keep
    there: such a file is unreadable instead, kept as it is and never saved over.
    """
    wrong = [f"'{key}' is a {type(raw[key]).__name__}, not a {' or '.join(t.__name__ for t in types)}"
             for key, types in _DATASET_SECTION_TYPES.items()
             if raw.get(key) is not None and not isinstance(raw[key], types)]
    return "; ".join(wrong) or None


def normalize_dataset_entry(raw: Any) -> DatasetCache:
    """Normalize raw YAML data (a loaded .image_labels.yaml) to the in-memory format.

    Starts from a copy of the raw dict, so keys this version does not know (written by a newer
    one) survive load -> save; only the known keys are validated. Keys that are never persisted
    (derived, runtime, obsolete and the file metadata) are dropped, except total_pairs: a copy
    an older version wrote is read back (type-checked) for the summary derivation, and the next
    save drops it; the handler and the workspace inspector replace it with a count on disk.
    reason_counts starts empty: the session rebuilds it from the marks.

    Expected marks format (unified):
        marks: {base: {reason: str, auto: bool, ...}}  (extra keys such as provenance are kept)

    overrides: YAML stores as List, memory uses Set
    """
    if not isinstance(raw, dict):
        raw = {}
    entry: DatasetCache = {key: value for key, value in deepcopy(raw).items() if not _is_runtime_key(key)}

    # Marks (unified format: base -> {reason, auto, ...}); a mark without a reason is skipped
    marks: Dict[str, Any] = {}
    raw_marks = entry.get("marks")
    if isinstance(raw_marks, dict):
        for base, value in raw_marks.items():
            if not isinstance(value, dict) or value.get("reason") is None:
                continue
            value["reason"] = str(value["reason"])
            value["auto"] = bool(value.get("auto", False))
            marks[str(base)] = value
    entry["marks"] = marks

    entry["reason_counts"] = {}

    calibration = entry.get("calibration")
    entry["calibration"] = calibration if isinstance(calibration, dict) else {}
    # extrinsic_errors are not read from the summary cache: they live solely in
    # .calibration_errors_cached.yaml (single source), loaded in dataset_session.
    entry["extrinsic_errors"] = {}

    # overrides: List→Set conversion at load boundary
    entry["overrides"] = overrides_from_yaml(entry.get("overrides", []))

    note = entry.get("note")
    entry["note"] = note if isinstance(note, str) else ""

    archived = entry.get("archived")
    entry["archived"] = {
        str(base): _archived_entry_from_yaml(value)
        for base, value in archived.items() if isinstance(value, dict)
    } if isinstance(archived, dict) else {}

    total_pairs = raw.get("total_pairs")
    entry["total_pairs"] = int(total_pairs) if isinstance(total_pairs, (int, float)) else 0

    sweep_flags = entry.get("sweep_flags")
    entry["sweep_flags"] = sweep_flags if isinstance(sweep_flags, dict) else {}

    return entry


def empty_dataset_entry() -> DatasetCache:
    """The entry of a dataset without a cache file: the shape normalize_dataset_entry gives
    every loaded file (the one definition of a dataset entry's sections and their types,
    overrides a set), with no sweep done."""
    return normalize_dataset_entry({"sweep_flags": dict.fromkeys(SWEEP_TYPES, False)})


def serialize_dataset_entry(entry: DatasetCache) -> DatasetCache:
    """Prepare dataset entry for YAML persistence.

    Every key is persisted except _NOT_PERSISTED_DATASET_KEYS and the '_'-prefixed runtime
    keys, so fields written by a newer version survive. Set→List conversion at save boundary
    (YAML doesn't handle sets well). Adds fresh file metadata (timestamp, app version).
    """
    result: DatasetCache = {k: deepcopy(v) for k, v in entry.items() if not _is_runtime_key(k)}
    result.setdefault("marks", {})
    result.setdefault("sweep_flags", {})

    # Set→List conversions at save boundary
    result["overrides"] = overrides_to_yaml(result.get("overrides", set()))

    # Add timestamp for traceability
    result.update(get_metadata_fields())

    return result


def serialize_calibration(calibration_dict: Any) -> Dict[str, Any]:
    """Convert the in-memory calibration dict to its YAML per-base form.

    Normalizes the types of auto, outlier (per channel) and results and keeps every other key
    (has_interp, provenance, ...). Drops only runtime keys: 'corners' (stored in the
    calibration/*.yaml files) and '_'-prefixed ones. An empty entry is skipped; presence in the
    dict means the base is a calibration candidate.
    """
    payload: Dict[str, Any] = {}
    if not isinstance(calibration_dict, dict):
        return payload

    for base, entry in calibration_dict.items():
        if not isinstance(base, str) or not isinstance(entry, dict) or not entry:
            continue
        base_payload = {key: deepcopy(value) for key, value in entry.items()
                        if key != "corners" and not (isinstance(key, str) and key.startswith("_"))}
        outlier = entry.get("outlier")
        if not isinstance(outlier, dict):
            outlier = {}
        base_payload["auto"] = bool(entry.get("auto", False))
        base_payload["outlier"] = {ch: bool(outlier.get(ch, False)) for ch in OUTLIER_CHANNELS}
        results = base_payload.get("results")
        base_payload["results"] = results if isinstance(results, dict) else {}
        payload[base] = base_payload
    return payload


def _normalize_cache(raw: Any) -> CacheData:
    """Normalize the global cache: recents, last dataset and preferences.

    Unknown top-level keys are kept as they are, except the dead keys of older versions
    (_DEAD_CACHE_KEYS, _DEAD_PREFERENCE_KEYS). Each ``datasets`` entry is reduced to {}: the
    keys only order the recents (older versions also stored the dataset state there, which
    now lives only in each dataset's own cache file), so the file is slimmed on load.
    """
    cache = _default_cache()
    if not isinstance(raw, dict):
        return cache
    for key, value in raw.items():
        if key not in cache and key not in _DEAD_CACHE_KEYS:
            cache[key] = value
    last_dataset = raw.get("last_dataset")
    if isinstance(last_dataset, str):
        cache["last_dataset"] = last_dataset
    datasets = raw.get("datasets")
    if isinstance(datasets, dict):
        cache["datasets"] = {path: {} for path in datasets if isinstance(path, str)}
    prefs = raw.get("preferences")
    if isinstance(prefs, dict):
        cache["preferences"] = {key: value for key, value in prefs.items() if key not in _DEAD_PREFERENCE_KEYS}
    return cache


def _migrate_legacy_cache_dir() -> None:
    """Copy the preferences from the old, misspelled config folder the first time (it is kept)."""
    if CACHE_DIR.exists() or not _LEGACY_CACHE_DIR.is_dir():
        return
    try:
        shutil.copytree(_LEGACY_CACHE_DIR, CACHE_DIR)
    except OSError as exc:
        log_warning(f"Could not copy preferences from {_LEGACY_CACHE_DIR}: {exc}", "CACHE")


def load_cache() -> CacheData:
    _migrate_legacy_cache_dir()
    if not CACHE_FILE.exists():
        return _default_cache()

    raw = load_yaml(CACHE_FILE)
    if raw=={} or raw is None:
        return _default_cache()

    cache = _normalize_cache(raw)
    cache["version"] = get_config().cache_version
    return cache


def save_cache(cache: CacheData) -> bool:
    """Write the global app cache (recents, last dataset, preferences); return whether it was
    written. One that was not (logged) keeps its content in memory, written by the next save."""
    config = get_config()
    cache["version"] = config.cache_version
    # Add timestamp for traceability
    cache.update(get_metadata_fields())
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        log_warning(f"App cache not saved: cannot create {CACHE_DIR}: {exc}", "CACHE")
        return False
    # Unsorted: the order of ``datasets`` is the recents order.
    if not save_yaml(CACHE_FILE, cache):
        log_warning("App cache (recent datasets, preferences) not saved: the next change saves it again", "CACHE")
        return False
    return True


def ensure_dataset_entry(cache: CacheData, dataset_path: str) -> None:
    """Add ``dataset_path`` to the recents (an empty entry: only its position matters)."""
    datasets = cache.setdefault("datasets", {})
    assert isinstance(datasets, dict)
    datasets.setdefault(dataset_path, {})


def touch_dataset(cache: CacheData, dataset_path: str) -> None:
    datasets = cache.get("datasets")
    if not isinstance(datasets, dict) or dataset_path not in datasets:
        return
    entry = datasets.pop(dataset_path)
    datasets[dataset_path] = entry


def trim_cache(cache: CacheData) -> None:
    max_entries = get_config().cache_max_datasets
    datasets = cache.get("datasets")
    if not isinstance(datasets, dict):
        cache["datasets"] = {}
        return
    while len(datasets) > max_entries:
        last_dataset = cache.get("last_dataset")
        for key in list(datasets.keys()):
            if key == last_dataset and len(datasets) > 1:
                continue
            datasets.pop(key)
            break
        else:
            # Could not trim without removing the active dataset
            break

