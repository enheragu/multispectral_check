"""High-level cache and calibration persistence helpers."""
from __future__ import annotations

import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

from backend.utils.cache import (CacheData, DatasetCache,
                                 deserialize_dataset_entry,
                                 ensure_dataset_entry, load_cache, save_cache,
                                 overrides_to_yaml, serialize_dataset_entry, touch_dataset,
                                 trim_cache)
from common.log_utils import log_debug, log_info, log_perf, log_warning
from common.yaml_utils import load_yaml, save_yaml
from config import get_config

if TYPE_CHECKING:
    from backend.services.viewer_state import ViewerState


# Image labels cache (marks in unified format, reason_counts, overrides, archived)


def _is_collection(dataset_path: Path) -> bool:
    """Check if a dataset path is actually a collection (has child datasets)."""
    if not dataset_path.exists() or not dataset_path.is_dir():
        return False

    # Check if any subdirectory is a dataset (has lwir and visible folders)
    for entry in dataset_path.iterdir():
        if not entry.is_dir():
            continue
        if (entry / "lwir").exists() and (entry / "visible").exists():
            return True
    return False


@dataclass(frozen=True)
class CachePersistPayload:
    cache_data: CacheData
    dataset_cache_path: Optional[Path]
    dataset_entry: DatasetCache


class CacheService:
    """Encapsulate signature/calibration persistence and dataset bookkeeping."""

    def __init__(self) -> None:
        t = time.perf_counter()
        self._cache: CacheData = load_cache()
        log_perf(f"load_cache {time.perf_counter() - t:.3f}s")

        self._dataset_path: Optional[str] = None
        self._dataset_cache_path: Optional[Path] = None
        self._dataset_entry: DatasetCache = empty_dataset_entry()
        self._workspace_root: Optional[Path] = None  # Workspace root to exclude from recent
        if "dataset_kinds" not in self._cache or not isinstance(self._cache.get("dataset_kinds"), dict):
            self._cache["dataset_kinds"] = {}

    def set_workspace_root(self, workspace_root: Optional[Path]) -> None:
        """Set workspace root to exclude from recent history."""
        self._workspace_root = workspace_root

    # ------------------------------------------------------------------
    # Lifecycle helpers
    # ------------------------------------------------------------------
    def set_active_dataset(self, dataset_path: Optional[Path]) -> None:
        self._dataset_path = str(dataset_path) if dataset_path else None
        if self._dataset_path:
            # Don't record workspace root in recent history
            if self._workspace_root and dataset_path and dataset_path == self._workspace_root:
                log_debug(f"Skipping workspace root {dataset_path.name} from recent history", "CACHE")
                self._dataset_cache_path = Path(self._dataset_path) / get_config().dataset_cache_filename
                self._dataset_entry = load_dataset_cache_file(self._dataset_cache_path)
                return

            # Determine what to record in recent history
            # Priority: If loading a collection directly, record it.
            # If loading a child dataset, record its parent collection.
            path_to_record = self._dataset_path
            if dataset_path:
                parent = dataset_path.parent
                is_parent_workspace = self._workspace_root and parent == self._workspace_root

                # Case 1: Loading a collection directly (current path IS a collection)
                if _is_collection(dataset_path):
                    path_to_record = str(dataset_path)
                    log_debug(f"Recording collection {dataset_path.name} (loaded directly)", "CACHE")
                # Case 2: Loading a child dataset whose parent is a collection
                elif parent and parent != dataset_path and _is_collection(parent) and not is_parent_workspace:
                    path_to_record = str(parent)
                    log_debug(f"Recording collection {parent.name} instead of child {dataset_path.name}", "CACHE")
                # Case 3: Loading a standalone dataset
                else:
                    log_debug(f"Recording standalone dataset {dataset_path.name}", "CACHE")

            self._cache["last_dataset"] = path_to_record
            ensure_dataset_entry(self._cache, path_to_record)
            touch_dataset(self._cache, path_to_record)
            trim_cache(self._cache)
            self._dataset_cache_path = Path(self._dataset_path) / get_config().dataset_cache_filename
            self._dataset_entry = load_dataset_cache_file(self._dataset_cache_path)

            # If image_labels.yaml doesn't exist but .summary_cache.yaml does, load sweep_flags from summary cache
            config = get_config()
            if not self._dataset_entry or not self._dataset_entry.get("sweep_flags"):
                summary_cache_path = Path(self._dataset_path) / config.summary_cache_filename
                if summary_cache_path.exists():
                    summary_data = load_dataset_cache_file(summary_cache_path)
                    if summary_data and isinstance(summary_data, dict):
                        # Merge sweep_flags from summary into entry
                        sweep_flags = summary_data.get("sweep_flags", {})
                        if sweep_flags and any(sweep_flags.values()):  # Only if there are actual flags set
                            if not self._dataset_entry:
                                self._dataset_entry = empty_dataset_entry()
                            if not self._dataset_entry.get("sweep_flags"):
                                self._dataset_entry["sweep_flags"] = {}
                            self._dataset_entry["sweep_flags"].update(sweep_flags)
                            log_debug(f"Loaded sweep_flags from summary: {sweep_flags}", "CACHE")

            # Persist changes to recent datasets
            self.save()
        else:
            self._dataset_cache_path = None
            self._dataset_entry = empty_dataset_entry()

    def set_dataset_note(self, dataset_path: Path, note: str) -> None:
        """Keep the active entry's note in step with a note saved to the dataset cache file.

        snapshot_state writes the active entry back, so without this the next save would
        restore the note that was loaded with the dataset.
        """
        if not self._dataset_path or not isinstance(self._dataset_entry, dict):
            return
        if Path(self._dataset_path).resolve() == Path(dataset_path).resolve():
            self._dataset_entry["note"] = note

    def last_dataset(self) -> Optional[str]:
        value = self._cache.get("last_dataset")
        return value if isinstance(value, str) else None

    def record_dataset_kind(self, dataset_path: Path, kind: str) -> None:
        kinds = self._cache.get("dataset_kinds")
        if not isinstance(kinds, dict):
            kinds = {}
            self._cache["dataset_kinds"] = kinds
        kinds[str(dataset_path)] = kind
        self.save()  # Persist changes

    def dataset_kind(self, dataset_path: Path) -> str:
        """Get dataset kind. Returns 'dataset', 'collection', or 'unknown'."""
        kinds = self._cache.get("dataset_kinds")
        if not isinstance(kinds, dict):
            return "unknown"
        value = kinds.get(str(dataset_path))
        return value if isinstance(value, str) else "unknown"

    def set_dataset_kind(self, dataset_path: Path, kind: str) -> None:
        """Set dataset kind ('dataset' or 'collection') in memory WITHOUT persisting.

        Differs from record_dataset_kind (which calls save()); used by tests that
        must seed the kind without writing the global cache to disk.
        """
        if "dataset_kinds" not in self._cache:
            self._cache["dataset_kinds"] = {}
        self._cache["dataset_kinds"][str(dataset_path)] = kind

    def _ensure_preferences(self) -> Dict[str, Any]:
        prefs = self._cache.get("preferences")
        if not isinstance(prefs, dict):
            prefs = {}
            self._cache["preferences"] = prefs
        return prefs

    def get_preferences(self) -> Dict[str, Any]:
        return dict(self._ensure_preferences())

    def get_preference(self, key: str, default: Any = None) -> Any:
        prefs = self._ensure_preferences()
        return prefs.get(key, default)

    def set_preference(self, key: str, value: Any) -> None:
        self.set_preferences(**{key: value})

    def set_preferences(self, **kwargs: Any) -> None:
        prefs = self._ensure_preferences()
        changed = False
        for key, value in kwargs.items():
            if prefs.get(key) == value:
                continue
            prefs[key] = value
            changed = True
        if changed:
            self.save()

    def clear_dataset_cache(self, dataset_path: Path) -> None:
        path_str = str(dataset_path)
        datasets = self._cache.get("datasets")
        if isinstance(datasets, dict):
            datasets.pop(path_str, None)
        cache_file = dataset_path / get_config().dataset_cache_filename
        try:
            cache_file.unlink()
        except OSError:
            pass
        if self._dataset_path == path_str:
            self._dataset_entry = empty_dataset_entry()
        self.save()

    def save(self) -> None:
        save_cache(self._cache)

    def recent_datasets(self, limit: int = 5) -> List[str]:
        datasets = self._cache.get("datasets")
        if not isinstance(datasets, dict):
            return []
        ordered = list(datasets.keys())

        # Filter: only collections and standalone datasets (not children of collections)
        filtered = []
        for path_str in ordered:
            path = Path(path_str)
            if not path.exists():
                continue
            parent = path.parent
            is_parent_workspace = self._workspace_root and parent == self._workspace_root
            if parent and _is_collection(parent) and not is_parent_workspace:
                continue
            if self._workspace_root and path == self._workspace_root:
                continue
            filtered.append(path_str)

        return list(reversed(filtered[-limit:]))

    # ------------------------------------------------------------------
    # Dataset snapshots
    # ------------------------------------------------------------------
    def load_dataset_entry(self) -> DatasetCache:
        if not self._dataset_path:
            return empty_dataset_entry()
        return self._dataset_entry

    def snapshot_state(
        self,
        state: "ViewerState",
        archived_entries: Dict[str, Dict[str, Any]],
        total_pairs: int,
    ) -> None:
        """Snapshot state to cache. Uses ViewerState.cache_data as single source of truth."""
        if not self._dataset_path:
            return

        entry = ensure_dataset_entry(self._cache, self._dataset_path)
        if isinstance(self._dataset_entry, dict) and isinstance(self._dataset_entry.get("note"), str):
            entry["note"] = self._dataset_entry.get("note", "")
        self._write_snapshot_entry(entry, state, archived_entries, total_pairs)
        touch_dataset(self._cache, self._dataset_path)
        trim_cache(self._cache)
        self._cache["last_dataset"] = self._dataset_path

        if self._dataset_cache_path:
            dataset_entry = deepcopy(self._dataset_entry) if self._dataset_entry else empty_dataset_entry()
            self._write_snapshot_entry(dataset_entry, state, archived_entries, total_pairs)
            self._dataset_entry = dataset_entry

    def _write_snapshot_entry(
        self,
        entry: DatasetCache,
        state: "ViewerState",
        archived_entries: Dict[str, Dict[str, Any]],
        total_pairs: int,
    ) -> None:
        """Write state to entry dict. Extracts data from ViewerState.cache_data."""
        cd = state.cache_data

        # Marks (unified format: base -> {reason, auto})
        entry["marks"] = cd["marks"]
        entry["reason_counts"] = {k: int(v) for k, v in cd["reason_counts"].items()
                                  if isinstance(k, str) and isinstance(v, (int, float))}

        # Log manual vs auto breakdown for debugging (count from unified format)
        total_marks = len(cd["marks"])
        auto_count = sum(1 for m in cd["marks"].values() if isinstance(m, dict) and m.get("auto", False))
        manual_count = total_marks - auto_count
        if manual_count > 0 or auto_count > 0:
            log_info(f"Saving marks: {total_marks} total ({manual_count} manual, {auto_count} auto)", "CACHE")

        # Calibration (serialize the whole calibration dict, preserving auto flag)
        calib_raw = cd.get("calibration", {})
        serialized_calib = serialize_calibration(calib_raw)
        entry["calibration"] = serialized_calib

        # Log calibration outliers for debugging
        outlier_counts = {"lwir": 0, "visible": 0, "stereo": 0}
        for base_entry in serialized_calib.values():
            if isinstance(base_entry, dict):
                outlier_dict = base_entry.get("outlier", {})
                if isinstance(outlier_dict, dict):
                    for ch in ("lwir", "visible", "stereo"):
                        if outlier_dict.get(ch):
                            outlier_counts[ch] += 1
        total_calib = len(serialized_calib)
        if total_calib > 0:
            log_info(f"Saving calibration: {total_calib} entries, outliers: lwir={outlier_counts['lwir']} visible={outlier_counts['visible']} stereo={outlier_counts['stereo']}", "CACHE")

        # NOTE: reproj_errors and extrinsic_errors are NOT persisted here - both are
        # regenerated from the dedicated .calibration_errors_cached.yaml on load (single source).

        # Other fields
        # The global cache is saved as is (no serialize step), so convert here with the cache.py helper.
        entry["overrides"] = overrides_to_yaml(cd["overrides"])
        entry["archived"] = serialize_archived_entries(archived_entries)
        entry["total_pairs"] = int(total_pairs)

        sweep_flags = cd.get("sweep_flags")
        if sweep_flags:
            entry["sweep_flags"] = dict(sweep_flags)


    def build_persist_payload(self) -> CachePersistPayload:
        cache_copy = deepcopy(self._cache)
        entry_copy = deepcopy(self._dataset_entry)
        return CachePersistPayload(cache_copy, self._dataset_cache_path, entry_copy)

    def get_last_collection(self) -> Optional[str]:
        value = self.get_preference("last_collection")
        return value if isinstance(value, str) else None

    def set_last_collection(self, collection_path: Optional[Path]) -> None:
        self.set_preference("last_collection", str(collection_path) if collection_path else None)

    def recent_collections(self, limit: int = 5) -> List[str]:
        raw = self.get_preference("recent_collections", [])
        if not isinstance(raw, list):
            return []
        entries = [p for p in raw if isinstance(p, str)]
        return entries[:limit]

    def touch_collection(self, collection_path: Path, *, limit: int = 10) -> None:
        prefs = self._ensure_preferences()
        raw = prefs.get("recent_collections")
        entries: List[str] = []
        if isinstance(raw, list):
            entries = [p for p in raw if isinstance(p, str)]
        path_str = str(collection_path)
        entries = [p for p in entries if p != path_str]
        entries.insert(0, path_str)
        entries = entries[: max(1, int(limit))]
        prefs["recent_collections"] = entries
        prefs["last_collection"] = path_str
        self.save()


# ----------------------------------------------------------------------
# Serialization helpers
# ----------------------------------------------------------------------
# TODO(refactor): Reduce serialization to only complex types (bytes, numpy)
# Simple dicts (marks, reason_counts, etc) should be used directly with type validation


def _deserialize_hex_to_bytes(data: Any) -> Optional[bytes]:
    """Helper: Deserialize hex string to bytes."""
    if isinstance(data, str):
        try:
            return bytes.fromhex(data)
        except ValueError:
            return None
    return None


def deserialize_signatures(raw: Any) -> Dict[str, Dict[str, Optional[bytes]]]:
    """✅ NECESSARY: Handles bytes type (hex -> bytes)."""
    cache: Dict[str, Dict[str, Optional[bytes]]] = {}
    if not isinstance(raw, dict):
        return cache
    for base, bucket in raw.items():
        if not isinstance(base, str) or not isinstance(bucket, dict):
            continue
        decoded: Dict[str, Optional[bytes]] = {}
        for type_dir, value in bucket.items():
            if not isinstance(type_dir, str):
                continue
            decoded[type_dir] = _deserialize_hex_to_bytes(value) if value else None
        if decoded:
            cache[base] = decoded
    return cache


def serialize_archived_entries(entries: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Serialize archived entries. Only corners need conversion (numpy arrays), rest passes through."""
    payload: Dict[str, Any] = {}
    for base, data in entries.items():
        if not isinstance(base, str) or not isinstance(data, dict):
            continue
        # Pass through all fields, only serialize corners if present
        entry = dict(data)  # shallow copy
        if "calibration_corners" in entry:
            entry["calibration_corners"] = _serialize_corners_bucket(entry.get("calibration_corners"))
        payload[base] = entry
    return payload


def deserialize_archived_entries(raw: Any) -> Dict[str, Dict[str, Any]]:
    """Deserialize archived entries. Only corners need conversion (numpy arrays), rest passes through."""
    if not isinstance(raw, dict):
        return {}
    restored: Dict[str, Dict[str, Any]] = {}
    for base, data in raw.items():
        if not isinstance(base, str) or not isinstance(data, dict):
            continue
        # Pass through all fields, only deserialize corners if present
        entry = dict(data)  # shallow copy
        if "calibration_corners" in entry:
            entry["calibration_corners"] = _deserialize_corners_bucket(entry.get("calibration_corners"))
        restored[base] = entry
    return restored


def serialize_calibration(
    calibration_dict: Dict[str, Any],
) -> Dict[str, Any]:
    """Convert ViewerState calibration dict to YAML per-base dict structure.

    Preserves: auto, outlier (nested dict), results
    NOTE: Corners deliberately excluded - stored in calibration/*.yaml files separately.
    NOTE: 'marked' field removed - presence in dict implies marked.
    """
    payload: Dict[str, Any] = {}

    if not isinstance(calibration_dict, dict):
        return payload

    for base, entry in calibration_dict.items():
        if not isinstance(base, str) or not isinstance(entry, dict):
            continue
        # Presence in dict = marked, so all entries should be serialized
        # Only skip if it's an empty dict somehow
        if not entry:
            continue

        # Extract outlier from nested dict format
        outlier_dict = entry.get("outlier", {})
        if isinstance(outlier_dict, dict):
            outlier_lwir = bool(outlier_dict.get("lwir", False))
            outlier_visible = bool(outlier_dict.get("visible", False))
            outlier_stereo = bool(outlier_dict.get("stereo", False))
        else:
            outlier_lwir = False
            outlier_visible = False
            outlier_stereo = False

        base_payload: Dict[str, Any] = {
            "auto": bool(entry.get("auto", False)),
            "outlier": {
                "lwir": outlier_lwir,
                "visible": outlier_visible,
                "stereo": outlier_stereo,
            },
            "results": entry.get("results", {}),
        }
        if entry.get("has_interp"):
            base_payload["has_interp"] = True
        payload[base] = base_payload
    return payload


def deserialize_calibration(raw: Any) -> Dict[str, Dict[str, Any]]:
    """Convert YAML per-base dict structure to ViewerState calibration dict.

    Returns dict with structure: {base: {marked, auto, outlier: {...}, results}}
    NOTE: Corners always loaded on-demand from calibration/*.yaml files.
    NOTE: 'marked' is inferred from presence in dict (always True when entry exists).
    """
    calibration: Dict[str, Dict[str, Any]] = {}

    if not isinstance(raw, dict):
        return calibration

    for base, entry in raw.items():
        if not isinstance(base, str) or not isinstance(entry, dict):
            continue

        # Extract results if valid
        entry_results = entry.get("results", {})
        results = {}
        if isinstance(entry_results, dict):
            results = {
                k: v for k, v in entry_results.items()
                if k in ("lwir", "visible") and (isinstance(v, bool) or v is None)
            }

        # Extract outlier from nested dict format (new format only)
        outlier_dict = entry.get("outlier", {})
        if isinstance(outlier_dict, dict):
            outlier = {
                "lwir": bool(outlier_dict.get("lwir", False)),
                "visible": bool(outlier_dict.get("visible", False)),
                "stereo": bool(outlier_dict.get("stereo", False)),
            }
        else:
            # Legacy format not supported - use defaults
            outlier = {"lwir": False, "visible": False, "stereo": False}

        # Presence in dict = marked (no explicit 'marked' field stored)
        base_entry: Dict[str, Any] = {
            "auto": bool(entry.get("auto", False)),
            "outlier": outlier,
            "results": results,
        }
        if entry.get("has_interp"):
            base_entry["has_interp"] = True
        calibration[base] = base_entry

    # Log loaded calibration outliers for debugging
    outlier_counts = {"lwir": 0, "visible": 0, "stereo": 0}
    for base_entry in calibration.values():
        outlier_dict = base_entry.get("outlier", {})
        for ch in ("lwir", "visible", "stereo"):
            if outlier_dict.get(ch):
                outlier_counts[ch] += 1
    if calibration:
        log_debug(f"Loaded calibration: {len(calibration)} entries, outliers: lwir={outlier_counts['lwir']} visible={outlier_counts['visible']} stereo={outlier_counts['stereo']}", "CACHE")

    return calibration


def _serialize_corners_bucket(
    bucket: Optional[Dict[str, Optional[List[List[float]]]]],
) -> Dict[str, Any]:
    if not isinstance(bucket, dict):
        return {}
    payload: Dict[str, Any] = {}
    for type_dir, points in bucket.items():
        if type_dir not in {"lwir", "visible"}:
            continue
        if not points:
            payload[type_dir] = []
            continue
        serialized: List[List[float]] = []
        for pair in points:
            if (
                isinstance(pair, list)
                and len(pair) == 2
                and all(isinstance(coord, (int, float)) for coord in pair)
            ):
                serialized.append([float(pair[0]), float(pair[1])])
        payload[type_dir] = serialized
    return payload


def _deserialize_corners_bucket(raw: Any) -> Dict[str, Optional[List[List[float]]]]:
    """Deserialize corner points. Uses List[List[float]] instead of tuples for YAML compatibility."""
    if not isinstance(raw, dict):
        return {}
    bucket: Dict[str, Optional[List[List[float]]]] = {}
    for type_dir, value in raw.items():
        if type_dir not in {"lwir", "visible"}:
            continue
        if value is None:
            bucket[type_dir] = None
            continue
        if not isinstance(value, list):
            continue
        points: List[List[float]] = []
        for pair in value:
            if (
                isinstance(pair, list)
                and len(pair) == 2
                and all(isinstance(coord, (int, float)) for coord in pair)
            ):
                points.append([float(pair[0]), float(pair[1])])
        bucket[type_dir] = points
    return bucket


def is_matrix3x3(value: Any) -> bool:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return False
    return all(
        isinstance(row, (list, tuple))
        and len(row) == 3
        and all(isinstance(num, (int, float)) for num in row)
        for row in value
    )


def is_distortion_vector(value: Any) -> bool:
    if not isinstance(value, (list, tuple)) or not value:
        return False
    return all(isinstance(num, (int, float)) for num in value)


def is_vector3(value: Any) -> bool:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return False
    return all(isinstance(num, (int, float)) for num in value)


def empty_dataset_entry() -> DatasetCache:
    # Schema must match _normalize_dataset_entry (backend/utils/cache.py). The
    # 'signatures'/'matrices'/'extrinsic' keys were never read, persisted, or
    # produced by normalize — dropped to keep the empty and loaded shapes equal.
    return {
        "marks": {},  # Unified format: {base: {reason: str, auto: bool}}
        "reason_counts": {},
        "calibration": {},
        "extrinsic_errors": {},
        "overrides": [],
        "note": "",
        "archived": {},
        "total_pairs": 0,
        "sweep_flags": {
            "duplicates": False,
            "missing": False,
            "quality": False,
            "patterns": False,
        },
    }


def load_dataset_cache_file(cache_path: Path) -> DatasetCache:
    """Load dataset cache file."""
    raw = load_yaml(cache_path)
    if raw=={} or raw is None:
        return empty_dataset_entry()
    return deserialize_dataset_entry(raw)


def save_dataset_cache_file(cache_path: Path, entry: DatasetCache) -> None:
    payload = serialize_dataset_entry(entry)
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    try:
        save_yaml(cache_path, payload, sort_keys=True)
    except OSError:
        return



__all__ = [
    "CachePersistPayload",
    "CacheService",
    "deserialize_signatures",
    "serialize_calibration",
    "deserialize_calibration",
    "is_matrix3x3",
    "is_distortion_vector",
    "is_vector3",
    "empty_dataset_entry",
    "load_dataset_cache_file",
    "save_dataset_cache_file",
]
