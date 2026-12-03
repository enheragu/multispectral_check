"""High-level cache and calibration persistence helpers."""
from __future__ import annotations

import threading
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from backend.dataset_layout import is_collection_dir
from backend.services.calibration.calibration_entries import OUTLIER_CHANNELS
from backend.utils.cache import (CacheData, DatasetCache,
                                 ensure_dataset_entry, load_cache,
                                 normalize_dataset_entry, save_cache,
                                 overrides_to_yaml, serialize_calibration,
                                 serialize_dataset_entry, touch_dataset, trim_cache)
from common.log_utils import log_debug, log_error, log_info, log_perf, log_warning
from common.yaml_utils import file_stamp, load_yaml, save_yaml
from config import get_config

if TYPE_CHECKING:
    from backend.services.viewer_state import ViewerState


# Image labels cache (marks in unified format, reason_counts, overrides, archived)

# yaml_utils.file_stamp of a dataset cache file as it was read (None: the file did not exist).
DatasetStamp = Optional[Tuple[int, int, int]]

# SaveOutcome.status values.
SAVE_WRITTEN = "written"
SAVE_CONFLICT = "conflict"  # changed on disk since it was read: the entry went to a conflict copy
SAVE_REFUSED = "refused"    # an earlier save of this holder found a conflict: the entry went to
                            # the holder's conflict copy again; no save of the file until a reload
SAVE_FAILED = "failed"      # the file could not be written (save_yaml logged why)


@dataclass(frozen=True)
class SaveOutcome:
    """What save_dataset_cache_file did. conflict_path is the conflict copy this save wrote
    (conflict/refused; None when it could not be written)."""
    status: str
    cache_path: Path
    conflict_path: Optional[Path] = None


@dataclass(frozen=True)
class CachePersistPayload:
    """A dataset cache write. The global app cache is never part of it: CacheService.save()
    writes that on the UI thread when the recents or preferences change.

    base is the holder's read of the file the entry comes from (see save_dataset_cache_file);
    every payload of one holder shares it, so a conflict found by one save refuses the others.
    """
    dataset_cache_path: Path
    dataset_entry: DatasetCache
    base: "SaveBase"


class CacheService:
    """Encapsulate signature/calibration persistence and dataset bookkeeping.

    ``app_cache`` selects whether the service uses the global app cache
    (~/.config/multispectral_viewer/cache.yaml: recents, last dataset, preferences). Only the
    GUI's own session opts in. Headless services (workspace, collection and batch operations,
    CLIs) never load or save it: they read and write only the dataset cache files, and their
    preferences live in memory.
    """

    def __init__(self, app_cache: bool = False) -> None:
        self._app_cache = app_cache
        if app_cache:
            t = time.perf_counter()
            self._cache: CacheData = load_cache()
            log_perf(f"load_cache {time.perf_counter() - t:.3f}s")
        else:
            self._cache = {}

        self._dataset_path: Optional[str] = None
        self._dataset_cache_path: Optional[Path] = None
        self._dataset_entry: DatasetCache = empty_dataset_entry()
        self._dataset_base = SaveBase(None)  # this holder's read of the dataset cache file
        self._workspace_root: Optional[Path] = None  # Workspace root to exclude from recent

    @property
    def workspace_root(self) -> Optional[Path]:
        """The GUI's workspace root (DatasetSession.workspace_root reads it from here)."""
        return self._workspace_root

    def set_workspace_root(self, workspace_root: Optional[Path]) -> None:
        """Set workspace root to exclude from recent history."""
        self._workspace_root = workspace_root

    # ------------------------------------------------------------------
    # Lifecycle helpers
    # ------------------------------------------------------------------
    def set_active_dataset(self, dataset_path: Optional[Path]) -> None:
        if not dataset_path:
            self._dataset_path = None
            self._dataset_cache_path = None
            self._dataset_entry = empty_dataset_entry()
            self._dataset_base = SaveBase(None)
            return

        self._dataset_path = str(dataset_path)
        self._dataset_cache_path = dataset_path / get_config().dataset_cache_filename
        self._dataset_entry, stamp = load_dataset_cache_file(self._dataset_cache_path)
        # A new read: a new base, which saves again even if the previous one had a conflict.
        self._dataset_base = SaveBase(stamp)
        # Don't record workspace root in recent history
        if self._workspace_root and dataset_path == self._workspace_root:
            log_debug(f"Skipping workspace root {dataset_path.name} from recent history", "CACHE")
            return

        if self._app_cache:
            self._record_recent(dataset_path)

    def _record_recent(self, dataset_path: Path) -> None:
        """Record the opened path as last dataset and in the recents, then persist them."""
        # Determine what to record in recent history
        # Priority: If loading a collection directly, record it.
        # If loading a child dataset, record its parent collection.
        path_to_record = str(dataset_path)
        parent = dataset_path.parent
        is_parent_workspace = self._workspace_root and parent == self._workspace_root

        # Case 1: Loading a collection directly (current path IS a collection)
        if is_collection_dir(dataset_path):
            log_debug(f"Recording collection {dataset_path.name} (loaded directly)", "CACHE")
        # Case 2: Loading a child dataset whose parent is a collection
        elif (parent and parent != dataset_path and not is_parent_workspace
              and is_collection_dir(parent)):
            path_to_record = str(parent)
            log_debug(f"Recording collection {parent.name} instead of child {dataset_path.name}", "CACHE")
        # Case 3: Loading a standalone dataset
        else:
            log_debug(f"Recording standalone dataset {dataset_path.name}", "CACHE")

        self._cache["last_dataset"] = path_to_record
        ensure_dataset_entry(self._cache, path_to_record)
        touch_dataset(self._cache, path_to_record)
        trim_cache(self._cache)
        # Persist changes to recent datasets
        self.save()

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
            self._dataset_base = SaveBase(file_stamp(cache_file))
        self.save()

    def save(self) -> None:
        """Persist the global app cache; headless services keep it in memory only."""
        if self._app_cache:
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
            if parent and not is_parent_workspace and is_collection_dir(parent):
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
        """Snapshot state to the dataset cache entry. Uses ViewerState.cache_data as single source of truth."""
        if not self._dataset_path:
            return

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

        # Calibration (types normalized, runtime keys such as corners dropped, other keys kept)
        calib_raw = cd.get("calibration", {})
        serialized_calib = serialize_calibration(calib_raw)
        entry["calibration"] = serialized_calib

        # Log calibration outliers for debugging
        outlier_counts = {ch: 0 for ch in OUTLIER_CHANNELS}
        for base_entry in serialized_calib.values():
            if isinstance(base_entry, dict):
                outlier_dict = base_entry.get("outlier", {})
                if isinstance(outlier_dict, dict):
                    for ch in OUTLIER_CHANNELS:
                        if outlier_dict.get(ch):
                            outlier_counts[ch] += 1
        total_calib = len(serialized_calib)
        if total_calib > 0:
            counts = " ".join(f"{ch}={count}" for ch, count in outlier_counts.items())
            log_info(f"Saving calibration: {total_calib} entries, outliers: {counts}", "CACHE")

        # NOTE: reproj_errors and extrinsic_errors are NOT persisted here - both are
        # regenerated from the dedicated .calibration_errors_cached.yaml on load (single source).

        # Other fields
        entry["overrides"] = overrides_to_yaml(cd["overrides"])
        entry["archived"] = deepcopy(archived_entries)
        entry["total_pairs"] = int(total_pairs)

        sweep_flags = cd.get("sweep_flags")
        if sweep_flags:
            entry["sweep_flags"] = dict(sweep_flags)


    def build_persist_payload(self) -> Optional[CachePersistPayload]:
        """The open dataset's entry to save; None when no dataset is open."""
        if self._dataset_cache_path is None:
            return None
        return CachePersistPayload(self._dataset_cache_path, deepcopy(self._dataset_entry), self._dataset_base)

    def not_saving(self) -> Dict[Path, Optional[Path]]:
        """The open dataset's cache file -> its conflict copy, when its saves are refused
        after a conflict (SaveBase); empty otherwise. Never waits for a save in progress."""
        base = self._dataset_base
        if self._dataset_cache_path is None or not base.conflicted:
            return {}
        return {self._dataset_cache_path: base.conflict_path}


def empty_dataset_entry() -> DatasetCache:
    # Schema must match normalize_dataset_entry (backend/utils/cache.py). The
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


def load_dataset_cache_file(cache_path: Path) -> Tuple[DatasetCache, DatasetStamp]:
    """Load a dataset cache file: its entry, and the file's stamp (taken before the read).

    The holder of the entry keeps the stamp as its SaveBase, the base of the entry's saves
    (save_dataset_cache_file).
    """
    stamp = file_stamp(cache_path)
    raw = load_yaml(cache_path)
    if raw=={} or raw is None:
        return empty_dataset_entry(), stamp
    return normalize_dataset_entry(raw), stamp


# A writer never replaces a dataset cache file whose current stamp it has not seen.
# _own_writes: the stamp of this process's last write of each file (updated only on a write,
# never on a read; keys are resolved paths). _SAVE_LOCK serialises the check-and-write of the
# saves (held across the disk I/O) and guards _own_writes and every SaveBase's conflict state.
_SAVE_LOCK = threading.Lock()
_own_writes: Dict[Path, DatasetStamp] = {}


class SaveBase:
    """What one holder of a dataset cache entry read: the base of all the saves of that entry.

    A holder is whatever keeps an entry in memory and saves it later: a CacheService (the
    viewer's, a headless session's), a Collection for each child, a one-off read-change-save.
    ``stamp`` is the file's stamp when the holder read it (load_dataset_cache_file).

    ``conflicted``: a save of this holder found the file changed on disk by another program.
    The file is kept; from then on every save of this holder is refused and rewrites the
    holder's own conflict copy instead, so the copy always holds the holder's latest state.
    ``conflict_path`` is that copy, None while it could not be written (the state then exists
    only in memory). Only reading the file again gives the holder a new base that saves again:
    no other holder's read or save clears a conflict.

    Only save_dataset_cache_file changes it (under _SAVE_LOCK); reading the attributes never
    waits for a save in progress, so the UI thread can ask.
    """

    __slots__ = ("stamp", "conflicted", "conflict_path", "_copy_target")

    def __init__(self, stamp: DatasetStamp) -> None:
        self.stamp = stamp
        self.conflicted = False
        self.conflict_path: Optional[Path] = None
        self._copy_target: Optional[Path] = None  # the copy this holder rewrites, once chosen


def save_dataset_cache_file(cache_path: Path, entry: DatasetCache, base: SaveBase) -> SaveOutcome:
    """Save a dataset cache entry held since ``base`` was read, unless the file changed on disk.

    The file on disk must still have base.stamp, or the stamp of this process's own last write
    of it (another save of an entry this process holds). Otherwise another program changed it:
    the file is kept, the entry is saved next to it as ``<name><dataset_conflict_infix><time>``
    (hidden, no .yaml suffix, never replacing another conflict copy), base becomes conflicted
    and the outcome is 'conflict'. Every later save with that base is 'refused' and rewrites
    the same copy. The outcome's conflict_path is None when the copy could not be written.

    Known gap: after an external change not yet seen by any save, a save made here from a
    fresh read (a note saved in the workspace table, a workspace operation) becomes this
    process's last write, so an older holder that has not conflicted yet passes the check and
    replaces the external change.
    """
    key = cache_path.resolve()
    payload = serialize_dataset_entry(entry)
    with _SAVE_LOCK:
        if base.conflicted:
            return SaveOutcome(SAVE_REFUSED, cache_path, _write_conflict_copy(cache_path, base, payload))
        on_disk = file_stamp(cache_path)
        if on_disk != base.stamp and not (key in _own_writes and _own_writes[key] == on_disk):
            base.conflicted = True
            kept = _write_conflict_copy(cache_path, base, payload)
            if kept is not None:
                log_error(f"{cache_path} was changed by another program after it was read here. "
                          f"It is kept as it is; the changes made here were saved to {kept.name}, "
                          "and this file is not saved again until it is read again.", "CACHE")
            else:
                log_error(f"{cache_path} was changed by another program after it was read here. "
                          "It is kept as it is, but the changes made here could NOT be saved to a "
                          "conflict copy either: they exist only in memory, and this file is not "
                          "saved again until it is read again.", "CACHE")
            return SaveOutcome(SAVE_CONFLICT, cache_path, kept)
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            log_warning(f"Cannot create {cache_path.parent}: {exc}", "CACHE")
            return SaveOutcome(SAVE_FAILED, cache_path)
        if not save_yaml(cache_path, payload, sort_keys=True):
            return SaveOutcome(SAVE_FAILED, cache_path)
        _own_writes[key] = file_stamp(cache_path)
        return SaveOutcome(SAVE_WRITTEN, cache_path)


def _write_conflict_copy(cache_path: Path, base: SaveBase, payload: Dict[str, Any]) -> Optional[Path]:
    """Write a conflicted holder's entry to its conflict copy (under _SAVE_LOCK); None if it failed.

    The first copy of a holder gets a name no other file has; later ones rewrite it.
    """
    if base._copy_target is None:
        config = get_config()
        stem = f"{cache_path.name}{config.dataset_conflict_infix}{time.strftime(config.dataset_conflict_time_format)}"
        target = cache_path.with_name(stem)
        counter = 2
        while target.exists():
            target = cache_path.with_name(f"{stem}-{counter}")
            counter += 1
        base._copy_target = target
    if save_yaml(base._copy_target, payload, sort_keys=True):
        base.conflict_path = base._copy_target
    else:
        log_error(f"Could not save the changes made here to {base._copy_target}: they exist only in memory.", "CACHE")
        base.conflict_path = None
    return base.conflict_path


__all__ = [
    "CachePersistPayload",
    "CacheService",
    "DatasetStamp",
    "SAVE_CONFLICT",
    "SAVE_FAILED",
    "SAVE_REFUSED",
    "SAVE_WRITTEN",
    "SaveBase",
    "SaveOutcome",
    "empty_dataset_entry",
    "load_dataset_cache_file",
    "save_dataset_cache_file",
]
