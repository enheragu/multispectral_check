"""High-level cache and calibration persistence helpers."""
from __future__ import annotations

import threading
import time
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Tuple

from backend.dataset_layout import is_collection_dir
from backend.services.calibration.calibration_entries import OUTLIER_CHANNELS
from backend.services.calibration_corners_io import save_conflict_corners
from backend.utils.cache import (CacheData, DatasetCache,
                                 ensure_dataset_entry, load_cache,
                                 normalize_dataset_entry, save_cache,
                                 overrides_to_yaml, serialize_calibration,
                                 serialize_dataset_entry, touch_dataset, trim_cache)
from common.log_utils import log_debug, log_error, log_info, log_perf, log_warning
from common.yaml_utils import YamlReadError, file_stamp, load_yaml, save_yaml
from config import get_config

if TYPE_CHECKING:
    from backend.services.viewer_state import ViewerState


# Image labels cache (marks in unified format, reason_counts, overrides, archived)

# yaml_utils.file_stamp of a dataset cache file as it was read (None: the file did not exist).
DatasetStamp = Optional[Tuple[int, int, int]]

# SaveOutcome.status values.
SAVE_WRITTEN = "written"
SAVE_CONFLICT = "conflict"  # changed on disk since it was read: the entry went to a conflict copy
SAVE_REFUSED = "refused"    # the holder does not save the file (an earlier save found a conflict,
                            # or its read found it unreadable): the entry went to the holder's
                            # conflict copy again; no save of the file until a reload
SAVE_FAILED = "failed"      # the file could not be written (save_yaml logged why)
SAVE_UNREADABLE = "unreadable"  # a note save found the file unreadable: kept, nothing written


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
    unsaved_corners are the holder's corner files that were not written into the dataset
    (local base -> corners, as the session holds them): a save that does not write the cache
    file (conflict, refused) keeps them next to its conflict copy (cache_writer).
    """
    dataset_cache_path: Path
    dataset_entry: DatasetCache
    base: "SaveBase"
    unsaved_corners: Mapping[str, Dict[str, Any]] = field(default_factory=dict)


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
        # A new read: a new base, which saves again even if the previous one had a conflict
        # (unless the file cannot be read: see load_dataset_cache_file).
        self._dataset_entry, self._dataset_base = load_dataset_cache_file(self._dataset_cache_path)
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


    def build_persist_payload(
        self, unsaved_corners: Optional[Mapping[str, Dict[str, Any]]] = None,
    ) -> Optional[CachePersistPayload]:
        """The open dataset's entry to save; None when no dataset is open.

        unsaved_corners: the corner files the session could not write into the dataset
        (CachePersistPayload.unsaved_corners)."""
        if self._dataset_cache_path is None:
            return None
        return CachePersistPayload(self._dataset_cache_path, deepcopy(self._dataset_entry), self._dataset_base,
                                   dict(unsaved_corners or {}))

    def save_bases(self) -> Dict[Path, "SaveBase"]:
        """The open dataset's cache file -> this holder's read of it (SaveBase); empty when
        no dataset is open. The save state the viewer asks about (not_saving, ...)."""
        if self._dataset_cache_path is None:
            return {}
        return {self._dataset_cache_path: self._dataset_base}

    def not_saving(self) -> Dict[Path, Optional[Path]]:
        """The open dataset's cache file -> its conflict copy, when its saves are refused
        (SaveBase.conflicted); empty otherwise. Never waits for a save in progress."""
        return not_saving(self.save_bases())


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


def load_dataset_cache_file(cache_path: Path) -> Tuple[DatasetCache, "SaveBase"]:
    """Load a dataset cache file: its entry, and the read it comes from (a new SaveBase,
    stamped before the read), the base of the entry's saves (save_dataset_cache_file).

    A file that exists but cannot be read (a read error, a merge marker or a hand edit that
    no longer parses, a top level that is not a mapping) gives an empty entry and a base that
    never saves the file (SaveBase.unreadable): taking it for empty would let the next save
    replace every mark, candidate, archive record and note in it. The file is kept as it is
    for a person to repair; reading it again once it parses gives a base that saves again.
    """
    try:
        stamp = file_stamp(cache_path)
        raw = load_yaml(cache_path, strict=True)
    except FileNotFoundError:
        return empty_dataset_entry(), SaveBase(None)
    except (OSError, YamlReadError) as exc:
        reason = str(exc.cause if isinstance(exc, YamlReadError) else exc)
        log_error(f"{cache_path} cannot be read ({reason}). It is kept as it is and not saved "
                  "until it can be read: fix or remove it, then open the dataset again.", "CACHE")
        # No stamp: a base that never saves the file never compares it.
        return empty_dataset_entry(), SaveBase(None, unreadable=reason)
    if not raw:
        return empty_dataset_entry(), SaveBase(stamp)
    return normalize_dataset_entry(raw), SaveBase(stamp)


# A writer never replaces a dataset cache file holding changes it has not seen. _note_writes
# records the note saves of this process (save_dataset_note_entry), the only writes another
# holder's save may build on: for each file (resolved path), the stamp each note save left ->
# the stamp it replaced. A save of a whole entry clears the file's record. _SAVE_LOCK
# serialises the check-and-write of the saves (held across the disk I/O) and guards
# _note_writes and every SaveBase's stamp and save state.
_SAVE_LOCK = threading.Lock()
_note_writes: Dict[Path, Dict[DatasetStamp, DatasetStamp]] = {}


class SaveBase:
    """What one holder of a dataset cache entry read: the base of all the saves of that entry.

    A holder is whatever keeps an entry in memory and saves it later: a CacheService (the
    viewer's, a headless session's), a Collection for each child, a one-off read-change-save.
    ``stamp`` is the file's stamp when the holder read it (load_dataset_cache_file), then the
    stamp of the holder's own last write of it.

    ``conflicted``: the holder does not save the file. Either a save of this holder found it
    changed on disk by another writer, or the read found it unreadable (``unreadable`` then
    says why). The file is kept; every save of this holder is refused and rewrites the
    holder's own conflict copy instead, so the copy always holds the holder's latest state.
    ``conflict_path`` is that copy, None while it could not be written (the state then exists
    only in memory). Only reading the file again gives the holder a new base that saves again:
    no other holder's read or save clears it.

    ``failed``: the holder's last save did not reach the file (a write error, or an exception
    such as an I/O error on a failing disk). Its state is still to save: the holder's next
    save writes it again (DatasetSession.has_unsaved_changes).

    Only save_dataset_cache_file and drop_failed change it (under _SAVE_LOCK); reading the
    attributes never waits for a save in progress, so the UI thread can ask.
    """

    __slots__ = ("stamp", "conflicted", "unreadable", "failed", "conflict_path", "_copy_target")

    def __init__(self, stamp: DatasetStamp, *, unreadable: Optional[str] = None) -> None:
        self.stamp = stamp
        self.unreadable = unreadable
        self.conflicted = unreadable is not None
        self.failed = False
        self.conflict_path: Optional[Path] = None
        self._copy_target: Optional[Path] = None  # the copy this holder rewrites, once chosen

    @property
    def copy_target(self) -> Optional[Path]:
        """The conflict copy this holder writes, chosen by its first refused save; None while
        no save was refused (a holder of an unreadable file that saved nothing yet)."""
        return self._copy_target

    def drop_failed(self) -> None:
        """The holder dropped the state its failed save held (it is about to read the file
        again): nothing is left to save. Waits for a save in progress."""
        with _SAVE_LOCK:
            self.failed = False


def not_saving(bases: Mapping[Path, SaveBase]) -> Dict[Path, Optional[Path]]:
    """Of ``bases`` (cache file -> its holder's base), the files whose saves are refused ->
    their conflict copy (None: not written yet, or it could not be written)."""
    return {path: base.conflict_path for path, base in list(bases.items()) if base.conflicted}


def _note_saves_since(key: Path, base_stamp: DatasetStamp, on_disk: DatasetStamp) -> Optional[int]:
    """How many note saves of this process lead from ``base_stamp`` to ``on_disk`` (0: the file
    is as the holder left it); None when anything else changed it since: another holder of this
    process or another program, which the holder's save must not replace."""
    chain = _note_writes.get(key, {})
    count = 0
    stamp = on_disk
    while stamp != base_stamp:
        if stamp not in chain or count > len(chain):
            return None
        stamp = chain[stamp]
        count += 1
    return count


def save_refused(cache_path: Path, base: SaveBase) -> bool:
    """Whether a save of ``base``'s holder would not write ``cache_path`` now: the holder does
    not save it (conflicted, unreadable), or another writer changed it since the holder's read.

    The corner files of the holder follow its cache file: while this is True they are not
    written into the dataset (DatasetSession). A stat, no lock: it never waits for a save in
    progress. An error reading the stamp counts as refused.
    """
    if base.conflicted:
        return True
    try:
        on_disk = file_stamp(cache_path)
    except OSError:
        return True
    return _note_saves_since(cache_path.resolve(), base.stamp, on_disk) is None


def save_dataset_cache_file(cache_path: Path, entry: DatasetCache, base: SaveBase) -> SaveOutcome:
    """Save a dataset cache entry held since ``base`` was read, unless another writer changed
    the file since then.

    The file on disk must be as the holder left it (base.stamp: its read or its own last
    write), possibly with note saves of this process on top (save_dataset_note_entry), whose
    note is then kept: the note is the one field this process saves on its own, and every
    other save carries it over from the file. Otherwise another writer changed it (another
    program, or another holder of this process): the file is kept, the entry is saved next to
    it as ``<name><dataset_conflict_infix><time>`` (hidden, no .yaml suffix, never replacing
    another conflict copy), base becomes conflicted and the outcome is 'conflict'. Every later
    save with that base is 'refused' and rewrites the same copy; so is every save of a base
    whose read found the file unreadable. The outcome's conflict_path is None when the copy
    could not be written.

    A save that fails ('failed') or raises leaves base.failed set until a save of the same
    base is written.
    """
    key = cache_path.resolve()
    payload = serialize_dataset_entry(entry)
    with _SAVE_LOCK:
        try:
            outcome = _save_locked(cache_path, key, payload, base)
        except BaseException:
            base.failed = True
            raise
        base.failed = outcome.status == SAVE_FAILED
        return outcome


def _save_locked(cache_path: Path, key: Path, payload: Dict[str, Any], base: SaveBase) -> SaveOutcome:
    """save_dataset_cache_file under _SAVE_LOCK."""
    if base.conflicted:
        return SaveOutcome(SAVE_REFUSED, cache_path, _write_conflict_copy(cache_path, base, payload))
    on_disk = file_stamp(cache_path)
    note_saves = _note_saves_since(key, base.stamp, on_disk)
    if note_saves is None:
        base.conflicted = True
        kept = _write_conflict_copy(cache_path, base, payload)
        if kept is not None:
            log_error(f"{cache_path} was changed by another writer after it was read here. "
                      f"It is kept as it is; the changes made here were saved to {kept.name}, "
                      "and this file is not saved again until it is read again.", "CACHE")
        else:
            log_error(f"{cache_path} was changed by another writer after it was read here. "
                      "It is kept as it is, but the changes made here could NOT be saved to a "
                      "conflict copy either: they exist only in memory, and this file is not "
                      "saved again until it is read again.", "CACHE")
        return SaveOutcome(SAVE_CONFLICT, cache_path, kept)
    if note_saves:
        # Only note saves of this process since the holder's read: keep the note they saved.
        on_disk_entry, on_disk_base = load_dataset_cache_file(cache_path)
        if on_disk_base.unreadable is not None:
            return SaveOutcome(SAVE_FAILED, cache_path)
        payload["note"] = on_disk_entry["note"]
    stamp = _write_entry(cache_path, payload)
    if stamp is None:
        return SaveOutcome(SAVE_FAILED, cache_path)
    base.stamp = stamp
    _note_writes.pop(key, None)  # a whole entry: no later save builds on an earlier note save
    return SaveOutcome(SAVE_WRITTEN, cache_path)


def _write_entry(cache_path: Path, payload: Dict[str, Any]) -> Optional[DatasetStamp]:
    """Write a serialized entry (under _SAVE_LOCK): the stamp of the file written, None if it
    could not be written (logged)."""
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        log_warning(f"Cannot create {cache_path.parent}: {exc}", "CACHE")
        return None
    if not save_yaml(cache_path, payload, sort_keys=True):
        return None
    return file_stamp(cache_path)


def save_dataset_note_entry(cache_path: Path, note: str) -> SaveOutcome:
    """Save a dataset's note, and only the note, on top of its cache file as it is on disk now.

    The file is read and written under _SAVE_LOCK, so no other save of this process lands in
    between, and the write is recorded as a note save: a holder that read the file before it
    keeps this note when it saves (save_dataset_cache_file). The read is a holder of its own,
    so the note lands on top of another program's version, and a holder that stopped saving
    after a conflict stays refused. A file that cannot be read is kept and nothing is written
    ('unreadable'); no conflict copy is made for a note alone.
    """
    key = cache_path.resolve()
    with _SAVE_LOCK:
        entry, base = load_dataset_cache_file(cache_path)
        if base.unreadable is not None:
            return SaveOutcome(SAVE_UNREADABLE, cache_path)
        entry["note"] = note
        stamp = _write_entry(cache_path, serialize_dataset_entry(entry))
        if stamp is None:
            return SaveOutcome(SAVE_FAILED, cache_path)
        _note_writes.setdefault(key, {})[stamp] = base.stamp
        return SaveOutcome(SAVE_WRITTEN, cache_path)


def keep_corners_with_conflict_copy(outcome: SaveOutcome, corners: Mapping[str, Dict[str, Any]]) -> None:
    """A save that did not write the cache file (conflict, refused) and wrote its conflict
    copy: keep the holder's corner files that were not written into the dataset next to that
    copy (calibration_corners_io.save_conflict_corners), so a detection made here is not lost.

    The holder sends all of them with each save while it is refused, so the file always holds
    them all. Nothing is written for any other outcome: the corners stay pending in the session.
    """
    if corners and outcome.status in (SAVE_CONFLICT, SAVE_REFUSED) and outcome.conflict_path is not None:
        save_conflict_corners(outcome.conflict_path, corners)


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
    "SAVE_UNREADABLE",
    "SAVE_WRITTEN",
    "SaveBase",
    "SaveOutcome",
    "empty_dataset_entry",
    "keep_corners_with_conflict_copy",
    "load_dataset_cache_file",
    "not_saving",
    "save_dataset_cache_file",
    "save_dataset_note_entry",
    "save_refused",
]
