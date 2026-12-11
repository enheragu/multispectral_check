"""Collection: Manages a group of datasets with aggregation and distribution."""
from __future__ import annotations

import time
from copy import deepcopy
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

from backend.dataset_layout import (classify_path, iter_dataset_dirs, namespaced_base,
                                    split_namespaced_base)
from backend.dataset_loader import DatasetLoader
from backend.services.cache_service import (SAVE_FAILED, SAVE_WRITTEN, CornerChange, SaveBase, SaveOutcome,
                                            load_dataset_cache_file, not_saving, save_dataset_cache_file)
from backend.services.handler_registry import get_handler_registry
from backend.services.image_source import ImageSource
from backend.services.stats_manager import DatasetStats
from backend.services.summary_derivation import derive_summary_from_entry
from backend.utils.cache import DatasetCache, serialize_calibration, serialize_dataset_entry
from common.dict_helpers import get_dict_path
from common.log_utils import log_debug, log_error, log_info, log_warning
from common.yaml_utils import without_metadata
from config import get_config


class _ChildSlices(NamedTuple):
    """A collection's state split by child: child key -> local base -> entry (overrides: a set)."""
    marks: Dict[str, Dict[str, Dict[str, Any]]]
    calibration: Dict[str, Dict[str, Dict[str, Any]]]
    overrides: Dict[str, Set[str]]


class ResolvedBase(NamedTuple):
    """A collection base split into the child dataset that owns it and its base in that child."""
    child_key: str
    child_dir: Path
    local_base: str


@dataclass(frozen=True)
class DatasetRef:
    """A dataset found under a root, with its loaded DatasetLoader.

    key is '' for a lone dataset, otherwise the child key: the dataset folder relative to
    the root, in posix form.
    """
    key: str
    path: Path
    loader: DatasetLoader


class Collection:
    """
    Collection encapsulates a group of child datasets.

    RESPONSIBILITIES (SOLID: Single Responsibility):
    - Discover and manage child datasets
    - Aggregate data FROM children (marks, calibration, overrides, stats, sweep flags)
    - Distribute data TO children (changes made at collection level)
    - Provide unified interface like a dataset

    OWNERSHIP PRINCIPLE:
    - Collection does NOT produce data (no marks, no detections)
    - Collection AGGREGATES data from children
    - Collection COORDINATES operations on children
    - Children OWN their data and persist it
    """

    def __init__(self, collection_path: Path) -> None:
        self.path = collection_path
        self.name = collection_path.name

        # Child management
        self._child_dirs: Dict[str, Path] = {}  # child_key -> path
        self._child_loaders: Dict[str, DatasetLoader] = {}  # child_key -> loader

        # Aggregated state (from children)
        self.image_bases: List[str] = []  # Namespaced: "child/base"
        self.channel_map: Dict[str, Set[str]] = {}  # Namespaced base -> channels
        self.stats = DatasetStats()  # Aggregated statistics

        # Children's entries, verbatim, keyed by namespaced base
        self._marks: Dict[str, Dict[str, Any]] = {}  # {base: {reason, auto, ...}}
        self._calibration: Dict[str, Dict[str, Any]] = {}  # {base: calibration candidate entry}
        self._overrides: Set[str] = set()  # bases whose automatic mark a person removed
        # The collection's read of each child's cache file (aggregate_from_children): the base
        # of the child's saves (cache_service.SaveBase, save_dataset_cache_file).
        self._child_bases: Dict[str, SaveBase] = {}

        # Sweep flags (aggregated with AND logic: all children must complete)
        self._sweep_flags: Dict[str, bool] = {
            "duplicates": False,
            "quality": False,
            "patterns": False,
        }

    def discover_children(self) -> bool:
        """
        Discover child datasets under collection directory.
        Returns True if at least one child dataset was found.
        """
        start = time.perf_counter()
        self._child_dirs.clear()
        self._child_loaders.clear()
        self.image_bases.clear()
        self.channel_map.clear()

        if not self.path.exists() or not self.path.is_dir():
            return False

        # Scan for dataset directories (recursive)
        dataset_dirs = iter_dataset_dirs(self.path)

        if not dataset_dirs:
            log_warning(f"Collection {self.name}: No child datasets found", "COLLECTION")
            return False

        # Load each child dataset
        for child_dir in dataset_dirs:
            loader = DatasetLoader(str(child_dir))
            # A child whose pairs are all in the trash is kept, with no pair, so it can be restored.
            if not loader.load_dataset() and not loader.has_trashed_images():
                log_warning(f"Collection {self.name}: Failed to load child {child_dir.name}", "COLLECTION")
                continue

            child_key = child_dir.relative_to(self.path).as_posix()
            self._child_dirs[child_key] = child_dir
            self._child_loaders[child_key] = loader

            # Namespace image bases with child key
            for base in loader.image_bases:
                namespaced = namespaced_base(child_key, base)
                self.image_bases.append(namespaced)
                channels = loader.channel_map.get(base, set())
                self.channel_map[namespaced] = set(channels)

        self.image_bases.sort()
        log_info(f"Collection {self.name}: Discovered {len(self._child_loaders)} children, {len(self.image_bases)} total images", "COLLECTION")

        elapsed = time.perf_counter() - start
        log_debug(f"Collection {self.name}: Discovery completed in {elapsed:.3f}s", "COLLECTION")
        return bool(self._child_loaders)  # children with pairs, or with pairs in their trash

    def child_refs(self) -> List[DatasetRef]:
        """Return one DatasetRef per discovered child, in discovery order."""
        return [DatasetRef(child_key, child_dir, self._child_loaders[child_key])
                for child_key, child_dir in self._child_dirs.items()]

    def aggregate_from_children(self) -> None:
        """
        Aggregate data from all children: marks, calibration entries, overrides, stats and
        sweep flags. This is the single source of truth for collection state.

        Mark and calibration entries are kept as each child stores them (every key, including
        ones this version does not know), under the namespaced base "<child key>/<local base>".
        """
        start = time.perf_counter()

        # Reset aggregated state
        self._marks.clear()
        self._calibration.clear()
        self._overrides.clear()
        self._child_bases.clear()
        self.stats = DatasetStats()

        # Track sweep flags from all children (for AND logic)
        children_sweep_flags: Dict[str, List[bool]] = {
            'duplicates': [],
            'quality': [],
            'patterns': [],
        }

        # Aggregate from each child
        for child_key, child_dir in self._child_dirs.items():
            try:
                # Load child's cache
                child_cache_path = child_dir / get_config().dataset_cache_filename
                # A new read: a new base, which saves again even after a conflict (unless the
                # file cannot be read: load_dataset_cache_file).
                child_cache, self._child_bases[child_key] = load_dataset_cache_file(child_cache_path)

                if not isinstance(child_cache, dict):
                    log_warning(f"Collection {self.name}: Invalid cache for child {child_key}", "COLLECTION")
                    continue

                for base, entry in child_cache["marks"].items():
                    self._marks[namespaced_base(child_key, base)] = entry
                for base, entry in child_cache["calibration"].items():
                    if isinstance(entry, dict):
                        self._calibration[namespaced_base(child_key, base)] = entry
                self._overrides.update(namespaced_base(child_key, base) for base in child_cache["overrides"])

                # Aggregate sweep flags
                child_sweep_flags = child_cache.get('sweep_flags', {})
                if isinstance(child_sweep_flags, dict):
                    children_sweep_flags['duplicates'].append(child_sweep_flags.get('duplicates', False))
                    children_sweep_flags['quality'].append(child_sweep_flags.get('quality', False))
                    children_sweep_flags['patterns'].append(child_sweep_flags.get('patterns', False))

                # Aggregate stats (using DatasetStats.merge)
                child_stats = self._extract_stats_from_cache(child_cache)
                self.stats.merge(child_stats)

            except Exception as e:
                log_error(f"Collection {self.name}: Failed to aggregate from child {child_key}: {e}", "COLLECTION")
                continue

        # Set collection sweep flags: ALL children must have completed (AND logic)
        if children_sweep_flags['duplicates']:
            self._sweep_flags["duplicates"] = all(children_sweep_flags['duplicates'])
        if children_sweep_flags['quality']:
            self._sweep_flags["quality"] = all(children_sweep_flags['quality'])
        if children_sweep_flags['patterns']:
            self._sweep_flags["patterns"] = all(children_sweep_flags['patterns'])

        # Count auto marks from unified format
        auto_mark_count = sum(1 for entry in self._marks.values() if entry.get("auto"))
        elapsed = time.perf_counter() - start
        log_info(
            f"Collection {self.name}: Aggregated from {len(self._child_dirs)} children: "
            f"{len(self._marks)} marks ({auto_mark_count} auto), {len(self._calibration)} calibration, "
            f"{len(self._overrides)} overrides, "
            f"sweep_flags=(D:{self._sweep_flags['duplicates']}, Q:{self._sweep_flags['quality']}, P:{self._sweep_flags['patterns']}) "
            f"in {elapsed:.3f}s",
            "COLLECTION"
        )

    def distribute_to_children(self, marks: Dict[str, Dict[str, Any]],
                               calibration: Dict[str, Dict[str, Any]],
                               overrides: Set[str],
                               sweep_flags: Dict[str, bool],
                               corner_changes: Optional[Dict[Path, Dict[str, CornerChange]]] = None,
                               ) -> List[SaveOutcome]:
        """
        Write the collection's state back to its child datasets.

        Each argument is keyed by namespaced base (the collection view's state). Every child
        gets its own slice: its marks, calibration entries and overrides are replaced by the
        slice (entries verbatim; calibration entries in their persisted form, see
        serialize_calibration, which drops only runtime keys), so a base missing from the slice
        is removed from the child. Sweep flags are only raised, never
        reset. Every other field of the child (note, archived, unknown keys) is kept.

        A child is written, and its handler flushed, only when its entry changes or it has
        corner changes to make: opening and closing an unchanged collection leaves the
        children's files untouched.

        A child's save is based on aggregate_from_children's read of it (its SaveBase), so a
        child changed on disk by another program since then is kept and gets a conflict copy
        (save_dataset_cache_file), and its later saves are refused until the collection reads
        it again; the other children are still written. So are the saves of a child whose file
        could not be read (it is kept as it is). A child aggregate_from_children could not read
        at all is not saved (outcome 'failed'), nor is one whose save stops with an error: its
        outcome is 'failed' and its state stays to save (SaveBase.failed), so the next save
        writes it again; the other children are still saved.

        Args:
            marks: base -> mark entry ({reason, auto, ...})
            calibration: base -> calibration candidate entry
            overrides: bases whose automatic mark a person removed
            sweep_flags: sweep type -> done (duplicates, quality, patterns, ...)
            corner_changes: child folder -> its corner files still to write (local base ->
                CornerChange). They follow the child's save (save_dataset_cache_file): written
                into the child once its file is written, or kept next to its conflict copy.

        Returns:
            The outcome of every child save attempted (children left unchanged have none).
        """
        start = time.perf_counter()
        slices = self._child_slices(marks, calibration, overrides)

        # Visit ALL children: a child missing from the slices loses its marks and calibration
        updated_children = 0
        outcomes: List[SaveOutcome] = []
        for child_key, child_dir in self._child_dirs.items():
            if not child_dir.exists():
                log_warning(f"Collection {self.name}: Child directory not found: {child_key}", "COLLECTION")
                continue

            child_cache_path = child_dir / get_config().dataset_cache_filename
            base = self._child_bases.get(child_key)
            if base is None:
                log_error(f"Collection {self.name}: {child_key} was not read; not saved", "COLLECTION")
                outcomes.append(SaveOutcome(SAVE_FAILED, child_cache_path))
                continue
            try:
                child_cache, on_disk = self._child_entry(child_key, slices, sweep_flags)
                child_corners = (corner_changes or {}).get(child_dir, {})
                # A child with corner changes is saved even if its entry is unchanged: they
                # follow its save. Compared in the persisted form (overrides as a sorted list)
                if (not child_corners and without_metadata(serialize_dataset_entry(child_cache))
                        == without_metadata(serialize_dataset_entry(on_disk))):
                    if base.failed:
                        base.drop_failed()  # the file already holds this slice: nothing left to save
                    continue
                outcome = save_dataset_cache_file(child_cache_path, child_cache, base, child_corners)
            except Exception as exc:  # noqa: BLE001 - one child's error does not stop the others
                # Not saved: the child's state stays to save (the next save writes it again) and
                # its outcome says so, like a save that could not be written.
                log_error(f"Collection {self.name}: Failed to distribute to child {child_key}: {exc}", "COLLECTION")
                base.mark_failed()
                outcomes.append(SaveOutcome(SAVE_FAILED, child_cache_path))
                continue
            outcomes.append(outcome)
            if outcome.status != SAVE_WRITTEN:
                log_warning(f"Collection {self.name}: {child_key} not saved ({outcome.status})", "COLLECTION")
                continue

            # Notify handler registry (the child's summary; it stays dirty if its flush fails)
            handler = get_handler_registry().get(child_dir)
            if handler:
                handler.mark_dirty()
                try:
                    handler.force_flush()
                except Exception as exc:  # noqa: BLE001 - the child is saved; only its summary is late
                    log_warning(f"Collection {self.name}: summary of {child_key} not refreshed: {exc}",
                                "COLLECTION")

            updated_children += 1
            log_info(f"Collection {self.name}: Distributed to {child_key}: {len(child_cache['marks'])} marks, "
                     f"{len(child_cache['calibration'])} calibration, {len(child_cache['overrides'])} overrides",
                     "COLLECTION")

        elapsed = time.perf_counter() - start
        log_info(f"Collection {self.name}: Distribution complete, updated {updated_children} children in {elapsed:.3f}s", "COLLECTION")
        return outcomes

    def child_entry_to_save(self, child_dir: Path, marks: Dict[str, Dict[str, Any]],
                            calibration: Dict[str, Dict[str, Any]], overrides: Set[str],
                            sweep_flags: Dict[str, bool]) -> Optional[DatasetCache]:
        """The entry distribute_to_children would save into child ``child_dir`` now, from the
        collection's state (the same arguments); None for a folder that is not a child. For a
        copy of a save that did not reach the child (DatasetSession.save_recovery_copies)."""
        for child_key, path in self._child_dirs.items():
            if path == child_dir:
                return self._child_entry(child_key, self._child_slices(marks, calibration, overrides),
                                         sweep_flags)[0]
        return None

    def _child_slices(self, marks: Dict[str, Dict[str, Any]], calibration: Dict[str, Dict[str, Any]],
                      overrides: Set[str]) -> "_ChildSlices":
        """The collection's state split by child (child key -> local base -> entry). An
        unresolvable base is logged by resolve() and skipped: it removes nothing from any child."""
        slices = _ChildSlices({}, {}, {})
        for prefixed_base, mark_entry in marks.items():
            resolved = self.resolve(prefixed_base)
            if resolved is not None:
                slices.marks.setdefault(resolved.child_key, {})[resolved.local_base] = mark_entry
        for prefixed_base, calib_entry in calibration.items():
            resolved = self.resolve(prefixed_base)
            if resolved is not None:
                slices.calibration.setdefault(resolved.child_key, {})[resolved.local_base] = calib_entry
        for prefixed_base in overrides:
            resolved = self.resolve(prefixed_base)
            if resolved is not None:
                slices.overrides.setdefault(resolved.child_key, set()).add(resolved.local_base)
        return slices

    def _child_entry(self, child_key: str, slices: "_ChildSlices",
                     sweep_flags: Dict[str, bool]) -> Tuple[DatasetCache, DatasetCache]:
        """(the entry to save into the child, its entry on disk now): the child's file as it is
        on disk with its marks, calibration entries (persisted form, serialize_calibration) and
        overrides replaced by its slice, and its sweep flags only raised, never reset."""
        child_cache_path = self._child_dirs[child_key] / get_config().dataset_cache_filename
        on_disk, _ = load_dataset_cache_file(child_cache_path)
        new_sweep = dict(on_disk["sweep_flags"])
        new_sweep.update({name: True for name, done in sweep_flags.items() if done})
        child_cache = {**on_disk,
                       "marks": deepcopy(slices.marks.get(child_key, {})),
                       "calibration": serialize_calibration(slices.calibration.get(child_key, {})),
                       "overrides": slices.overrides.get(child_key, set()),
                       "sweep_flags": new_sweep}
        return child_cache, on_disk

    def resolve(self, base: str) -> Optional[ResolvedBase]:
        """Resolve a namespaced base "<child key>/<local base>" to the child that owns it.

        Child keys and local bases may both contain '/'; the longest matching child key wins
        (dataset_layout.split_namespaced_base). Logs an error and returns None when no child
        matches.
        """
        split = split_namespaced_base(base, self._child_dirs)
        if split is None:
            log_error(f"Collection {self.name}: no child dataset for base {base!r}", "COLLECTION")
            return None
        child_key, local_base = split
        return ResolvedBase(child_key, self._child_dirs[child_key], local_base)

    def get_image_path(self, base: str, channel: str) -> Optional[Path]:
        """Get image path for namespaced base."""
        resolved = self.resolve(base)
        if resolved is None:
            return None
        return self._child_loaders[resolved.child_key].get_image_path(resolved.local_base, channel)

    def read_image(self, base: str, channel: str, *, gray: bool = False) -> Optional[np.ndarray]:
        """Decode the image of a namespaced base (DatasetLoader.read_image of its child)."""
        resolved = self.resolve(base)
        if resolved is None:
            return None
        return self._child_loaders[resolved.child_key].read_image(resolved.local_base, channel, gray=gray)

    def image_size(self, base: str, channel: str) -> Optional[Tuple[int, int]]:
        """(width, height) of the image of a namespaced base (DatasetLoader.image_size of its child)."""
        resolved = self.resolve(base)
        if resolved is None:
            return None
        return self._child_loaders[resolved.child_key].image_size(resolved.local_base, channel)

    def get_metadata(self, base: str, channel: str) -> Optional[Dict]:
        """Get metadata for namespaced base."""
        resolved = self.resolve(base)
        if resolved is None:
            return None
        return self._child_loaders[resolved.child_key].get_metadata(resolved.local_base, channel)

    def count_trash_pairs(self) -> int:
        """Count total trashed images across all children."""
        return sum(loader.count_trash_pairs() for loader in self._child_loaders.values())

    def missing_channel_counts(self) -> Dict[str, int]:
        """Count missing channels across all images."""
        counts = {"lwir": 0, "visible": 0}
        for channels in self.channel_map.values():
            if "lwir" not in channels:
                counts["lwir"] += 1
            if "visible" not in channels:
                counts["visible"] += 1
        return counts

    # Properties for read-only access to aggregated data
    @property
    def child_dirs(self) -> Dict[str, Path]:
        """Child datasets (child key -> folder), including those with every pair in the trash."""
        return dict(self._child_dirs)

    def save_bases(self) -> Dict[Path, SaveBase]:
        """Each child's cache file -> the collection's read of it (SaveBase): the save state
        the viewer asks about (not_saving, ...). Never waits for a save in progress."""
        name = get_config().dataset_cache_filename
        return {self._child_dirs[key] / name: base
                for key, base in list(self._child_bases.items()) if key in self._child_dirs}

    def not_saving(self) -> Dict[Path, Optional[Path]]:
        """Children's cache files whose saves are refused (a conflict, or unreadable) -> their
        conflict copy (None: it could not be written). Never waits for a save in progress."""
        return not_saving(self.save_bases())

    @property
    def marks(self) -> Dict[str, Dict[str, Any]]:
        """Aggregated marks (namespaced), as the children store them ({reason, auto, ...})."""
        return dict(self._marks)

    @property
    def calibration(self) -> Dict[str, Dict[str, Any]]:
        """Aggregated calibration candidate entries (namespaced), as the children store them."""
        return dict(self._calibration)

    @property
    def overrides(self) -> Set[str]:
        """Aggregated overrides (namespaced): bases whose automatic mark a person removed."""
        return set(self._overrides)

    @property
    def sweep_flags(self) -> Dict[str, bool]:
        """Aggregated sweep flags (AND logic)."""
        return dict(self._sweep_flags)

    # Helper methods
    def _extract_stats_from_cache(self, cache: Dict) -> DatasetStats:
        """Extract DatasetStats from cache dict using derive_summary_from_entry."""

        # Use derive_summary_from_entry for consistency (single source of truth)
        summary = derive_summary_from_entry(cache)
        stats_data = get_dict_path(summary, "stats", {}, dict) or {}
        return DatasetStats(stats_data)


def source_refs(root: Path, source: ImageSource) -> List[DatasetRef]:
    """The datasets *source* loads: a collection's children, or the dataset at *root* (key '')."""
    if isinstance(source, Collection):
        return source.child_refs()
    return [DatasetRef("", root, source)]


def open_datasets(root: Path, patterns: Sequence[str] = ()) -> List[DatasetRef]:
    """Return the datasets under root (a dataset, a collection or a workspace root).

    Side-effect free: it only lists folders and image file names, and never touches
    DatasetSession, the caches or the handler registry, so CLIs and batch runners can use it.
    A lone dataset gives one ref with key ''; a collection or a workspace root gives one ref
    per child dataset that discover_children keeps: the datasets of dataset_layout's one walk
    (a dataset with child datasets is a collection, so only its children count), less those
    with no image and no trashed pair. patterns are fnmatch globs matched against the key and
    the folder name; with none, every dataset is returned. Raises ValueError when root is not
    a folder.
    """
    if not root.is_dir():
        raise ValueError(f"Not a folder: {root}")
    source: ImageSource
    if classify_path(root) == "dataset":
        source = loader = DatasetLoader(str(root))
        loader.load_dataset()
    else:
        source = collection = Collection(root)
        collection.discover_children()
    refs = source_refs(root, source)
    if not patterns:
        return refs
    return [ref for ref in refs
            if any(fnmatch(ref.key, pattern) or fnmatch(ref.path.name, pattern) for pattern in patterns)]
