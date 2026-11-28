"""Collection: Manages a group of datasets with aggregation and distribution."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from backend.dataset_loader import DatasetLoader
from backend.services.cache_service import (deserialize_signatures,
                                            load_dataset_cache_file,
                                            save_dataset_cache_file)
from backend.services.handler_registry import get_handler_registry
from backend.services.stats_manager import DatasetStats
from backend.services.summary_derivation import derive_summary_from_entry
from backend.services.workspace_inspector import _is_dataset_dir as is_dataset_dir
from common.dict_helpers import get_dict_path
from common.log_utils import log_debug, log_error, log_info, log_warning
from config import get_config


class Collection:
    """
    Collection encapsulates a group of child datasets.

    RESPONSIBILITIES (SOLID: Single Responsibility):
    - Discover and manage child datasets
    - Aggregate data FROM children (marks, stats, sweep flags)
    - Distribute data TO children (marks made at collection level)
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

        # Cache for marks (in-memory aggregation from children)
        # New unified format: {base: {reason: str, auto: bool}}
        self._marks: Dict[str, Dict[str, Any]] = {}
        self._calibration_marked: Set[str] = set()  # Namespaced bases
        self._calibration_auto: Dict[str, bool] = {}  # Namespaced base -> is_auto flag
        self._calibration_results: Dict[str, Dict[str, bool]] = {}  # Namespaced base -> {lwir: bool, visible: bool}
        self._calibration_outliers: Dict[str, Dict[str, bool]] = {}  # Namespaced base -> {lwir: bool, visible: bool, stereo: bool}
        self._signatures: Dict[str, Dict[str, bytes]] = {}  # Namespaced base -> channel -> signature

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
        dataset_dirs: List[Path] = []
        visited: Set[Path] = set()
        stack = [self.path]

        while stack:
            current = stack.pop()
            if current in visited or current.name == "to_delete":
                continue
            visited.add(current)

            if self._is_dataset_dir(current) and current != self.path:
                dataset_dirs.append(current)

            try:
                children = [p for p in sorted(current.iterdir()) if p.is_dir() and p.name != "to_delete"]
            except OSError:
                continue
            stack.extend(children)

        if not dataset_dirs:
            log_warning(f"Collection {self.name}: No child datasets found", "COLLECTION")
            return False

        # Load each child dataset
        for child_dir in sorted(dataset_dirs):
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
                namespaced = f"{child_key}/{base}"
                self.image_bases.append(namespaced)
                channels = loader.channel_map.get(base, set())
                self.channel_map[namespaced] = set(channels)

        self.image_bases.sort()
        log_info(f"Collection {self.name}: Discovered {len(self._child_loaders)} children, {len(self.image_bases)} total images", "COLLECTION")

        elapsed = time.perf_counter() - start
        log_debug(f"Collection {self.name}: Discovery completed in {elapsed:.3f}s", "COLLECTION")
        return bool(self._child_loaders)  # children with pairs, or with pairs in their trash

    def aggregate_from_children(self) -> None:
        """
        Aggregate data from all children: marks, stats, sweep flags.
        This is the single source of truth for collection state.
        """
        start = time.perf_counter()

        # Reset aggregated state
        self._marks.clear()
        self._calibration_marked.clear()
        self._calibration_auto.clear()
        self._calibration_results.clear()
        self._calibration_outliers.clear()
        self._signatures.clear()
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
                child_cache = load_dataset_cache_file(child_cache_path)

                if not isinstance(child_cache, dict):
                    log_warning(f"Collection {self.name}: Invalid cache for child {child_key}", "COLLECTION")
                    continue

                # Aggregate marks (prefix with child key)
                # New unified format: marks[base] = {reason: str, auto: bool}
                child_marks = child_cache.get('marks', {})
                if isinstance(child_marks, dict):
                    for base, entry in child_marks.items():
                        prefixed_base = f"{child_key}/{base}"
                        if isinstance(entry, dict):
                            self._marks[prefixed_base] = entry

                # Note: auto_marks is now embedded in marks, no separate aggregation needed

                # Aggregate signatures
                child_sigs = child_cache.get('signatures', {})
                if isinstance(child_sigs, dict):
                    deserialized_sigs = deserialize_signatures(child_sigs)
                    for base, sig_dict in deserialized_sigs.items():
                        prefixed_base = f"{child_key}/{base}"
                        # Filter out None values
                        filtered_sigs = {k: v for k, v in sig_dict.items() if v is not None}
                        if filtered_sigs:
                            self._signatures[prefixed_base] = filtered_sigs

                # Aggregate calibration_marked, calibration_auto, and calibration_results
                # Format: calibration: { base: {auto: bool, results: {...}, outlier: {...}} }
                # Presence in dict = marked (no explicit 'marked' field)
                child_calib = child_cache.get('calibration', {})
                if isinstance(child_calib, dict):
                    for base, calib_entry in child_calib.items():
                        if isinstance(calib_entry, dict):
                            prefixed_base = f"{child_key}/{base}"
                            # Presence in calibration dict means it's marked
                            self._calibration_marked.add(prefixed_base)
                            # Store auto flag for each marked calibration image
                            self._calibration_auto[prefixed_base] = calib_entry.get('auto', False)
                            # Also aggregate results (detection status per channel)
                            results = calib_entry.get('results', {})
                            if isinstance(results, dict) and results:
                                self._calibration_results[prefixed_base] = dict(results)
                            # Also aggregate outlier flags
                            outlier = calib_entry.get('outlier', {})
                            if isinstance(outlier, dict):
                                self._calibration_outliers[prefixed_base] = {
                                    "lwir": bool(outlier.get("lwir", False)),
                                    "visible": bool(outlier.get("visible", False)),
                                    "stereo": bool(outlier.get("stereo", False)),
                                }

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
        auto_mark_count = sum(1 for entry in self._marks.values() if isinstance(entry, dict) and entry.get("auto"))
        elapsed = time.perf_counter() - start
        log_info(
            f"Collection {self.name}: Aggregated from {len(self._child_dirs)} children: "
            f"{len(self._marks)} marks ({auto_mark_count} auto), "
            f"sweep_flags=(D:{self._sweep_flags['duplicates']}, Q:{self._sweep_flags['quality']}, P:{self._sweep_flags['patterns']}) "
            f"in {elapsed:.3f}s",
            "COLLECTION"
        )

    def distribute_to_children(self, marks: Dict[str, Dict[str, Any]],
                               calibration_marked: Set[str],
                               calibration_data: Optional[Dict[str, Dict[str, Any]]] = None,
                               sweep_flags: Optional[Dict[str, bool]] = None) -> None:
        """
        Distribute marks made at collection level back to child datasets.

        When marks are made in collection view, they need to be saved
        to individual child dataset caches.

        Args:
            marks: Dict of base -> {reason: str, auto: bool}
            calibration_marked: Set of bases marked for calibration
            calibration_data: Optional dict of base -> {marked, auto, results, ...}
            sweep_flags: Optional dict of sweep type -> bool (duplicates, quality, patterns)
        """
        start = time.perf_counter()
        calibration_data = calibration_data or {}
        sweep_flags = sweep_flags or {}

        # Group by child
        child_marks: Dict[str, Dict[str, Dict[str, Any]]] = {}  # child_key -> {base: {reason, auto}}
        child_calibration: Dict[str, Dict[str, Dict[str, Any]]] = {}  # child_key -> {base: calib_entry}

        # Process marks (unified format with embedded auto flag)
        for prefixed_base, mark_entry in marks.items():
            if "/" not in prefixed_base:
                continue
            child_key, local_base = self._split_base(prefixed_base)
            child_marks.setdefault(child_key, {})[local_base] = mark_entry

        # Process calibration data - only marked entries (presence = marked)
        # Unmarked entries should not exist in the child cache
        for prefixed_base in calibration_marked:
            if "/" not in prefixed_base:
                continue
            child_key, local_base = self._split_base(prefixed_base)
            # Get full calibration entry if available, or create minimal one
            calib_entry = calibration_data.get(prefixed_base, {})
            # Presence in dict = marked (no explicit field needed)
            child_calibration.setdefault(child_key, {})[local_base] = dict(calib_entry)

            # Log outlier distribution
            outlier_dict = calib_entry.get("outlier", {})
            if isinstance(outlier_dict, dict) and any(outlier_dict.values()):
                log_debug(f"Distributing outliers for {prefixed_base}: {outlier_dict}", "COLLECTION")

        # Save to each child's cache - visit ALL children to handle removals
        updated_children = 0
        for child_key, child_dir in self._child_dirs.items():
            if not child_dir or not child_dir.exists():
                log_warning(f"Collection {self.name}: Child directory not found: {child_key}", "COLLECTION")
                continue

            try:
                # Load existing cache
                child_cache_path = child_dir / get_config().dataset_cache_filename
                child_cache = load_dataset_cache_file(child_cache_path)

                # Sync marks - add new, remove unmarked
                # marks_for_child contains ONLY the bases that should be marked
                existing_marks = child_cache.get("marks", {})
                if not isinstance(existing_marks, dict):
                    existing_marks = {}
                marks_for_child = child_marks.get(child_key, {})

                # First, remove marks that are no longer present
                marks_to_remove = [
                    local_base for local_base in existing_marks
                    if local_base not in marks_for_child
                ]
                for local_base in marks_to_remove:
                    del existing_marks[local_base]
                    log_debug(f"Collection {self.name}: Removed mark for {child_key}/{local_base}", "COLLECTION")

                # Then add/update marks
                existing_marks.update(marks_for_child)
                child_cache["marks"] = existing_marks

                # Sync calibration - add new, remove unmarked
                # calibration_to_add contains ONLY the bases that should be marked
                calibration_to_add = child_calibration.get(child_key, {})
                existing_calib = child_cache.get("calibration", {})
                if not isinstance(existing_calib, dict):
                    existing_calib = {}

                # First, remove entries that are no longer marked
                # (they exist in existing but not in calibration_to_add)
                bases_to_remove = [
                    local_base for local_base in existing_calib
                    if local_base not in calibration_to_add
                ]
                for local_base in bases_to_remove:
                    del existing_calib[local_base]
                    log_debug(f"Collection {self.name}: Removed calibration mark for {child_key}/{local_base}", "COLLECTION")

                # Then add/update marked entries
                for local_base, calib_entry in calibration_to_add.items():
                        if local_base not in existing_calib:
                            existing_calib[local_base] = {}
                        # Merge entry preserving existing data
                        existing_entry = existing_calib[local_base]
                        if not isinstance(existing_entry, dict):
                            existing_entry = {}
                        # Presence in dict = marked (no explicit field needed)
                        # Update with new values (auto, results, outliers)
                        if "auto" in calib_entry:
                            existing_entry["auto"] = calib_entry["auto"]
                        if "results" in calib_entry and calib_entry["results"]:
                            existing_entry["results"] = calib_entry["results"]
                        # Handle outlier in new nested format
                        if "outlier" in calib_entry and isinstance(calib_entry["outlier"], dict):
                            if "outlier" not in existing_entry:
                                existing_entry["outlier"] = {"lwir": False, "visible": False, "stereo": False}
                            existing_entry["outlier"]["lwir"] = calib_entry["outlier"].get("lwir", False)
                            existing_entry["outlier"]["visible"] = calib_entry["outlier"].get("visible", False)
                            existing_entry["outlier"]["stereo"] = calib_entry["outlier"].get("stereo", False)
                        existing_calib[local_base] = existing_entry

                # Always update calibration in cache (may have removals)
                child_cache["calibration"] = existing_calib

                # Update reason_counts from marks
                reason_counts: Dict[str, int] = {}
                for base, mark_entry in existing_marks.items():
                    if isinstance(mark_entry, dict):
                        reason = mark_entry.get("reason", "")
                    else:
                        continue
                    if reason:
                        reason_counts[reason] = reason_counts.get(reason, 0) + 1
                child_cache["reason_counts"] = reason_counts

                # Propagate sweep flags to child (collection sweep applies to all children)
                if sweep_flags:
                    existing_sweep = child_cache.get("sweep_flags", {})
                    if not isinstance(existing_sweep, dict):
                        existing_sweep = {}
                    # Merge: only set True flags (don't reset False)
                    for flag_name, flag_value in sweep_flags.items():
                        if flag_value:
                            existing_sweep[flag_name] = True
                    child_cache["sweep_flags"] = existing_sweep

                # Save child cache
                save_dataset_cache_file(child_cache_path, child_cache)

                # Notify handler registry
                registry = get_handler_registry()
                handler = registry.get(child_dir)
                if handler:
                    handler.mark_dirty()
                    handler.force_flush()

                updated_children += 1
                mark_count = len(marks_for_child)
                auto_count = sum(1 for m in marks_for_child.values() if isinstance(m, dict) and m.get("auto"))
                calib_count = len(calibration_to_add)
                if mark_count or calib_count:
                    log_info(f"Collection {self.name}: Distributed to {child_key}: {mark_count} marks ({auto_count} auto), {calib_count} calibration", "COLLECTION")

            except Exception as e:
                log_error(f"Collection {self.name}: Failed to distribute to child {child_key}: {e}", "COLLECTION")
                continue

        elapsed = time.perf_counter() - start
        log_info(f"Collection {self.name}: Distribution complete, updated {updated_children} children in {elapsed:.3f}s", "COLLECTION")

    def get_image_path(self, base: str, channel: str) -> Optional[Path]:
        """Get image path for namespaced base."""
        child_key, child_base = self._split_base(base)
        loader = self._child_loaders.get(child_key)
        if loader:
            return loader.get_image_path(child_base, channel)
        return None

    def get_loader_for_base(self, base: str) -> Optional["DatasetLoader"]:
        """Get the loader for a namespaced base."""
        child_key, _ = self._split_base(base)
        return self._child_loaders.get(child_key)

    def get_metadata(self, base: str, channel: str) -> Optional[Dict]:
        """Get metadata for namespaced base."""
        child_key, child_base = self._split_base(base)
        loader = self._child_loaders.get(child_key)
        if loader:
            return loader.get_metadata(child_base, channel)
        return None

    def delete_entry(self, base: str, reason: str, auto: bool = False) -> bool:
        """Delete entry from appropriate child dataset."""
        child_key, child_base = self._split_base(base)
        loader = self._child_loaders.get(child_key)
        if not loader:
            return False
        ok = loader.delete_entry(child_base, reason, auto=auto)
        if ok:
            # Reload children to reflect changes
            self.discover_children()
        return ok

    def restore_from_trash(self) -> int:
        """Restore all trashed images from all children."""
        restored = 0
        for child_key, loader in self._child_loaders.items():
            child_restored = loader.restore_from_trash()
            restored += child_restored
            if child_restored > 0:
                log_info(f"Collection {self.name}: Restored {child_restored} images from child {child_key}", "COLLECTION")

        if restored:
            self.discover_children()

        return restored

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

    @property
    def marks(self) -> Dict[str, Dict[str, Any]]:
        """Aggregated marks (namespaced).

        New unified format: {base: {reason: str, auto: bool}}
        """
        return dict(self._marks)

    @property
    def calibration_marked(self) -> Set[str]:
        """Aggregated calibration marks (namespaced)."""
        return set(self._calibration_marked)

    @property
    def calibration_auto(self) -> Dict[str, bool]:
        """Aggregated calibration auto flags (namespaced base -> is_auto)."""
        return dict(self._calibration_auto)

    @property
    def calibration_results(self) -> Dict[str, Dict[str, bool]]:
        """Aggregated calibration detection results (namespaced)."""
        return dict(self._calibration_results)

    @property
    def calibration_outliers(self) -> Dict[str, Dict[str, bool]]:
        """Aggregated calibration outlier flags (namespaced base -> {lwir, visible, stereo})."""
        return dict(self._calibration_outliers)

    @property
    def signatures(self) -> Dict[str, Dict[str, bytes]]:
        """Aggregated signatures (namespaced)."""
        return dict(self._signatures)

    @property
    def sweep_flags(self) -> Dict[str, bool]:
        """Aggregated sweep flags (AND logic)."""
        return dict(self._sweep_flags)

    # Helper methods
    @staticmethod
    def _is_dataset_dir(path: Path) -> bool:
        """Check if directory contains lwir/ and visible/ subdirs.

        Same rule as the workspace scan: a dataset's own labels/ (labels/lwir, labels/visible)
        and similar folders are not datasets, so a labelled dataset is not taken for a collection.
        """
        return is_dataset_dir(path)

    @staticmethod
    def _split_base(base: str) -> Tuple[str, str]:
        """Split namespaced base into child_key and local base."""
        if "/" in base:
            child_key, child_base = base.rsplit("/", 1)
            return child_key, child_base
        return "", base

    def _extract_stats_from_cache(self, cache: Dict) -> DatasetStats:
        """Extract DatasetStats from cache dict using derive_summary_from_entry."""

        # Use derive_summary_from_entry for consistency (single source of truth)
        summary = derive_summary_from_entry(cache)
        stats_data = get_dict_path(summary, "stats", {}, dict) or {}
        return DatasetStats(stats_data)

    @staticmethod
    def is_collection_dir(path: Path) -> bool:
        """
        Check if path is a collection directory (contains child datasets).
        Static method for use before instantiation.
        """
        if not path.is_dir():
            return False

        stack = [path]
        visited: Set[Path] = set()

        while stack:
            current = stack.pop()
            if current in visited or current.name == "to_delete":
                continue
            visited.add(current)

            if current != path and Collection._is_dataset_dir(current):
                return True

            try:
                children = [p for p in current.iterdir() if p.is_dir()]
            except OSError:
                continue
            stack.extend(children)

        return False
