"""Encapsulate dataset lifecycle, cache persistence, and destructive actions.

A session holds the dataset_lock of what it has loaded (a collection: of every child) from
load() until it loads something else or reset_state(): every session writes its dataset,
so none works on one that another process holds.
"""
from __future__ import annotations

import time
from copy import deepcopy
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import (TYPE_CHECKING, Any, Callable, Dict, Iterable, List,
                    Optional, Sequence, Set, Tuple)

from PyQt6.QtGui import QPixmap

from backend.dataset_layout import CHANNEL_DIR_NAMES, has_channel_dir, namespaced_base
from backend.dataset_loader import DatasetLoader
from backend.services import dataset_lock
from backend.services.cache_service import (SAVE_WRITTEN, CachePersistPayload, CacheService,
                                            SaveBase, SaveOutcome, save_refused)
from backend.services.cache_writer import write_cache_payload
from backend.services.calibration.calibration_resolver import (CalibrationReadError,
                                                               CalibrationResolution,
                                                               CalibrationSource,
                                                               LoadedCalibration,
                                                               load_calibration,
                                                               load_imported_calibration,
                                                               resolve_calibration)
from backend.services.calibration_corners_io import (delete_corners,
                                                     list_images_with_corners,
                                                     load_corners,
                                                     save_corners)
from backend.services.collection import Collection, source_refs
from backend.services.dataset_lock import (DatasetInUseError, DatasetLocks, LockRefusal,
                                           LockUnavailableError, lock_skip)
from backend.services.image_source import ImageSource
from backend.services.lru_index import LRUIndex
from backend.services.pattern_sweep import match_patterns
from backend.services.patterns.pattern_matcher import PatternMatcher
from backend.services.quality.quality_controller import (QualityRecord,
                                                         classify_quality,
                                                         measure_quality)
from backend.services.viewer_state import ViewerState
from backend.services.workspace_config import find_workspace_root, is_inside
from backend.services.workspace_inspector import save_dataset_note
from backend.utils.calibration import undistort_pixmap
from backend.utils.duplicates import (get_signature, image_signature,
                                      incomplete_sweep_message,
                                      signature_distance, store_signature)
from common.log_utils import log_debug, log_info, log_perf, log_warning
from common.provenance import stamp, sweep_origin
from common.reasons import (REASON_BLURRY, REASON_DUPLICATE,
                            REASON_MISSING_PAIR, REASON_MOTION, REASON_PATTERN)
from common.ui_messages import (calibration_source_text, dataset_display_name,
                                with_skipped_datasets)
from common.yaml_utils import load_yaml
from config import get_config

if TYPE_CHECKING:
    from backend.services.progress_reporter import ProgressReporter

PIXMAP_CACHE_LIMIT = 24


def same_folder(first: Path, second: Path) -> bool:
    """True if both paths name the same folder (symlinks and relative parts resolved)."""
    return Path(first).resolve() == Path(second).resolve()


def _empty_calibration(resolution: CalibrationResolution) -> LoadedCalibration:
    """No calibration content: for a broken resolution, whose files are not used."""
    return LoadedCalibration(resolution=resolution, matrices={}, extrinsic=None, pattern_size=None,
                             square_size=None, image_size={}, file_metadata={})


@dataclass
class DeleteOutcome:
    moved: int
    failed: List[str]
    dataset_available: bool


class DatasetSession:
    def __init__(self, app_cache: bool = False) -> None:
        """``app_cache``: use the global app cache (recents, last dataset, preferences).

        Only the GUI's own session passes True; every other session is headless (see CacheService).
        """
        self.loader: Optional[DatasetLoader] = None
        self.collection: Optional[Collection] = None  # For collections
        self.dataset_path: Optional[Path] = None
        self.loaded_kind: Optional[str] = None  # 'dataset' or 'collection'
        self.state = ViewerState()
        self.cache_service = CacheService(app_cache=app_cache)
        self.cache_dirty = False
        self._pixmap_cache_order = LRUIndex(PIXMAP_CACHE_LIMIT)
        self._archived_entries: Dict[str, Dict[str, Any]] = {}
        self._dirty_corners: Set[str] = set()  # Track which image bases have modified corners
        self._collection_save_logged = False  # Throttle repetitive collection save logs
        self._locks: Optional[DatasetLocks] = None  # dataset_lock of what is loaded
        # What reload_calibration() / import_calibration() applied, the only record of the
        # calibration in use (its resolution included). None while nothing is loaded.
        self.loaded_calibration: Optional[LoadedCalibration] = None

    def calibration_matrices(self, channel: str) -> Optional[Dict[str, Any]]:
        """The intrinsic section of ``channel`` in the calibration in use; None without one."""
        loaded = self.loaded_calibration
        return loaded.matrices.get(channel) if loaded is not None else None

    @property
    def calibration_extrinsic(self) -> Optional[Dict[str, Any]]:
        """The extrinsic of the calibration in use; None without one."""
        loaded = self.loaded_calibration
        return loaded.extrinsic if loaded is not None else None

    @property
    def workspace_root(self) -> Optional[Path]:
        """The GUI's workspace, which the calibration of a folder inside it resolves against;
        None for a headless session. Kept once, by the cache service (set_workspace_root)."""
        return self.cache_service.workspace_root

    def set_workspace_root(self, workspace_root: Optional[Path]) -> None:
        """The workspace the GUI works in: calibration resolves against it, and the recent
        history skips it (CacheService.set_workspace_root)."""
        self.cache_service.set_workspace_root(workspace_root)

    # ------------------------------------------------------------------
    # Dataset lifecycle
    # ------------------------------------------------------------------
    def last_dataset(self) -> Optional[str]:
        return self.cache_service.last_dataset()

    def reset_state(self) -> None:
        # Full unload: after this the session holds no dataset/collection and has_images() is False.
        self.loader = None
        self.collection = None
        self.dataset_path = None
        self.loaded_kind = None
        self.cache_service.set_active_dataset(None)
        self.state.reset()
        self._dirty_corners.clear()
        self._pixmap_cache_order.clear()
        self._archived_entries.clear()
        self.loaded_calibration = None
        self._replace_locks(None)

    def _replace_locks(self, locks: Optional[DatasetLocks]) -> None:
        """Hold ``locks`` from now on and release the previous ones (taken first: no gap on reload)."""
        previous, self._locks = self._locks, locks
        if previous is not None:
            previous.release()

    def hold_locks(self) -> Optional[DatasetLocks]:
        """One more reference to the locks of what is loaded, kept after reset_state() until released.

        None when nothing is loaded. The caller releases it.
        """
        if self._locks is None:
            return None
        return dataset_lock.acquire(self._locks.paths)

    def load(self, dir_path: Path, *, take_over_foreign: bool = False) -> bool:
        """Load a dataset, locked first: DatasetInUseError leaves the session as it was.

        take_over_foreign takes over a lock left by another host (see dataset_lock.acquire).
        Returns False, unloaded, when the folder holds no dataset.
        """
        log_debug(f"DatasetSession.load() called: {dir_path}", "SESSION")
        if not Path(dir_path).is_dir():
            log_warning(f"Not a folder: {dir_path}", "SESSION")
            self.reset_state()
            return False
        # No pair can load without a channel folder or a trash: no lock file is left in such a folder.
        if not has_channel_dir(Path(dir_path)) and not (Path(dir_path) / get_config().to_delete_dir).is_dir():
            log_warning(f"Not a dataset (no lwir/, visible/ or trash): {dir_path}", "SESSION")
            self.reset_state()
            return False
        locks = dataset_lock.acquire([dir_path], take_over_foreign=take_over_foreign)
        try:
            loader = DatasetLoader(str(dir_path))
            # A dataset whose pairs are all in the trash still loads, with no pair, so that
            # it can be restored.
            loaded = loader.load_dataset() or loader.has_trashed_images()
        except BaseException:
            locks.release()
            raise
        if not loaded:
            log_warning("DatasetLoader.load_dataset() failed", "SESSION")
            locks.release()
            self.reset_state()
            return False
        self._replace_locks(locks)
        self.loader = loader
        self.collection = None  # Loading a standalone dataset must clear any previously-loaded collection
        self.dataset_path = dir_path
        self.loaded_kind = "dataset"
        log_info(f"Dataset loaded successfully: {dir_path.name}, pairs={len(loader.image_bases)}", "SESSION")
        self.state.reset()
        self._dirty_corners.clear()
        self._pixmap_cache_order.clear()
        self.cache_service.set_active_dataset(dir_path)
        self._collection_save_logged = False
        self._hydrate_from_cache()
        # Opening a dataset rewrites .image_labels.yaml only when loading changed the state.
        changes = self._reconcile_corner_files()
        self.reload_calibration()
        # Sweep flags were already restored into cache_data["sweep_flags"] by _hydrate_from_cache().
        changes += self._filter_state_by_loader()
        changes += self._auto_mark_missing_pairs()
        # A cache file that cannot be read is not saved (its saves go to a conflict copy): what
        # loading derived from the files on disk is derived again at the next open, so it does
        # not make a conflict copy on its own.
        if changes and not self.unreadable_cache_files():
            self.mark_cache_dirty()
        return True

    def load_collection(self, dir_path: Path, *, take_over_foreign: bool = False) -> bool:
        """Load a collection with every child locked first, all or nothing (see load())."""
        log_debug(f"DatasetSession.load_collection() called: {dir_path}", "SESSION")

        # Create and initialize Collection
        collection = Collection(dir_path)
        if not collection.discover_children():
            log_warning("Collection.discover_children() failed - no children found", "SESSION")
            self.reset_state()
            return False

        locks = dataset_lock.acquire(collection.child_dirs.values(), take_over_foreign=take_over_foreign)
        try:
            # Aggregate data from children
            collection.aggregate_from_children()
        except BaseException:
            locks.release()
            raise
        self._replace_locks(locks)

        # Use collection as loader (has DatasetLoader-compatible interface)
        self.collection = collection
        self.loader = None  # Collection is NOT a DatasetLoader
        self.dataset_path = dir_path
        self.loaded_kind = "collection"

        log_info(f"Collection loaded successfully: {dir_path.name}, pairs={len(collection.image_bases)}", "SESSION")

        # Reset state and populate from collection's aggregated data
        self.state.reset()
        self._dirty_corners.clear()
        self._pixmap_cache_order.clear()
        self.cache_service.set_active_dataset(dir_path)
        self._collection_save_logged = False

        # Hydrate state from the children's entries, namespaced and verbatim (see
        # Collection.aggregate_from_children); distribute_to_children writes them back.
        self.state.hydrate({
            "marks": collection.marks,
            "calibration": collection.calibration,
            "overrides": collection.overrides,
            "sweep_flags": collection.sweep_flags,
        })

        # Calculate missing counts
        self.state.missing_counts = collection.missing_channel_counts()

        # Corner files a CLI wrote into the children become entries; the session is then
        # dirty and distribute_to_children saves the children whose entries changed (a
        # collection has no cache of its own).
        if self._reconcile_corner_files():
            self.mark_cache_dirty()
        self.reload_calibration()
        return True

    def total_pairs(self) -> int:
        return len(self._image_bases())

    def has_images(self) -> bool:
        return bool(self._image_bases())

    @property
    def image_source(self) -> Optional[ImageSource]:
        """What resolves and reads the open bases' images: the collection (namespaced
        bases) or the dataset loader (local ones); None when nothing is open."""
        return self.collection if self.collection is not None else self.loader

    def _image_bases(self) -> Sequence[str]:
        """The live base list of the collection or dataset, not copied: callers only read it."""
        source = self.image_source
        return source.image_bases if source is not None else ()

    def get_base(self, index: int) -> Optional[str]:
        image_bases = self._image_bases()
        if index < 0 or index >= len(image_bases):
            return None
        return image_bases[index]

    def get_all_bases(self) -> List[str]:
        """Get all image bases (works for both datasets and collections)."""
        return list(self._image_bases())

    def get_image_path(self, base: str, channel: str) -> Optional[Path]:
        """Get image path for a base (works for both datasets and collections)."""
        source = self.image_source
        return source.get_image_path(base, channel) if source is not None else None

    def get_original_image_size(self, base: str, channel: str) -> Optional[Tuple[int, int]]:
        """Get the original image size (width, height) from disk without decoding the image.

        This returns the size of the image file on disk, before any undistortion
        or other transformations. Useful for transforming normalized coordinates.
        """
        source = self.image_source
        return source.image_size(base, channel) if source is not None else None

    def get_metadata_text(self, base: str, type_dir: str) -> str:
        source = self.image_source
        metadata = source.get_metadata(base, type_dir) if source is not None else None
        if not metadata:
            return "No metadata found"
        lines = [f"{key}: {value}" for key, value in metadata.items()]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Cache coordination
    # ------------------------------------------------------------------
    def mark_cache_dirty(self) -> None:
        self.cache_dirty = True

    def mark_sweep_done(self, sweep_type: str) -> None:
        """Record a completed sweep and mark the cache dirty, so the flag is saved.

        The only production way to record a sweep, and always the caller's job: the code that
        runs a sweep (run_*_sweep, the GUI completion handlers) calls it only for a sweep that
        finished without cancel or failure; the apply_* methods only mark. Sweep types:
        duplicates, missing, quality, patterns.
        """
        self.state.mark_sweep_done(sweep_type)
        self.mark_cache_dirty()
        log_debug(f"Marked sweep '{sweep_type}' as done: {self.state.cache_data['sweep_flags']}", "SESSION")

    # ------------------------------------------------------------------
    # Sweep operations (dataset owns and executes sweeps on its images)
    # ------------------------------------------------------------------
    def run_missing_pair_sweep(self) -> None:
        """Mark every base lacking one of its channels as missing_pair.

        Auto-marks cache dirty and sweep done.
        """
        self._auto_mark_missing_pairs()
        self.mark_sweep_done('missing')

    def run_pattern_sweep(
        self,
        matcher: PatternMatcher,
        cancel_check: Optional[Callable[[], bool]] = None,
        reporter: Optional["ProgressReporter"] = None,
    ) -> int:
        """Mark the dataset or collection images that match one of matcher's patterns.

        The same matching loop (match_patterns) and marking (apply_pattern_matches) as the
        GUI sweep. A cancelled sweep keeps the marks found so far and leaves the sweep
        flag unset. Returns the number of marks set.

        Args:
            matcher: PatternMatcher instance with loaded patterns
            cancel_check: Optional callable that returns True if operation should be cancelled
            reporter: Optional progress reporter for GUI/terminal feedback (advanced per image)
        """
        bases = self.get_all_bases()
        if not bases:
            return 0

        def should_cancel() -> bool:
            return bool((cancel_check is not None and cancel_check())
                        or (reporter is not None and reporter.is_cancelled()))

        def on_progress(done: int, total: int, base: str) -> None:
            if reporter is not None:
                reporter.advance(suffix="patterns")

        matched, complete = match_patterns(
            self.image_source, bases, matcher, cancel_check=should_cancel, on_progress=on_progress)
        match_count = self.apply_pattern_matches(matched, stamp(sweep_origin("patterns")))
        if complete:
            self.mark_sweep_done('patterns')
        return match_count

    def apply_pattern_matches(self, matched: Dict[str, str], mark_stamp: Dict[str, str]) -> int:
        """Mark each matched base with 'pattern:<name>' (the pattern that matched).

        Automatic marks follow set_mark_reason's rules: an existing mark or an override is
        never replaced. ``mark_stamp`` is the sweep run's stamp (origin sweep:patterns). Only
        marks: the caller records the sweep (mark_sweep_done) when every image was matched.
        Returns the number of marks set.
        """
        match_count = self.state.apply_auto_marks(
            {base: f"{REASON_PATTERN}:{pattern_name}" for base, pattern_name in matched.items()}, mark_stamp)
        if match_count:
            self.mark_cache_dirty()
        return match_count

    def run_duplicate_sweep(
        self,
        cancel_check: Optional[Callable[[], bool]] = None,
        reporter: Optional["ProgressReporter"] = None,
        failed_bases: Optional[List[str]] = None,
    ) -> int:
        """
        Execute duplicate detection sweep on dataset images.
        Auto-marks cache dirty. The sweep is recorded as done only when every image was
        processed: a cancelled sweep leaves the flag unset, and so does an image that cannot
        be read (a file that exists but cannot be decoded). Such an image is skipped and the
        sweep goes on, so the duplicates found in the other images are kept and saved.
        Returns duplicate count.

        Args:
            cancel_check: Optional callable that returns True if operation should be cancelled
            reporter: Optional progress reporter for GUI/terminal feedback
            failed_bases: Optional list that receives the bases whose images failed, so the
                caller can report an incomplete sweep
        """
        bases = self.get_all_bases()
        if not bases:
            return 0

        source = self.image_source
        total = len(bases)
        position = {base: idx for idx, base in enumerate(bases)}
        sweep_stamp = stamp(sweep_origin("duplicates"))
        dup_count = 0
        needs_save = False
        cancelled = False
        failed: List[str] = []

        # Use reporter's cancel check if available, else use provided one
        should_cancel = (reporter.is_cancelled if reporter else None) or cancel_check

        for idx, base in enumerate(bases):
            if should_cancel and should_cancel():
                log_debug(f"Duplicate sweep cancelled at {idx}/{total}", "SESSION")
                cancelled = True
                break

            try:
                lwir_sig = image_signature(source, base, "lwir")
                vis_sig = image_signature(source, base, "visible")
            except (ValueError, OSError) as exc:
                failed.append(base)
                log_warning(f"Duplicate sweep: {base} failed: {exc}", "SESSION")
            else:
                changed, duplicates = self.apply_signatures(idx, lwir_sig, vis_sig, sweep_stamp)
                if changed:
                    needs_save = True
                # Count each base that duplicates an earlier one (signatures left by an
                # earlier sweep can also match it with a later base).
                if any(position[other] < idx for other in duplicates):
                    dup_count += 1

            if reporter:
                reporter.advance(suffix=f"dups: {dup_count}")

        if needs_save:
            self.mark_cache_dirty()
        if failed:
            log_warning(incomplete_sweep_message(failed, total), "SESSION")
            if failed_bases is not None:
                failed_bases.extend(failed)
        if not cancelled and not failed:
            self.mark_sweep_done('duplicates')
        return dup_count

    def run_quality_sweep(
        self,
        cancel_check: Optional[Callable[[], bool]] = None,
        reporter: Optional["ProgressReporter"] = None,
        failed_bases: Optional[List[str]] = None,
    ) -> Tuple[int, int]:
        """
        Execute the blur/motion sweep (experimental) on dataset images.
        Measures every image (measure_quality), then marks through apply_quality_marks. A
        cancelled sweep marks nothing. The sweep is recorded as done only when every image was
        measured: an image that exists but cannot be decoded is skipped and logged, the other
        images are still marked, and the flag stays unset. Returns (blurry_count, motion_count).

        Args:
            cancel_check: Optional callable that returns True if operation should be cancelled
            reporter: Optional progress reporter for GUI/terminal feedback
            failed_bases: Optional list that receives the bases whose images failed, so the
                caller can report an incomplete sweep (as in run_duplicate_sweep)
        """
        bases = self.get_all_bases()
        if not bases:
            return (0, 0)

        source = self.image_source
        total = len(bases)
        should_cancel = (reporter.is_cancelled if reporter else None) or cancel_check

        records: List[QualityRecord] = []
        failed: List[str] = []
        for idx, base in enumerate(bases):
            if should_cancel and should_cancel():
                log_debug(f"Quality sweep cancelled at {idx}/{total}", "SWEEP")
                return (0, 0)
            try:
                lwir_metrics = measure_quality(source, base, "lwir")
                vis_metrics = measure_quality(source, base, "visible")
            except (ValueError, OSError) as exc:
                failed.append(base)
                log_warning(f"Quality sweep: {base} failed: {exc}", "SESSION")
            else:
                records.append(QualityRecord(base, lwir_metrics, vis_metrics))
            if reporter:
                reporter.advance(suffix="analyzing")

        counts = self.apply_quality_marks(records, stamp(sweep_origin("quality")))
        if failed:
            log_warning(incomplete_sweep_message(failed, total, sweep="Quality"), "SESSION")
            if failed_bases is not None:
                failed_bases.extend(failed)
        else:
            self.mark_sweep_done('quality')
        return counts

    def apply_quality_marks(self, records: Sequence[QualityRecord], mark_stamp: Dict[str, str]) -> Tuple[int, int]:
        """Mark the blur/motion candidates among the measured records (classify_quality).

        Automatic marks follow set_mark_reason's rules: an existing mark or an override is
        never replaced. ``mark_stamp`` is the sweep run's stamp (origin sweep:quality). Only
        marks: the caller records the sweep (mark_sweep_done) when every image was measured.
        Returns (blurry_count, motion_count) of the marks set.
        """
        reasons = classify_quality(records)
        blurry_count = self.state.apply_auto_marks(
            {base: reason for base, reason in reasons.items() if reason == REASON_BLURRY}, mark_stamp)
        motion_count = self.state.apply_auto_marks(
            {base: reason for base, reason in reasons.items() if reason == REASON_MOTION}, mark_stamp)
        if blurry_count or motion_count:
            self.mark_cache_dirty()
        return blurry_count, motion_count

    def save_bases(self) -> Dict[Path, SaveBase]:
        """The cache files of what is loaded -> this session's read of each (SaveBase): the
        dataset's, or each collection child's; empty while nothing is loaded. Their save state
        (refused after a conflict, unreadable, last save failed) is what the viewer reports.
        Never waits for a save in progress."""
        if self.loaded_kind == "collection" and self.collection is not None:
            return self.collection.save_bases()
        if self.dataset_path:
            return self.cache_service.save_bases()
        return {}

    def unreadable_cache_files(self) -> Dict[Path, str]:
        """Cache files of what is loaded that could not be read -> why (SaveBase.unreadable):
        they are kept as they are and never saved; their saves go to a conflict copy."""
        return {path: base.unreadable for path, base in self.save_bases().items() if base.unreadable is not None}

    def failed_cache_files(self) -> List[Path]:
        """Cache files of what is loaded whose last save did not reach the disk (SaveBase.failed):
        their state is still to save. A refused file (conflict, unreadable) is not listed: its
        state goes to its conflict copy."""
        return [path for path, base in self.save_bases().items() if base.failed and not base.conflicted]

    def discard_unsaved_changes(self) -> None:
        """Drop what is not saved yet, so the next save writes nothing until the state changes
        again: for a state that predates a change made on disk here (a workspace operation),
        which reading the dataset again replaces."""
        self.cache_dirty = False
        self._dirty_corners.clear()
        for base in self.save_bases().values():
            base.drop_failed()

    @property
    def has_unsaved_changes(self) -> bool:
        """Whether a save has something to write: a change since the last save was taken
        (cache_dirty), a corner file not written yet (refused or failed, _write_dirty_corners),
        or a cache file whose last save did not reach the disk (SaveBase.failed: it failed or
        raised). So a save that did not happen is made again by the next one, and by the save
        at close."""
        return (self.cache_dirty or bool(self._dirty_corners)
                or any(base.failed for base in self.save_bases().values()))

    def snapshot_cache_payload(self) -> Optional[CachePersistPayload]:
        """The open dataset's cache write (None: nothing to save); its changed corner files are
        written now, unless the save would be refused (_write_dirty_corners). A collection has
        no cache of its own: it saves with distribute_to_children()."""
        if self.loaded_kind == "collection":
            raise RuntimeError("A collection has no cache payload: use distribute_to_children()")
        if not self.has_unsaved_changes:
            return None
        if not self.dataset_path:
            self.cache_dirty = False
            return None

        # Corner files first: the snapshot's entry says which candidates have them.
        unsaved_corners = self._write_dirty_corners().get(self.dataset_path, {})

        # Simplified: snapshot_state now takes ViewerState directly
        self.cache_service.snapshot_state(
            self.state,
            self._archived_entries,
            self.total_pairs(),
        )
        payload = self.cache_service.build_persist_payload(deepcopy(unsaved_corners))
        self.cache_dirty = False
        return payload

    def distribute_to_children(self) -> List[SaveOutcome]:
        """Save an open collection: write each child's slice of the state back to it
        (Collection.distribute_to_children), changed corner files included.

        Returns the outcome of every child save attempted; empty when nothing changed.
        """
        if self.loaded_kind != "collection" or self.collection is None:
            raise RuntimeError("distribute_to_children() needs an open collection")
        if not self.has_unsaved_changes:
            return []
        if not self._collection_save_logged:
            log_debug("Collection save: changes distributed to children", "SESSION")
            self._collection_save_logged = True
        # Corners are stored in child datasets
        unsaved_corners = self._write_dirty_corners()
        self.cache_dirty = False
        cd = self.state.cache_data
        return self.collection.distribute_to_children(
            cd["marks"], cd["calibration"], cd["overrides"], cd["sweep_flags"],
            unsaved_corners=deepcopy(unsaved_corners),
        )

    # ------------------------------------------------------------------
    # Calibration corners management (individual files)
    # ------------------------------------------------------------------
    def record_calibration_detection(
        self,
        base: str,
        results: Dict[str, Optional[bool]],
        corners: Dict[str, Any],
        *,
        origin: str,
    ) -> bool:
        """Store a chessboard detection of ``base`` and its corners; return whether it was stored.

        The entry gets the results (ViewerState.record_calibration_detection, which decides
        whether a non-candidate becomes one) and the corners go to the corner file with the
        entry's new detection stamp, which they carry from now on under "provenance".
        """
        if not self.state.record_calibration_detection(base, results, corners, origin=origin):
            return False
        detection = self.state.get_calibration_provenance(base)["detection"]
        self.set_corners(base, {**corners, "provenance": dict(detection)})
        return True

    def set_corners(self, base: str, corners: Dict[str, Optional[List[List[float]]]]) -> None:
        """Set corners for an image and mark them as dirty for saving.

        Args:
            base: Image base name
            corners: Dict with corner keys:
                - "lwir": LWIR corners
                - "visible": Visible corners
        """
        lwir_count = len(corners.get('lwir', []) or [])
        vis_count = len(corners.get('visible', []) or [])
        log_debug(f"set_corners({base}): LWIR={lwir_count}, VIS={vis_count}", "SESSION")
        self.state.cache_data["_corners"][base] = corners
        self.state.refresh_has_interp(base, corners)
        self._dirty_corners.add(base)
        self.mark_cache_dirty()

    def _corners_location(self, base: str) -> Optional[Tuple[Path, str]]:
        """Return (dataset dir, local base) that own the corner file of base.

        A collection base is resolved to its child dataset (Collection.resolve, which logs an
        unresolvable base); a dataset owns its bases. None when nothing is loaded or the base
        cannot be resolved.
        """
        if self.collection:
            resolved = self.collection.resolve(base)
            if resolved is None:
                return None
            return resolved.child_dir, resolved.local_base
        if self.dataset_path:
            return self.dataset_path, base
        return None

    def get_corners(self, base: str) -> Optional[Dict[str, Optional[List[List[float]]]]]:
        """Get corners for an image (lazy load from disk if needed)."""
        loaded = self.state.cache_data["_corners"]
        if base in loaded:
            log_debug(f"get_corners({base}): Found in memory", "SESSION")
            return loaded[base]

        # Lazy load from disk
        location = self._corners_location(base)
        if location:
            log_debug(f"get_corners({base}): Loading from disk...", "SESSION")
            corners = load_corners(*location)
            if corners is not None:
                loaded[base] = corners
                self.state.refresh_has_interp(base, corners)
                return corners

        return None

    def delete_corners(self, base: str) -> None:
        """Delete corners for an image (from memory and disk).

        While the dataset that owns the file does not take writes (_writes_refused), the file
        stays: it belongs to the version on disk, which is kept as it is.
        """
        log_debug(f"delete_corners({base})", "SESSION")
        self.state.cache_data["_corners"].pop(base, None)
        self._dirty_corners.discard(base)
        location = self._corners_location(base)
        if location and not self._writes_refused(location[0]):
            delete_corners(*location)

    def _writes_refused(self, dataset_dir: Path) -> bool:
        """Whether nothing is written into ``dataset_dir`` (the dataset, or a collection child)
        now: a save of its cache file would be refused (cache_service.save_refused: a conflict,
        an unreadable file, or another writer changed it since it was read here)."""
        if self.collection is not None:
            return self.collection.refuses_writes(dataset_dir)
        return any(save_refused(path, base) for path, base in self.cache_service.save_bases().items())

    def _write_dirty_corners(self) -> Dict[Path, Dict[str, Dict[str, Any]]]:
        """Write the changed corner files into their datasets; return those not written, by
        dataset folder (local base -> corners as held here).

        A corner file follows its dataset's cache file: while that file's save would be refused
        (_writes_refused) nothing is written into the dataset, and the save that is refused
        keeps the corners next to its conflict copy instead (CachePersistPayload.unsaved_corners).
        A corner file that is not written, refused or failed, stays changed (has_unsaved_changes):
        the next save writes it, or keeps it with the conflict copy again.

        Each file keeps the stamp its corners carry under "provenance": the one load_corners
        read from the file, or the one record_calibration_detection gave a new detection (none
        for corners found before provenance existed).
        """
        unsaved: Dict[Path, Dict[str, Dict[str, Any]]] = {}
        if not self.dataset_path or not self._dirty_corners:
            return unsaved

        log_debug(f"_write_dirty_corners(): {len(self._dirty_corners)} modified corners", "SESSION")
        refused: Dict[Path, bool] = {}  # asked once per dataset
        for base in list(self._dirty_corners):
            corners = self.state.cache_data["_corners"].get(base)
            location = self._corners_location(base)
            if corners is None or location is None:
                self._dirty_corners.discard(base)
                continue
            dataset_dir, local_base = location
            if dataset_dir not in refused:
                refused[dataset_dir] = self._writes_refused(dataset_dir)
            if not refused[dataset_dir] and save_corners(dataset_dir, local_base, corners,
                                                         image_sizes=corners.get("image_size"),
                                                         provenance=corners.get("provenance")):
                self._dirty_corners.discard(base)
            else:
                unsaved.setdefault(dataset_dir, {})[local_base] = corners
        if unsaved:
            log_debug(f"_write_dirty_corners(): {sum(map(len, unsaved.values()))} not written", "SESSION")
        return unsaved

    # ------------------------------------------------------------------
    # Dangerous operations
    # ------------------------------------------------------------------
    def delete_marked_entries(
        self,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        *,
        reason: Optional[str] = None,
    ) -> DeleteOutcome:
        """Move the marked pairs to the trash: those whose mark matches ``reason``, or every
        marked pair when None (see delete_entries). The one "Delete marked" of the dataset,
        collection and workspace menus, and of the workspace sweep."""
        return self.delete_entries(self.state.marked_bases(reason), progress_cb)

    def delete_entries(
        self,
        bases: Sequence[str],
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> DeleteOutcome:
        """Move the marked ``bases`` to the trash, each recorded with its own mark (reason, source).

        Each moved base is archived and dropped from the live state; the other marks are left
        as they are. Every base must be marked. A dataset only: with a collection open nothing
        is moved (the trash and the archived state belong to each child dataset).
        """
        start = time.perf_counter()
        if not self.loader or not bases:
            return DeleteOutcome(0, [], bool(self.loader and self.loader.image_bases))
        failed: List[str] = []
        moved = 0
        total = len(bases)
        for idx, base in enumerate(bases, start=1):
            mark = self.state.cache_data["marks"].get(base)
            if mark is None:
                raise ValueError(f"delete_entries: {base!r} is not marked")
            try:
                moved_here = self.loader.delete_entry(base, mark)
            except OSError as exc:  # delete_entry moves back what it moved; the others go on
                log_warning(f"delete_entries: {base} not moved: {exc}", "SESSION")
                moved_here = False
            if not moved_here:
                failed.append(base)
                continue
            self._forget_deleted_entry(base)
            moved += 1
            if progress_cb:
                progress_cb(idx, total)
        dataset_available = self._refresh_after_delete()
        log_perf(
            f"delete_entries moved={moved} failed={len(failed)} total={total} in {time.perf_counter()-start:.3f}s"
        )
        return DeleteOutcome(moved, failed, dataset_available)

    def untag_by_reason(self, reason: Optional[str]) -> List[str]:
        """Remove the marks matching ``reason`` (every mark when None); return their bases.

        A reset (ViewerState.remove_marks): no override is recorded, so a later sweep may
        mark these images again.
        """
        bases = self.state.remove_marks(reason)
        if bases:
            self.mark_cache_dirty()
        return bases

    def record_deleted_entries(self, bases: Iterable[str]) -> bool:
        """Update the state after ``bases`` were moved to the trash outside delete_marked_entries.

        Each base is archived and cleared exactly as delete_marked_entries does, so restoring it
        brings its tags back. Returns True if the dataset still has pairs.
        """
        if not self.loader:
            return False
        for base in bases:
            self._forget_deleted_entry(base)
        return self._refresh_after_delete()

    def _forget_deleted_entry(self, base: str) -> None:
        """Archive the state of a base just moved to the trash, then drop it from the live state.

        The corner file of a candidate is deleted too: its corners are loaded first, so the
        archive carries them even when this session never read them, and a restore writes the
        file back. The session is dirty from then on: the archive is the only copy of those
        corners, so it is saved even when the operation stops right after (an error).
        """
        if self.state.is_calibration_marked(base):
            self.get_corners(base)
        self._archived_entries[base] = self.state.archive_base(base)
        self.state.forget_base(base)
        self._evict_pixmap_cache_entry(base)
        self.mark_cache_dirty()
        self.delete_corners(base)  # Use new method to delete from disk too

    def _refresh_after_delete(self) -> bool:
        """Bring the state in line with the loader after pairs left for the trash."""
        if not self.loader:
            return False
        dataset_available = self.loader.load_dataset()
        self._clear_pixmap_cache()
        self.state.signatures = {}
        if dataset_available:
            self._filter_state_by_loader()
            self._auto_mark_missing_pairs()
        else:
            # No pair left: no base keeps any state
            self.state.retain_bases(())
        self.state.rebuild_reason_counts()
        self.state.rebuild_calibration_summary()
        self.mark_cache_dirty()
        return dataset_available

    def restore_from_trash(self) -> int:
        """Restore every trashed pair of the dataset. A collection restores through each child's
        own session instead (DatasetActions._restore_collection)."""
        start = time.perf_counter()
        if not self.loader:
            return 0
        restored_pairs = self.loader.restore_from_trash()
        if restored_pairs == 0:
            return 0
        self._refresh_after_restore()
        log_perf(f"restore_from_trash restored={restored_pairs} in {time.perf_counter()-start:.3f}s")
        return restored_pairs

    def restore_from_trash_by_reason(self, reason: str) -> int:
        """Restore only the trashed pairs that were deleted with ``reason``.

        The files come back as in restore_from_trash, and the archived state of each
        restored pair is reinstated. Pairs deleted for other reasons stay in the trash
        and keep their archived state.
        """
        start = time.perf_counter()
        if not self.loader:
            return 0
        restored_pairs = self.loader.restore_from_trash_by_reason(reason)
        if restored_pairs == 0:
            return 0
        self._refresh_after_restore()
        log_perf(
            f"restore_from_trash_by_reason reason={reason} restored={restored_pairs} "
            f"in {time.perf_counter()-start:.3f}s"
        )
        return restored_pairs

    def _refresh_after_restore(self) -> None:
        """Bring the state in line with the loader after files came back from the trash."""
        if not self.loader:
            return
        dataset_available = self.loader.load_dataset()
        self._clear_pixmap_cache()
        if dataset_available:
            self._filter_state_by_loader()
            # Only archived bases that are back in the loader are reinstated.
            self._reinstate_archived_entries()
            self._auto_mark_missing_pairs()
        self.state.rebuild_reason_counts()
        self.state.rebuild_calibration_summary()
        self.mark_cache_dirty()

    def reset_dataset_pristine(self) -> bool:
        """Reset the open dataset: every trashed pair comes back, and the marks, the computed
        calibration and the caches go. The labels, the corner files (those of the candidates
        restored from the trash included) and the dataset note stay.

        Only what the app wrote goes: the trash loses its delete records and empty folders
        only (DatasetLoader.remove_trash_records), so a file that could not be restored stays
        in it, and no other folder of the dataset is touched.
        """
        start = time.perf_counter()
        if not self.loader or not self.dataset_path:
            return False
        dataset_path = Path(self.dataset_path)
        unreadable = self.unreadable_cache_files()
        if unreadable:
            # The reset deletes the cache file, and keeps the note it cannot read here: never.
            log_warning(f"reset_dataset_pristine: not reset, {', '.join(map(str, unreadable))} cannot be "
                        "read (it is kept as it is)", "SESSION")
            return False
        note = self.cache_service.load_dataset_entry().get("note")
        try:
            self.restore_from_trash()
        except Exception as exc:  # noqa: BLE001
            log_warning(f"reset_dataset_pristine: restore_from_trash failed: {exc}", "SESSION")
        left = self.loader.remove_trash_records()
        if left:
            log_warning(f"reset_dataset_pristine: {left} file(s) could not be restored and stay in "
                        f"{self.loader.to_delete_dir}", "SESSION")
        self.cache_service.clear_dataset_cache(dataset_path)
        # A restored candidate's corners came back in memory only (set_corners): write them now,
        # as the state that holds them is cleared below. After clearing the cache file, which
        # the reset replaces whatever it held, so no earlier conflict holds them back.
        self._write_dirty_corners()

        config = get_config()
        cache_files_to_remove = [
            get_config().dataset_cache_filename,  # image_labels.yaml
            config.calibration_intrinsic_filename,  # calibration_intrinsic.yaml
            config.calibration_extrinsic_filename,  # calibration_extrinsic.yaml
            config.calibration_errors_filename,  # .calibration_errors_cached.yaml
            config.calibration_report_cache_filename,  # .calibration_report_cache.yaml
            config.summary_cache_filename,  # .summary_cache.yaml
            config.labels_summary_cache_filename,  # .labels_summary_cache.yaml
        ]

        for filename in cache_files_to_remove:
            cache_file = dataset_path / filename
            try:
                if cache_file.exists():
                    cache_file.unlink()
            except OSError:
                pass
        if isinstance(note, str) and note.strip():
            # The note is the person's, not cached state: a cache file with the note alone.
            save_dataset_note(dataset_path, note)
        # Reuse existing loader to avoid double reload when nothing changed.
        if not self.loader.load_dataset():
            return False
        self.state.reset()
        self._dirty_corners.clear()
        self._pixmap_cache_order.clear()
        self._archived_entries.clear()
        self.cache_service.set_active_dataset(dataset_path)
        self.cache_dirty = False
        self.state.rebuild_reason_counts()
        self.state.rebuild_calibration_summary()
        # Its own calibration is gone: it now uses what it inherits, as after a reopen.
        self.reload_calibration()
        log_perf(
            f"reset_dataset_pristine path={dataset_path.name} trash_cleared={self.count_trash_pairs()==0} in {time.perf_counter()-start:.3f}s"
        )
        return True

    def count_trash_pairs(self) -> int:
        """Trashed pairs of the dataset, or of every child dataset of the collection."""
        source = self.image_source
        return source.count_trash_pairs() if source is not None else 0

    def apply_signatures(
        self,
        current_index: int,
        lwir_signature: Optional[bytes],
        vis_signature: Optional[bytes],
        mark_stamp: Dict[str, str],
    ) -> Tuple[bool, List[str]]:
        """Persist provided signatures and auto-mark duplicates if needed.

        ``mark_stamp`` is the provenance of the duplicate marks (origin sweep:duplicates): the
        sweep run's stamp, or a fresh one for an image scanned on its own.

        A base is compared with every base within the duplicate window on either side that
        already has its signatures, so a pair is found whichever of the two is applied last:
        the GUI applies results in completion order, not index order. In a collection only
        bases of the same child count: frames of different datasets are never duplicates.

        Returns (changed, duplicates): changed is True only when the signatures or a mark
        changed, so re-applying the same signatures reports no change; duplicates are the
        bases found to be duplicates by this call, whether or not their mark changed
        (set_mark_reason keeps an earlier mark). Only a mark change marks the cache dirty:
        signatures are runtime state and are never saved.
        """
        bases = self._image_bases()
        if current_index < 0 or current_index >= len(bases):
            return False, []
        base = bases[current_index]
        bucket = self.state.signatures.setdefault(base, {})
        signatures_changed = (
            bucket.get("lwir") != lwir_signature
            or bucket.get("visible") != vis_signature
        )
        store_signature(self.state.signatures, base, "lwir", lwir_signature)
        store_signature(self.state.signatures, base, "visible", vis_signature)
        if not (lwir_signature and vis_signature):
            return signatures_changed, []
        config = get_config()
        window = config.duplicate_window
        threshold = config.signature_threshold
        child_key = self._child_key(base)
        lo = max(0, current_index - window)
        hi = min(len(bases) - 1, current_index + window)
        duplicates: List[str] = []
        for idx in range(lo, hi + 1):
            other = bases[idx]
            if idx == current_index or other == base or self._child_key(other) != child_key:
                continue
            other_lwir = get_signature(self.state.signatures, other, "lwir")
            other_vis = get_signature(self.state.signatures, other, "visible")
            if not (other_lwir and other_vis):
                continue
            if signature_distance(lwir_signature, other_lwir) <= threshold and signature_distance(vis_signature, other_vis) <= threshold:
                for name in (base, other):
                    if name not in duplicates:
                        duplicates.append(name)
        marks_changed = self.state.apply_auto_marks({name: REASON_DUPLICATE for name in duplicates}, mark_stamp)
        if marks_changed:
            self.mark_cache_dirty()
        return signatures_changed or marks_changed > 0, duplicates

    def _child_key(self, base: str) -> Optional[str]:
        """Key of the collection child that owns *base*; None for a regular dataset."""
        if not self.collection:
            return None
        resolved = self.collection.resolve(base)
        if resolved is None:
            raise ValueError(f"Base {base!r} belongs to no child of collection {self.collection.name}")
        return resolved.child_key

    def _filter_state_by_loader(self) -> int:
        """Drop state entries for bases that are not present in the current loader/collection.

        Returns how many persisted entries (marks, calibration entries, overrides) were dropped.
        """
        image_bases = self._image_bases()
        if not image_bases:
            return 0
        before = self._persisted_entry_count()
        self.state.retain_bases(image_bases)
        return before - self._persisted_entry_count()

    def _persisted_entry_count(self) -> int:
        """Number of per-base entries the dataset cache stores: marks, calibration entries, overrides."""
        cd = self.state.cache_data
        return len(cd["marks"]) + len(cd["calibration"]) + len(cd["overrides"])

    def _auto_mark_missing_pairs(self) -> int:
        """Mark every base lacking one of its channels as missing_pair; return how many marks changed.

        Each call is one sweep run: its marks share one stamp (origin sweep:missing).
        """
        source = self.image_source
        if source is None:
            return 0

        # Always assign missing_counts (even if both are 0)
        self.state.missing_counts = source.missing_channel_counts()
        log_debug(f"_auto_mark_missing_pairs: missing_counts={self.state.missing_counts}", "SESSION")

        return self.state.apply_auto_marks({
            base: REASON_MISSING_PAIR
            for base, channels in source.channel_map.items()
            if 'lwir' not in channels or 'visible' not in channels
        }, stamp(sweep_origin("missing")))

    def prepare_display_pair(self, base: str, view_rectified: bool) -> Tuple[Optional[QPixmap], Optional[QPixmap]]:
        """Load and cache LWIR/visible pixmaps; optionally apply rectification.

        Note: We always load fresh pixmaps (no caching) because view modes
        (rectified, aligned) can change the output. The overlay orchestrator
        handles its own caching with proper invalidation.
        """
        def _load_channel(channel: str) -> Optional[QPixmap]:
            source = self.image_source
            if source is None:
                return None
            img_path = source.get_image_path(base, channel)
            if not img_path or not img_path.exists():
                # Every redraw comes here: debug only (the missing-pairs sweep reports these)
                log_debug(f"Missing {channel} image for base '{base}'", "SESSION")
                return None

            pixmap: Optional[QPixmap] = QPixmap(str(img_path))
            if pixmap is None or pixmap.isNull():
                log_warning(
                    f"Failed to decode {channel} image for base '{base}': {img_path}",
                    "SESSION",
                )
                return None

            if view_rectified:
                matrices = self.calibration_matrices(channel)
                if matrices:
                    log_debug(f"Applying undistort to {channel}: camera_matrix={type(matrices.get('camera_matrix'))}", "SESSION")
                    pixmap = undistort_pixmap(
                        pixmap,
                        matrices.get("camera_matrix"),
                        matrices.get("distortion"),
                    )
            return pixmap

        lwir_pm = _load_channel("lwir")
        vis_pm = _load_channel("visible")
        return lwir_pm, vis_pm

    def load_raw_pixmaps(self, base: str) -> Tuple[Optional[QPixmap], Optional[QPixmap]]:
        """Load raw (unrectified) pixmaps for calibration analysis.

        Returns:
            Tuple of (lwir_pixmap, visible_pixmap)
        """
        return self.prepare_display_pair(base, view_rectified=False)

    def _clear_pixmap_cache(self) -> None:
        self.state.pixmap_cache.clear()
        self._pixmap_cache_order.clear()

    def _evict_pixmap_cache_entry(self, base: str) -> None:
        self.state.pixmap_cache.pop(base, None)
        for key in list(self._pixmap_cache_order):
            if str(key).startswith(f"{base}:"):
                self._pixmap_cache_order.remove(key)

    def _hydrate_from_cache(self) -> None:
        """Load dataset cache and populate state."""
        if not self.dataset_path:
            return

        # Load cache from dataset-specific file
        cache_entry = self.cache_service.load_dataset_entry()
        if not cache_entry or not isinstance(cache_entry, dict):
            log_debug("No cache entry found for dataset", "SESSION")
            return

        # Also rebuilds the derived summaries (reason counts, calibration detection bins)
        self.state.hydrate(cache_entry)

        # Load archived entries (a copy: the session changes its own archive)
        archived_raw = cache_entry.get("archived", {})
        if isinstance(archived_raw, dict):
            self._archived_entries = deepcopy(archived_raw)

        # Count auto marks from unified format
        auto_mark_count = sum(1 for entry in self.state.cache_data["marks"].values()
                              if isinstance(entry, dict) and entry.get("auto", False))
        log_debug(f"Hydrated cache: {len(self.state.cache_data['marks'])} marks ({auto_mark_count} auto), sweep_flags={self.state.cache_data['sweep_flags']['duplicates']}", "SESSION")

    def clear_child_calibration_files(self) -> int:
        """Remove per-child calibration files after a collection-level calibration.

        A collection writes its solved calibration at the collection root; a child opened
        standalone would otherwise silently load its own (now stale) matrices instead. Only acts
        for collections — standalone datasets are never touched. Returns the number of files removed.
        """
        if not self.collection:
            return 0
        config = get_config()
        names = (
            config.calibration_intrinsic_filename,
            config.calibration_extrinsic_filename,
            config.calibration_errors_filename,
        )
        removed = 0
        for child_dir in self.collection.child_dirs.values():
            for name in names:
                path = child_dir / name
                try:
                    if path.exists():
                        path.unlink()
                        removed += 1
                        log_info(f"Removed stale child calibration: {child_dir.name}/{name}", "SESSION")
                except OSError as exc:
                    log_warning(f"Failed to remove stale child calibration {path}: {exc}", "SESSION")
        return removed

    def reload_calibration(self) -> Optional[CalibrationResolution]:
        """Load, from disk, the calibration the open dataset or collection uses (calibration_resolver).

        It resolves against _calibration_workspace_root(). A broken resolution leaves the matrices empty and carries its
        problem. With nothing open the calibration in memory is cleared and None is returned.
        """
        if self.dataset_path is None:
            self.loaded_calibration = None
            self._clear_calibration_memory()
            return None
        resolution = resolve_calibration(self.dataset_path, self._calibration_workspace_root())
        loaded = _empty_calibration(resolution)
        if not resolution.broken:
            try:
                loaded = load_calibration(resolution)
            except CalibrationReadError as exc:
                resolution = replace(resolution, intrinsic=None, extrinsic=None, problem=str(exc))
                loaded = _empty_calibration(resolution)
        self._apply_calibration(loaded)

        if resolution.broken:
            log_warning(f"Calibration ({resolution.source.value}) cannot be used: {resolution.problem}", "SESSION")
        elif resolution.inherited:
            where = calibration_source_text(resolution.source.value, resolution.source_dataset,
                                            source_dir=resolution.source_dir)
            log_info(f"Using the calibration {where} ({resolution.source_dir})", "SESSION")
        elif loaded.matrices or loaded.extrinsic:
            log_info(f"Loaded own calibration: {sorted(loaded.matrices)}"
                     f"{' + extrinsic' if loaded.extrinsic else ''}", "SESSION")
        return resolution

    def _calibration_workspace_root(self) -> Optional[Path]:
        """The root the open folder's calibration resolves against, for a reload and an import alike.

        The session's workspace root when the folder lies inside it, else the nearest folder
        holding a workspace settings file (find_workspace_root), else None (no known workspace).
        """
        folder = Path(self.dataset_path).resolve()
        if self.workspace_root is not None:
            root = Path(self.workspace_root).resolve()
            if is_inside(root, folder):
                return root
        return find_workspace_root(folder)

    def import_calibration(self, path: Path) -> CalibrationResolution:
        """Apply the complete calibration of one file, for this session only (nothing is written).

        It replaces the whole calibration in memory (load_imported_calibration): never mixed
        with another source. Raises CalibrationReadError, with nothing changed, when the file
        cannot be read, is not valid or does not hold a complete calibration.
        """
        loaded = load_imported_calibration(path, self.dataset_path, self._calibration_workspace_root())
        self._apply_calibration(loaded)
        where = calibration_source_text(loaded.resolution.source.value, loaded.resolution.source_dataset)
        log_info(f"Using the calibration {where} ({loaded.resolution.source_dataset})", "SESSION")
        return loaded.resolution

    def _clear_calibration_memory(self) -> None:
        """Forget the reprojection errors of the previous calibration (loaded_calibration holds the rest)."""
        cd = self.state.cache_data
        for bucket in cd["reproj_errors"].values():
            bucket.clear()
        cd["extrinsic_errors"].clear()

    def _apply_calibration(self, loaded: LoadedCalibration) -> None:
        """Make ``loaded`` the calibration in use, replacing all of the previous one.

        The matrices and extrinsic in memory become its own and the reprojection errors are
        cleared, so memory matches what a reopen loads. The errors cache
        (.calibration_errors_cached.yaml) is read only for the dataset's own calibration: any
        other was solved on other images.
        """
        self.loaded_calibration = loaded
        self._clear_calibration_memory()
        if loaded.resolution.source is CalibrationSource.OWN and not loaded.resolution.broken:
            self._load_calibration_errors()

    def _load_calibration_errors(self) -> None:
        """Per-view and per-pair reprojection errors from the dataset's errors cache file."""
        errors_path = self.dataset_path / get_config().calibration_errors_filename
        errors_data = load_yaml(errors_path)
        if not errors_data:
            return
        cd = self.state.cache_data
        for channel in CHANNEL_DIR_NAMES:
            channel_errors = (errors_data.get("channels") or {}).get(channel) or {}
            per_view = channel_errors.get("per_view_errors", {})
            if isinstance(per_view, dict):
                for base, err in per_view.items():
                    if isinstance(err, (int, float)):
                        cd["reproj_errors"].setdefault(channel, {})[base] = float(err)
        per_pair = (errors_data.get("stereo") or {}).get("per_pair_errors", [])
        if isinstance(per_pair, list):
            for entry in per_pair:
                if isinstance(entry, dict) and isinstance(entry.get("base"), str):
                    reproj = entry.get("stereo_reproj_error")
                    if isinstance(reproj, (int, float)):
                        cd["extrinsic_errors"][entry["base"]] = float(reproj)
        log_info(f"Loaded calibration errors from {errors_path.name}", "SESSION")

    def _reconcile_corner_files(self) -> int:
        """Bring the calibration entries in line with the corner files on disk; return how many changed.

        A corner file is the output of a chessboard detection (GUI or CLI). The files of the
        dataset, or of every child of a collection (under the namespaced base), are read. Only
        images of the dataset count, and only those whose entry has no results yet are read:
        a base without an entry becomes an automatic candidate, an entry without results gets
        them (ViewerState.reconcile_calibration_with_corner_file). Every other entry is left
        as it is.
        """
        source = self.image_source
        if source is None or not self.dataset_path:
            return 0
        changed = 0
        for ref in source_refs(self.dataset_path, source):
            in_loader = set(ref.loader.image_bases)
            for local_base in list_images_with_corners(ref.path):
                base = namespaced_base(ref.key, local_base)
                if local_base not in in_loader or self.state.get_calibration_results(base):
                    continue
                corners = load_corners(ref.path, local_base)
                if corners is None:
                    log_warning(f"[CONSISTENCY] Unreadable corner file for {base}: entry left as it is", "SESSION")
                    continue
                if self.state.reconcile_calibration_with_corner_file(base, corners):
                    changed += 1
        if changed:
            log_info(f"[CONSISTENCY] Restored {changed} calibration entries from corner files", "SESSION")
        return changed

    def _reinstate_archived_entries(self) -> None:
        """Restore archived entries after images are restored from trash.

        Only the archived bases that are back in the loader are reinstated, verbatim
        (ViewerState.restore_base); the others stay archived. Archived corners are written
        back to their corner file through set_corners (the file was deleted with the pair);
        set_corners goes first so that restore_base still brings the entry back verbatim
        (has_interp included). reproj_errors and extrinsic_errors are not archived: both
        are regenerated from .calibration_errors_cached.yaml on load (single source).
        """
        if not self._archived_entries or not self.loader:
            return
        valid_bases = set(self.loader.image_bases)
        restored = [base for base in self._archived_entries if base in valid_bases]
        for base in restored:
            archived = self._archived_entries.pop(base)
            corners = (archived.get("calibration") or {}).get("corners")
            if corners is not None:
                self.set_corners(base, corners)
            self.state.restore_base(base, archived)
        if restored:
            log_info(f"Reinstated {len(restored)} archived entries", "SESSION")

    def build_outlier_rows(self, bases: Iterable[str]) -> List[Dict[str, Any]]:
        """Build outlier table rows with reprojection errors and inclusion status.

        Args:
            bases: Image base names to include in the outlier table.

        Returns:
            List of dicts with keys:
            - base: image base name
            - lwir, visible, stereo: reprojection errors (float or None)
            - include_lwir, include_visible, include_stereo: inclusion flags (bool)
        """
        reproj_errors = self.state.cache_data.get("reproj_errors", {})
        lwir_errs = reproj_errors.get("lwir", {})
        vis_errs = reproj_errors.get("visible", {})
        stereo_errs = self.state.cache_data.get("extrinsic_errors", {})

        # Get outlier flags per channel from calibration data
        outliers_lwir = self.state.calibration_outliers_intrinsic.get("lwir", set())
        outliers_vis = self.state.calibration_outliers_intrinsic.get("visible", set())
        outliers_stereo = self.state.calibration_outliers_extrinsic

        rows: List[Dict[str, Any]] = []
        for base in bases:
            is_marked = self.state.is_calibration_marked(base)
            is_outlier_lwir = base in outliers_lwir
            is_outlier_vis = base in outliers_vis
            is_outlier_stereo = base in outliers_stereo

            rows.append({
                "base": base,
                "lwir": lwir_errs.get(base) if isinstance(lwir_errs, dict) else None,
                "visible": vis_errs.get(base) if isinstance(vis_errs, dict) else None,
                "stereo": stereo_errs.get(base) if isinstance(stereo_errs, dict) else None,
                "include_lwir": is_marked and not is_outlier_lwir,
                "include_visible": is_marked and not is_outlier_vis,
                "include_stereo": is_marked and not is_outlier_stereo,
            })

        return rows


class DatasetWriteStatus(Enum):
    """What write_dataset did with one dataset. The skips for the lock are the
    dataset_lock.LockRefusal members, by value: DatasetWriteStatus(refusal.value)."""
    WRITTEN = "written"          # changed, and saved (or it had nothing left to save)
    UNCHANGED = "unchanged"      # the operation changed nothing: not saved
    NOT_LOADED = "not_loaded"    # the folder holds no dataset
    IN_USE = LockRefusal.IN_USE.value            # skipped: another process on this computer holds it
    FOREIGN = LockRefusal.FOREIGN.value          # skipped: its lock names a program on another computer
    UNAVAILABLE = LockRefusal.UNAVAILABLE.value  # skipped: it cannot be locked (read-only, no permission)
    UNREADABLE = "unreadable"    # skipped: its cache file cannot be read (kept as it is, never saved)
    NOT_SAVED = "not_saved"      # changed, but the save was not written (conflict, refused, failed)


# The statuses of a dataset skipped because it could not be locked.
LOCKED_OUT = frozenset(DatasetWriteStatus(refusal.value) for refusal in LockRefusal)
# The statuses of a dataset skipped without running the operation (reported, not a failure).
SKIPPED = LOCKED_OUT | {DatasetWriteStatus.UNREADABLE}


@dataclass(frozen=True)
class DatasetWriteOutcome:
    path: Path
    status: DatasetWriteStatus
    changed: int = 0  # what the operation reported (0 when it did not run)
    detail: str = ""  # why it was skipped: the lock error (IN_USE, FOREIGN, UNAVAILABLE)


@dataclass
class DatasetsWriteOutcome:
    """write_dataset outcomes of many datasets: what was written, skipped or not saved."""
    changed: int = 0  # sum of what the operation reported
    written: List[Path] = field(default_factory=list)  # datasets the operation changed, saved
    in_use: List[Path] = field(default_factory=list)  # skipped: another process held them
    foreign: List[Path] = field(default_factory=list)  # skipped: locked by a program on another computer
    unavailable: List[Path] = field(default_factory=list)  # skipped: cannot be locked (read-only, no permission)
    unreadable: List[Path] = field(default_factory=list)  # skipped: their cache file cannot be read
    # changed but their save was not written (cache_service: conflict, refused or failed)
    not_saved: List[Path] = field(default_factory=list)

    def add(self, outcome: DatasetWriteOutcome) -> None:
        """Count one dataset's outcome (not thread-safe: parallel callers serialize it)."""
        self.changed += outcome.changed
        listed = {
            DatasetWriteStatus.WRITTEN: self.written,
            DatasetWriteStatus.IN_USE: self.in_use,
            DatasetWriteStatus.FOREIGN: self.foreign,
            DatasetWriteStatus.UNAVAILABLE: self.unavailable,
            DatasetWriteStatus.UNREADABLE: self.unreadable,
            DatasetWriteStatus.NOT_SAVED: self.not_saved,
        }.get(outcome.status)
        if listed is not None:
            listed.append(outcome.path)

    def has_skipped(self) -> bool:
        """Whether some dataset was skipped (locked, unreadable cache file) or not saved."""
        return bool(self.in_use or self.foreign or self.unavailable or self.unreadable or self.not_saved)

    def with_skipped(self, message: str, root: Optional[Path] = None, *, separator: str = ". ") -> str:
        """``message`` plus the datasets skipped or not saved, named under ``root`` (the one
        report of every workspace and collection write, ui_messages.with_skipped_datasets)."""

        def names(paths: List[Path]) -> List[str]:
            return sorted(dataset_display_name(path, root) for path in paths)

        return with_skipped_datasets(message, names(self.in_use), names(self.unavailable),
                                     names(self.not_saved), foreign=names(self.foreign),
                                     unreadable=names(self.unreadable), separator=separator)


def write_dataset(path: Path, operation: Callable[[DatasetSession], int]) -> DatasetWriteOutcome:
    """Run ``operation`` on one dataset in its own headless session and save it if it changed.

    operation returns how many items it changed (0: nothing to save). The dataset is locked
    by the load: one another process holds is skipped (IN_USE, or FOREIGN for a lock from
    another computer), and so is one that cannot be locked (UNAVAILABLE). One whose cache
    file cannot be read is skipped before the operation runs (UNREADABLE): the operation
    would work on an empty state and could not save it, so the file is kept as it is. A
    changed dataset is WRITTEN only when its save was written (or it had nothing left to
    save); otherwise NOT_SAVED (changed on disk by another writer since it was loaded here,
    or a write error: save_dataset_cache_file). The session is reset afterwards, which
    releases the lock. Any other error of the load or the operation propagates.
    """
    session = DatasetSession()
    try:
        if not session.load(path):
            return DatasetWriteOutcome(path, DatasetWriteStatus.NOT_LOADED)
        unreadable = session.unreadable_cache_files()
        if unreadable:
            detail = "; ".join(f"{cache}: {why}" for cache, why in unreadable.items())
            log_warning(f"Skipped {path}: its cache file cannot be read ({detail})", "SESSION")
            return DatasetWriteOutcome(path, DatasetWriteStatus.UNREADABLE, detail=detail)
        changed = operation(session)
        if not changed:
            return DatasetWriteOutcome(path, DatasetWriteStatus.UNCHANGED)
        payload = session.snapshot_cache_payload()
        if payload is None or write_cache_payload(payload).status == SAVE_WRITTEN:
            return DatasetWriteOutcome(path, DatasetWriteStatus.WRITTEN, changed)
        return DatasetWriteOutcome(path, DatasetWriteStatus.NOT_SAVED, changed)
    except (DatasetInUseError, LockUnavailableError) as exc:
        refusal = lock_skip(exc).refusal
        log = log_warning if refusal is LockRefusal.UNAVAILABLE else log_info
        log(f"Skipped {path}: {exc}", "SESSION")
        return DatasetWriteOutcome(path, DatasetWriteStatus(refusal.value), detail=str(exc))
    finally:
        session.reset_state()


def write_datasets(paths: Iterable[Path], operation: Callable[[DatasetSession], int]) -> DatasetsWriteOutcome:
    """write_dataset on each dataset in turn, the outcomes counted together."""
    outcome = DatasetsWriteOutcome()
    for path in paths:
        outcome.add(write_dataset(path, operation))
    return outcome
