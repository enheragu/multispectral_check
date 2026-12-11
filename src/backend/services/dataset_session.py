"""Encapsulate dataset lifecycle, cache persistence, and destructive actions.

A session holds the dataset_lock of what it has loaded (a collection: of every child) from
load() until it loads something else or reset_state(): every session writes its dataset,
so none works on one that another process holds.
"""
from __future__ import annotations

import itertools
import time
from copy import deepcopy
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import (TYPE_CHECKING, Any, Callable, Collection, Dict, Iterable, List,
                    Optional, Sequence, Set, Tuple)

from PyQt6.QtGui import QPixmap

from backend.dataset_layout import CHANNEL_DIR_NAMES, has_channel_dir, namespaced_base
from backend.dataset_loader import DatasetLoader
from backend.services import dataset_lock
from backend.services.cache_service import (SAVE_WRITTEN, CachePersistPayload, CacheService, CornerChange,
                                            SaveBase, SaveOutcome, save_recovery_copy, save_refused)
from backend.services.cache_writer import write_cache_payload
from backend.services.calibration.calibration_resolver import (CalibrationReadError,
                                                               CalibrationResolution,
                                                               CalibrationSource,
                                                               LoadedCalibration,
                                                               load_calibration,
                                                               load_imported_calibration,
                                                               resolve_calibration)
from backend.services.calibration.calibration_views import intrinsics_for_image
from backend.services.calibration_corners_io import (apply_corner_change,
                                                     list_images_with_corners,
                                                     load_corners)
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
from backend.utils.cache import DatasetCache
from backend.utils.calibration import undistort_pixmap
from backend.utils.duplicates import (get_signature, image_signature,
                                      incomplete_sweep_message,
                                      signature_distance, store_signature)
from common.log_utils import log_debug, log_error, log_info, log_perf, log_warning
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

# Tokens of the corner changes of every session (CornerChange.token): unique in the process.
_CORNER_CHANGE_TOKENS = itertools.count(1)

# Why a dataset cache file of what is loaded cannot be saved now (DatasetSession.unsavable_cache_files).
CANNOT_SAVE_UNREADABLE = "unreadable"  # it could not be read when it was opened: kept as it is
CANNOT_SAVE_CONFLICT = "conflict"      # another program changed it since it was read here
CANNOT_SAVE_FAILED = "failed"          # its last save did not reach the disk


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
        # Image bases whose corner file is still to write or delete -> the token of their last
        # change (CornerChange.token): pending until a save wrote that change (_settle_corner_changes).
        self._dirty_corners: Dict[str, int] = {}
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

        # Corner files a CLI wrote into the children become entries; the session is then
        # dirty and distribute_to_children saves the children whose entries changed (a
        # collection has no cache of its own).
        if self._reconcile_corner_files():
            self.mark_cache_dirty()
        self.reload_calibration()
        # As opening a dataset does: the entries of pairs no longer there go, and the missing
        # pairs are tagged; saved unless a child's cache file cannot be read (see load()).
        changes = self._filter_state_by_loader() + self._auto_mark_missing_pairs()
        if changes and not self.unreadable_cache_files():
            self.mark_cache_dirty()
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

    def mark_sweep_done(self, sweep_type: str, *, failed_bases: Iterable[str] = ()) -> None:
        """Record a sweep that went through every image but ``failed_bases`` (images that could
        not be read), and mark the cache dirty, so the flag is saved.

        A dataset records it only when no image failed. In a collection, each child swept
        whole records it (the collection shows it once every child with pairs has it), as the
        Workspace sweep does dataset by dataset. A dataset or child without pairs records
        nothing: the sweep went through no image.

        The only production way to record a sweep, and always the caller's job: the code that
        runs a sweep (run_*_sweep, the GUI sweep managers and handlers) calls it only for a
        sweep that went to its end, never for a cancelled one; the apply_* methods only mark.
        Sweep types: duplicates, missing, quality, patterns.
        """
        failed = set(failed_bases)
        if self.collection is not None:
            failed_children = {self._child_key(base) for base in failed}
            swept = [key for key in self.collection.child_dirs
                     if key not in failed_children and self.collection.child_has_pairs(key)]
            if not swept:
                return
            self.collection.record_sweep_done(sweep_type, swept)
            self.state.cache_data["sweep_flags"][sweep_type] = self.collection.sweep_flags[sweep_type]
        else:
            if failed or not self.has_images():
                return
            self.state.mark_sweep_done(sweep_type)
        self.mark_cache_dirty()
        log_debug(f"Marked sweep '{sweep_type}' as done: {self.state.cache_data['sweep_flags']}", "SESSION")

    # ------------------------------------------------------------------
    # Sweep operations (dataset owns and executes sweeps on its images)
    # ------------------------------------------------------------------
    def run_missing_pair_sweep(self) -> None:
        """Mark every base lacking one of its channels as missing_pair (_auto_mark_missing_pairs).

        Records the sweep, except in a dataset or collection child whose missing pairs cannot
        be told (incomplete_datasets).
        """
        if self._auto_mark_missing_pairs():
            self.mark_cache_dirty()
        self.mark_sweep_done('missing', failed_bases=self._bases_of_incomplete_datasets())

    def incomplete_datasets(self) -> Dict[Path, List[str]]:
        """Folders of the open dataset or collection children whose missing pairs cannot be
        told -> why (DatasetLoader.channel_problems): a channel folder missing, without
        images or unreadable. Their pairs are never tagged missing_pair."""
        if self.collection is not None:
            return {ref.path: problems for ref in self.collection.child_refs()
                    if (problems := ref.loader.channel_problems())}
        if self.loader is not None and self.dataset_path is not None:
            problems = self.loader.channel_problems()
            if problems:
                return {Path(self.dataset_path): problems}
        return {}

    def _bases_of_incomplete_datasets(self) -> Set[str]:
        """The open bases that belong to a dataset of incomplete_datasets."""
        if self.collection is not None:
            keys = {ref.key for ref in self.collection.child_refs() if ref.loader.channel_problems()}
            if not keys:
                return set()
            return {base for base in self._image_bases() if self._child_key(base) in keys}
        if self.loader is not None and self.loader.channel_problems():
            return set(self._image_bases())
        return set()

    def run_pattern_sweep(
        self,
        matcher: PatternMatcher,
        cancel_check: Optional[Callable[[], bool]] = None,
        reporter: Optional["ProgressReporter"] = None,
        failed_bases: Optional[List[str]] = None,
    ) -> int:
        """Mark the dataset or collection images that match one of matcher's patterns.

        The same matching loop (match_patterns) and marking (apply_pattern_matches) as the
        GUI sweep. A cancelled sweep keeps the marks found so far and leaves the sweep
        flag unset; so does an image that cannot be decoded (skipped, as in
        run_duplicate_sweep). Returns the number of images that match, marked or not.

        Args:
            matcher: PatternMatcher instance with loaded patterns
            cancel_check: Optional callable that returns True if operation should be cancelled
            reporter: Optional progress reporter for GUI/terminal feedback (advanced per image)
            failed_bases: Optional list that receives the bases whose images failed, so the
                caller can report an incomplete sweep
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

        failed: List[str] = []
        matched, complete = match_patterns(
            self.image_source, bases, matcher, cancel_check=should_cancel, on_progress=on_progress,
            failed_bases=failed)
        self.apply_pattern_matches(matched, stamp(sweep_origin("patterns")))
        if failed:
            log_warning(incomplete_sweep_message(failed, len(bases), sweep="Pattern"), "SESSION")
            if failed_bases is not None:
                failed_bases.extend(failed)
        if complete:
            self.mark_sweep_done('patterns', failed_bases=failed)
        return len(matched)

    def apply_pattern_matches(self, matched: Dict[str, str], mark_stamp: Dict[str, str]) -> int:
        """Mark each matched base with 'pattern:<name>' (the pattern that matched).

        Automatic marks follow set_mark_reason's rules: an existing mark or an override is
        never replaced. A base that is no longer open (moved to the trash while the sweep
        ran) is not marked. ``mark_stamp`` is the sweep run's stamp (origin sweep:patterns).
        Only marks: the caller records the sweep (mark_sweep_done) when every image was
        matched. Returns the number of marks set.
        """
        present = set(self._image_bases())
        match_count = self.state.apply_auto_marks(
            {base: f"{REASON_PATTERN}:{pattern_name}" for base, pattern_name in matched.items()
             if base in present}, mark_stamp)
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
        Execute duplicate detection sweep on dataset images, from fresh signatures (those of
        an earlier sweep are dropped: an image may have changed since).
        Auto-marks cache dirty. The sweep is recorded as done only when every image was
        processed: a cancelled sweep leaves the flag unset, and so does an image that cannot
        be read (a file that exists but cannot be decoded). Such an image is skipped and the
        sweep goes on, so the duplicates found in the other images are kept and saved.
        Returns how many images repeat an earlier one (the first copy is not counted),
        marked or not.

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
        self.state.signatures = {}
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
                # Images go in order: a repeat found now is this image (later ones have no
                # signature yet)
                if base in duplicates:
                    dup_count += 1

            if reporter:
                reporter.advance(suffix=f"dups: {dup_count}")

        if needs_save:
            self.mark_cache_dirty()
        if failed:
            log_warning(incomplete_sweep_message(failed, total), "SESSION")
            if failed_bases is not None:
                failed_bases.extend(failed)
        if not cancelled:
            if not failed:
                self.settle_duplicate_marks()
            self.mark_sweep_done('duplicates', failed_bases=failed)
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
        images are still marked, and the flag stays unset. Returns (blurry_count, motion_count)
        as apply_quality_marks.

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
        self.mark_sweep_done('quality', failed_bases=failed)
        return counts

    def apply_quality_marks(self, records: Sequence[QualityRecord], mark_stamp: Dict[str, str]) -> Tuple[int, int]:
        """Mark the blur/motion candidates among the measured records (classify_quality).

        Each dataset is judged on its own: in a collection, every child's records are
        classified apart, against that child's own median and spread, as the Workspace sweep
        does dataset by dataset. Automatic marks follow set_mark_reason's rules: an existing
        mark or an override is never replaced. ``mark_stamp`` is the sweep run's stamp (origin
        sweep:quality). Only marks: the caller records the sweep (mark_sweep_done) when every
        image was measured. Returns (blurry_count, motion_count) of the candidates found,
        marked or not.
        """
        groups: Dict[Optional[str], List[QualityRecord]] = {}
        for record in records:
            groups.setdefault(self._child_key(record.base), []).append(record)
        reasons: Dict[str, str] = {}
        for group in groups.values():
            reasons.update(classify_quality(group))
        changed = self.state.apply_auto_marks(reasons, mark_stamp)
        if changed:
            self.mark_cache_dirty()
        found = list(reasons.values())
        return found.count(REASON_BLURRY), found.count(REASON_MOTION)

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

    def unsavable_cache_files(self) -> Dict[Path, str]:
        """Cache files of what is loaded that a save would not write into the dataset now ->
        why: CANNOT_SAVE_UNREADABLE, CANNOT_SAVE_CONFLICT (another program changed it since it
        was read here, or an earlier save found that) or CANNOT_SAVE_FAILED (its last save did
        not reach the disk). An operation that moves, restores, untags or resets pairs records
        them in that file (the archive of a trashed pair, the state of a restored one), so the
        viewer refuses it while the file it touches is listed (OperationGuard). A stat per file,
        no lock: it never waits for a save in progress."""
        found: Dict[Path, str] = {}
        for path, base in self.save_bases().items():
            if base.unreadable is not None:
                found[path] = CANNOT_SAVE_UNREADABLE
            elif base.failed:
                found[path] = CANNOT_SAVE_FAILED
            elif save_refused(path, base):
                found[path] = CANNOT_SAVE_CONFLICT
        return found

    def unsaved_cache_files(self) -> List[Path]:
        """Cache files of what is loaded whose changes made here are on disk nowhere: the last
        save did not reach the file (SaveBase.failed: it failed or raised), or a refused save
        (conflict, unreadable) could not write its conflict copy either. Closing the dataset
        now would lose them: the viewer asks first (Retry, Save a copy, Discard)."""
        return [path for path, base in self.save_bases().items()
                if base.failed or (base.conflicted and base.copy_target is not None
                                   and base.conflict_path is None)]

    def save_recovery_copies(self, folder: Path, cache_files: Iterable[Path]) -> Tuple[List[Path], List[Path]]:
        """Keep in ``folder`` (chosen by the user) the changes made here to ``cache_files``
        (unsaved_cache_files), one recovery copy each (cache_service.save_recovery_copy): the
        entry a save would write now, and the corner files not written into that dataset.
        Nothing is written into the datasets. Returns (copies written, cache files whose copy
        could not be written)."""
        self._settle_corner_changes()
        pending_corners = {dataset_dir: {local_base: change.corners for local_base, change in changes.items()
                                         if change.corners is not None}
                           for dataset_dir, changes in self._pending_corner_changes().items()}
        written: List[Path] = []
        failed: List[Path] = []
        for cache_path in cache_files:
            entry = self._entry_to_save(cache_path)
            copy = None if entry is None else save_recovery_copy(
                folder, cache_path, entry, pending_corners.get(cache_path.parent, {}))
            (written if copy is not None else failed).append(copy if copy is not None else cache_path)
        return written, failed

    def _entry_to_save(self, cache_path: Path) -> Optional[DatasetCache]:
        """The entry a save of ``cache_path`` (the dataset's, or a collection child's) would
        write now; None for a file of nothing loaded."""
        cd = self.state.cache_data
        if self.loaded_kind == "collection" and self.collection is not None:
            return self.collection.child_entry_to_save(cache_path.parent, cd["marks"], cd["calibration"],
                                                       cd["overrides"])
        if self.dataset_path is None or cache_path not in self.cache_service.save_bases():
            return None
        self.cache_service.snapshot_state(self.state, self._archived_entries, self.total_pairs())
        return deepcopy(self.cache_service.load_dataset_entry())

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
        (cache_dirty), a corner file not written yet (_dirty_corners: a save in another thread
        may have written it meanwhile, which the next save settles first), or a cache file whose
        last save did not reach the disk (SaveBase.failed: it failed or raised). So a save that
        did not happen is made again by the next one, and by the save at close."""
        return (self.cache_dirty or bool(self._dirty_corners)
                or any(base.failed for base in self.save_bases().values()))

    def snapshot_cache_payload(self) -> Optional[CachePersistPayload]:
        """The open dataset's cache write (None: nothing to save), with its corner files still
        to write or delete (_pending_corner_changes): the save makes them right after it writes
        the dataset file (cache_service.save_dataset_cache_file). A collection has no cache of
        its own: it saves with distribute_to_children()."""
        if self.loaded_kind == "collection":
            raise RuntimeError("A collection has no cache payload: use distribute_to_children()")
        self._settle_corner_changes()
        if not self.has_unsaved_changes:
            return None
        if not self.dataset_path:
            self.cache_dirty = False
            return None

        # Simplified: snapshot_state now takes ViewerState directly
        self.cache_service.snapshot_state(
            self.state,
            self._archived_entries,
            self.total_pairs(),
        )
        payload = self.cache_service.build_persist_payload(
            self._pending_corner_changes().get(self.dataset_path, {}))
        self.cache_dirty = False
        return payload

    def distribute_to_children(self) -> List[SaveOutcome]:
        """Save an open collection: write each child's slice of the state back to it
        (Collection.distribute_to_children), changed corner files included.

        Returns the outcome of every child save attempted; empty when nothing changed.
        """
        if self.loaded_kind != "collection" or self.collection is None:
            raise RuntimeError("distribute_to_children() needs an open collection")
        self._settle_corner_changes()
        if not self.has_unsaved_changes:
            return []
        if not self._collection_save_logged:
            log_debug("Collection save: changes distributed to children", "SESSION")
            self._collection_save_logged = True
        # Corners are stored in child datasets: each child's follow its save
        corner_changes = self._pending_corner_changes()
        self.cache_dirty = False
        cd = self.state.cache_data
        outcomes = self.collection.distribute_to_children(
            cd["marks"], cd["calibration"], cd["overrides"], corner_changes=corner_changes,
        )
        self._settle_corner_changes()
        return outcomes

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
        self._dirty_corners[base] = next(_CORNER_CHANGE_TOKENS)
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
        """Get corners for an image (lazy load from disk if needed).

        A base whose corners changed and are not written yet is answered from memory only: its
        file on disk is about to be replaced or deleted (_pending_corner_changes)."""
        loaded = self.state.cache_data["_corners"]
        if base in loaded:
            log_debug(f"get_corners({base}): Found in memory", "SESSION")
            return loaded[base]
        if base in self._dirty_corners:
            return None  # dropped (delete_corners): the file goes with the next save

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
        """Drop the corners of an image: from memory now, and its corner file with the next save.

        The file goes when the dataset file that no longer lists the candidate is saved (right
        after it, by that save: cache_service.save_dataset_cache_file), never earlier: a corner
        file of an image that is not a candidate makes it one again at the next open
        (_reconcile_corner_files), so the two change together. While the dataset's saves are
        not written (a conflict, an unreadable or failed file), the file stays: it belongs to
        the version on disk, kept as it is.
        """
        log_debug(f"delete_corners({base})", "SESSION")
        self.state.cache_data["_corners"].pop(base, None)
        self._dirty_corners[base] = next(_CORNER_CHANGE_TOKENS)
        self.mark_cache_dirty()

    def set_calibration_candidate(self, base: str, enabled: bool, *, origin: str) -> bool:
        """Make ``base`` a calibration candidate, or stop it being one; return whether it changed.

        One step for the entry (ViewerState.set_calibration_candidate), the corner file and
        the unsaved changes: unmarking drops the corners too (delete_corners), so the corner
        file leaves the dataset with the save of the entry that no longer lists the candidate.
        A new candidate has no corners until its detection runs (record_calibration_detection).
        """
        if not self.state.set_calibration_candidate(base, enabled, origin=origin):
            return False
        if not enabled:
            self.delete_corners(base)
        self.mark_cache_dirty()
        return True

    def _pending_corner_changes(self) -> Dict[Path, Dict[str, CornerChange]]:
        """The corner files still to write into their datasets, or to delete (delete_corners), by
        dataset folder: local base -> CornerChange (a copy of the corners as held here, None to
        delete the file). They stay pending until a save writes them (_settle_corner_changes).

        A corner file follows its dataset's cache file: the save makes these changes right after
        it writes that file, under the same lock, or keeps the corners to write next to its
        conflict copy when it does not write it (cache_service.save_dataset_cache_file). Each
        file keeps the stamp its corners carry under "provenance": the one load_corners read
        from the file, or the one record_calibration_detection gave a new detection (none for
        corners found before provenance existed).
        """
        changes: Dict[Path, Dict[str, CornerChange]] = {}
        for base, token in list(self._dirty_corners.items()):
            location = self._corners_location(base)
            if location is None:
                del self._dirty_corners[base]
                continue
            corners = self.state.cache_data["_corners"].get(base)
            changes.setdefault(location[0], {})[location[1]] = CornerChange(deepcopy(corners), token)
        return changes

    def _settle_corner_changes(self) -> None:
        """Drop the corner changes that a save wrote into their dataset (SaveBase.take_written_corners).

        A save may run in another thread (the viewer's background flush), so it records what it
        wrote and the session settles it here, before the next save is taken. A base changed
        again since that save keeps its newer change pending (its token differs).
        """
        written: Set[int] = set()
        for base in self.save_bases().values():
            written |= base.take_written_corners()
        if not written:
            return
        for image_base, token in list(self._dirty_corners.items()):
            if token in written:
                del self._dirty_corners[image_base]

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

        The corner file of a candidate goes too, with the save of the archive (delete_corners):
        its corners are loaded first, so the archive carries them even when this session never
        read them, and a restore writes the file back. The session is dirty from then on: the archive is the only copy of those
        corners, so it is saved even when the operation stops right after (an error).
        """
        if self.state.is_calibration_marked(base):
            self.get_corners(base)
        self._archived_entries[base] = self.state.archive_base(base)
        self.state.forget_base(base)
        self._evict_pixmap_cache_entry(base)
        self.mark_cache_dirty()
        self.delete_corners(base)  # the corner file goes with the save of the archive that holds it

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
        self.mark_cache_dirty()

    def reset_dataset_pristine(self) -> bool:
        """Reset the open dataset: every trashed pair comes back, and the marks, the computed
        calibration and the caches go. The labels, the corner files (those of the candidates
        restored from the trash included) and the dataset note stay.

        Only what the app wrote goes: the trash loses its delete records and empty folders
        only (DatasetLoader.remove_trash_records), so a file that could not be restored stays
        in it, and no other folder of the dataset is touched. A pair left in the trash keeps
        its archived state, the only copy of its marks and corners: the reset writes it back
        into the dataset file, so a later restore still brings them back. How many pairs were
        left is logged, and count_trash_pairs gives it afterwards.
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
        # A restored candidate's corners came back in memory only (set_corners), and other
        # corner changes may not be saved yet: taken now, as the state that holds them is
        # cleared below.
        self._settle_corner_changes()
        corner_changes = self._pending_corner_changes().get(self.dataset_path, {})
        left_files = self.loader.remove_trash_records()
        left_pairs = self.loader.trash_bases()
        kept_archive = {base: entry for base, entry in self._archived_entries.items() if base in left_pairs}
        if left_pairs:
            log_warning(f"reset_dataset_pristine: {len(left_pairs)} pair(s) could not be restored ({left_files} "
                        f"file(s) stay in {self.loader.to_delete_dir}); their archived state ({len(kept_archive)} "
                        "with marks or corners) is kept, so a later restore brings it back", "SESSION")
        self.cache_service.clear_dataset_cache(dataset_path)
        # After clearing the cache file, which the reset replaces whatever it held, so no
        # earlier conflict holds them back.
        for local_base, change in corner_changes.items():
            if not apply_corner_change(dataset_path, local_base, change.corners):
                log_warning(f"reset_dataset_pristine: the corner file of {local_base} in {dataset_path.name} "
                            "could not be changed (see above)", "SESSION")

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
            if save_dataset_note(dataset_path, note).status != SAVE_WRITTEN:
                log_error(f"reset_dataset_pristine: the note of {dataset_path.name} could not be written "
                          f"back (see above); its text was: {note!r}", "SESSION")
        # Reuse existing loader to avoid double reload when nothing changed.
        dataset_available = self.loader.load_dataset()
        self.state.reset()
        self._dirty_corners.clear()
        self._pixmap_cache_order.clear()
        self._archived_entries = kept_archive
        self.cache_service.set_active_dataset(dataset_path)
        self.cache_dirty = False
        if kept_archive:
            # Saved now, as part of the reset: it went with the cache file deleted above. Not
            # written, it stays to save (SaveBase.failed), as after any failed save.
            self.mark_cache_dirty()
            payload = self.snapshot_cache_payload()
            if payload is not None and write_cache_payload(payload).status != SAVE_WRITTEN:
                log_error(f"reset_dataset_pristine: the archived state of the pairs left in the trash of "
                          f"{dataset_path.name} could not be written back (see above); it is still to save",
                          "SESSION")
        if not dataset_available:
            return False
        self.state.rebuild_reason_counts()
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
        the GUI applies results in completion order, not index order. Of two images found
        alike, only the later one (in base order) is marked: the first copy is kept, so
        "Delete marked" never takes every copy. In a collection only bases of the same child
        count: frames of different datasets are never duplicates.

        Returns (changed, duplicates): changed is True only when the signatures or a mark
        changed, so re-applying the same signatures reports no change; duplicates are the
        bases found to repeat an earlier one by this call, whether or not their mark changed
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
        duplicates: List[str] = []
        for idx in self._alike_indices(current_index):
            later = base if idx < current_index else bases[idx]
            if later not in duplicates:
                duplicates.append(later)
        marks_changed = self.state.apply_auto_marks({name: REASON_DUPLICATE for name in duplicates}, mark_stamp)
        if marks_changed:
            self.mark_cache_dirty()
        return signatures_changed or marks_changed > 0, duplicates

    def _alike_indices(self, index: int) -> List[int]:
        """Indices of the bases alike the one at ``index`` (apply_signatures' rule): within the
        duplicate window on either side, of the same collection child, with both signatures
        known and both within the signature threshold. Empty while ``index`` lacks one."""
        bases = self._image_bases()
        base = bases[index]
        lwir_signature = get_signature(self.state.signatures, base, "lwir")
        vis_signature = get_signature(self.state.signatures, base, "visible")
        if not (lwir_signature and vis_signature):
            return []
        config = get_config()
        window = config.duplicate_window
        threshold = config.signature_threshold
        child_key = self._child_key(base)
        alike: List[int] = []
        for idx in range(max(0, index - window), min(len(bases) - 1, index + window) + 1):
            other = bases[idx]
            if idx == index or other == base or self._child_key(other) != child_key:
                continue
            other_lwir = get_signature(self.state.signatures, other, "lwir")
            other_vis = get_signature(self.state.signatures, other, "visible")
            if not (other_lwir and other_vis):
                continue
            if (signature_distance(lwir_signature, other_lwir) <= threshold
                    and signature_distance(vis_signature, other_vis) <= threshold):
                alike.append(idx)
        return alike

    def settle_duplicate_marks(self) -> int:
        """After a duplicate sweep that went through every image (every signature is fresh):
        take back the automatic duplicate marks of the images that repeat no earlier one, such
        as the first copies an older version marked too, or an image changed since. A person's
        mark stays. Returns how many marks went."""
        position = {base: idx for idx, base in enumerate(self._image_bases())}
        # Only the marked images are compared again: the sweep already compared every pair
        stale = [base for base in self.state.get_auto_marks_for_reason(REASON_DUPLICATE)
                 if base in position
                 and not any(other < position[base] for other in self._alike_indices(position[base]))]
        removed = self.state.remove_auto_marks(stale, REASON_DUPLICATE)
        if removed:
            self.mark_cache_dirty()
        return removed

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

        Nothing is dropped while a channel folder cannot be read (DatasetLoader.unreadable_channels):
        the pairs it holds would look gone. Returns how many persisted entries (marks,
        calibration entries, overrides) were dropped.
        """
        image_bases = self._image_bases()
        if not image_bases:
            return 0
        loaders = ([ref.loader for ref in self.collection.child_refs()] if self.collection is not None
                   else [self.loader] if self.loader is not None else [])
        if any(loader.unreadable_channels for loader in loaders):
            return 0
        before = self._persisted_entry_count()
        self.state.retain_bases(image_bases)
        return before - self._persisted_entry_count()

    def _persisted_entry_count(self) -> int:
        """Number of per-base entries the dataset cache stores: marks, calibration entries, overrides."""
        cd = self.state.cache_data
        return len(cd["marks"]) + len(cd["calibration"]) + len(cd["overrides"])

    def _auto_mark_missing_pairs(self) -> int:
        """Mark every base lacking one of its channels as missing_pair, and take back the
        automatic missing_pair marks of pairs that are complete again (a person's mark stays);
        return how many marks changed.

        A dataset whose missing pairs cannot be told (incomplete_datasets: a whole channel
        missing or unreadable) gets no mark, and loses the automatic ones it had: every pair
        of it would look incomplete. Each call is one sweep run: its marks share one stamp
        (origin sweep:missing).
        """
        source = self.image_source
        if source is None:
            return 0

        # Always assign missing_counts (even if both are 0)
        self.state.missing_counts = source.missing_channel_counts()
        log_debug(f"_auto_mark_missing_pairs: missing_counts={self.state.missing_counts}", "SESSION")

        channel_map = source.channel_map
        lacking = {base for base, channels in channel_map.items()
                   if 'lwir' not in channels or 'visible' not in channels}
        incomplete = self._bases_of_incomplete_datasets()
        changes = self.state.apply_auto_marks(
            {base: REASON_MISSING_PAIR for base in lacking - incomplete}, stamp(sweep_origin("missing")))
        taken_back = [base for base in self.state.get_auto_marks_for_reason(REASON_MISSING_PAIR)
                      if base in incomplete or (base in channel_map and base not in lacking)]
        return changes + self.state.remove_auto_marks(taken_back, REASON_MISSING_PAIR)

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
                # Only a calibration solved for this image size undistorts it (calibration_views)
                matrices = intrinsics_for_image(self.loaded_calibration, channel,
                                                (pixmap.width(), pixmap.height()))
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

        # Also rebuilds the reason counts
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
        as it is. A dataset whose cache file cannot be read is skipped: its entries are not
        known here and it is never saved, so its corner files are read again at the next open
        that can read it (reconciling them now would only make a conflict copy).
        """
        source = self.image_source
        if source is None or not self.dataset_path:
            return 0
        unreadable = {cache.parent for cache in self.unreadable_cache_files()}
        changed = 0
        for ref in source_refs(self.dataset_path, source):
            if ref.path in unreadable:
                continue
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
    # skipped: the viewer closed it without its changes (copied elsewhere or discarded), so its
    # file is not what the user was shown when confirming the operation
    CHANGES_NOT_SAVED = "changes_not_saved"


# The statuses of a dataset skipped because it could not be locked.
LOCKED_OUT = frozenset(DatasetWriteStatus(refusal.value) for refusal in LockRefusal)
# The statuses of a dataset skipped without running the operation (reported, not a failure).
SKIPPED = LOCKED_OUT | {DatasetWriteStatus.UNREADABLE, DatasetWriteStatus.CHANGES_NOT_SAVED}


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
    # skipped: closed in the viewer without their changes (write_dataset's changes_not_saved)
    changes_not_saved: List[Path] = field(default_factory=list)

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
            DatasetWriteStatus.CHANGES_NOT_SAVED: self.changes_not_saved,
        }.get(outcome.status)
        if listed is not None:
            listed.append(outcome.path)

    def has_skipped(self) -> bool:
        """Whether some dataset was skipped (locked, unreadable cache file, closed without its
        changes) or not saved."""
        return bool(self.in_use or self.foreign or self.unavailable or self.unreadable or self.not_saved
                    or self.changes_not_saved)

    def with_skipped(self, message: str, root: Optional[Path] = None, *, separator: str = ". ") -> str:
        """``message`` plus the datasets skipped or not saved, named under ``root`` (the one
        report of every workspace and collection write, ui_messages.with_skipped_datasets)."""

        def names(paths: List[Path]) -> List[str]:
            return sorted(dataset_display_name(path, root) for path in paths)

        return with_skipped_datasets(message, names(self.in_use), names(self.unavailable),
                                     names(self.not_saved), foreign=names(self.foreign),
                                     unreadable=names(self.unreadable),
                                     changes_not_saved=names(self.changes_not_saved), separator=separator)


def write_dataset(path: Path, operation: Callable[[DatasetSession], int], *,
                  changes_not_saved: Collection[Path] = ()) -> DatasetWriteOutcome:
    """Run ``operation`` on one dataset in its own headless session and save it if it changed.

    ``changes_not_saved`` are the dataset folders the viewer closed for the operation without
    their changes (copied elsewhere or discarded: ImageViewer._save_before_closing): their
    file is not what the user saw when confirming it, so one of them is skipped untouched
    (CHANGES_NOT_SAVED), as every operation started from the viewer does.

    operation returns how many items it changed (0: nothing to save). The dataset is locked
    by the load: one another process holds is skipped (IN_USE, or FOREIGN for a lock from
    another computer), and so is one that cannot be locked (UNAVAILABLE). One whose cache
    file cannot be read is skipped before the operation runs (UNREADABLE): the operation
    would work on an empty state and could not save it, so the file is kept as it is. A
    changed dataset is WRITTEN only when its save was written (or it had nothing left to
    save); otherwise NOT_SAVED (changed on disk by another writer since it was loaded here,
    or a write error: save_dataset_cache_file). The session is reset afterwards, which
    releases the lock. Any other error of the load or the operation propagates; an error of
    the operation once it changed the state is raised after saving what it did (the pairs it
    already moved keep their tags in the archive).
    """
    if any(same_folder(path, folder) for folder in changes_not_saved):
        log_info(f"Skipped {path}: it was closed without its changes, so its file is not what was shown",
                 "SESSION")
        return DatasetWriteOutcome(path, DatasetWriteStatus.CHANGES_NOT_SAVED)
    session = DatasetSession()
    try:
        if not session.load(path):
            return DatasetWriteOutcome(path, DatasetWriteStatus.NOT_LOADED)
        unreadable = session.unreadable_cache_files()
        if unreadable:
            detail = "; ".join(f"{cache}: {why}" for cache, why in unreadable.items())
            log_warning(f"Skipped {path}: its cache file cannot be read ({detail})", "SESSION")
            return DatasetWriteOutcome(path, DatasetWriteStatus.UNREADABLE, detail=detail)
        try:
            changed = operation(session)
        except BaseException:
            _save_after_error(session, path)
            raise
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


def _save_after_error(session: DatasetSession, path: Path) -> None:
    """Save what an operation of write_dataset did before it stopped with an error.

    A delete or restore changes the files on disk pair by pair, and records each pair in the
    session as it goes (the archive of a pair moved to the trash, the state brought back with
    a restored one): that record must reach the dataset file even when the operation stops
    half way. Nothing is saved when the operation changed nothing. A save that fails or
    raises here is logged: the operation's own error is the one that propagates.
    """
    if not session.has_unsaved_changes:
        return
    try:
        payload = session.snapshot_cache_payload()
        if payload is not None and write_cache_payload(payload).status != SAVE_WRITTEN:
            log_warning(f"{path}: the operation stopped with an error, and what it did could not be "
                        "saved (see above)", "SESSION")
    except Exception as exc:  # noqa: BLE001 - the operation's error goes on
        log_warning(f"{path}: the operation stopped with an error, and saving what it did failed too: {exc}",
                    "SESSION")


def write_datasets(paths: Iterable[Path], operation: Callable[[DatasetSession], int], *,
                   changes_not_saved: Collection[Path] = ()) -> DatasetsWriteOutcome:
    """write_dataset on each dataset in turn (each closed without its changes skipped), the
    outcomes counted together."""
    outcome = DatasetsWriteOutcome()
    for path in paths:
        outcome.add(write_dataset(path, operation, changes_not_saved=changes_not_saved))
    return outcome
