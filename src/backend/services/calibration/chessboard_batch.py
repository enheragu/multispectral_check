"""Headless chessboard detection over one dataset (the GUI's auto calibration search, batch form).

run_chessboard_detection detects chessboards on the images of a dataset the GUI's
auto-search scans, plus the candidates without results, and writes one corner file per
detection (save_corners, stamped with origin cli). It reads the dataset's marks and
calibration entries but never writes .image_labels.yaml, the global cache or anything
else: the next open of that dataset, or of a collection holding it (DatasetSession.load,
load_collection), reconciles the corner files with the entries (an image without an entry
becomes an automatic candidate with results, an entry without results gets them). No
DatasetSession, no Qt objects, so a CLI (scripts/detect_chessboards_cli.py) can run it.

The dataset's lock (dataset_lock.acquire_or_skip) is held for the whole call; a dataset
it cannot lock (held by another process or another host, or read-only) is reported in
ChessboardBatchStats.locked_out and nothing is written, so a batch over many datasets
goes on. So is a dataset whose .image_labels.yaml cannot be read (ChessboardBatchStats.
unreadable): its marks and candidates are not known, so the images tagged for delete and
the candidates with results cannot be told apart.
"""
from __future__ import annotations

import threading
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import List, Mapping, Optional, Tuple

from backend.dataset_layout import CHANNEL_DIR_NAMES, namespaced_base
from backend.services import dataset_lock
from backend.services.cache_service import load_dataset_cache_file
from backend.services.calibration.calibration_entries import (Calibration,
                                                              apply_chessboard_detection,
                                                              chessboard_search_targets)
from backend.services.calibration_corners_io import get_corners_file, save_corners
from backend.services.collection import DatasetRef
from backend.services.dataset_lock import LockSkip
from backend.services.progress_reporter import ProgressReporter
from backend.utils.calibration import analyze_base
from common.log_utils import log_error, log_info
from common.provenance import ORIGIN_CLI, stamp
from config import get_config

# How often a run waiting for detections checks its cancel event (seconds).
_CANCEL_POLL_S = 0.2


@dataclass
class ChessboardBatchStats:
    """What run_chessboard_detection did (or, with dry_run, would do) on one dataset.

    total: images of the dataset. skipped_marked: tagged for delete. skipped_missing_pair:
    without both channels. skipped_done: candidates with results, or images whose corner
    file is already written and waits for the next open to import it. targets: images
    detected (after limit). both/lwir_only/visible_only/none: per-channel outcome of the
    detected images, less those whose detection failed in both channels; saved: corner files
    written; not_written: corner files that could not be written (logged); errors: images
    whose detection failed (in either channel). locked_out: why the dataset could not be
    locked (None when it was), and nothing was done. unreadable: why its .image_labels.yaml
    cannot be read (None when it can), and nothing was done.
    """
    total: int = 0
    skipped_marked: int = 0
    skipped_missing_pair: int = 0
    skipped_done: int = 0
    targets: int = 0
    both: int = 0
    lwir_only: int = 0
    visible_only: int = 0
    none: int = 0
    saved: int = 0
    not_written: int = 0
    errors: int = 0
    cancelled: bool = False
    locked_out: Optional[LockSkip] = None
    unreadable: Optional[str] = None


def run_chessboard_detection(
    ref: DatasetRef,
    *,
    pattern_size: Tuple[int, int],
    workers: int,
    reporter: ProgressReporter,
    cancel: threading.Event,
    limit: int = 0,
    dry_run: bool = False,
) -> ChessboardBatchStats:
    """Detect chessboards on the auto-search targets of ``ref`` and its result-less candidates.

    Targets: images not tagged for delete, with both channels, that are not candidates yet
    (what the GUI's auto-search scans) or are candidates without results
    (chessboard_search_targets), less those whose corner file already exists; ``limit``
    keeps the first N (0 = all). Marks and calibration are read under the lock; the image
    list is ref.loader's, as loaded when ``ref`` was resolved, so an image trashed in
    between is still targeted and counts as an error (same as autolabel_runner).
    ``workers`` threads run analyze_base; the results are recorded on this thread. A
    detection is kept when apply_chessboard_detection would record it (some channel found
    the board, or the image is a candidate already) and its corners go to the image's
    corner file; a detection that failed in both channels is only counted as an error, so
    a read error is never recorded as "no board". The entries are only read: the next open
    of the dataset imports the corner files.

    ``reporter`` (started by the caller with ref.loader.image_bases as total) advances once
    per image, skipped ones included. Setting ``cancel`` stops the run: pending detections
    are dropped at once (within _CANCEL_POLL_S), the running ones are waited for and kept.
    An exception (a second Ctrl+C's KeyboardInterrupt) drops the pending ones too. dry_run
    only counts the targets and writes nothing (not even the lock file); locked_out then
    says whether the run would skip it now (dataset_lock.probe_skip). A dataset whose
    .image_labels.yaml cannot be read is skipped (stats.unreadable), dry run or not.
    """
    if dry_run:
        stats = _select(ref, limit)[1]
        reporter.advance(stats.total)
        stats.locked_out = dataset_lock.probe_skip(ref.path)
        return stats
    lock = dataset_lock.acquire_or_skip(ref.path)
    if isinstance(lock, LockSkip):
        reporter.advance(len(ref.loader.image_bases))
        return ChessboardBatchStats(total=len(ref.loader.image_bases), locked_out=lock)
    with lock:
        targets, stats, calibration = _select(ref, limit)
        reporter.advance(stats.total - stats.targets)
        if targets:
            _detect(ref, targets, calibration, stats, pattern_size=pattern_size, workers=workers,
                    reporter=reporter, cancel=cancel)
    if stats.unreadable is None:
        log_info(f"{ref.path}: {stats.saved} corner file(s) from {stats.targets} image(s), "
                 f"{stats.not_written} not written, {stats.errors} error(s)"
                 f"{', cancelled' if stats.cancelled else ''}", "CALIBRATION")
    return stats


def _select(ref: DatasetRef, limit: int) -> Tuple[List[str], ChessboardBatchStats, Calibration]:
    """(targets, stats with the skip counts, the calibration entries as read; never saved).

    No target when the dataset's .image_labels.yaml cannot be read (stats.unreadable): read as
    empty, its images tagged for delete would be detected, and their corner files would make
    them candidates at the next open.
    """
    entry, base = load_dataset_cache_file(ref.path / get_config().dataset_cache_filename)
    if base.unreadable is not None:
        return [], ChessboardBatchStats(total=len(ref.loader.image_bases), unreadable=base.unreadable), {}
    marks = entry["marks"]
    calibration = entry["calibration"]
    bases = ref.loader.image_bases
    new, already = chessboard_search_targets(bases, marks, calibration, ref.loader.channel_map)
    without_results = [base for base in already if not calibration[base].get("results")]
    eligible = set(new) | set(already)
    stats = ChessboardBatchStats(total=len(bases))
    stats.skipped_marked = sum(1 for base in bases if base not in eligible and base in marks)
    stats.skipped_missing_pair = len(bases) - len(eligible) - stats.skipped_marked
    targets = [base for base in sorted(new + without_results)
               if not get_corners_file(ref.path, base).exists()]
    stats.skipped_done = len(eligible) - len(targets)
    if limit:
        targets = targets[:limit]
    stats.targets = len(targets)
    return targets, stats, calibration


def _detect(
    ref: DatasetRef,
    targets: List[str],
    calibration: Calibration,
    stats: ChessboardBatchStats,
    *,
    pattern_size: Tuple[int, int],
    workers: int,
    reporter: ProgressReporter,
    cancel: threading.Event,
) -> None:
    """Detect ``targets`` on ``workers`` threads and write the corner files of the kept ones."""
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = {pool.submit(analyze_base, ref.loader, base, pattern_size): base for base in targets}
        pending = set(futures)
        while pending:
            done, pending = wait(pending, timeout=_CANCEL_POLL_S, return_when=FIRST_COMPLETED)
            if cancel.is_set() and not stats.cancelled:
                stats.cancelled = True
                for future in pending:
                    future.cancel()
            for future in done:
                if future.cancelled():
                    continue
                base = futures[future]
                _record(ref, base, future, calibration, stats)
                reporter.advance(suffix=namespaced_base(ref.key, base))
    finally:
        # Nothing is pending after a full run; after an exception the queued detections are
        # dropped, not run, and only the running ones are waited for.
        pool.shutdown(cancel_futures=True)


def _record(ref: DatasetRef, base: str, future: Future, calibration: Calibration,
            stats: ChessboardBatchStats) -> None:
    """Count the finished detection of ``base`` and write its corner file when it is kept."""
    try:
        results, corners, errors = future.result()
    except Exception as exc:  # one bad image must not stop the run
        log_error(f"Chessboard detection failed for {ref.path}: {base}: {exc}", "CALIBRATION")
        stats.errors += 1
        return
    if errors:  # per-channel errors, logged with their traceback by analyze_pair_images
        stats.errors += 1
        if set(errors) >= set(CHANNEL_DIR_NAMES):  # nothing was detected: no outcome to keep
            return
    _count(stats, results)
    if apply_chessboard_detection(calibration, base, results, corners, origin=ORIGIN_CLI):
        if save_corners(ref.path, base, corners, image_sizes=corners.get("image_size"),
                        provenance=stamp(ORIGIN_CLI)):
            stats.saved += 1
        else:  # save_corners logged why; the next run detects the image again
            stats.not_written += 1


def _count(stats: ChessboardBatchStats, results: Mapping[str, Optional[bool]]) -> None:
    lwir = results.get("lwir") is True
    visible = results.get("visible") is True
    if lwir and visible:
        stats.both += 1
    elif lwir:
        stats.lwir_only += 1
    elif visible:
        stats.visible_only += 1
    else:
        stats.none += 1
