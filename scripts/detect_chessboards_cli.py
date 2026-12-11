#!/usr/bin/env python3
"""Headless chessboard detection (the GUI's "Auto calibration search" in CLI mode).

Detects chessboards on the images of the datasets under the given dataset, collection or
workspace folders: the images the GUI's auto-search scans (not tagged for delete, with both
channels, not a calibration candidate yet) plus the candidates without results, less those
that already have a corner file. Each detection goes to the image's corner file,
calibration/<base>.yaml, stamped with origin cli; .image_labels.yaml is never written.

The corner files are imported the next time the dataset, or a collection holding it, is
opened in the viewer: its detected images then become automatic calibration candidates
with their results, as after an auto-search in the GUI.

A dataset open in a viewer (or held by another tool) is locked, so it is skipped and
reported, as is a read-only one; re-run with --only once it is free. A dataset whose
.image_labels.yaml cannot be read is skipped and reported too: its tags and candidates are
not known. Fix or remove that file, then run again.

Usage:
    python scripts/detect_chessboards_cli.py /data/workspace
    python scripts/detect_chessboards_cli.py /data/calib_col --only 'set*' --workers 4 --dry-run

Exit codes: 0 done, 1 some detection failed or some corner file could not be written, 2 usage error,
3 some dataset was skipped (could not be locked, or its .image_labels.yaml cannot be read), 130 interrupted (Ctrl+C drops the pending detections and stops after the running ones; a second
Ctrl+C aborts once the running detections end).
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

# Make the project source importable when run standalone.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

# First: importing cli turns OpenCV's OpenCL off, which must happen before cv2 is imported.
from backend.utils import cli  # noqa: E402
from backend.services.calibration.chessboard_batch import (  # noqa: E402
    ChessboardBatchStats, run_chessboard_detection,
)
from backend.services.collection import DatasetRef  # noqa: E402
from backend.services.dataset_lock import LockSkip  # noqa: E402
from backend.services.progress_reporter import NestedProgress  # noqa: E402
from backend.services.worker_limits import WorkerLimits  # noqa: E402
from config import get_config  # noqa: E402

# Every int field of ChessboardBatchStats is a counter that adds up over datasets (its
# module uses postponed annotations, so field.type is the string "int").
_COUNTERS = tuple(field.name for field in dataclasses.fields(ChessboardBatchStats)
                  if field.type == "int")


def _skipped(stats: ChessboardBatchStats) -> str:
    return (f"skipped: {stats.skipped_marked} tagged for delete, {stats.skipped_missing_pair} "
            f"without both channels, {stats.skipped_done} already detected")


def _summary(stats: ChessboardBatchStats) -> str:
    not_written = f", {stats.not_written} not written (the log says why)" if stats.not_written else ""
    return (f"{stats.saved} corner file(s) from {stats.targets} image(s){not_written} (both={stats.both}, "
            f"lwir_only={stats.lwir_only}, visible_only={stats.visible_only}, none={stats.none}), "
            f"{stats.errors} error(s); {_skipped(stats)}")


def _unreadable(stats: ChessboardBatchStats) -> str:
    why = " ".join(str(stats.unreadable).split())  # a YAML error spans several lines
    return f"skipped, {get_config().dataset_cache_filename} cannot be read ({why})"


def _print_stats(ref: DatasetRef, stats: ChessboardBatchStats, dry_run: bool) -> None:
    if stats.unreadable is not None:
        print(f"{ref.path}: {_unreadable(stats)}")
    elif dry_run:
        locked_out = f"  [{cli.locked_out_tag(stats.locked_out)}: skipped]" if stats.locked_out else ""
        print(f"{ref.path}: {stats.targets} of {stats.total} image(s) to detect; "
              f"{_skipped(stats)}{locked_out}")
    elif stats.locked_out:
        print(f"{ref.path}: {cli.locked_out_tag(stats.locked_out)}, skipped")
    else:
        print(f"{ref.path}: {_summary(stats)}")


def _total(runs: List[ChessboardBatchStats]) -> ChessboardBatchStats:
    total = ChessboardBatchStats()
    for stats in runs:
        for name in _COUNTERS:
            setattr(total, name, getattr(total, name) + getattr(stats, name))
    return total


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = cli.build_parser(__doc__, workers=WorkerLimits.calculate().calibration_detect, limit=True)
    args = parser.parse_args(argv)
    cli.configure(args)
    targets = cli.resolve_targets(args)
    pattern_size = get_config().chessboard_size
    cancel = cli.cancel_event()

    runs: List[ChessboardBatchStats] = []
    locked_out: Dict[Path, LockSkip] = {}
    unreadable: List[Path] = []
    with NestedProgress(len(targets), "Chessboards", slots=1, use_tqdm=not args.quiet,
                        cancel_check=cancel.is_set) as progress:
        for ref in targets:
            if cancel.is_set():
                break
            with progress.child(len(ref.loader.image_bases), ref.key or ref.path.name) as reporter:
                stats = run_chessboard_detection(
                    ref, pattern_size=pattern_size, workers=args.workers, reporter=reporter,
                    cancel=cancel, limit=args.limit, dry_run=args.dry_run,
                )
            progress.advance()
            runs.append(stats)
            if stats.locked_out:
                locked_out[ref.path] = stats.locked_out
            elif stats.unreadable is not None:
                unreadable.append(ref.path)
            _print_stats(ref, stats, args.dry_run)

    total = _total([stats for stats in runs if not stats.locked_out and stats.unreadable is None])
    if args.dry_run:
        print(f"Dry run: {total.targets} image(s) would be detected with pattern {pattern_size}; "
              f"nothing written")
        _print_unreadable(unreadable)
        cli.print_locked_out(locked_out)
        return cli.EXIT_OK
    cancelled = cancel.is_set()
    interrupted = " (interrupted)" if cancelled else ""
    done = len(runs) - len(locked_out) - len(unreadable)
    print(f"Chessboards{interrupted} in {done} dataset(s): {_summary(total)}")
    if total.saved:
        print("Open the datasets (or their collection) in the viewer: their detected images then "
              "become automatic calibration candidates.")
    _print_unreadable(unreadable)
    cli.print_locked_out(locked_out)
    return cli.exit_code(cancelled, total.errors + total.not_written, len(locked_out) + len(unreadable))


def _print_unreadable(paths: List[Path]) -> None:
    """The datasets skipped because their .image_labels.yaml cannot be read, and what to do."""
    if paths:
        print(f"{len(paths)} dataset(s) skipped, {get_config().dataset_cache_filename} cannot be read "
              f"(fix or remove it, then run again): {', '.join(str(path) for path in paths)}")


if __name__ == "__main__":
    sys.exit(cli.run(main))
