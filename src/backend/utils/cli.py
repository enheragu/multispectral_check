"""Shared bootstrap for the command-line tools (scripts/*_cli.py).

Every CLI takes the same targets and shared options, so their parsing, logging setup,
target listing, Ctrl+C handling and exit codes live here once. Per-tool options
(``--limit``, ``--workers``) are declared through build_parser's arguments. A script only
adds its own arguments and the per-dataset work:

    def main() -> int:
        parser = cli.build_parser(__doc__, workers=WorkerLimits.calculate().calibration_detect, limit=True)
        args = parser.parse_args()
        cli.configure(args)
        targets = cli.resolve_targets(args)
        cancel = cli.cancel_event()
        ...  # per-dataset work under dataset_lock.acquire_or_skip; stop when cancel is set
        cli.print_locked_out(locked_out)
        return cli.exit_code(cancel.is_set(), len(errors), len(locked_out))

    if __name__ == "__main__":
        sys.exit(cli.run(main))

Usage errors (bad arguments, no matching dataset) exit with EXIT_USAGE through
SystemExit, as argparse itself does. A CLI writes a dataset only while it holds its
dataset_lock; datasets it cannot lock (held by another process or host, or read-only) are
skipped and reported with print_locked_out.

A CLI imports this module before any other module of the app: importing it turns OpenCV's
OpenCL off for the process (common/opencv_runtime.py), which must happen before cv2 is imported.
"""
from __future__ import annotations

import argparse
import signal
import sys
import threading
import traceback
from pathlib import Path
from typing import Callable, List, Mapping, Optional, Set

from common.opencv_runtime import disable_opencl

disable_opencl()  # before the imports below load cv2

from backend.services import dataset_lock  # noqa: E402
from backend.services.collection import DatasetRef, open_datasets  # noqa: E402
from backend.services.dataset_lock import LockRefusal, LockSkip  # noqa: E402
from common.crash_reporter import open_cli_log  # noqa: E402
from common.log_utils import (get_log_file_path, log_error, log_info,  # noqa: E402
                              log_warning, set_log_file, set_log_level)
from config import get_config  # noqa: E402

EXIT_OK = 0
EXIT_FAILURES = 1
EXIT_USAGE = 2
EXIT_LOCKED_OUT = 3  # some dataset was skipped: it could not be locked (in use, another host, read-only)
EXIT_INTERRUPTED = 130

_PROJECT_ROOT = Path(__file__).resolve().parents[3]  # src/backend/utils/cli.py -> repo root

# The event handed out by cancel_event() and the SIGINT handler it replaced; run()
# turns a set event into EXIT_INTERRUPTED and restores the handler when main returns.
_cancel: Optional[threading.Event] = None
_previous_sigint = None


def _count(minimum: int) -> Callable[[str], int]:
    """argparse type for an integer >= minimum."""
    def parse(text: str) -> int:
        value = int(text)
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be >= {minimum}, got {value}")
        return value
    parse.__name__ = "integer"
    return parse


def build_parser(
    description: Optional[str], *, workers: Optional[int] = None, limit: bool = False,
) -> argparse.ArgumentParser:
    """Parser with the options every CLI shares; the caller adds its own arguments.

    The shared options only some tools support are declared here by the tool, so its
    --help offers only what it accepts: --workers when *workers* gives its default (the
    WorkerLimits.calculate() field that fits the tool's work, e.g. calibration_detect, so
    CLIs and the GUI size their pools the same way), and --limit with *limit*.
    """
    parser = argparse.ArgumentParser(description=description,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path,
                        help="Dataset, collection or workspace folder(s)")
    parser.add_argument("--only", action="append", default=[], metavar="GLOB",
                        help="Only datasets whose key or folder name matches GLOB (repeatable)")
    if limit:
        parser.add_argument("--limit", type=_count(0), default=0, metavar="N",
                            help="Only process the first N images of each dataset (0 = all)")
    if workers is not None:
        parser.add_argument("--workers", type=_count(1), default=workers, metavar="N",
                            help=f"Parallel workers (default {workers})")
    parser.add_argument("--dry-run", action="store_true",
                        help="Report what would be done and write nothing")
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument("-v", "--verbose", action="store_true", help="Show debug messages")
    verbosity.add_argument("-q", "--quiet", action="store_true", help="No progress bars")
    parser.add_argument("--log-file", type=Path, metavar="PATH",
                        help="Also write the log to PATH "
                             "(default: logs/cli_<tool>_<timestamp>.log in the project)")
    return parser


def configure(args: argparse.Namespace) -> None:
    """Apply the logging options and name this process in the dataset locks it takes.

    -v enables debug messages. The log is mirrored to --log-file, else to
    logs/cli_<tool>_<timestamp>.log under the project root, which diagnostic reports attach
    (crash_reporter.open_cli_log; the GUI session log and logs/latest.log are left alone).
    The locks say 'cli' and the script name, which is also the <tool> of the log name.
    """
    tool = Path(sys.argv[0]).stem
    dataset_lock.set_process_holder("cli", tool)
    if args.verbose:
        set_log_level("DEBUG")
    if args.log_file is not None:
        set_log_file(args.log_file)
        if get_log_file_path() is None:
            log_error(f"Cannot open log file {args.log_file}", "CLI")
            raise SystemExit(EXIT_USAGE)
    elif open_cli_log(_PROJECT_ROOT, tool) is None:
        log_warning(f"Cannot open a log file under {_PROJECT_ROOT / 'logs'}; logging to the "
                    f"terminal only", "CLI")


def resolve_targets(args: argparse.Namespace) -> List[DatasetRef]:
    """Datasets under args.paths filtered by --only, each listed once.

    Logs one line per target and warns about the targets the run would skip now
    (dataset_lock.probe_skip), unless they are free by then. Exits with EXIT_USAGE when a
    path is not a folder or nothing matches.
    """
    refs: List[DatasetRef] = []
    seen: Set[Path] = set()
    for path in args.paths:
        try:
            found = open_datasets(path, args.only)
        except ValueError as exc:
            log_error(str(exc), "CLI")
            raise SystemExit(EXIT_USAGE) from exc
        for ref in found:
            resolved = ref.path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            refs.append(ref)
    if not refs:
        only = f" matching {', '.join(args.only)}" if args.only else ""
        log_error(f"No dataset{only} under {', '.join(str(p) for p in args.paths)}", "CLI")
        raise SystemExit(EXIT_USAGE)
    for ref in refs:
        log_info(f"{ref.path}: {len(ref.loader.image_bases)} images", "CLI")
        skip = dataset_lock.probe_skip(ref.path)
        if skip is not None:
            log_warning(f"{ref.path}: {skip.describe()}; it will be skipped", "CLI")
    return refs


def exit_code(cancelled: bool, failures: int, locked_out: int) -> int:
    """Exit code of a run: interrupted, else failures, else datasets skipped (not
    lockable), else OK."""
    if cancelled:
        return EXIT_INTERRUPTED
    if failures:
        return EXIT_FAILURES
    if locked_out:
        return EXIT_LOCKED_OUT
    return EXIT_OK


def locked_out_tag(skip: LockSkip) -> str:
    """Short tag of why a dataset is skipped, for one-line listings (LockRefusal.tag);
    print_locked_out gives the details."""
    return skip.refusal.tag


def print_locked_out(locked_out: Mapping[Path, LockSkip]) -> None:
    """Report on stderr the datasets skipped because they could not be locked, and the fix.

    locked_out maps each skipped dataset folder to why (dataset_lock.acquire_or_skip).
    """
    if not locked_out:
        return
    lines = [f"{len(locked_out)} dataset(s) skipped, they could not be locked:"]
    lines.extend(f"  {path}: {skip.describe()}" for path, skip in locked_out.items())
    refusals = {skip.refusal for skip in locked_out.values()}
    if LockRefusal.IN_USE in refusals:
        lines.append("Close them in the viewer or wait for the other tool to finish.")
    if LockRefusal.FOREIGN in refusals:
        lines.append(f"A lock from another host was copied with the dataset: check that host no "
                     f"longer uses it, then delete <dataset>/{get_config().dataset_lock_filename} "
                     f"or use 'Take over' in the viewer.")
    if LockRefusal.UNAVAILABLE in refusals:
        lines.append("A dataset that cannot be locked is read-only or not yours: make its folder "
                     "writable.")
    only = " ".join(f"--only {path.name}" for path in locked_out)
    lines.append(f"Then re-run with {only}")
    log_warning("\n".join(lines), "CLI")


def cancel_event() -> threading.Event:
    """Event set by the first Ctrl+C; a second Ctrl+C raises KeyboardInterrupt.

    The work loop checks the event to stop cleanly (finishing and saving what is done);
    the second Ctrl+C aborts at once. Installs the SIGINT handler on the first call (main
    thread only) and returns the same event on later calls.
    """
    global _cancel, _previous_sigint
    if _cancel is not None:
        return _cancel
    event = threading.Event()

    def on_sigint(signum, frame) -> None:
        if event.is_set():
            raise KeyboardInterrupt
        log_warning("Interrupted: finishing the current work; press Ctrl+C again to abort", "CLI")
        event.set()

    _previous_sigint = signal.signal(signal.SIGINT, on_sigint)
    _cancel = event
    return event


def run(main: Callable[[], int]) -> int:
    """Call main and return the process exit code.

    KeyboardInterrupt and a set cancel_event() give EXIT_INTERRUPTED; an unexpected
    exception is logged with its traceback and gives EXIT_FAILURES. SystemExit (usage
    errors, --help) passes through.
    """
    global _cancel, _previous_sigint
    try:
        code = main()
        if _cancel is not None and _cancel.is_set():
            return EXIT_INTERRUPTED
        return code
    except KeyboardInterrupt:
        log_warning("Aborted", "CLI")
        return EXIT_INTERRUPTED
    except Exception as exc:
        log_error(f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}", "CLI")
        return EXIT_FAILURES
    finally:
        if _cancel is not None:
            signal.signal(signal.SIGINT, _previous_sigint)
            _cancel = None
            _previous_sigint = None
