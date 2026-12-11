"""Pattern sweep across dataset images: the matching loop and its background runnable."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from PyQt6.QtCore import QObject, QRunnable, pyqtSignal
from tqdm import tqdm

from backend.services.image_source import ImageSource
from backend.services.patterns.pattern_matcher import PatternMatcher
from common.log_utils import log_debug, log_warning
from common.ui_messages import no_pattern_templates_message


def match_patterns(
    source: ImageSource,
    bases: Sequence[str],
    matcher: PatternMatcher,
    *,
    cancel_check: Optional[Callable[[], bool]] = None,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
    failed_bases: Optional[List[str]] = None,
) -> Tuple[Dict[str, str], bool]:
    """Match each base against the matcher's patterns.

    The one matching loop of the GUI runnable and the session sweep. It stops before the
    next image once cancel_check returns True; on_progress(done, total, base) follows every
    image. It draws no progress bar of its own: each caller reports progress its own way
    (the runnable's tqdm bar, the session's ProgressReporter). bases are image bases as
    get_all_bases() lists them (never empty). An image that exists but cannot be decoded is
    skipped and the loop goes on; its base goes to ``failed_bases``, so the caller reports
    the sweep as incomplete and does not record it.

    Returns ({base: pattern_name}, complete): the matches found so far, and False when the
    loop was cancelled before every image was matched.
    """
    matched: Dict[str, str] = {}
    total = len(bases)
    for idx, base in enumerate(bases, start=1):
        if cancel_check is not None and cancel_check():
            log_debug(f"Pattern sweep cancelled at {idx - 1}/{total}", "SWEEP")
            return matched, False
        try:
            pattern_name = matcher.match_base(source, base)
        except (ValueError, OSError) as exc:
            log_warning(f"Pattern sweep: {base} failed: {exc}", "SWEEP")
            if failed_bases is not None:
                failed_bases.append(base)
            pattern_name = None
        if pattern_name:
            matched[base] = pattern_name
        if on_progress is not None:
            on_progress(idx, total, base)
    return matched, True


class PatternSweepSignals(QObject):
    progress = pyqtSignal(int, int, str)
    # {base: pattern_name}, complete (False when cancelled); the bases whose images failed
    # are in the runnable's failed_bases by then
    finished = pyqtSignal(dict, bool)
    failed = pyqtSignal(str)  # the sweep did not run (no pattern template) or a bug stopped it


class PatternSweepRunnable(QRunnable):
    def __init__(
        self,
        source: ImageSource,
        bases: List[str],
        *,
        patterns_dir: Path,
        threshold: float,
    ) -> None:
        super().__init__()
        self._source = source  # Resolves and reads the bases' images (PatternMatcher.match_base)
        self._bases = bases
        self._patterns_dir = patterns_dir
        self._threshold = float(threshold)
        self._cancelled = False
        self._pbar: Optional[tqdm] = None  # The GUI sweep's own terminal bar (run)
        self.failed_bases: List[str] = []  # Images that could not be decoded (match_patterns)
        self.not_run = False  # No pattern template: failed carries why, and nothing was compared
        self.signals = PatternSweepSignals()

    def cancel(self) -> None:
        """Stop before the next image; finished still carries the matches found so far."""
        self._cancelled = True

    def _is_cancelled(self) -> bool:
        return self._cancelled

    def _emit_progress(self, idx: int, total: int, base: str) -> None:
        if self._pbar is not None:
            self._pbar.update(1)
        # Periodic, to keep the GUI responsive
        if idx == 1 or idx % 10 == 0 or idx == total:
            try:
                self.signals.progress.emit(idx, total, base)
            except RuntimeError:
                # The receiver is gone: nobody waits for the rest of the sweep
                self.cancel()

    def run(self) -> None:
        try:
            matcher = PatternMatcher(self._patterns_dir, threshold=self._threshold)
            matcher.load()
            if not matcher.has_patterns:
                # Nothing could be compared: not a sweep, as in the Workspace sweep
                self.not_run = True
                self.signals.failed.emit(no_pattern_templates_message(self._patterns_dir))
                return
            matched: Dict[str, str] = {}
            complete = not self._cancelled
            if self._bases:
                with tqdm(total=len(self._bases), desc="Pattern sweep", unit="img",
                          leave=False, position=0, miniters=1) as pbar:
                    self._pbar = pbar
                    try:
                        matched, complete = match_patterns(
                            self._source,
                            self._bases,
                            matcher,
                            cancel_check=self._is_cancelled,
                            on_progress=self._emit_progress,
                            failed_bases=self.failed_bases,
                        )
                    finally:
                        self._pbar = None
            try:
                self.signals.finished.emit(matched, complete)
            except RuntimeError:
                pass
        except Exception as exc:  # noqa: BLE001
            try:
                self.signals.failed.emit(str(exc))
            except RuntimeError:
                pass
