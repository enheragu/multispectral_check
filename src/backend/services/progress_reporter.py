"""Unified progress reporting for GUI and terminal.

Provides a single interface for progress reporting that:
- Emits to GUI via ProgressTracker (UI thread only)
- Emits to an on_progress callback (worker threads wire it to a queued Qt signal)
- Emits to terminal via tqdm
- Supports cancellation checking
- Supports nested progress via NestedProgress (outer bar plus per-dataset bars)

Usage:
    # In a sweep method:
    def run_duplicate_sweep(self, reporter: Optional[ProgressReporter] = None):
        for idx, base in enumerate(self.loader.image_bases):
            if reporter and reporter.is_cancelled():
                break
            # ... do work ...
            if reporter:
                reporter.advance()
"""
from __future__ import annotations

from contextlib import contextmanager
from threading import Lock
from typing import Callable, Iterator, List, Optional, TYPE_CHECKING

from tqdm import tqdm

if TYPE_CHECKING:
    from backend.services.progress_tracker import ProgressTracker


class ProgressReporter:
    """Unified progress reporter for both GUI and terminal output.

    Design Philosophy:
    - Single interface, multiple outputs (GUI + terminal)
    - No code duplication in sweep methods
    - Supports cancellation without passing callbacks everywhere
    - Minimal API: start, advance, finish, is_cancelled
    """

    def __init__(
        self,
        *,
        tracker: Optional["ProgressTracker"] = None,
        task_id: str = "task",
        use_tqdm: bool = True,
        cancel_check: Optional[Callable[[], bool]] = None,
        on_progress: Optional[Callable[[int, int, str], None]] = None,
        unit: str = "img",
        position: Optional[int] = None,
        leave: bool = False,
        ncols: int = 100,
        bar_format: Optional[str] = None,
        mininterval: float = 0.1,
        miniters: Optional[int] = None,
    ) -> None:
        """Initialize progress reporter.

        Args:
            tracker: Optional GUI ProgressTracker for Qt progress bar (UI thread only)
            task_id: Identifier for this task in the tracker
            use_tqdm: Whether to show terminal progress bar
            cancel_check: Optional callable that returns True if cancelled
            on_progress: Optional callable(current, total, label), called on start and advance
            unit: tqdm unit name
            position: tqdm line position (None lets tqdm choose)
            leave: Whether the tqdm bar stays on screen after finish
            ncols: tqdm line width
            bar_format: tqdm bar format (None keeps tqdm's default, with rate and postfix)
            mininterval: Minimum seconds between tqdm refreshes
            miniters: Minimum steps between tqdm refreshes (None lets tqdm adapt it)
        """
        self._tracker = tracker
        self._task_id = task_id
        self._use_tqdm = use_tqdm
        self._cancel_check = cancel_check
        self._on_progress = on_progress
        self._unit = unit
        self._position = position
        self._leave = leave
        self._ncols = ncols
        self._bar_format = bar_format
        self._mininterval = mininterval
        self._miniters = miniters

        self._tqdm: Optional[tqdm] = None
        self._total = 0
        self._current = 0
        self._label = ""

    def start(self, total: int, label: str = "") -> None:
        """Start progress tracking with known total."""
        self._total = max(1, total)
        self._current = 0
        self._label = label

        # Start GUI tracker
        if self._tracker:
            self._tracker.start(self._task_id, label, self._total)

        if self._on_progress:
            self._on_progress(0, self._total, label)

        # Start tqdm
        if self._use_tqdm:
            self._tqdm = tqdm(
                total=self._total,
                desc=label,
                unit=self._unit,
                position=self._position,
                leave=self._leave,
                ncols=self._ncols,
                bar_format=self._bar_format,
                mininterval=self._mininterval,
                miniters=self._miniters,
            )

    def advance(self, n: int = 1, suffix: str = "") -> None:
        """Advance progress by n steps."""
        self._current = min(self._current + n, self._total)

        # Update GUI tracker
        if self._tracker:
            self._tracker.update(self._task_id, self._current)

        if self._on_progress:
            self._on_progress(self._current, self._total, suffix)

        # Update tqdm
        # Update tqdm: set the postfix without a redraw, so update() draws both and
        # mininterval still limits how often the line is redrawn.
        if self._tqdm:
            if suffix:
                self._tqdm.set_postfix_str(suffix, refresh=False)
            self._tqdm.update(n)

    def set_description(self, desc: str) -> None:
        """Update the description/label."""
        self._label = desc
        if self._tqdm:
            self._tqdm.set_description(desc)

    def is_cancelled(self) -> bool:
        """Check if operation should be cancelled."""
        if self._cancel_check:
            return self._cancel_check()
        return False

    def finish(self) -> None:
        """Finish progress tracking."""
        # Close tqdm
        if self._tqdm:
            self._tqdm.close()
            self._tqdm = None

        # Finish GUI tracker
        if self._tracker:
            self._tracker.finish(self._task_id)

        self._current = 0
        self._total = 0

    def __enter__(self) -> "ProgressReporter":
        return self

    def __exit__(self, *args) -> None:
        self.finish()


class NullReporter(ProgressReporter):
    """No-op reporter for when progress reporting is not needed.

    Useful for testing or when called without a reporter.
    """

    def __init__(self, cancel_check: Optional[Callable[[], bool]] = None) -> None:
        super().__init__(use_tqdm=False, cancel_check=cancel_check)

    def start(self, total: int, label: str = "") -> None:
        pass

    def advance(self, n: int = 1, suffix: str = "") -> None:
        pass

    def set_description(self, desc: str) -> None:
        pass

    def finish(self) -> None:
        pass


class NestedProgress:
    """Outer bar at position 0 plus a pool of positions for per-dataset bars.

    Each concurrent dataset takes a free position for its bar and returns it when
    done, so parallel bars never overlap (DESIGN_PHILOSOPHY §10). Size *slots* to
    the worker count: running out of positions is a caller bug.

    Usage:
        with NestedProgress(len(paths), "Workspace", slots=workers) as progress:
            def work(path):
                with progress.child(count(path), path.name) as reporter:
                    ...  # reporter.advance() per image
                progress.advance()
    """

    def __init__(
        self,
        total: int,
        label: str,
        *,
        slots: int,
        unit: str = "dataset",
        use_tqdm: bool = True,
        cancel_check: Optional[Callable[[], bool]] = None,
        on_progress: Optional[Callable[[int, int, str], None]] = None,
        ncols: int = 100,
        bar_format: Optional[str] = None,
        child_mininterval: float = 0.1,
        child_miniters: Optional[int] = None,
    ) -> None:
        """*ncols* and *bar_format* apply to the outer and child bars; the child_*
        refresh limits only to the per-dataset bars (see ProgressReporter)."""
        if slots < 1:
            raise ValueError(f"NestedProgress needs at least one slot, got {slots}")
        self._use_tqdm = use_tqdm
        self._cancel_check = cancel_check
        self._ncols = ncols
        self._bar_format = bar_format
        self._child_mininterval = child_mininterval
        self._child_miniters = child_miniters
        self._positions: List[int] = list(range(1, slots + 1))
        self._lock = Lock()
        self.outer = ProgressReporter(
            use_tqdm=use_tqdm,
            cancel_check=cancel_check,
            on_progress=on_progress,
            unit=unit,
            position=0,
            leave=True,
            ncols=ncols,
            bar_format=bar_format,
        )
        self.outer.start(total, label)

    def acquire_position(self) -> int:
        """Take the lowest free position."""
        with self._lock:
            if not self._positions:
                raise RuntimeError("NestedProgress has no free position; size slots to the worker count")
            return self._positions.pop(0)

    def release_position(self, position: int) -> None:
        """Return a position to the pool."""
        with self._lock:
            if position in self._positions:
                raise RuntimeError(f"Position {position} released twice")
            self._positions.append(position)
            self._positions.sort()

    @contextmanager
    def child(self, total: int, label: str, *, unit: str = "img") -> Iterator[ProgressReporter]:
        """Per-dataset reporter on a free position; finished and released on exit."""
        position = self.acquire_position()
        reporter = ProgressReporter(
            use_tqdm=self._use_tqdm,
            cancel_check=self._cancel_check,
            unit=unit,
            position=position,
            leave=False,
            ncols=self._ncols,
            bar_format=self._bar_format,
            mininterval=self._child_mininterval,
            miniters=self._child_miniters,
        )
        try:
            reporter.start(total, label)
            yield reporter
        finally:
            reporter.finish()
            self.release_position(position)

    def advance(self, n: int = 1, suffix: str = "") -> None:
        """Advance the outer bar; safe to call from worker threads."""
        with self._lock:
            self.outer.advance(n, suffix)

    def is_cancelled(self) -> bool:
        return self.outer.is_cancelled()

    def finish(self) -> None:
        self.outer.finish()

    def __enter__(self) -> "NestedProgress":
        return self

    def __exit__(self, *args) -> None:
        self.finish()
