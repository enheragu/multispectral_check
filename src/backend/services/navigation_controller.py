"""Navigation controller for browsing dataset images with filtering support."""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional, Sequence

from PyQt6.QtCore import QObject, pyqtSignal

from backend.services.filter_modes import FILTER_ALL
from common.log_utils import log_debug

if TYPE_CHECKING:
    from backend.services.dataset_session import DatasetSession


def index_after_change(bases: Sequence[str], previous_bases: Sequence[str],
                       previous: Optional[str]) -> Optional[int]:
    """Index in ``bases`` of the image to show once pairs left for the trash or came back.

    The image shown before (``previous``, in the list ``previous_bases``) when it is still
    in ``bases``; else the nearest one of the previous list that still is, the next one on a
    tie (the one that takes its place). Kept by image, not by index: a restore puts pairs
    before it, a delete takes pairs away. None when there is no such image (``previous`` in
    neither list, or nothing of the previous list left).
    """
    position = {base: index for index, base in enumerate(bases)}
    if previous in position:
        return position[previous]
    try:
        old = list(previous_bases).index(previous)
    except ValueError:
        return None
    survivors = [(abs(index - old), index < old, base)
                 for index, base in enumerate(previous_bases) if base in position]
    return position[min(survivors)[2]] if survivors else None


class NavigationController(QObject):
    """Manages image navigation (prev/next/jump) with filter-aware movement."""

    indexChanged = pyqtSignal(int)  # Emitted when current index changes
    navigationBlocked = pyqtSignal(str)  # Emitted when navigation is blocked with reason message

    def __init__(
        self,
        session: DatasetSession,
        get_filter_mode: Callable[[], int],
        filter_accepts: Callable[[Optional[str]], bool],
        parent: Optional[QObject] = None,
    ) -> None:
        """Initialize navigation controller.

        Args:
            session: Dataset session providing image list and filtering
            get_filter_mode: Callable that returns current filter mode
            filter_accepts: Callable that checks if a base passes current filter
            parent: Optional parent QObject
        """
        super().__init__(parent)
        self.session = session
        self._get_filter_mode = get_filter_mode
        self._filter_accepts = filter_accepts
        self._current_index = 0

    @property
    def current_index(self) -> int:
        """Get current image index."""
        return self._current_index

    @current_index.setter
    def current_index(self, value: int) -> None:
        """Set current image index and emit signal if changed."""
        if value != self._current_index:
            log_debug(f"current_index changed: {self._current_index} -> {value}, emitting indexChanged", "NAV")
            self._current_index = value
            self.indexChanged.emit(value)

    def prev(self, message_label: str = "filtered images", step: int = 1) -> bool:
        """Navigate to previous image respecting current filter.

        Args:
            message_label: Label to use in status message if navigation blocked
            step: Number of positions to move (default 1)

        Returns:
            True if navigation succeeded, False if blocked
        """
        if not self.session.has_images():
            return False
        if not self._navigate(-1, step):
            filter_mode = self._get_filter_mode()
            if filter_mode != FILTER_ALL:
                self.navigationBlocked.emit(f"No previous {message_label}.")
            return False
        return True

    def next(self, message_label: str = "filtered images", step: int = 1) -> bool:
        """Navigate to next image respecting current filter.

        Args:
            message_label: Label to use in status message if navigation blocked
            step: Number of positions to move (default 1)

        Returns:
            True if navigation succeeded, False if blocked
        """
        if not self.session.has_images():
            return False
        if not self._navigate(1, step):
            filter_mode = self._get_filter_mode()
            if filter_mode != FILTER_ALL:
                self.navigationBlocked.emit(f"No more {message_label}.")
            return False
        return True

    def jump_to(self, target_index: int) -> bool:
        """Jump directly to specific index.

        Args:
            target_index: Index to jump to

        Returns:
            True if jump succeeded, False if index invalid
        """
        if not self.session.has_images():
            return False
        count = self.session.total_pairs()
        if 0 <= target_index < count:
            self.current_index = target_index
            return True
        return False

    def reset(self) -> None:
        """Reset navigation to first image."""
        self.current_index = 0

    def _navigate(self, direction: int, step: int = 1) -> bool:
        """Internal navigation with filter support.

        Args:
            direction: 1 for next, -1 for previous
            step: Number of matching images to skip (default 1)

        Returns:
            True if navigation succeeded
        """
        if not self.session.has_images():
            return False

        # Use total_pairs() to support both datasets and collections
        total = self.session.total_pairs()
        if total <= 0:
            return False

        filter_mode = self._get_filter_mode()

        # No filter - simple circular navigation
        if filter_mode == FILTER_ALL:
            self.current_index = (self.current_index + direction * step) % total
            return True

        # Filter active - search for next matching image, skip `step` matches
        start = self._current_index
        candidate = start
        matches_found = 0
        for _ in range(total):
            candidate = (candidate + direction) % total
            base = self.session.get_base(candidate)
            if base and self._filter_accepts(base):
                matches_found += 1
                if matches_found >= step:
                    self.current_index = candidate  # Only emit once we found the target
                    return True

        # Fewer matches than step — land on the last match found (if any)
        if matches_found > 0:
            # Re-scan to find the last accepted candidate
            candidate = start
            last_match = start
            found = 0
            for _ in range(total):
                candidate = (candidate + direction) % total
                base = self.session.get_base(candidate)
                if base and self._filter_accepts(base):
                    found += 1
                    last_match = candidate
                    if found >= step:
                        break
            if last_match != start:
                self.current_index = last_match
                return True

        # No match found - index stays unchanged
        return False

    def filtered_position(self) -> tuple[int, int]:
        """Get current position in filtered list.

        Returns:
            Tuple of (current_index_in_filtered, total_filtered_count)
        """
        filter_mode = self._get_filter_mode()

        total = self.session.total_pairs()
        if filter_mode == FILTER_ALL or total == 0:
            return 0, 0

        filtered_total = 0
        filtered_index = 0
        for idx in range(total):
            base = self.session.get_base(idx)
            if not base or not self._filter_accepts(base):
                continue
            filtered_total += 1
            if idx == self.current_index:
                filtered_index = filtered_total

        return filtered_index, filtered_total
