"""View state controller managing display toggles and overlay invalidation.

Manages view state flags (grid, labels, rectified) and coordinates overlay
cache invalidation when these settings change.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional

from PyQt6.QtCore import QObject, pyqtSignal

if TYPE_CHECKING:
    from backend.services.dataset_session import DatasetSession


class ViewStateController(QObject):
    """Manages view state flags and coordinates overlay cache invalidation."""

    viewStateChanged = pyqtSignal()
    statusMessage = pyqtSignal(str, int)

    def __init__(
        self,
        session: "DatasetSession",
        parent: Optional[QObject] = None,
        # Callbacks
        invalidate_overlay_cache: Optional[Callable[[], None]] = None,
        load_current: Optional[Callable[[], None]] = None,
        has_calibration_data: Optional[Callable[[], bool]] = None,
        persist_preferences: Optional[Callable[..., None]] = None,
    ):
        """Initialize view state controller.

        Args:
            session: Dataset session
            parent: Optional parent QObject
            invalidate_overlay_cache: Callback to invalidate overlay cache
            load_current: Callback to reload current image
            has_calibration_data: Callback to check if calibration data exists
            persist_preferences: Callback to persist preference changes
        """
        super().__init__(parent)
        self.session = session

        self._invalidate_overlay_cache = invalidate_overlay_cache or (lambda: None)
        self._load_current = load_current or (lambda: None)
        self._has_calibration_data = has_calibration_data or (lambda: False)
        self._persist_preferences = persist_preferences or (lambda **kwargs: None)

        self._grid_mode = "off"  # "off", "thirds", "detailed"
        self._show_labels = False
        self._show_projected_labels = True
        self._show_overlays = True  # Info overlay (status text, calibration markers)
        self._view_rectified = False

    @property
    def grid_mode(self) -> str:
        """Get grid display mode: 'off', 'thirds', or 'detailed'."""
        return self._grid_mode

    @grid_mode.setter
    def grid_mode(self, value: str) -> None:
        """Set grid display mode."""
        if value not in ("off", "thirds", "detailed"):
            value = "off"
        if self._grid_mode != value:
            self._grid_mode = value
            self._persist_preferences(grid_mode=value)
            self._invalidate_overlay_cache()
            if self.session.has_images():
                self._load_current()
            self.viewStateChanged.emit()

    @property
    def show_labels(self) -> bool:
        """Get label display state."""
        return self._show_labels

    @show_labels.setter
    def show_labels(self, value: bool) -> None:
        """Set label display state."""
        if self._show_labels != value:
            self._show_labels = value
            self._persist_preferences(show_labels=value)
            self._invalidate_overlay_cache()
            if self.session.has_images():
                self._load_current()
            self.viewStateChanged.emit()

    @property
    def show_projected_labels(self) -> bool:
        """Get projected-label display state."""
        return self._show_projected_labels

    @show_projected_labels.setter
    def show_projected_labels(self, value: bool) -> None:
        """Set projected-label display state."""
        if self._show_projected_labels != value:
            self._show_projected_labels = value
            self._persist_preferences(show_projected_labels=value)
            self._invalidate_overlay_cache()
            if self.session.has_images():
                self._load_current()
            self.viewStateChanged.emit()

    def toggle_projected_labels(self, enabled: bool) -> None:
        """Toggle projected-label display."""
        self.show_projected_labels = enabled

    @property
    def show_overlays(self) -> bool:
        """Get info overlay display state (status text, calibration markers, corners)."""
        return self._show_overlays

    @show_overlays.setter
    def show_overlays(self, value: bool) -> None:
        """Set info overlay display state."""
        if self._show_overlays != value:
            self._show_overlays = value
            self._persist_preferences(show_overlays=value)
            self._invalidate_overlay_cache()
            if self.session.has_images():
                self._load_current()
            self.viewStateChanged.emit()

    def toggle_overlays(self, enabled: bool) -> None:
        """Toggle info overlay display.

        Args:
            enabled: True to show info overlays
        """
        self.show_overlays = enabled

    @property
    def view_rectified(self) -> bool:
        """Whether the images are shown undistorted (the only copy of this setting: the
        overlays are drawn with it)."""
        return self._view_rectified

    def toggle_labels(self, enabled: bool) -> None:
        """Toggle label display.

        Args:
            enabled: True to show labels
        """
        self.show_labels = enabled

    def toggle_rectified(self, enabled: bool) -> bool:
        """Show the images undistorted or not (the user's toggle), saved as a preference.

        Turning it on needs a calibration. A change redraws the current image once.

        Returns:
            True if toggle was successful, False if validation failed
        """
        if enabled and not self._has_calibration_data():
            self.statusMessage.emit(
                "Import calibration data before enabling rectified rendering.",
                4000
            )
            return False
        if self._view_rectified != enabled:
            self._view_rectified = enabled
            self._persist_preferences(view_rectified=enabled)
            self._invalidate_overlay_cache()
            if self.session.has_images():
                self._load_current()
            msg = "Rectified view enabled" if enabled else "Rectified view disabled"
            self.statusMessage.emit(msg, 3000)
            self.viewStateChanged.emit()
        return True

    def drop_rectified_without_calibration(self) -> bool:
        """Stop showing the images undistorted when the open data has no calibration; return
        whether it did.

        The preference is kept, so the next dataset with a calibration opens undistorted again.
        The caller draws the image again (it does so after every load).
        """
        if not self._view_rectified or self._has_calibration_data():
            return False
        self._view_rectified = False
        self._invalidate_overlay_cache()
        self.viewStateChanged.emit()
        return True

    def load_preferences(
        self,
        show_labels: bool = False,
        show_projected_labels: bool = True,
        show_overlays: bool = True,
        grid_mode: str = "off",
        view_rectified: bool = False,
    ) -> None:
        """Load view preferences without triggering cache invalidation.

        Args:
            show_labels: Initial label display state
            show_projected_labels: Initial projected-label display state (default True)
            show_overlays: Initial info overlay display state (default True)
            grid_mode: Grid display mode ("off", "thirds", "detailed")
            view_rectified: Initial undistorted view state (default False)
        """
        self._view_rectified = view_rectified
        self._grid_mode = grid_mode if grid_mode in ("off", "thirds", "detailed") else "off"
        self._show_labels = show_labels
        self._show_projected_labels = show_projected_labels
        self._show_overlays = show_overlays
