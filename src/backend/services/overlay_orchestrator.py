"""Overlay orchestrator for managing image overlays with caching and prefetching.

Coordinates rendering of calibration and label overlays on top of base images,
manages cache invalidation, and coordinates prefetching for smooth navigation.

Extracts overlay data from session/state and delegates rendering to OverlayWorkflow.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Set, Tuple

from PyQt6.QtCore import QObject
from PyQt6.QtGui import QColor, QPixmap

from common.reasons import format_reason_label
from common.log_utils import log_debug, log_warning
from backend.services.calibration.calibration_views import intrinsics_for_image
from backend.services.calibration.channel_projection import (CHANNELS, ChannelProjection, StereoGeometry,
                                                              calibration_square_size_mm, reference_depth_m)
from backend.services.labels.bbox_transform import BoxMappingError, DisplayMapping
from backend.utils.stereo_alignment import (AlignmentTransform, align_fov_crop, align_fov_with_padding,
                                            align_max_overlap)

if TYPE_CHECKING:
    from backend.services.dataset_session import DatasetSession
    from backend.services.viewer_state import ViewerState
    from backend.services.overlays.overlay_prefetcher import OverlayPrefetcher
    from backend.services.overlays.overlay_workflow import OverlayWorkflow


class OverlayOrchestrator(QObject):
    """Orchestrates overlay rendering, caching, and prefetching.

    Extracts all overlay-related data from session/state and passes it to
    OverlayWorkflow.render(). This centralizes the data extraction logic
    that was previously scattered in ImageViewer.
    """

    _MAX_ALIGNMENT_TRANSFORMS = 32

    def __init__(
        self,
        overlay_workflow: "OverlayWorkflow",
        overlay_prefetcher: "OverlayPrefetcher",
        session: "DatasetSession",
        state: "ViewerState",
        *,
        get_label_boxes: Callable[[str, str], List[Tuple[str, float, float, float, float, QColor, bool]]],
        get_label_signature: Callable[[str, str], Tuple[Any, ...]],
        get_label_notice: Callable[[str, str], Optional[str]],
        get_error_thresholds: Callable[[], Dict[str, float]],
        is_view_rectified: Callable[[], bool],
        parent: Optional[QObject] = None,
    ) -> None:
        """Initialize overlay orchestrator.

        Args:
            overlay_workflow: Workflow for rendering and caching overlays
            overlay_prefetcher: Prefetcher for preloading nearby overlays
            session: Dataset session providing loader and corners
            state: Viewer state with cache_data
            get_label_boxes: Callback to get label boxes for (base, channel)
            get_label_signature: Callback giving the signature of what the overlay
                draws for (base, channel), labels and suggestions (cache invalidation)
            get_label_notice: Callback giving a warning about the labels of (base, channel)
                drawn with the info texts (e.g. outdated suggestions), or None
            get_error_thresholds: Callback to get calibration error thresholds
            is_view_rectified: Callback giving whether the images are shown undistorted
                (the view state holds that setting; the caches key on it)
            parent: Optional parent QObject
        """
        super().__init__(parent)
        self.workflow = overlay_workflow
        self.prefetcher = overlay_prefetcher
        self.session = session
        self.state = state
        self._get_label_boxes = get_label_boxes
        self._get_label_signature = get_label_signature
        self._get_label_notice = get_label_notice
        self._get_error_thresholds = get_error_thresholds
        self._is_view_rectified = is_view_rectified

        # View settings (controlled by ImageViewer)
        self.align_mode = "disabled"  # "disabled", "full", "fov_focus"
        self.grid_mode = "thirds"  # "off", "thirds", "detailed"
        self.show_labels = False
        self.show_projected_labels = True
        self.show_overlays = True  # Info overlay (status text, calibration markers, corners)

        # Geometry of the calibration in use, kept with the calibration object it was built from
        self._geometry: Optional[Tuple[Any, Optional[StereoGeometry]]] = None
        # Homography of the stereo alignment, kept with what it was computed for:
        # (geometry, effective parallax, homography)
        self._cached_homography: Optional[Tuple[Any, Tuple[Any, ...], Any]] = None

        # Parallax correction: the plane at the reference depth (on) or at infinity (off), plus
        # the user's fine-tuning offset (visible pixels, Shift+WASD)
        self.parallax_offset_h: float = 0.0
        self.parallax_offset_v: float = 0.0
        self.apply_parallax_correction: bool = True

        # Last aligned pair: (alignment key, lwir_pixmap, vis_pixmap, transform); the key is
        # (base, align_mode, view_rectified, plane depth, parallax offset). Only the last one is kept
        # to avoid memory bloat.
        self._aligned_cache: Optional[
            Tuple[Tuple[Any, ...], QPixmap, QPixmap, Optional[AlignmentTransform]]
        ] = None
        # Alignment transform per alignment key (small objects, a few recent bases), so
        # display_mapping() finds the transform of the shown base even after the prefetcher
        # rendered (and replaced _aligned_cache with) a neighbour.
        self._alignment_transforms: "OrderedDict[Tuple[Any, ...], Optional[AlignmentTransform]]" = OrderedDict()

    @property
    def view_rectified(self) -> bool:
        """Whether the images are shown undistorted (read from the view state, never stored here)."""
        return self._is_view_rectified()

    def render_pair(self, base: str) -> Tuple[Optional[QPixmap], Optional[QPixmap]]:
        """Render overlayed pair for given base.

        Extracts all necessary data from session/state and renders both channels.

        Args:
            base: Image base name

        Returns:
            Tuple of (lwir_pixmap, vis_pixmap), either can be None
        """
        # Extract mark/reason data (unified format: base -> {reason, auto})
        cd = self.state.cache_data
        mark_entry = cd["marks"].get(base) or {}
        reason = mark_entry.get("reason")
        auto_reason = mark_entry.get("auto", False)

        reason_label = format_reason_label(reason, auto=auto_reason) if reason else None

        # Calibration data
        calibration_flag = self.state.is_calibration_marked(base)
        calibration_auto = self.state.is_calibration_auto(base)
        calib_results = self.state.get_calibration_results(base)
        # Only load corners if we need to show them (calibration marked AND has detection)
        calib_corners: Dict[str, Any] = {}
        if calibration_flag and (calib_results.get("lwir") or calib_results.get("visible")):
            calib_corners = self.session.get_corners(base) or {}

        # findChessboardCornersSB corners are already subpixel-accurate; show them directly.
        lwir_corners_primary = calib_corners.get("lwir")
        lwir_meta_primary = calib_corners.get("lwir_meta")
        vis_corners_primary = calib_corners.get("visible")
        vis_meta_primary = calib_corners.get("visible_meta")

        # Error data
        thresholds = self._get_error_thresholds()
        # Explicit keys, not a dotted path: bases may contain '.'
        calibration_errors: Dict[str, Optional[float]] = {
            "lwir": cd["reproj_errors"]["lwir"].get(base),
            "visible": cd["reproj_errors"]["visible"].get(base),
        }
        stereo_error = cd["extrinsic_errors"].get(base)

        # Get base pixmaps from session
        display_lwir, display_vis = self.session.prepare_display_pair(base, self.view_rectified)

        # Apply stereo alignment if enabled (any mode except "disabled")
        alignment_transform = None
        if self.align_mode != "disabled" and display_lwir and display_vis:
            key = self._alignment_key(base)
            cache = self._aligned_cache
            if cache is not None and cache[0] == key:
                display_lwir, display_vis, alignment_transform = cache[1], cache[2], cache[3]
                log_debug(f"Alignment cache hit for {base}", "ALIGN")
            else:
                display_lwir, display_vis, alignment_transform = self._apply_stereo_alignment(
                    display_lwir, display_vis, self.align_mode
                )
                self._aligned_cache = (key, display_lwir, display_vis, alignment_transform)
                log_debug(f"Alignment cache miss for {base}, cached", "ALIGN")
            self._remember_alignment(key, alignment_transform)

        # Label data (only if showing labels)
        # Format: (display_name, x_center, y_center, width, height, color, is_projected, is_auto)
        label_boxes_lwir: List[Tuple[str, float, float, float, float, QColor, bool, bool]] = []
        label_boxes_vis: List[Tuple[str, float, float, float, float, QColor, bool, bool]] = []
        label_sig_lwir: Optional[Tuple[Any, ...]] = None
        label_sig_vis: Optional[Tuple[Any, ...]] = None
        label_notice_lwir: Optional[str] = None
        label_notice_vis: Optional[str] = None

        if self.show_labels:
            # Get direct labels for each channel (is_projected=False)
            raw_lwir = self._get_label_boxes(base, "lwir")
            raw_vis = self._get_label_boxes(base, "visible")

            # Add is_projected=False flag to direct labels, keep is_auto
            label_boxes_lwir = [(d, x, y, w, h, c, False, auto) for d, x, y, w, h, c, auto in raw_lwir]
            label_boxes_vis = [(d, x, y, w, h, c, False, auto) for d, x, y, w, h, c, auto in raw_vis]

            # Project labels from the other channel (is_projected=True), straight into the
            # displayed image
            projected_to_lwir = self._project_labels(
                raw_vis, "visible", "lwir", base, self._display_mapping(base, "lwir", alignment_transform)
            )
            projected_to_vis = self._project_labels(
                raw_lwir, "lwir", "visible", base, self._display_mapping(base, "visible", alignment_transform)
            )

            # Append projected labels (only if show_projected_labels is enabled)
            if self.show_projected_labels:
                label_boxes_lwir.extend(projected_to_lwir)
                label_boxes_vis.extend(projected_to_vis)

            # Each channel also draws the other channel's boxes (projected): both signatures count
            sig_lwir = self._get_label_signature(base, "lwir")
            sig_vis = self._get_label_signature(base, "visible")
            label_sig_lwir = (sig_lwir, sig_vis)
            label_sig_vis = (sig_vis, sig_lwir)
            # An info text, so only with the info overlay
            if self.show_overlays:
                label_notice_lwir = self._get_label_notice(base, "lwir")
                label_notice_vis = self._get_label_notice(base, "visible")

        # When show_overlays is False, suppress info overlays (but keep grid and labels)
        if not self.show_overlays:
            reason = None
            reason_label = None
            calibration_flag = False
            calibration_auto = False
            calibration_errors = None
            stereo_error = None
            lwir_corners_primary = None
            lwir_meta_primary = None
            vis_corners_primary = None
            vis_meta_primary = None

        # Render LWIR with overlays
        # Pass corners based on display mode - transformation happens inside render
        display_lwir = self.workflow.render(
            base,
            "lwir",
            display_lwir,
            grid_mode=self.grid_mode,
            reason=reason,
            reason_label=reason_label,
            calibration=calibration_flag,
            calibration_auto=calibration_auto,
            calibration_detected=calib_results.get("lwir") if self.show_overlays else None,
            corner_points=lwir_corners_primary,
            corner_meta=lwir_meta_primary,
            warning_text=None,
            calibration_errors=calibration_errors,
            stereo_error=stereo_error,
            thresholds=thresholds,
            label_boxes=label_boxes_lwir,
            label_sig=label_sig_lwir,
            label_notice=label_notice_lwir,
            mapping=self._display_mapping(base, "lwir", alignment_transform),
        )

        # Render Visible with overlays
        # Pass corners based on display mode - transformation happens inside render
        display_vis = self.workflow.render(
            base,
            "visible",
            display_vis,
            grid_mode=self.grid_mode,
            reason=reason,
            reason_label=reason_label,
            calibration=calibration_flag,
            calibration_auto=calibration_auto,
            calibration_detected=calib_results.get("visible") if self.show_overlays else None,
            corner_points=vis_corners_primary,
            corner_meta=vis_meta_primary,
            warning_text=None,
            calibration_errors=calibration_errors,
            stereo_error=stereo_error,
            thresholds=thresholds,
            label_boxes=label_boxes_vis,
            label_sig=label_sig_vis,
            label_notice=label_notice_vis,
            mapping=self._display_mapping(base, "visible", alignment_transform),
        )

        return display_lwir, display_vis

    def display_mapping(self, base: str, channel: str) -> DisplayMapping:
        """How stored boxes of *base* map to the image the viewer shows for *channel*.

        The same mapping render_pair draws the labels with, so the GUI hit-tests and
        edits the boxes the user sees. The alignment is the one render_pair applies to
        *base* with the current view settings (none when it cannot align it), whichever
        base was rendered last.
        """
        return self._display_mapping(base, channel, self._alignment_for(base))

    def _alignment_for(self, base: str) -> Optional[AlignmentTransform]:
        """Alignment transform render_pair applies to *base* (None when not aligned)."""
        if self.align_mode == "disabled":
            return None
        key = self._alignment_key(base)
        if key in self._alignment_transforms:
            self._alignment_transforms.move_to_end(key)
            return self._alignment_transforms[key]
        cache = self._aligned_cache
        if cache is not None and cache[0] == key:
            transform = cache[3]
        else:
            # Not rendered with these settings (or forgotten): align it as render_pair would.
            lwir, vis = self.session.prepare_display_pair(base, self.view_rectified)
            transform = None
            if lwir and vis:
                _, _, transform = self._apply_stereo_alignment(lwir, vis, self.align_mode)
        self._remember_alignment(key, transform)
        return transform

    def _remember_alignment(
        self, key: Tuple[Any, ...], transform: Optional[AlignmentTransform],
    ) -> None:
        self._alignment_transforms[key] = transform
        self._alignment_transforms.move_to_end(key)
        while len(self._alignment_transforms) > self._MAX_ALIGNMENT_TRANSFORMS:
            self._alignment_transforms.popitem(last=False)

    def _drop_aligned(self) -> None:
        """Forget aligned pixmaps and transforms (view, parallax or calibration changed)."""
        self._aligned_cache = None
        self._alignment_transforms.clear()

    def _display_mapping(
        self, base: str, channel: str, alignment: Optional[AlignmentTransform],
    ) -> DisplayMapping:
        """DisplayMapping of *channel* for the current view settings and *alignment*."""
        original_size = self.session.get_original_image_size(base, channel)
        # Undistorted as the image is: only by a calibration solved for its size (calibration_views)
        matrices = intrinsics_for_image(self.session.loaded_calibration, channel, original_size) or {}
        return DisplayMapping(
            channel=channel,
            original_size=original_size,
            rectified=self.view_rectified,
            camera_matrix=matrices.get("camera_matrix"),
            distortion=matrices.get("distortion"),
            alignment=alignment,
        )

    def _alignment_key(self, base: str) -> Tuple[Any, ...]:
        """Everything the aligned pair of *base* depends on (cache key)."""
        return (base, self.align_mode, self.view_rectified, *self._effective_parallax())

    def ensure_cached(self, base: str) -> None:
        """Ensure overlay for base is in cache by rendering it."""
        self.render_pair(base)

    def prepare_prefetch(
        self,
        current_index: int,
        total_pairs: int,
        current_base: Optional[str],
        calibration_marked: Set[str],
        get_base: Callable[[int], Optional[str]],
    ) -> None:
        """Prepare prefetching for nearby images."""
        self.prefetcher.prepare(
            current_index=current_index,
            total_pairs=total_pairs,
            current_base=current_base,
            calibration_marked=calibration_marked,
            get_base=get_base,
        )

    def invalidate(self, base: Optional[str] = None) -> None:
        """Invalidate overlay cache."""
        self.workflow.invalidate(base)

    def invalidate_alignment_cache(self) -> None:
        """Invalidate cached homography and aligned pixmaps (call when calibration data changes)."""
        self._geometry = None
        self._cached_homography = None
        self._drop_aligned()

    def _project_labels(
        self,
        labels: List[Tuple[str, float, float, float, float, QColor, bool]],
        source_channel: str,
        target_channel: str,
        base: str,
        mapping: Optional[DisplayMapping] = None,
    ) -> List[Tuple[str, float, float, float, float, QColor, bool, bool]]:
        """Project labels from one channel to the other using calibration, into the image
        the viewer shows for the target channel.

        Each box maps through the plane the stereo alignment uses (ChannelProjection), on the
        export's path: into the target's raw image, or, when the view shows it undistorted,
        straight into its undistorted image (as the export's undistorted labels), and from
        there into the view (DisplayMapping.to_display). So the drawn box is the exported
        one and is not enclosed twice. All returned labels have is_projected=True and are in
        display coordinates (normalized to the displayed image).

        Args:
            labels: List of (display_name, x_center, y_center, width, height, color, is_auto)
            source_channel: 'visible' or 'lwir' - where labels were annotated
            target_channel: 'visible' or 'lwir' - where to project
            base: Image base name
            mapping: The target channel's display mapping (display_mapping by default)

        Returns:
            List of projected labels with is_projected=True flag
        """
        if not labels:
            return []

        geometry = self._stereo_geometry()
        if geometry is None:
            log_debug("No calibration relating the channels for label projection", "LABELS")
            return []
        depth, offset = self._effective_parallax()
        projection = ChannelProjection(geometry, depth, offset)

        # Get image sizes for normalization
        source_size = self.session.get_original_image_size(base, source_channel)
        target_size = self.session.get_original_image_size(base, target_channel)

        if not source_size or not target_size:
            log_debug(f"No image sizes for label projection", "LABELS")
            return []
        if mapping is None:
            mapping = self.display_mapping(base, target_channel)
        undistorted = mapping.shows_undistorted

        projected: List[Tuple[str, float, float, float, float, QColor, bool, bool]] = []

        for display_name, xc, yc, w, h, color, is_auto in labels:
            bbox = (xc, yc, w, h)
            try:
                proj_bbox = projection.project_box(source_channel, bbox, source_size, target_size,
                                                   undistorted_target=undistorted)
            except BoxMappingError as exc:
                log_warning(f"{base}: {source_channel} label {display_name!r} not projected onto "
                            f"{target_channel}: {exc}", "LABELS")
                continue
            shown = mapping.to_display(proj_bbox, undistorted=undistorted) if proj_bbox else None
            if shown:
                # Same color, with is_projected=True
                projected.append((display_name, *shown, color, True, is_auto))

        if projected:
            log_debug(
                f"Projected {len(projected)}/{len(labels)} labels from {source_channel} to {target_channel}",
                "LABELS"
            )

        return projected

    def clear(self) -> None:
        """Clear all cached overlays and cancel prefetching."""
        self.prefetcher.clear()
        self.invalidate()
        self.invalidate_alignment_cache()

    def set_align_mode(self, mode: str) -> None:
        """Set stereo alignment mode.

        Args:
            mode: One of:
                - 'disabled': No alignment, show original images
                - 'full': Full view with FOV highlighted
                - 'fov_focus': Crop to FOV region only
                - 'max_overlap': Show maximum overlap area (no green padding)
        """
        if mode not in ("disabled", "full", "fov_focus", "max_overlap"):
            mode = "disabled"
        if mode != self.align_mode:
            self.align_mode = mode
            self.invalidate()

    def set_parallax_offset(self, h: float, v: float) -> None:
        """Set the parallax fine-tuning offset in visible pixels (horizontal / vertical).

        Changing either component invalidates the cached homography so
        the next render recomputes it.
        """
        if h != self.parallax_offset_h or v != self.parallax_offset_v:
            self.parallax_offset_h = h
            self.parallax_offset_v = v
            self._cached_homography = None
            self._drop_aligned()
            self.invalidate()

    def set_apply_parallax_correction(self, enabled: bool) -> None:
        """Map through the plane at the reference depth (on) or at infinity (off); the
        calibration's reprojection stays on either way."""
        enabled = bool(enabled)
        if enabled != self.apply_parallax_correction:
            self.apply_parallax_correction = enabled
            self._cached_homography = None
            self._drop_aligned()
            self.invalidate()

    def set_grid_mode(self, mode: str) -> None:
        """Set grid display mode: 'off', 'thirds', or 'detailed'."""
        if mode not in ("off", "thirds", "detailed"):
            mode = "off"
        if mode != self.grid_mode:
            self.grid_mode = mode
            self.invalidate()

    def _effective_parallax(self) -> Tuple[Optional[float], Tuple[float, float]]:
        """(plane depth in metres or None for infinity, fine-tuning offset) the homographies use."""
        if self.apply_parallax_correction:
            return reference_depth_m(), (self.parallax_offset_h, self.parallax_offset_v)
        return None, (0.0, 0.0)

    def _stereo_geometry(self) -> Optional[StereoGeometry]:
        """The geometry of the calibration in use (None when it does not relate the channels),
        rebuilt when the session's calibration object changes."""
        calib = self.session.loaded_calibration
        cached = self._geometry
        if cached is None or cached[0] is not calib:
            cached = (calib, StereoGeometry.from_calibration(calib, calibration_square_size_mm(calib)))
            self._geometry = cached
        return cached[1]

    def set_show_labels(self, show: bool) -> None:
        """Set whether to show label box overlays."""
        if show != self.show_labels:
            self.show_labels = show
            self.invalidate()

    def set_show_projected_labels(self, show: bool) -> None:
        """Set whether to show projected (cross-channel) label overlays."""
        if show != self.show_projected_labels:
            self.show_projected_labels = show
            self.invalidate()

    def set_show_overlays(self, show: bool) -> None:
        """Set whether to show info overlays (status text, calibration markers, corners)."""
        if show != self.show_overlays:
            self.show_overlays = show
            self.invalidate()

    def _apply_stereo_alignment(
        self,
        lwir_pixmap: QPixmap,
        vis_pixmap: QPixmap,
        mode: str,
    ) -> Tuple[QPixmap, QPixmap, Optional[AlignmentTransform]]:
        """Apply stereo alignment based on mode.

        Args:
            lwir_pixmap: LWIR camera pixmap
            vis_pixmap: Visible camera pixmap
            mode: Alignment mode:
                - 'full': Show both images with FOV highlighted, visible area darkened outside FOV
                - 'fov_focus': Crop both images to show only the FOV region
                - 'max_overlap': Show maximum overlap area without green padding

        Returns:
            Tuple of (aligned_lwir, aligned_vis, transform); the pixmaps unchanged and
            no transform when the calibration does not allow alignment.
        """
        log_debug(f"_apply_stereo_alignment called with mode={mode}", "ALIGN")

        geometry = self._stereo_geometry()
        sizes = geometry.image_size if geometry is not None else {}
        if geometry is None or "lwir" not in sizes or "visible" not in sizes:
            log_debug("Missing calibration data for alignment", "ALIGN")
            return (lwir_pixmap, vis_pixmap, None)
        lwir_calib_size = sizes["lwir"]
        vis_calib_size = sizes["visible"]

        # The homography LWIR -> Visible, recomputed when the calibration or the parallax changes
        parallax = self._effective_parallax()
        cached = self._cached_homography
        if cached is not None and cached[0] is geometry and cached[1] == parallax:
            homography = cached[2]
            log_debug("Using cached homography", "ALIGN")
        else:
            depth, offset = parallax
            homography = geometry.homography("lwir", depth_m=depth, offset=offset)
            self._cached_homography = (geometry, parallax, homography)
            log_debug("Computed and cached new homography", "ALIGN")

        if homography is None:
            log_debug("Failed to compute alignment homography", "ALIGN")
            return (lwir_pixmap, vis_pixmap, None)

        # Apply alignment based on mode
        if mode == "fov_focus":
            # Crop to FOV only
            lwir_aligned, vis_aligned, transform = align_fov_crop(
                lwir_pixmap, vis_pixmap,
                homography,
                lwir_calib_size,
                vis_calib_size,
            )
        elif mode == "max_overlap":
            # Max overlap - the export's crop, no padding; in the rectified view it is computed
            # in the undistorted images, as the export computes it
            lwir_aligned, vis_aligned, transform = align_max_overlap(
                lwir_pixmap, vis_pixmap,
                homography,
                lwir_calib_size,
                vis_calib_size,
                rectified_with=({ch: (geometry.camera_matrix[ch], geometry.distortion[ch]) for ch in CHANNELS}
                                if self.view_rectified else None),
            )
        else:
            # Full view with FOV highlighted
            lwir_aligned, vis_aligned, transform = align_fov_with_padding(
                lwir_pixmap, vis_pixmap,
                homography,
                lwir_calib_size,
                vis_calib_size,
            )

        if transform is not None:
            log_debug(f"Alignment transform: output_size={transform.output_size}", "ALIGN")
        return (lwir_aligned, vis_aligned, transform)
