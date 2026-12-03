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
from common.log_utils import log_debug
from backend.services.labels.bbox_transform import DisplayMapping
from backend.utils.stereo_alignment import (AlignmentTransform, align_fov_crop, align_fov_with_padding,
                                            align_max_overlap, compute_alignment_homography)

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

        # View settings (controlled by ImageViewer)
        self.view_rectified = False
        self.align_mode = "disabled"  # "disabled", "full", "fov_focus"
        self.grid_mode = "thirds"  # "off", "thirds", "detailed"
        self.show_labels = False
        self.show_projected_labels = True
        self.show_overlays = True  # Info overlay (status text, calibration markers, corners)

        # Cached homography for stereo alignment (computed once per calibration)
        self._cached_homography: Optional[Any] = None
        self._cached_lwir_calib_size: Optional[Tuple[int, int]] = None
        self._cached_vis_calib_size: Optional[Tuple[int, int]] = None
        self._cached_extrinsic_id: Optional[int] = None  # Track if extrinsic changed
        self._cached_parallax_h: float = 0.0  # Track parallax used for cached H
        self._cached_parallax_v: float = 0.0

        # User-adjustable parallax correction (horizontal / vertical pixels)
        self.parallax_h: float = 0.0
        self.parallax_v: float = 0.0
        self.apply_parallax_correction: bool = True

        # Last aligned pair: (alignment key, lwir_pixmap, vis_pixmap, transform); the key is
        # (base, align_mode, view_rectified, parallax h, parallax v). Only the last one is kept
        # to avoid memory bloat.
        self._aligned_cache: Optional[
            Tuple[Tuple[Any, ...], QPixmap, QPixmap, Optional[AlignmentTransform]]
        ] = None
        # Alignment transform per alignment key (small objects, a few recent bases), so
        # display_mapping() finds the transform of the shown base even after the prefetcher
        # rendered (and replaced _aligned_cache with) a neighbour.
        self._alignment_transforms: "OrderedDict[Tuple[Any, ...], Optional[AlignmentTransform]]" = OrderedDict()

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

            # Project labels from other channel (is_projected=True)
            # vis -> lwir projection
            projected_to_lwir = self._project_labels(
                raw_vis, "visible", "lwir", base
            )
            # lwir -> vis projection
            projected_to_vis = self._project_labels(
                raw_lwir, "lwir", "visible", base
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
        matrices = self.session.calibration_matrices(channel) or {}
        return DisplayMapping(
            channel=channel,
            original_size=self.session.get_original_image_size(base, channel),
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
        self._cached_homography = None
        self._cached_extrinsic_id = None
        self._cached_lwir_calib_size = None
        self._cached_vis_calib_size = None
        self._drop_aligned()

    def _project_labels(
        self,
        labels: List[Tuple[str, float, float, float, float, QColor, bool]],
        source_channel: str,
        target_channel: str,
        base: str,
    ) -> List[Tuple[str, float, float, float, float, QColor, bool, bool]]:
        """Project labels from one channel to the other using calibration.

        Uses the homography computed for stereo alignment to project bbox coordinates.
        All returned labels have is_projected=True.

        Args:
            labels: List of (display_name, x_center, y_center, width, height, color, is_auto)
            source_channel: 'visible' or 'lwir' - where labels were annotated
            target_channel: 'visible' or 'lwir' - where to project
            base: Image base name

        Returns:
            List of projected labels with is_projected=True flag
        """
        if not labels:
            return []

        # Get calibration data for projection
        # Need both intrinsics and extrinsic
        lwir_mat = self.session.calibration_matrices("lwir") or {}
        vis_mat = self.session.calibration_matrices("visible") or {}
        extrinsic = self.session.calibration_extrinsic or {}

        if not lwir_mat or not vis_mat or not extrinsic:
            log_debug(
                f"No calibration data for label projection "
                f"(lwir={bool(lwir_mat)}, vis={bool(vis_mat)}, ext={bool(extrinsic)})",
                "LABELS"
            )
            return []

        # Get or compute homography for this projection direction
        homography = self._get_projection_homography(
            source_channel, target_channel, lwir_mat, vis_mat, extrinsic, base
        )

        if homography is None:
            return []

        # Get image sizes for normalization
        source_size = self.session.get_original_image_size(base, source_channel)
        target_size = self.session.get_original_image_size(base, target_channel)

        if not source_size or not target_size:
            log_debug(f"No image sizes for label projection", "LABELS")
            return []

        # Import here to avoid circular imports
        from backend.services.labels.bbox_transform import project_bbox_with_homography

        projected: List[Tuple[str, float, float, float, float, QColor, bool, bool]] = []

        for display_name, xc, yc, w, h, color, is_auto in labels:
            bbox = (xc, yc, w, h)
            proj_bbox = project_bbox_with_homography(
                bbox, homography, source_size, target_size
            )
            if proj_bbox:
                proj_xc, proj_yc, proj_w, proj_h = proj_bbox
                # Use same color but with is_projected=True
                projected.append((display_name, proj_xc, proj_yc, proj_w, proj_h, color, True, is_auto))

        if projected:
            log_debug(
                f"Projected {len(projected)}/{len(labels)} labels from {source_channel} to {target_channel}",
                "LABELS"
            )

        return projected

    def _get_projection_homography(
        self,
        source_channel: str,
        target_channel: str,
        lwir_mat: Dict[str, Any],
        vis_mat: Dict[str, Any],
        extrinsic: Dict[str, Any],
        base: str,
    ) -> Optional[Any]:
        """Get or compute homography for label projection between channels.

        Reuses compute_alignment_homography from stereo_alignment.py.
        """
        # Determine source and target matrices
        if source_channel == "visible":
            source_mat = vis_mat
            target_mat = lwir_mat
            source_is_lwir = False
        else:
            source_mat = lwir_mat
            target_mat = vis_mat
            source_is_lwir = True

        # Get image size for homography computation
        source_size = self.session.get_original_image_size(base, source_channel)
        if not source_size:
            return None

        effective_h, effective_v = self._effective_parallax()

        try:
            homography = compute_alignment_homography(
                source_matrix=source_mat,
                target_matrix=target_mat,
                rotation=extrinsic["rotation"],
                translation=extrinsic["translation"],
                image_size=source_size,
                source_is_lwir=source_is_lwir,
                parallax_h=effective_h,
                parallax_v=effective_v,
            )
            return homography
        except Exception as e:
            log_debug(f"Failed to compute projection homography: {e}", "LABELS")
            return None

    def clear(self) -> None:
        """Clear all cached overlays and cancel prefetching."""
        self.prefetcher.clear()
        self.invalidate()
        self.invalidate_alignment_cache()

    def set_view_rectified(self, rectified: bool) -> None:
        """Set whether to show rectified images."""
        if rectified != self.view_rectified:
            self.view_rectified = rectified
            self._drop_aligned()  # Invalidate aligned cache on view change
            self.invalidate()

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

    def set_parallax_correction(self, h: float, v: float) -> None:
        """Set the parallax correction in pixels (horizontal / vertical).

        Changing either component invalidates the cached homography so
        the next render recomputes it.
        """
        if h != self.parallax_h or v != self.parallax_v:
            self.parallax_h = h
            self.parallax_v = v
            # Force homography recomputation (parallax changes the matrix)
            self._cached_homography = None
            self._drop_aligned()
            self.invalidate()

    def set_apply_parallax_correction(self, enabled: bool) -> None:
        """Enable or disable additive parallax correction without disabling calibration reprojection."""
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

    def _effective_parallax(self) -> Tuple[float, float]:
        """Get parallax actually applied in homography computations."""
        if self.apply_parallax_correction:
            return self.parallax_h, self.parallax_v
        return 0.0, 0.0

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

        # Get calibration data
        lwir_matrices = self.session.calibration_matrices("lwir")
        vis_matrices = self.session.calibration_matrices("visible")
        extrinsic = self.session.calibration_extrinsic

        log_debug(f"Matrices available: lwir={lwir_matrices is not None}, vis={vis_matrices is not None}, ext={extrinsic is not None}", "ALIGN")

        if not lwir_matrices or not vis_matrices or not extrinsic:
            log_debug("Missing calibration data for alignment", "ALIGN")
            return (lwir_pixmap, vis_pixmap, None)

        # Get calibration sizes
        lwir_size_raw = lwir_matrices.get("image_size")
        vis_size_raw = vis_matrices.get("image_size")

        lwir_calib_size = (int(lwir_size_raw[0]), int(lwir_size_raw[1])) if lwir_size_raw else (640, 480)
        vis_calib_size = (int(vis_size_raw[0]), int(vis_size_raw[1])) if vis_size_raw else (1600, 1200)

        # Use cached homography if valid (extrinsic data hasn't changed)
        extrinsic_id = id(extrinsic)
        effective_h, effective_v = self._effective_parallax()
        if (
            self._cached_homography is not None
            and self._cached_extrinsic_id == extrinsic_id
            and self._cached_lwir_calib_size == lwir_calib_size
            and self._cached_vis_calib_size == vis_calib_size
            and self._cached_parallax_h == effective_h
            and self._cached_parallax_v == effective_v
        ):
            homography = self._cached_homography
            log_debug("Using cached homography", "ALIGN")
        else:
            # Compute and cache homography LWIR → Visible
            homography = compute_alignment_homography(
                lwir_matrices, vis_matrices,
                extrinsic["rotation"],
                extrinsic["translation"],
                lwir_calib_size,
                source_is_lwir=True,
                parallax_h=effective_h,
                parallax_v=effective_v,
            )
            if homography is not None:
                self._cached_homography = homography
                self._cached_extrinsic_id = extrinsic_id
                self._cached_lwir_calib_size = lwir_calib_size
                self._cached_vis_calib_size = vis_calib_size
                self._cached_parallax_h = effective_h
                self._cached_parallax_v = effective_v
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
            # Max overlap - no green padding, show only valid image data
            lwir_aligned, vis_aligned, transform = align_max_overlap(
                lwir_pixmap, vis_pixmap,
                homography,
                lwir_calib_size,
                vis_calib_size,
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
