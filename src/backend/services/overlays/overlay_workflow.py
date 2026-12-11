"""Draw and cache per-image overlays (labels, reasons, calibration cues) for the viewer."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QColor, QPainter, QPen, QPixmap

from backend.dataset_layout import CHANNEL_DIR_NAMES
from backend.services.labels.bbox_transform import DisplayMapping
from backend.services.lru_index import LRUIndex
from backend.utils.overlays import (
    draw_calibration_overlay,
    draw_overlay_labels,
    draw_label_boxes,
    draw_reason_overlay,
    paint_rule_of_thirds,
)
from common.reasons import REASON_STYLES
from common.log_utils import log_debug

# LabelOverlay: (display_name, x_center, y_center, width, height, color, is_projected, is_auto)
# is_projected=True means label was computed from other channel, shown with dashed line; its box
# is in display coordinates already (the others in stored, original-image coordinates)
# is_auto=True means label is auto-detected and pending review
LabelOverlay = Tuple[str, float, float, float, float, QColor, bool, bool]
CALIBRATION_BORDER_COLOR = QColor("#00ffea")
CALIBRATION_ERROR_COLOR = QColor("#dc3545")
WARNING_LABEL_COLOR = QColor("#ffb347")
INTERPOLATED_CORNER_COLOR = QColor("#ff8c00")  # orange for interpolated corners
_META_DIRECT_THRESH = 0.5


@dataclass
class OverlayCacheEntry:
    signature: Tuple[Any, ...]
    pixmap: QPixmap


class OverlayWorkflow:
    def __init__(self, cache_limit: int = 24) -> None:
        self.cache_limit = cache_limit
        self._overlay_cache: Dict[str, Dict[str, OverlayCacheEntry]] = {}
        self._overlay_cache_order = LRUIndex(cache_limit)

    def invalidate(self, base: Optional[str] = None) -> None:
        if base is None:
            self._overlay_cache.clear()
            self._overlay_cache_order.clear()
            return
        self._overlay_cache.pop(base, None)
        self._overlay_cache_order.remove(base)

    def is_cached(self, base: str) -> bool:
        bucket = self._overlay_cache.get(base)
        if not bucket:
            return False
        for channel in CHANNEL_DIR_NAMES:
            entry = bucket.get(channel)
            if not entry or not entry.pixmap or entry.pixmap.isNull():
                return False
        return True

    def _corner_signature(
        self,
        corner_points: Optional[List[List[float]]],
        corner_meta: Optional[List[float]] = None,
    ) -> Optional[Tuple[Any, ...]]:
        if not corner_points:
            return None
        pts = tuple((round(pt[0], 4), round(pt[1], 4)) for pt in corner_points)
        if corner_meta is None:
            return pts
        meta_sig = tuple(int(v > _META_DIRECT_THRESH) for v in corner_meta)
        return pts + (meta_sig,)

    def build_signature(
        self,
        view_rectified: bool,
        grid_mode: str,
        reason: Optional[str],
        reason_label: Optional[str],
        calibration: bool,
        calibration_auto: bool,
        calibration_detected: Optional[bool],
        corner_points: Optional[List[List[float]]],
        warning_text: Optional[str] = None,
        calibration_errors: Optional[Dict[str, Optional[float]]] = None,
        stereo_error: Optional[float] = None,
        thresholds: Optional[Dict[str, float]] = None,
        label_sig: Optional[Tuple[Any, ...]] = None,
        alignment_output_size: Optional[Tuple[int, int]] = None,
        corner_meta: Optional[List[float]] = None,
        label_notice: Optional[str] = None,
    ) -> Tuple[Any, ...]:
        def _rounded_errors(errors: Optional[Dict[str, Optional[float]]]) -> Optional[Tuple[Tuple[str, float], ...]]:
            if not errors:
                return None
            items = []
            for key in sorted(errors.keys()):
                val = errors.get(key)
                if isinstance(val, (int, float)):
                    items.append((key, round(float(val), 4)))
            return tuple(items) if items else None

        def _rounded_thresholds(data: Optional[Dict[str, float]]) -> Optional[Tuple[Tuple[str, float], ...]]:
            if not data:
                return None
            return tuple(sorted((k, round(float(v), 4)) for k, v in data.items()))

        return (
            view_rectified,
            grid_mode,
            reason or "",
            (reason_label or "")[:64],
            calibration,
            calibration_auto,
            calibration_detected,
            self._corner_signature(corner_points, corner_meta),
            (warning_text or "")[:64],
            _rounded_errors(calibration_errors),
            round(stereo_error, 4) if isinstance(stereo_error, (int, float)) else None,
            _rounded_thresholds(thresholds),
            label_sig,
            alignment_output_size,
            label_notice or "",
        )

    def _get_cached_overlay(
        self,
        base: str,
        channel: str,
        signature: Tuple[Any, ...],
    ) -> Optional[QPixmap]:
        bucket = self._overlay_cache.get(base)
        if not bucket:
            return None
        entry = bucket.get(channel)
        if not entry:
            return None
        if entry.signature != signature or not entry.pixmap or entry.pixmap.isNull():
            return None
        return entry.pixmap

    def _track_overlay_cache_use(self, base: Optional[str]) -> None:
        if not base:
            return
        evicted = self._overlay_cache_order.touch(base)
        for key in evicted:
            if key in self._overlay_cache:
                del self._overlay_cache[key]
        self._enforce_overlay_cache_limit()

    def _enforce_overlay_cache_limit(self) -> None:
        while len(self._overlay_cache) > self.cache_limit:
            evicted = self._overlay_cache_order.pop_oldest()
            if evicted is None:
                break
            if evicted in self._overlay_cache:
                del self._overlay_cache[evicted]

    def _transform_label_boxes(
        self,
        label_boxes: List[LabelOverlay],
        mapping: DisplayMapping,
    ) -> List[LabelOverlay]:
        """Map label boxes (stored, original-image coordinates) to the displayed image.

        Projected boxes already are in display coordinates (OverlayOrchestrator._project_labels
        projects them straight into the displayed image) and pass as they are. A box with no
        part in view is dropped.
        """
        transformed: List[LabelOverlay] = []
        for display_name, xc, yc, w, h, color, is_projected, is_auto in label_boxes:
            box = (xc, yc, w, h) if is_projected else mapping.to_display((xc, yc, w, h))
            if box is not None:
                transformed.append((display_name, *box, color, is_projected, is_auto))
        return transformed

    def render(
        self,
        base: str,
        channel: str,
        pixmap: Optional[QPixmap],
        *,
        grid_mode: str,
        reason: Optional[str],
        reason_label: Optional[str],
        calibration: bool,
        calibration_auto: bool,
        calibration_detected: Optional[bool],
        corner_points: Optional[List[List[float]]],
        corner_meta: Optional[List[float]] = None,
        warning_text: Optional[str],
        calibration_errors: Optional[Dict[str, Optional[float]]],
        stereo_error: Optional[float],
        thresholds: Optional[Dict[str, float]],
        label_boxes: List[LabelOverlay],
        label_sig: Optional[Tuple[Any, ...]],
        label_notice: Optional[str],
        mapping: DisplayMapping,
    ) -> Optional[QPixmap]:
        """Draw the overlays of one channel on a copy of *pixmap* (cached per signature).

        *mapping* maps stored coordinates (labels, calibration corners) to the
        displayed image; it also says whether the view is rectified and aligned.
        *label_notice* is a warning about the channel's labels or suggestions, drawn
        with the info texts.
        """
        if not pixmap or pixmap.isNull():
            return None
        view_rectified = mapping.rectified
        signature = self.build_signature(
            view_rectified,
            grid_mode,
            reason,
            reason_label,
            calibration,
            calibration_auto,
            calibration_detected,
            corner_points,
            warning_text,
            calibration_errors,
            stereo_error,
            thresholds,
            label_sig,
            alignment_output_size=mapping.alignment.output_size if mapping.alignment else None,
            corner_meta=corner_meta,
            label_notice=label_notice,
        )
        cached = self._get_cached_overlay(base, channel, signature)
        if cached is not None:
            return cached

        base_pix = pixmap.copy()
        base_w, base_h = base_pix.width(), base_pix.height()
        overlay_pen_width = max(2, int(max(base_w, base_h) / 200))
        painter = QPainter(base_pix)

        if grid_mode and grid_mode != "off":
            paint_rule_of_thirds(painter, base_w, base_h, detailed=(grid_mode == "detailed"))

        label_entries: List[Tuple[str, QColor]] = []
        if reason:
            style = REASON_STYLES.get(reason, {"color": QColor("red"), "text": reason})
            label_color: QColor = style.get("color", QColor("red"))  # type: ignore[assignment]
            label_text = reason_label or str(style.get("text", reason))
            draw_reason_overlay(painter, base_pix, label_color, label_text, overlay_pen_width)
            label_entries.append((label_text, label_color))
        if calibration:
            draw_calibration_overlay(painter, base_pix, CALIBRATION_BORDER_COLOR, max(3, overlay_pen_width + 1))
            # Build calibration status with Auto/User prefix
            prefix = "Auto" if calibration_auto else "Manual"
            if warning_text:
                status = f"{prefix}: Calibration. Chessboard discarded"
            elif calibration_detected is not None:
                status = f"{prefix}: Calibration"
            else:
                status = f"{prefix}: Calibration"
            label_entries.append((status, CALIBRATION_BORDER_COLOR))
        if warning_text:
            trimmed = warning_text if len(warning_text) <= 60 else f"{warning_text[:57]}…"
            prefix = "Discarded" if calibration else "Warning"
            label_entries.append((f"{prefix}: {trimmed}", WARNING_LABEL_COLOR))
        if calibration_errors:
            channel_map = {"lwir": "LWIR", "visible": "Visible"}
            value = calibration_errors.get(channel)
            if isinstance(value, (int, float)):
                threshold = (thresholds or {}).get(channel, 0.0)
                color = CALIBRATION_ERROR_COLOR if threshold and float(value) > threshold else CALIBRATION_BORDER_COLOR
                label_entries.append((f"{channel_map.get(channel, channel).upper()} {float(value):.3f} px", color))
        if isinstance(stereo_error, (int, float)):
            threshold = (thresholds or {}).get("stereo", 0.0)
            color = CALIBRATION_ERROR_COLOR if threshold and float(stereo_error) > threshold else CALIBRATION_BORDER_COLOR
            label_entries.append((f"Stereo {float(stereo_error):.3f} px", color))
        if label_notice:
            label_entries.append((label_notice, WARNING_LABEL_COLOR))
        if label_entries:
            draw_overlay_labels(painter, base_pix.width(), base_pix.height(), label_entries)

        # Transform and draw label boxes
        if label_boxes:
            draw_label_boxes(painter, base_w, base_h, self._transform_label_boxes(label_boxes, mapping))

        # Calibration corners (stored normalised to the original image) in display pixels;
        # interpolated corners are drawn as an orange cross
        if corner_points and mapping.original_size:
            dot_color = WARNING_LABEL_COLOR if warning_text else CALIBRATION_BORDER_COLOR
            u0, v0 = corner_points[0]
            log_debug(
                f"Corner transform [{channel}]: orig_size={mapping.original_size}, base={base_w}x{base_h}, "
                f"has_align={mapping.alignment is not None}, view_rectified={view_rectified}, "
                f"corner0=({u0:.4f},{v0:.4f})",
                "OVERLAY"
            )
            r = max(3, overlay_pen_width)
            r_interp = max(4, overlay_pen_width + 1)
            pen_interp = QPen(INTERPOLATED_CORNER_COLOR, overlay_pen_width)
            for i, (px, py) in enumerate(mapping.points_to_display(corner_points)):
                x, y = int(px), int(py)
                is_interp = corner_meta is not None and i < len(corner_meta) and corner_meta[i] <= _META_DIRECT_THRESH
                if is_interp:
                    painter.setPen(pen_interp)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawLine(x - r_interp, y - r_interp, x + r_interp, y + r_interp)
                    painter.drawLine(x - r_interp, y + r_interp, x + r_interp, y - r_interp)
                else:
                    painter.setPen(dot_color)
                    painter.setBrush(dot_color)
                    painter.drawEllipse(QPoint(x, y), r, r)

        painter.end()
        bucket = self._overlay_cache.setdefault(base, {})
        bucket[channel] = OverlayCacheEntry(signature, base_pix)
        self._track_overlay_cache_use(base)
        return base_pix
