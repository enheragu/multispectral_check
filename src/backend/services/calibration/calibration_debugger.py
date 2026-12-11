"""Builds calibration debug artifacts (corner overlays of cached detections) and status summaries."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QColor, QPainter, QPixmap

from backend.dataset_layout import CHANNEL_DIR_NAMES
from backend.services.dataset_session import DatasetSession
from backend.utils.calibration import CalibrationCorners, CalibrationResult
from common.log_utils import log_error
from config import get_config

# One channel's overlay: detected, corners_found, expected_corners, refined, pixmap
CalibrationDebugPayload = Dict[str, Any]
CalibrationDebugBundle = Dict[str, Optional[CalibrationDebugPayload]]


class CalibrationDebugger:
    """Status formatting and debug overlays of the detections already cached (never detects)."""

    def __init__(
        self,
        session: DatasetSession,
        chessboard_size: Tuple[int, int],
    ) -> None:
        self.session = session
        self.chessboard_size = chessboard_size

    # ------------------------------------------------------------------
    # Detection state
    # ------------------------------------------------------------------
    def needs_corner_refresh(
        self,
        results: Optional[CalibrationResult],
        corners: Optional[Dict[str, Any]],  # Accept flexible corner format
    ) -> bool:
        """Check if corner detection needs to be run.

        Returns True only if results are missing. Does NOT check corners
        because corners are lazy-loaded from disk on demand.
        """
        # If we have results (even if False), detection was already run
        if results:
            # Check if at least one channel was processed
            lwir_result = results.get("lwir")
            vis_result = results.get("visible")
            if lwir_result is not None or vis_result is not None:
                return False  # Detection was already done
        return True  # No results, needs detection

    # ------------------------------------------------------------------
    # Status + debug bundle helpers
    # ------------------------------------------------------------------
    def format_status(
        self,
        base: str,
        results: Optional[CalibrationResult],
        corners: Optional[CalibrationCorners],
        *,
        include_counts: bool,
    ) -> str:
        expected = self.chessboard_size[0] * self.chessboard_size[1]
        status_parts: List[str] = []
        refined_flags = (corners or {}).get("refined", {}) if isinstance(corners, dict) else {}
        for label, key in (("LWIR", "lwir"), ("Visible", "visible")):
            result = (results or {}).get(key)
            if result is True:
                entry = f"{label}: detected"
            elif result is False:
                entry = f"{label}: not found"
            else:
                continue
            if include_counts:
                count = len(((corners or {}).get(key)) or [])
                is_refined = refined_flags.get(key, False) if isinstance(refined_flags, dict) else False
                refined_tag = ", refined" if is_refined else ""
                entry += f" ({count}/{expected} corners{refined_tag})"
            status_parts.append(entry)
        if not status_parts:
            status_parts.append("Chessboard detection skipped")
        return f"Calibration tagged for {base} ({'; '.join(status_parts)})"

    def build_cached_debug_bundle(
        self,
        base: str,
        results: Optional[CalibrationResult],
        corners: Optional[CalibrationCorners],
    ) -> Optional[CalibrationDebugBundle]:
        if not results:
            return None
        lwir_pixmap, vis_pixmap = self.session.load_raw_pixmaps(base)
        refined_flags = (corners or {}).get("refined", {}) if isinstance(corners, dict) else {}
        bundle: CalibrationDebugBundle = {
            "lwir": self._render_payload(
                lwir_pixmap,
                results.get("lwir"),
                (corners or {}).get("lwir"),
                refined=refined_flags.get("lwir", False) if isinstance(refined_flags, dict) else False,
            ),
            "visible": self._render_payload(
                vis_pixmap,
                results.get("visible"),
                (corners or {}).get("visible"),
                refined=refined_flags.get("visible", False) if isinstance(refined_flags, dict) else False,
            ),
        }
        if not any(bundle.values()):
            return None
        return bundle

    def save_debug_bundle(
        self,
        base: str,
        bundle: Optional[CalibrationDebugBundle],
    ) -> Tuple[Optional[Path], List[str]]:
        if not bundle:
            return None, []
        lines = [f"[calibration-debug] {base}"]
        saved_paths: List[Path] = []
        for channel in CHANNEL_DIR_NAMES:
            payload = bundle.get(channel) if isinstance(bundle, dict) else None
            if not payload:
                lines.append(f"  - {channel}: no frame")
                continue
            detected = payload.get("detected")
            if detected is True:
                status_label = "detected"
            elif detected is False:
                status_label = "missing"
            else:
                status_label = "unknown"
            found = payload.get("corners_found", 0)
            expected = payload.get("expected_corners", 0)
            lines.append(f"  - {channel}: {status_label} ({found}/{expected} corners)")
            saved = self._save_snapshot(base, channel, payload.get("pixmap"))
            if saved:
                lines.append(f"    saved: {saved}")
                saved_paths.append(saved)
        final_path = saved_paths[-1] if saved_paths else None
        return final_path, lines

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _render_payload(
        self,
        pixmap: Optional[QPixmap],
        detected: Optional[bool],
        corner_points: Optional[List[List[float]]],
        refined: bool = False,
    ) -> Optional[Dict[str, Any]]:
        if not pixmap or pixmap.isNull():
            return None
        canvas = pixmap.copy()
        painter = QPainter(canvas)
        pen_color = QColor("#00c853") if detected else QColor("#ff5252")
        count = len(corner_points or [])
        expected = self.chessboard_size[0] * self.chessboard_size[1]
        if corner_points:
            painter.setPen(pen_color)
            painter.setBrush(pen_color)
            radius = max(3, int(max(canvas.width(), canvas.height()) / 200))
            width = canvas.width()
            height = canvas.height()
            for u, v in corner_points:
                x = int(u * width)
                y = int(v * height)
                painter.drawEllipse(QPoint(x, y), radius, radius)
        painter.setBrush(QColor(0, 0, 0, 160))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRect(10, 10, 420, 48)  # Wider to accommodate "refined"
        painter.setPen(QColor("white"))
        if detected is True:
            status_label = "detected"
        elif detected is False:
            status_label = "missing"
        else:
            status_label = "unknown"
        refined_tag = ", refined" if refined else ""
        painter.drawText(20, 42, f"{status_label} ({count}/{expected} corners{refined_tag})")
        painter.end()
        return {
            "detected": detected,
            "corners_found": count,
            "expected_corners": expected,
            "refined": refined,
            "pixmap": canvas,
        }

    def _save_snapshot(
        self,
        base: str,
        channel: str,
        pixmap: Optional[QPixmap],
    ) -> Optional[Path]:
        """Save one overlay in the open dataset's debug folder (config.calibration_debug_dir)."""
        if not pixmap or pixmap.isNull():
            return None
        if self.session.dataset_path is None:
            log_error(f"No dataset is open: the debug overlay of {base} ({channel}) is not saved", "CALIB")
            return None
        debug_dir = Path(self.session.dataset_path) / get_config().calibration_debug_dir
        try:
            debug_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            return None
        safe_base = base.replace("/", "_")
        file_path = debug_dir / f"{safe_base}_{channel}_debug.png"
        if pixmap.save(str(file_path), "PNG"):
            return file_path
        return None