"""Dialog to review calibration errors and mark outliers."""
from __future__ import annotations

from statistics import mean
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from backend.services.calibration.outlier_rejection import channel_thresholds, row_errors
from backend.services.progress_tracker import ProgressSnapshot
from frontend.widgets import style
from frontend.widgets.progress_panel import ProgressPanel


# Table color config (adjust here if you want a different palette)
DEFAULT_BG = QColor(232, 235, 239)  # neutral soft gray for missing/metadata cells
VALID_BG = QColor(252, 253, 254)    # near-white for valid numeric values
OUTLIER_BG = QColor(220, 53, 69)    # red for outliers
TEXT_DEFAULT = QColor(36, 40, 44)   # dark gray text
TEXT_INVERT = Qt.GlobalColor.white

# Sentinel value for non-numeric items (always sorted last)
_NON_NUMERIC_SENTINEL = float("inf")


class NumericTableItem(QTableWidgetItem):
    """QTableWidgetItem that sorts numerically using UserRole data.

    Non-numeric items (no UserRole set or inf) are always placed at the end,
    regardless of ascending/descending sort order.

    We achieve this by storing float('inf') for non-numeric values in UserRole.
    This way they naturally sort to the end in ascending order.
    For descending order, we need to detect the sort order and adjust.
    """

    def __lt__(self, other: QTableWidgetItem) -> bool:
        self_val = self.data(Qt.ItemDataRole.UserRole)
        other_val = other.data(Qt.ItemDataRole.UserRole)

        # Get numeric values - None or inf means "invalid/no data"
        self_num = float(self_val) if isinstance(self_val, (int, float)) else float("inf")
        other_num = float(other_val) if isinstance(other_val, (int, float)) else float("inf")

        self_is_invalid = self_num == float("inf")
        other_is_invalid = other_num == float("inf")

        # Check if we're sorting descending by looking at header
        table = self.tableWidget()
        descending = False
        if table:
            header = table.horizontalHeader()
            if header:
                sort_col = header.sortIndicatorSection()
                if sort_col == self.column():
                    descending = header.sortIndicatorOrder() == Qt.SortOrder.DescendingOrder

        # Invalid values always go to the end regardless of sort direction
        if self_is_invalid and other_is_invalid:
            # Both invalid: compare by text
            return (self.text() or "") < (other.text() or "")
        if self_is_invalid:
            # self is invalid, other is valid
            # In ascending: invalid goes last (return False = self > other)
            # In descending: invalid still goes last (return True = self < other, but Qt inverts it)
            return descending
        if other_is_invalid:
            # other is invalid, self is valid
            return not descending

        # Both valid: normal numeric comparison
        return self_num < other_num


class CalibrationOutliersDialog(QDialog):
    def __init__(
        self,
        rows: List[Dict[str, Optional[float]]],
        parent=None,
        refresh_intrinsic_callback: Optional[Callable[[Dict[str, Set[str]], Dict[str, Set[str]]], None]] = None,
        refresh_extrinsic_callback: Optional[Callable[[Dict[str, Set[str]], Dict[str, Set[str]]], None]] = None,
        calibration_info: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Calibration outliers")
        self._rows = rows  # full set
        self._display_rows: List[Dict[str, Optional[float]]] = []
        self._row_lookup: Dict[str, Dict[str, Optional[float]]] = {}
        self._include_state: Dict[str, Dict[str, bool]] = {}
        # Threshold of each channel on the shown errors (outlier_rejection.reject_round)
        self._thresholds: Dict[str, float] = {}
        self._updating_table = False
        self._refresh_intrinsic_callback = refresh_intrinsic_callback
        self._refresh_extrinsic_callback = refresh_extrinsic_callback
        self._calibration_info = calibration_info or {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)

        card = QWidget(self)
        card.setObjectName("outliers_card")
        card.setStyleSheet(style.card_style("outliers_card") + style.table_widget_style())

        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(14, 14, 14, 14)
        card_layout.setSpacing(10)

        table_title = QLabel("Image summary (error and inclusion):")
        table_title.setStyleSheet(style.heading_style())
        table_title.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard)
        card_layout.addWidget(table_title)

        hint = QLabel(
            "Per-channel reprojection error (px). The solver already auto-excludes outlier "
            "views/pairs on each run; this panel is for reviewing and overriding that choice. "
            "Uncheck a cell to exclude that view from solves, or re-check (or 'Add all') to force it back in, "
            "then 'Rerun' to recompute."
        )
        hint.setWordWrap(True)
        hint.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard)
        card_layout.addWidget(hint)

        self.table = QTableWidget(len(rows), 8, card)
        self.table.setHorizontalHeaderLabels(
            ["#", "Image", "LWIR", "Visible", "Stereo", "Include LWIR", "Include Visible", "Include Stereo"]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)

        # Fail fast: check header exists
        v_header = self.table.verticalHeader()
        h_header = self.table.horizontalHeader()
        if v_header is not None:
            v_header.setVisible(False)
        if h_header is not None:
            h_header.setStretchLastSection(True)
            # Set minimum widths for columns to fit header text
            h_header.setMinimumSectionSize(40)
            # Resize mode: fit content but allow user resize
            h_header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)

        self.table.setAlternatingRowColors(False)
        self.table.setSortingEnabled(True)
        card_layout.addWidget(self.table)

        # Add progress panel (hidden by default, shown during calibration)
        self.progress_panel = ProgressPanel(card)
        self.progress_panel.hide()
        card_layout.addWidget(self.progress_panel)

        self.stats_title = QLabel("Reprojection error summary:")
        self.stats_title.setStyleSheet(style.heading_style())
        self.stats_title.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard)
        card_layout.addWidget(self.stats_title)
        stats_box, stats_layout = style.make_panel("outliers_stats_panel", margins=(8, 6, 8, 8))
        self.stats_label = QLabel()
        self.stats_label.setWordWrap(True)
        self.stats_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard)
        stats_layout.addWidget(self.stats_label)

        # Add calibration info note if available
        if self._calibration_info:
            self.calib_info_label = QLabel()
            self.calib_info_label.setWordWrap(True)
            self.calib_info_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard)
            self.calib_info_label.setStyleSheet(f"color: {style.TEXT_CAPTION}; font-size: 11px; margin-top: 6px;")
            self._update_calibration_info_label()
            stats_layout.addWidget(self.calib_info_label)
        else:
            self.calib_info_label = None

        card_layout.addWidget(stats_box)

        self._populate_table(rows)
        self.table.itemChanged.connect(self._handle_item_changed)

        buttons_layout = QHBoxLayout()
        self.refresh_intrinsic_btn: Optional[QPushButton] = None
        self.refresh_extrinsic_btn: Optional[QPushButton] = None
        if self._refresh_intrinsic_callback is not None:
            self.refresh_intrinsic_btn = QPushButton("Rerun intrinsics")
            self.refresh_intrinsic_btn.setFixedHeight(style.BUTTON_HEIGHT)
            self.refresh_intrinsic_btn.clicked.connect(self._handle_refresh_intrinsic)
            buttons_layout.addWidget(self.refresh_intrinsic_btn)
        if self._refresh_extrinsic_callback is not None:
            self.refresh_extrinsic_btn = QPushButton("Rerun extrinsics")
            self.refresh_extrinsic_btn.setFixedHeight(style.BUTTON_HEIGHT)
            self.refresh_extrinsic_btn.clicked.connect(self._handle_refresh_extrinsic)
            buttons_layout.addWidget(self.refresh_extrinsic_btn)
        add_all_btn = QPushButton("Add all")
        add_all_btn.setFixedHeight(style.BUTTON_HEIGHT)
        add_all_btn.clicked.connect(self.include_all)
        buttons_layout.addWidget(add_all_btn)
        buttons_layout.addStretch(1)
        card_layout.addLayout(buttons_layout)

        layout.addWidget(card)

    def _update_calibration_info_label(self) -> None:
        """Update the calibration info label with source file information."""
        if not self.calib_info_label or not self._calibration_info:
            return
        parts: List[str] = []
        intrinsic_path = self._calibration_info.get("intrinsic_path")
        intrinsic_date = self._calibration_info.get("intrinsic_date")
        extrinsic_path = self._calibration_info.get("extrinsic_path")
        extrinsic_date = self._calibration_info.get("extrinsic_date")

        if intrinsic_path:
            intrinsic_note = f"Intrinsic: {intrinsic_path}"
            if intrinsic_date:
                intrinsic_note += f" ({intrinsic_date})"
            parts.append(intrinsic_note)
        if extrinsic_path:
            extrinsic_note = f"Extrinsic: {extrinsic_path}"
            if extrinsic_date:
                extrinsic_note += f" ({extrinsic_date})"
            parts.append(extrinsic_note)

        if parts:
            self.calib_info_label.setText("\n".join(parts))
        else:
            self.calib_info_label.setText("No calibration files found")

    def _populate_table(self, rows: List[Dict[str, Optional[float]]]) -> None:
        self._rows = rows
        self._display_rows = list(rows)
        # Asegurar que las keys sean str
        self._row_lookup = {str(r.get("base", f"row-{idx}")): r for idx, r in enumerate(rows)}
        self._updating_table = True
        prev_sort = self.table.isSortingEnabled()
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(rows))
        for row_idx, row in enumerate(rows):
            index_item = QTableWidgetItem(str(row_idx + 1))
            index_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table.setItem(row_idx, 0, index_item)
            base = str(row.get("base", ""))
            base_item = QTableWidgetItem(base)
            self.table.setItem(row_idx, 1, base_item)
            for col, key, detect_key in (
                (2, "lwir", "detect_lwir"),
                (3, "visible", "detect_visible"),
                (4, "stereo", None),
            ):
                value = row.get(key)
                detect_val = row.get(detect_key) if detect_key else None
                detect_flag = bool(detect_val) if detect_val is not None else None
                text = self._format_error_value(value, detect_flag, key)
                # Use NumericTableItem for proper numeric sorting
                item = NumericTableItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if isinstance(value, (int, float)) and value is not None:
                    item.setData(Qt.ItemDataRole.UserRole, float(value))
                self.table.setItem(row_idx, col, item)
            # Rows are built from cache_data (the single source of truth for outlier flags),
            # so the include state always reflects the incoming row — this lets solver-side
            # auto-rejection show up as unchecked instead of being masked by stale local state.
            current_state = {
                "lwir": bool(row.get("include_lwir", True)),
                "visible": bool(row.get("include_visible", True)),
                "stereo": bool(row.get("include_stereo", True)),
            }
            base_str = str(base)
            self._include_state[base_str] = current_state
            for col, channel in ((5, "lwir"), (6, "visible"), (7, "stereo")):
                include_item = QTableWidgetItem()
                include_item.setFlags(include_item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                include_item.setCheckState(
                    Qt.CheckState.Checked if current_state.get(channel, True) else Qt.CheckState.Unchecked
                )
                self.table.setItem(row_idx, col, include_item)
        self.table.resizeColumnsToContents()
        # Ensure minimum widths for header text visibility
        h_header = self.table.horizontalHeader()
        if h_header:
            for col in range(self.table.columnCount()):
                header_text = self.table.horizontalHeaderItem(col)
                if header_text:
                    # Measure header text width + padding
                    fm = self.table.fontMetrics()
                    text_width = fm.horizontalAdvance(header_text.text()) + 20
                    if h_header.sectionSize(col) < text_width:
                        h_header.resizeSection(col, text_width)
        self.table.setSortingEnabled(prev_sort)
        self._updating_table = False
        self._update_stats_and_styles()

    def _format_error_value(self, value: Optional[float], detected: Optional[bool], key: str) -> str:
        if isinstance(value, (int, float)):
            return f"{value:.3f}"
        if key == "stereo":
            # No stereo error = either no pair or calibration not yet computed
            if detected is True:
                return "Not computed"  # Has detection but no error yet
            return "No pair"
        # For LWIR/Visible: check detection status
        if detected is True:
            return "Not computed"  # Chessboard detected but calibration not yet run
        if detected is False:
            return "No chessboard"
        return "—"  # Unknown state

    def _update_stats_and_styles(self) -> None:
        """The threshold of the solvers' outlier round on the shown errors of each channel
        drives the red cells and the summary."""
        errors = row_errors(self._display_rows)
        self._thresholds = channel_thresholds(errors)
        self._apply_threshold_styles(self._thresholds)
        self._update_stats_label(list(errors["lwir"].values()), list(errors["visible"].values()),
                                 list(errors["stereo"].values()), self._thresholds)

    def _apply_threshold_styles(self, thresholds: Dict[str, float]) -> None:
        default_bg = DEFAULT_BG
        default_fg = TEXT_DEFAULT
        for row_idx in range(self.table.rowCount()):
            base_item = self.table.item(row_idx, 1)
            row = self._row_lookup.get(base_item.text() if base_item else "")
            if not row:
                continue
            for col in (0, 1, 5, 6, 7):
                item = self.table.item(row_idx, col)
                if item:
                    item.setBackground(default_bg)
                    item.setForeground(default_fg)
            for col, key in ((2, "lwir"), (3, "visible"), (4, "stereo")):
                item = self.table.item(row_idx, col)
                if not item:
                    continue
                value = row.get(key)
                threshold = thresholds.get(key, 0.0)
                is_numeric = isinstance(value, (int, float))
                is_outlier = is_numeric and threshold > 0 and value > threshold  # type: ignore[operator]
                if not is_numeric:
                    item.setBackground(default_bg)
                    item.setForeground(default_fg)
                elif is_outlier:
                    item.setBackground(OUTLIER_BG)
                    item.setForeground(TEXT_INVERT)
                else:
                    item.setBackground(VALID_BG)
                    item.setForeground(default_fg)

    def _update_stats_label(
        self,
        lwir_vals: List[float],
        vis_vals: List[float],
        stereo_vals: List[float],
        thresholds: Dict[str, float],
    ) -> None:
        def _mean_or_dash(values: List[float]) -> str:
            return f"{mean(values):.3f} px" if values else "—"
        def _max_or_dash(values: List[float]) -> str:
            return f"{max(values):.3f} px" if values else "—"
        def _min_or_dash(values: List[float]) -> str:
            return f"{min(values):.3f} px" if values else "—"

        lwir_count = len(lwir_vals)
        vis_count = len(vis_vals)
        stereo_count = len(stereo_vals)
        lwir_above = sum(1 for v in lwir_vals if v > thresholds.get("lwir", 0.0))
        vis_above = sum(1 for v in vis_vals if v > thresholds.get("visible", 0.0))
        stereo_above = sum(1 for v in stereo_vals if v > thresholds.get("stereo", 0.0))
        parts = [
            f"<b>• LWIR: </b> mean: {_mean_or_dash(lwir_vals)} (min,max): ({_min_or_dash(lwir_vals)},{_max_or_dash(lwir_vals)}) (threshold {thresholds.get('lwir', 0.0):.3f} px, n={lwir_count}, above: {lwir_above})",
            f"<br><b>• Visible:</b> mean: {_mean_or_dash(vis_vals)} (min,max): ({_min_or_dash(vis_vals)},{_max_or_dash(vis_vals)}) (threshold {thresholds.get('visible', 0.0):.3f} px, n={vis_count}, above: {vis_above})",
            f"<br><b>• Stereo:</b> mean: {_mean_or_dash(stereo_vals)} (min,max): ({_min_or_dash(stereo_vals)},{_max_or_dash(stereo_vals)}) (threshold {thresholds.get('stereo', 0.0):.3f} px, n={stereo_count}, above: {stereo_above})",
        ]
        note = (
            "<br><br><b>Note:</b> The solver auto-excludes outliers on each run (robust median+MAD on per-view "
            "reprojection for intrinsics, on stereo reprojection for extrinsics); those show here already unchecked. "
            "The red cells are above the solver's threshold on the errors shown. "
            "A high residual that survives filtering usually points to weak board coverage rather than a single bad view."
        )
        self.stats_label.setText("".join(parts) + note)

    def include_all(self) -> None:
        self._updating_table = True
        for row_idx in range(self.table.rowCount()):
            base_item = self.table.item(row_idx, 1)
            if not base_item:
                continue
            base = base_item.text()
            state = self._include_state.setdefault(base, {"lwir": True, "visible": True, "stereo": True})
            for col, key in ((5, "lwir"), (6, "visible"), (7, "stereo")):
                include_item = self.table.item(row_idx, col)
                if not include_item:
                    continue
                state[key] = True
                include_item.setCheckState(Qt.CheckState.Checked)
        self._updating_table = False
        self._update_stats_and_styles()

    def _invoke_refresh(self, callback: Optional[Callable[[Dict[str, Set[str]], Dict[str, Set[str]]], None]], button: Optional[QPushButton]) -> None:
        if not callback:
            return
        if button:
            button.setEnabled(False)
        try:
            include, exclude = self.selected_channel_sets()
            callback(include, exclude)
        finally:
            if button:
                button.setEnabled(True)

    def _handle_refresh_intrinsic(self) -> None:
        self._invoke_refresh(self._refresh_intrinsic_callback, self.refresh_intrinsic_btn)

    def _handle_refresh_extrinsic(self) -> None:
        self._invoke_refresh(self._refresh_extrinsic_callback, self.refresh_extrinsic_btn)

    def update_rows(self, rows: List[Dict[str, Optional[float]]]) -> None:
        self._populate_table(rows)

    def selected_channel_sets(self) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]]]:
        include: Dict[str, Set[str]] = {"lwir": set(), "visible": set(), "stereo": set()}
        exclude: Dict[str, Set[str]] = {"lwir": set(), "visible": set(), "stereo": set()}
        for row in range(self.table.rowCount()):
            base_item = self.table.item(row, 1)
            if not base_item:
                continue
            base = base_item.text()
            for col, key in ((5, "lwir"), (6, "visible"), (7, "stereo")):
                include_item = self.table.item(row, col)
                if not include_item:
                    continue
                target = include if include_item.checkState() == Qt.CheckState.Checked else exclude
                target[key].add(base)
        return include, exclude

    def _handle_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating_table or item.column() not in (5, 6, 7):
            return
        base_item = self.table.item(item.row(), 1)
        if not base_item:
            return
        channel = {5: "lwir", 6: "visible", 7: "stereo"}.get(item.column())
        if not channel:
            return
        state = self._include_state.setdefault(base_item.text(), {"lwir": True, "visible": True, "stereo": True})
        state[channel] = item.checkState() == Qt.CheckState.Checked

    # ----------------------------------------------------------------
    # Progress panel interface
    # ----------------------------------------------------------------
    def set_progress(self, snapshot: Optional[ProgressSnapshot]) -> None:
        """Update progress panel with a snapshot (or hide if None)."""
        self.progress_panel.set_snapshot(snapshot)
