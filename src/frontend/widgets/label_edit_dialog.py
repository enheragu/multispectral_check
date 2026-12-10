"""Dialog for editing label attributes.

Provides a dialog to edit annotation attributes including:
- Class selection (with autocomplete)
- Bounding box corners (P1=top-left, P2=bottom-right) with live preview
- Source and detection score of the annotation (read-only)
- Universal attributes (one field per ``universal_attrs`` entry of the schema)
- Class-specific attributes (dynamically generated based on selected class)
- Advanced attributes (YAML text for keys the schema does not define)

The dialog returns the complete attribute dict, which replaces the annotation's
(LabelService.edit): an enum left unset removes its key, and a class change
drops the attributes the new class does not define.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple, TYPE_CHECKING

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QCompleter,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

if TYPE_CHECKING:
    from backend.services.labels.label_types import (
        Annotation,
        AttributeDefinition,
        LabelConfig,
    )

import yaml

from backend.services.labels.bbox_transform import bbox_to_xyxy, bbox_touches_edge
from backend.services.labels.label_types import RESERVED_ATTRIBUTE_NAMES
from frontend.widgets import style

# Universal attribute that gets the "bbox at image edge" hint
_TRUNCATION_ATTR = "truncation"


class LabelEditDialog(QDialog):
    """Dialog for editing annotation class and attributes."""

    # Placeholder text for enum combos when no value has been set.
    # An attribute left at this value is omitted from get_attributes(),
    # so saving removes the key from the annotation.
    _UNSET_PLACEHOLDER = "\u2014"  # em-dash  —

    # Backgrounds of highlighted attribute fields
    _SUGGESTED_BG = "#b8d4ff"  # filled by a machine, waiting for confirmation
    _CONFLICT_BG = "#ffd29e"   # an adjacent frame says otherwise

    # Signal emitted when bbox changes (for live preview)
    # Emits: (x1, y1, x2, y2) as normalized corner coordinates
    bboxChanged = pyqtSignal(float, float, float, float)

    def __init__(
        self,
        parent: Optional[QWidget],
        config: Optional["LabelConfig"],
        annotation: Optional["Annotation"] = None,
        bbox: Optional[tuple] = None,
        is_new: bool = False,
        image_size: Optional[tuple] = None,
        on_bbox_changed: Optional[Callable[[float, float, float, float], None]] = None,
        edge_check: Callable[[tuple], bool] = bbox_touches_edge,
    ):
        """Initialize the label edit dialog.

        Args:
            parent: Parent widget
            config: Label configuration with class definitions
            annotation: Existing annotation to edit (None for new)
            bbox: Bounding box (x_center, y_center, width, height) for new annotations
            is_new: True if creating new annotation, False if editing
            image_size: Original image size (width, height) for pixel display
            on_bbox_changed: Callback for live bbox preview (receives x1, y1, x2, y2 normalized)
            edge_check: True when a box (as the dialog shows it) touches the image edge,
                for the truncation hint. The viewer passes DisplayMapping.touches_edge,
                so in an aligned view the image edge counts, not the edge of the view.
        """
        super().__init__(parent)
        self.config = config
        self.annotation = annotation
        self.bbox = bbox or (annotation.bbox if annotation else (0.5, 0.5, 0.1, 0.1))
        self.is_new = is_new
        self.image_size = image_size or (1920, 1080)  # Default assumption
        self._on_bbox_changed = on_bbox_changed
        self._edge_check = edge_check

        self._class_widgets: Dict[str, QWidget] = {}
        self._universal_widgets: Dict[str, QWidget] = {}
        self._class_attr_widgets: Dict[str, QWidget] = {}
        self._advanced_text: Optional[QPlainTextEdit] = None
        self._class_attrs_layout: Optional[QFormLayout] = None
        self._class_attrs_group: Optional[QGroupBox] = None
        self._advanced_group: Optional[QGroupBox] = None
        # Universal truncation checkbox and its edge hint (when the schema defines it)
        self._truncation_check: Optional[QCheckBox] = None
        self._truncation_hint: Optional[QLabel] = None

        # Bbox corner spinboxes (P1=top-left, P2=bottom-right)
        self._p1_x_spin: Optional[QSpinBox] = None
        self._p1_y_spin: Optional[QSpinBox] = None
        self._p2_x_spin: Optional[QSpinBox] = None
        self._p2_y_spin: Optional[QSpinBox] = None

        self._ok_button: Optional[QWidget] = None
        self._delete_requested: bool = False

        # Attribute keys a machine filled (detector or propagation) and keys an adjacent
        # frame contradicts (not reviewed yet): highlighted while the annotation's own
        # class is shown, and confirmed by saving the dialog
        self._suggested_keys: set = set(annotation.suggested_attrs) if annotation else set()
        self._conflicts: Dict[str, Dict[str, Any]] = annotation.open_conflicts() if annotation else {}
        self._shown_flagged_keys: set = set()  # the keys rendered highlighted now

        # Block signals during setup
        self._setup_in_progress = True
        self._setup_ui()
        self._populate_from_annotation()
        self._setup_in_progress = False
        # The corners as first shown: the spin boxes hold whole pixels, so the box is
        # only rebuilt from them once a corner changes (bbox_changed)
        self._initial_corners = self._corners()

        # Trigger initial class change to populate attrs
        self._on_class_changed(self._class_combo.currentText())

        # Emit initial bbox for preview
        self._emit_bbox_preview()

        # Adjust dialog size to content
        self.adjustSize()

    def _setup_ui(self) -> None:
        """Build the dialog UI."""
        self.setWindowTitle("Edit Label" if not self.is_new else "New Label")
        # Let dialog size to content, with reasonable minimums
        self.setMinimumWidth(450)
        self.setMinimumHeight(400)
        # Allow dialog to expand as needed
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)

        layout = QVBoxLayout(self)
        layout.setSpacing(6)
        layout.setContentsMargins(8, 8, 8, 8)

        # Scroll area for content
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(6)

        # === Class Selection ===
        class_group = QGroupBox("Class")
        class_group.setStyleSheet(style.titled_group_box_style())
        class_layout = QFormLayout(class_group)
        class_layout.setContentsMargins(8, 12, 8, 8)

        self._class_combo = QComboBox()
        self._class_combo.setEditable(True)
        self._class_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)

        # Populate with classes from config
        if self.config:
            self._class_combo.addItems(self.config.class_choices())

            # Setup autocomplete
            completer = self._class_combo.completer()
            if completer:
                completer.setFilterMode(Qt.MatchFlag.MatchContains)
                completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
                completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)

        class_layout.addRow("Class:", self._class_combo)
        content_layout.addWidget(class_group)

        # === Bounding Box (Corner-based) ===
        bbox_group = QGroupBox("Bounding Box")
        bbox_group.setStyleSheet(style.titled_group_box_style())
        bbox_layout = QVBoxLayout(bbox_group)
        bbox_layout.setContentsMargins(8, 12, 8, 8)
        bbox_layout.setSpacing(4)

        # Convert center format to corners
        img_w, img_h = self.image_size
        left, top, right, bottom = bbox_to_xyxy(self.bbox)
        x1 = int(left * img_w)
        y1 = int(top * img_h)
        x2 = int(right * img_w)
        y2 = int(bottom * img_h)

        # One grid row per corner, so the columns line up and every label fits its text
        corners = QGridLayout()
        corners.setHorizontalSpacing(4)
        corners.setVerticalSpacing(4)
        self._p1_x_spin, self._p1_y_spin = self._add_corner_row(
            corners, 0, "P1 (top-left):", (0, img_w - 1), (0, img_h - 1), (max(0, x1), max(0, y1)))
        self._p2_x_spin, self._p2_y_spin = self._add_corner_row(
            corners, 1, "P2 (bottom-right):", (1, img_w), (1, img_h), (min(img_w, x2), min(img_h, y2)))
        corners.setColumnStretch(5, 1)
        bbox_layout.addLayout(corners)

        # Size info label
        self._size_label = QLabel()
        self._size_label.setStyleSheet(f"color: {style.TEXT_CAPTION}; font-size: 11px;")
        self._update_size_label()
        bbox_layout.addWidget(self._size_label)

        content_layout.addWidget(bbox_group)

        # === Universal Attributes ===
        universal_group = QGroupBox("Attributes")
        universal_group.setStyleSheet(style.titled_group_box_style())
        universal_layout = QFormLayout(universal_group)
        universal_layout.setContentsMargins(8, 12, 8, 8)
        universal_layout.setSpacing(4)

        # Source (read-only) + Confidence (read-only) on same row
        info_layout = QHBoxLayout()
        self._source_label = QLabel("manual")
        self._source_label.setStyleSheet(f"color: {style.TEXT_CAPTION}; font-style: italic;")
        info_layout.addWidget(QLabel("Source:"))
        info_layout.addWidget(self._source_label)
        info_layout.addSpacing(20)
        info_layout.addWidget(QLabel("Conf:"))
        self._confidence_label = QLabel("1.00")
        self._confidence_label.setStyleSheet(f"color: {style.TEXT_CAPTION}; font-style: italic;")
        info_layout.addWidget(self._confidence_label)
        info_layout.addStretch()
        universal_layout.addRow(info_layout)

        # One field per universal attribute of the schema (every class has them)
        universal_attrs = self.config.universal_attrs if self.config else {}
        for attr_name, attr_def in universal_attrs.items():
            widget = self._create_attr_widget(attr_def)
            self._universal_widgets[attr_name] = widget
            if attr_name == _TRUNCATION_ATTR and isinstance(widget, QCheckBox):
                self._truncation_check = widget
                self._truncation_hint = QLabel("")
                self._truncation_hint.setStyleSheet(f"color: {style.TEXT_CAPTION}; font-size: 10px;")
                truncation_layout = QHBoxLayout()
                truncation_layout.addWidget(widget)
                truncation_layout.addWidget(self._truncation_hint)
                truncation_layout.addStretch()
                universal_layout.addRow(self._attr_label_text(attr_name), truncation_layout)
            else:
                universal_layout.addRow(self._attr_label_text(attr_name), widget)

        # Check if bbox touches edges and auto-set truncation
        self._check_auto_truncation()

        content_layout.addWidget(universal_group)

        # === Class-Specific Attributes (dynamic) ===
        self._class_attrs_group = QGroupBox("Class Attributes")
        self._class_attrs_group.setStyleSheet(style.titled_group_box_style())
        self._class_attrs_layout = QFormLayout(self._class_attrs_group)
        self._class_attrs_layout.setContentsMargins(8, 12, 8, 8)
        self._class_attrs_layout.setSpacing(4)
        self._class_attrs_group.setVisible(False)  # Hidden until class with attrs selected
        content_layout.addWidget(self._class_attrs_group)

        # === Advanced Attributes (YAML fallback) ===
        self._advanced_group = QGroupBox("Advanced (YAML)")
        self._advanced_group.setStyleSheet(style.titled_group_box_style())
        self._advanced_group.setCheckable(True)
        self._advanced_group.setChecked(False)
        advanced_layout = QVBoxLayout(self._advanced_group)
        advanced_layout.setContentsMargins(8, 12, 8, 8)

        self._advanced_text = QPlainTextEdit()
        self._advanced_text.setPlaceholderText("# custom_attr: value")
        self._advanced_text.setMaximumHeight(80)
        advanced_layout.addWidget(self._advanced_text)

        content_layout.addWidget(self._advanced_group)
        content_layout.addStretch()

        scroll.setWidget(content)
        layout.addWidget(scroll)

        # === Dialog Buttons ===
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        # Delete button (only when editing an existing annotation)
        if not self.is_new:
            from PyQt6.QtWidgets import QPushButton
            delete_btn = QPushButton("Delete")
            delete_btn.setStyleSheet(
                "QPushButton { color: #cc3333; font-weight: bold; }"
                "QPushButton:hover { background-color: #ffdddd; }"
            )
            buttons.addButton(delete_btn, QDialogButtonBox.ButtonRole.DestructiveRole)
            delete_btn.clicked.connect(self._handle_delete)

        layout.addWidget(buttons)

        # Connect class change AFTER setup to avoid spurious updates
        self._class_combo.currentTextChanged.connect(self._on_class_changed)

        # Validate class selection when text changes (prevent invalid classes)
        self._ok_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self._class_combo.currentTextChanged.connect(self._validate_class_selection)
        self._class_combo.editTextChanged.connect(self._validate_class_selection)
        # Initial validation
        self._validate_class_selection(self._class_combo.currentText())

    def _add_corner_row(
        self,
        grid: QGridLayout,
        row: int,
        title: str,
        x_range: Tuple[int, int],
        y_range: Tuple[int, int],
        value: Tuple[int, int],
    ) -> Tuple[QSpinBox, QSpinBox]:
        """Add one corner (title, then the x and y spin boxes) as row `row` of `grid`."""
        grid.addWidget(QLabel(title), row, 0)
        spins = []
        for column, (axis, (low, high), start) in enumerate(zip("xy", (x_range, y_range), value)):
            grid.addWidget(QLabel(f"{axis}:"), row, 1 + 2 * column)
            spin = QSpinBox()
            spin.setRange(low, high)
            spin.setValue(start)
            spin.setMinimumWidth(70)
            spin.valueChanged.connect(self._on_bbox_spin_changed)
            grid.addWidget(spin, row, 2 + 2 * column)
            spins.append(spin)
        return spins[0], spins[1]

    def _update_size_label(self) -> None:
        """Update the size info label with current dimensions."""
        if not self._p1_x_spin or not self._p2_x_spin:
            return
        w = abs(self._p2_x_spin.value() - self._p1_x_spin.value())
        h = abs(self._p2_y_spin.value() - self._p1_y_spin.value())
        self._size_label.setText(f"Size: {w} × {h} px")

    def _on_bbox_spin_changed(self) -> None:
        """Handle bbox spinbox value changes."""
        if self._setup_in_progress:
            return

        # Update size label
        self._update_size_label()

        # Update internal bbox (convert corners to center format)
        self._update_bbox_from_corners()

        # Update truncation auto-detection
        self._check_auto_truncation()

        # Emit preview
        self._emit_bbox_preview()

    def _update_bbox_from_corners(self) -> None:
        """Update internal bbox from corner spinbox values."""
        img_w, img_h = self.image_size

        # Get corner values (ensure P1 < P2)
        x1 = min(self._p1_x_spin.value(), self._p2_x_spin.value())
        y1 = min(self._p1_y_spin.value(), self._p2_y_spin.value())
        x2 = max(self._p1_x_spin.value(), self._p2_x_spin.value())
        y2 = max(self._p1_y_spin.value(), self._p2_y_spin.value())

        # Convert to normalized center format
        width = (x2 - x1) / img_w
        height = (y2 - y1) / img_h
        x_center = (x1 + x2) / 2 / img_w
        y_center = (y1 + y2) / 2 / img_h

        self.bbox = (x_center, y_center, max(0.001, width), max(0.001, height))

    def _emit_bbox_preview(self) -> None:
        """Emit bbox change signal for live preview."""
        img_w, img_h = self.image_size

        # Get corner coordinates normalized
        x1 = self._p1_x_spin.value() / img_w
        y1 = self._p1_y_spin.value() / img_h
        x2 = self._p2_x_spin.value() / img_w
        y2 = self._p2_y_spin.value() / img_h

        # Emit signal
        self.bboxChanged.emit(x1, y1, x2, y2)

        # Call callback if provided
        if self._on_bbox_changed:
            self._on_bbox_changed(x1, y1, x2, y2)

    def _check_auto_truncation(self) -> None:
        """Check if bbox touches image edges and suggest truncation."""
        if not self.bbox or self._truncation_check is None:
            return

        at_edge = self._edge_check(self.bbox)

        if at_edge and self.is_new:
            self._truncation_check.setChecked(True)
            self._truncation_hint.setText("(auto: bbox at image edge)")
        elif at_edge:
            self._truncation_hint.setText("(bbox at image edge)")
        else:
            self._truncation_hint.setText("")

    def _populate_from_annotation(self) -> None:
        """Populate dialog fields from existing annotation."""
        if not self.annotation:
            return

        # Set class
        cls_id = self.annotation.class_id
        if self.config and cls_id in self.config.classes:
            cls_def = self.config.classes[cls_id]
            text = f"{cls_id}: {cls_def.name}"
            idx = self._class_combo.findText(text)
            if idx >= 0:
                self._class_combo.setCurrentIndex(idx)

        # Set source (read-only)
        source = self.annotation.source.value if hasattr(self.annotation.source, 'value') else str(self.annotation.source)
        self._source_label.setText(source)

        # Set detection score (read-only); a box drawn by hand has none
        suggestion = self.annotation.provenance.suggestion
        self._confidence_label.setText(f"{suggestion.score:.2f}" if suggestion else "—")

        # Universal attributes; the class ones are set by _on_class_changed
        attrs = self.annotation.attributes or {}
        self._set_widget_values(self._universal_widgets, attrs)
        if self._truncation_check is not None and attrs.get(_TRUNCATION_ATTR):
            self._truncation_hint.setText("")  # Clear auto label if manually set

        self._populate_advanced_attrs(attrs)

    @staticmethod
    def _attr_label_text(attr_name: str) -> str:
        """Form label of an attribute field: ``age_group`` -> ``Age Group:``."""
        return attr_name.replace('_', ' ').title() + ":"

    def _set_widget_values(self, widgets: Dict[str, QWidget], attrs: Dict[str, Any]) -> None:
        """Show the values of *attrs* in the attribute widgets (missing keys stay unset)."""
        for attr_name, widget in widgets.items():
            value = attrs.get(attr_name)

            if isinstance(widget, QComboBox):
                if value is None:
                    # Leave at placeholder (index 0 = "—")
                    widget.setCurrentIndex(0)
                    continue
                idx = widget.findText(str(value))
                if idx >= 0:
                    widget.setCurrentIndex(idx)
            elif isinstance(widget, QCheckBox):
                if value is None:
                    widget.setCheckState(Qt.CheckState.PartiallyChecked)  # unset
                else:
                    widget.setChecked(bool(value))
            elif isinstance(widget, QDoubleSpinBox):
                if value is not None:
                    widget.setValue(float(value))

    def _schema_keys(self) -> set:
        """Attribute keys the schema defines: the universal ones and those of every class."""
        if not self.config:
            return set()
        keys = set(self.config.universal_attrs)
        for cls_def in self.config.classes.values():
            keys.update(cls_def.attributes)
        return keys

    def _populate_advanced_attrs(self, attrs: Dict[str, Any]) -> None:
        """Put the attributes the schema does not define in the advanced YAML section.

        Schema attributes have their own fields (or are dropped when the selected
        class does not define them), so they never appear here.
        """
        extra = {k: v for k, v in attrs.items() if k not in self._schema_keys()}
        if extra:
            self._advanced_text.setPlainText(yaml.safe_dump(extra, default_flow_style=False, sort_keys=False))
            # Expand the advanced section if there's content
            self._advanced_group.setChecked(True)

    def _parse_advanced_attrs(self) -> Dict[str, Any]:
        """Attributes typed in the advanced YAML section (comments only or empty: none).

        Raises:
            ValueError: the text is not a YAML mapping, or it sets a schema attribute
                (those are set with their fields; another class's cannot be added)
                or a label field (RESERVED_ATTRIBUTE_NAMES).
        """
        text = self._advanced_text.toPlainText().strip()
        if not text:
            return {}
        try:
            extra = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ValueError(f"The Advanced (YAML) text is not valid YAML:\n{exc}") from exc
        if extra is None:
            return {}
        if not isinstance(extra, dict):
            raise ValueError("The Advanced (YAML) text must be 'key: value' lines.")
        label_fields = sorted(str(k) for k in set(extra) & RESERVED_ATTRIBUTE_NAMES)
        if label_fields:
            raise ValueError(
                f"Advanced (YAML) cannot set {', '.join(label_fields)}: they are fields of "
                "the label itself (how it was made and the detector score), not attributes."
            )
        schema_keys = sorted(str(k) for k in set(extra) & self._schema_keys())
        if schema_keys:
            raise ValueError(
                f"Advanced (YAML) cannot set schema attributes ({', '.join(schema_keys)}). "
                "Set them with their fields; attributes of another class cannot be added."
            )
        return extra

    def _on_class_changed(self, text: str) -> None:
        """Handle class selection change - update class-specific attributes."""
        if self._setup_in_progress:
            return

        # Clear existing class attribute widgets
        self._clear_class_attrs()

        if not self.config or not text:
            self._class_attrs_group.setVisible(False)
            return

        # Parse class ID from "id: name" format
        cls_id = text.split(":")[0].strip() if ":" in text else text.strip()
        cls_def = self.config.classes.get(cls_id)

        if not cls_def:
            self._class_attrs_group.setVisible(False)
            return

        if not cls_def.attributes:
            self._class_attrs_group.setVisible(False)
            return

        # Build widgets for class-specific attributes
        self._class_attrs_group.setVisible(True)
        self._class_attrs_group.setTitle(f"Attributes: {cls_def.name}")

        # The marks belong to the annotation's class: another class shows none
        own_class = self.annotation is not None and cls_id == str(self.annotation.class_id)
        for attr_name, attr_def in cls_def.attributes.items():
            widget = self._create_attr_widget(attr_def)
            label_text = self._attr_label_text(attr_name)
            conflict = self._conflicts.get(attr_name) if own_class else None
            if conflict is not None:
                tip = (
                    f"Adjacent frame {conflict.get('from')} says {conflict.get('value')!r}. "
                    "Your value was kept: check which one is right. Saving marks this "
                    "contradiction as checked, and it is not flagged again."
                )
                self._add_flagged_row(attr_name, f"\u26a0 {label_text}", widget, self._CONFLICT_BG, tip)
            elif own_class and attr_name in self._suggested_keys:
                self._add_flagged_row(attr_name, label_text, widget, self._SUGGESTED_BG,
                                      self._suggested_tip(attr_name))
            else:
                self._class_attrs_layout.addRow(label_text, widget)
            self._class_attr_widgets[attr_name] = widget

        # Populate from existing annotation if editing
        if self.annotation and self.annotation.attributes:
            self._set_widget_values(self._class_attr_widgets, self.annotation.attributes)

        # Connect change signals for suggested fields — after population to avoid spurious clears
        self._connect_suggestion_signals()

    def _suggested_tip(self, attr_name: str) -> str:
        """Tooltip of a suggested attribute: the attribute model and its probability when the
        model suggested this value (provenance.attributes), else detector or adjacent frame."""
        origin = self.annotation.provenance.attributes if self.annotation else None
        if origin is not None and attr_name in origin.scores:
            return (f"Suggested by the attribute model {origin.model.get('key')} "
                    f"(probability {origin.scores[attr_name]:.2f}). Verify and correct it if needed.")
        return "Suggested automatically (detector or adjacent frame). Verify and correct it if needed."

    def _add_flagged_row(
        self, key: str, label_text: str, widget: QWidget, background: str, tip: str,
    ) -> None:
        """Add a class attribute row highlighted as suggested or contradicted."""
        self._shown_flagged_keys.add(key)
        lbl = QLabel(label_text)
        lbl.setStyleSheet("font-weight: bold; font-style: italic;")
        lbl.setToolTip(tip)
        self._class_attrs_layout.addRow(lbl, widget)
        widget.setStyleSheet(f"background-color: {background};")
        widget.setToolTip(tip)

    def _connect_suggestion_signals(self) -> None:
        """Connect widget change signals to clear the suggested mark on user edit."""
        for attr_name, widget in self._class_attr_widgets.items():
            if attr_name not in self._suggested_keys or attr_name in self._conflicts:
                continue
            if isinstance(widget, QComboBox):
                widget.currentIndexChanged.connect(
                    lambda _, k=attr_name: self._clear_suggested(k)
                )
            elif isinstance(widget, QCheckBox):
                widget.stateChanged.connect(
                    lambda _, k=attr_name: self._clear_suggested(k)
                )
            elif isinstance(widget, QDoubleSpinBox):
                widget.valueChanged.connect(
                    lambda _, k=attr_name: self._clear_suggested(k)
                )

    def _clear_suggested(self, key: str) -> None:
        """Mark an attribute as manually edited, removing its suggested status."""
        self._suggested_keys.discard(key)
        widget = self._class_attr_widgets.get(key)
        if widget:
            widget.setStyleSheet("")
            widget.setToolTip("")

    def _clear_class_attrs(self) -> None:
        """Remove all class-specific attribute widgets."""
        for widget in self._class_attr_widgets.values():
            widget.deleteLater()
        self._class_attr_widgets.clear()
        self._shown_flagged_keys.clear()

        # Clear the layout
        if self._class_attrs_layout:
            while self._class_attrs_layout.count():
                item = self._class_attrs_layout.takeAt(0)
                if item.widget():
                    item.widget().deleteLater()

    def _create_attr_widget(self, attr_def: "AttributeDefinition") -> QWidget:
        """Create appropriate widget for an attribute definition.

        An enum (at its placeholder) and a bool (partly checked) start unset and
        are not saved until a person sets them; a float field always yields a value.
        """
        from backend.services.labels.label_types import AttributeType

        if attr_def.attr_type == AttributeType.ENUM:
            combo = QComboBox()
            # First item is a placeholder meaning "not set".
            # It will be skipped by get_attributes() when saving.
            combo.addItem(self._UNSET_PLACEHOLDER)
            combo.addItems(attr_def.options or [])
            combo.setCurrentIndex(0)  # Start at placeholder
            # Grey-out the placeholder item so it looks distinct
            combo.setItemData(0, combo.palette().placeholderText(), Qt.ItemDataRole.ForegroundRole)
            return combo

        elif attr_def.attr_type == AttributeType.BOOL:
            # Three states, so a box nobody ticked is not saved as False (propagation
            # would take that False for a value a person confirmed)
            check = QCheckBox()
            check.setTristate(True)
            check.setCheckState(Qt.CheckState.PartiallyChecked)
            check.setToolTip("Partly checked: not set")
            return check

        elif attr_def.attr_type == AttributeType.FLOAT:
            spin = QDoubleSpinBox()
            if attr_def.range:
                spin.setRange(attr_def.range[0], attr_def.range[1])
            else:
                spin.setRange(0.0, 1.0)
            spin.setDecimals(2)
            spin.setSingleStep(0.1)
            return spin

        raise ValueError(f"Unsupported attribute type: {attr_def.attr_type}")

    def _widget_value(self, widget: QWidget) -> Any:
        """Value an attribute field holds (None for an enum at the placeholder or a
        partly checked bool)."""
        if isinstance(widget, QComboBox):
            value = widget.currentText()
            return value if value and value != self._UNSET_PLACEHOLDER else None
        if isinstance(widget, QCheckBox):
            state = widget.checkState()
            return None if state == Qt.CheckState.PartiallyChecked else state == Qt.CheckState.Checked
        return widget.value()

    def _validate_class_selection(self, text: str = "") -> None:
        """Enable OK button only if the current class text resolves to a valid config class."""
        if not self._ok_button:
            return
        resolved = self._resolve_class_id(text or self._class_combo.currentText())
        self._ok_button.setEnabled(resolved is not None)
        if resolved is None and text:
            self._ok_button.setToolTip("Class not found in label configuration")
        else:
            self._ok_button.setToolTip("")

    def _resolve_class_id(self, text: str) -> Optional[str]:
        """Class ID the input names (LabelConfig.resolve_class); without a config, the text as-is."""
        if not self.config:
            return text.strip() or None
        return self.config.resolve_class(text)

    def accept(self) -> None:
        """Validate class selection and the advanced YAML before accepting the dialog."""
        from PyQt6.QtWidgets import QMessageBox
        resolved = self._resolve_class_id(self._class_combo.currentText())
        if resolved is None:
            QMessageBox.warning(
                self, "Invalid class",
                "The selected class is not in the label configuration.\n\n"
                "Please select a class from the dropdown or type a valid name."
            )
            self._class_combo.setFocus()
            return
        try:
            self._parse_advanced_attrs()
        except ValueError as exc:
            QMessageBox.warning(self, "Advanced attributes", str(exc))
            self._advanced_group.setChecked(True)
            self._advanced_text.setFocus()
            return
        super().accept()

    def _handle_delete(self) -> None:
        """Handle Delete button with confirmation."""
        from PyQt6.QtWidgets import QMessageBox
        reply = QMessageBox.question(
            self,
            "Delete annotation",
            "Are you sure you want to delete this annotation?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._delete_requested = True
            self.reject()  # Close dialog — caller checks _delete_requested

    def get_class_id(self) -> Optional[str]:
        """Get the selected class ID (validated against config)."""
        return self._resolve_class_id(self._class_combo.currentText())

    def _corners(self) -> Tuple[int, int, int, int]:
        """The corner spin box values (x1, y1, x2, y2) in pixels."""
        return (self._p1_x_spin.value(), self._p1_y_spin.value(),
                self._p2_x_spin.value(), self._p2_y_spin.value())

    def bbox_changed(self) -> bool:
        """Whether a corner differs from the one first shown."""
        return self._corners() != self._initial_corners

    def get_bbox(self) -> tuple:
        """Get the current bounding box (normalized center format)."""
        # Ensure bbox is updated from spinboxes
        self._update_bbox_from_corners()
        return self.bbox

    def get_bbox_corners(self) -> tuple:
        """Get bbox as normalized corner coordinates (x1, y1, x2, y2)."""
        img_w, img_h = self.image_size
        x1 = self._p1_x_spin.value() / img_w
        y1 = self._p1_y_spin.value() / img_h
        x2 = self._p2_x_spin.value() / img_w
        y2 = self._p2_y_spin.value() / img_h
        return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

    def get_attributes(self) -> Dict[str, Any]:
        """The complete attribute dict; it replaces the annotation's (LabelService.edit).

        Holds the universal and selected-class fields (an enum left at the
        placeholder or a partly checked bool is omitted, so saving removes that
        key) plus the advanced
        YAML keys. Attributes the selected class does not define are not
        included, so a class change drops them.

        Raises:
            ValueError: invalid advanced YAML (accept() refuses it first).
        """
        attrs: Dict[str, Any] = {}
        for attr_name, widget in {**self._universal_widgets, **self._class_attr_widgets}.items():
            value = self._widget_value(widget)
            if value is not None:
                attrs[attr_name] = value
        attrs.update(self._parse_advanced_attrs())
        return attrs

    def get_reviewed_attrs(self) -> List[str]:
        """Suggested or contradicted keys rendered highlighted when the dialog was saved.

        Saving confirms them (LabelService.edit, reviewed=...): their suggested mark
        is cleared and their conflict is kept as reviewed, so it is not flagged again.
        """
        return sorted(self._shown_flagged_keys)

    @classmethod
    def edit_annotation(
        cls,
        parent: QWidget,
        config: Optional["LabelConfig"],
        annotation: "Annotation",
        image_size: Optional[tuple] = None,
        on_bbox_changed: Optional[Callable[[float, float, float, float], None]] = None,
        edge_check: Callable[[tuple], bool] = bbox_touches_edge,
    ) -> Optional[Dict[str, Any]]:
        """Show dialog to edit an existing annotation.

        Returns:
            Dict with 'class_id', 'bbox', 'attributes' and 'reviewed_attrs' (the
            highlighted keys the person saw and saved, see get_reviewed_attrs) if accepted,
            Dict with 'deleted': True if user chose to delete,
            None if cancelled. 'bbox' is None when no corner was changed, so the
            caller keeps the exact box (the corners are whole pixels).
        """
        dialog = cls(
            parent, config,
            annotation=annotation,
            is_new=False,
            image_size=image_size,
            on_bbox_changed=on_bbox_changed,
            edge_check=edge_check,
        )
        result_code = dialog.exec()
        if dialog._delete_requested:
            return {"deleted": True}
        if result_code == QDialog.DialogCode.Accepted:
            return {
                "class_id": dialog.get_class_id(),
                "bbox": dialog.get_bbox() if dialog.bbox_changed() else None,
                "attributes": dialog.get_attributes(),
                "reviewed_attrs": dialog.get_reviewed_attrs(),
            }
        return None

    @classmethod
    def new_annotation(
        cls,
        parent: QWidget,
        config: Optional["LabelConfig"],
        bbox: tuple,
        image_size: Optional[tuple] = None,
        on_bbox_changed: Optional[Callable[[float, float, float, float], None]] = None,
        edge_check: Callable[[tuple], bool] = bbox_touches_edge,
    ) -> Optional[Dict[str, Any]]:
        """Show dialog to create a new annotation.

        Returns:
            Dict with 'class_id', 'bbox', and 'attributes' if accepted, None if cancelled
        """
        dialog = cls(
            parent, config,
            bbox=bbox,
            is_new=True,
            image_size=image_size,
            on_bbox_changed=on_bbox_changed,
            edge_check=edge_check,
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            return {
                "class_id": dialog.get_class_id(),
                "bbox": dialog.get_bbox(),
                "attributes": dialog.get_attributes(),
            }
        return None
