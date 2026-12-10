"""Dialog of Labelling › Configure model…: the detection model and whether the attribute
model suggests attribute values together with the boxes.

Labelling works three ways: the detector alone (boxes), the detector with attributes
(recommended, preselected) and attributes only, for the labels already there, which is
its own action (Labelling › Suggest attributes for labels…)."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from backend.services.labels.detection.attribute_model import AttributeModelSpec
from backend.services.labels.detection.detector_factory import ModelSpec
from backend.services.labels.label_types import LABEL_CHANNELS, LabelConfig


def describe_suggested_attributes(config: Optional[LabelConfig]) -> str:
    """What the schema's ``suggest`` blocks make the attribute model suggest, per channel
    ("visible: person (role, age group)"), or why it suggests nothing."""
    if config is None:
        return "No label schema is loaded."
    lines: List[str] = []
    for channel in LABEL_CHANNELS:
        per_class: Dict[str, List[str]] = {
            config.classes[class_id].name: [name.replace("_", " ") for name in rules]
            for class_id, rules in config.suggested_attributes(channel).items()
        }
        if per_class:
            classes = "; ".join(f"{name} ({', '.join(attrs)})" for name, attrs in per_class.items())
            lines.append(f"{channel}: {classes}")
    if not lines:
        return "The label schema suggests no attribute (no attribute has a 'suggest' block)."
    return "The label schema suggests:\n" + "\n".join(f"  {line}" for line in lines)


class LabelModelDialog(QDialog):
    """Picks the detection model and whether to suggest attributes with it."""

    def __init__(self, parent: Optional[QWidget], specs: Sequence[ModelSpec], current_key: Optional[str],
                 attributes: bool, attribute_spec: AttributeModelSpec, schema_text: str) -> None:
        super().__init__(parent)
        self.setWindowTitle("Configure labelling model")
        self._specs = list(specs)
        layout = QVBoxLayout(self)

        layout.addWidget(QLabel("Detection model:"))
        self._combo = QComboBox()
        self._combo.addItems([spec.display_name for spec in self._specs])
        keys = [spec.key for spec in self._specs]
        self._combo.setCurrentIndex(keys.index(current_key) if current_key in keys else 0)
        layout.addWidget(self._combo)
        self._description = QLabel()
        self._description.setWordWrap(True)
        layout.addWidget(self._description)
        self._combo.currentIndexChanged.connect(self._show_description)
        self._show_description()

        self._attributes = QCheckBox(f"Suggest attributes with {attribute_spec.display_name} (recommended)")
        self._attributes.setChecked(attributes)
        layout.addWidget(self._attributes)
        note = QLabel(
            f"{schema_text}\n\n"
            "A value is suggested only when the model is very sure, and stays unconfirmed "
            "until someone reviews it. Only empty attributes are filled.\n"
            f"The model is downloaded the first time ({attribute_spec.download}).\n"
            "For the labels already there, use Labelling › Suggest attributes for labels…"
        )
        note.setWordWrap(True)
        layout.addWidget(note)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _show_description(self) -> None:
        self._description.setText(self._specs[self._combo.currentIndex()].description)

    def choice(self) -> Tuple[ModelSpec, bool]:
        """The detection model picked, and whether to suggest attributes with it."""
        return self._specs[self._combo.currentIndex()], self._attributes.isChecked()

    @classmethod
    def ask(cls, parent: Optional[QWidget], specs: Sequence[ModelSpec], current_key: Optional[str],
            attributes: bool, attribute_spec: AttributeModelSpec,
            schema_text: str) -> Optional[Tuple[ModelSpec, bool]]:
        """(detection model, attributes) picked, or None when the person cancels."""
        dialog = cls(parent, specs, current_key, attributes, attribute_spec, schema_text)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return dialog.choice()
