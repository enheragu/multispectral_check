"""Label edit dialog: fields built from the schema, full attribute dict, removable keys.

The dialog returns the complete attribute dict and LabelService.edit replaces the
annotation's attributes with it, so what the dialog leaves out is removed from disk.
"""
import pytest
import yaml

pytest.importorskip("PyQt6")
from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtWidgets import QApplication, QCheckBox, QComboBox, QLabel  # noqa: E402

from backend.dataset_loader import DatasetLoader  # noqa: E402
from backend.services.labels.label_service import LabelService  # noqa: E402
from backend.services.labels.label_types import Annotation, LabelConfig  # noqa: E402
from frontend.widgets.label_edit_dialog import LabelEditDialog  # noqa: E402
from viewer_harness import make_dataset  # noqa: E402

SCHEMA = {
    "schema_version": "2.0.0",
    "universal_attrs": {
        "occlusion": {"type": "enum", "options": ["none", "partial", "heavy"]},
        "truncation": {"type": "bool"},
        "lighting": {"type": "enum", "options": ["day", "night"]},
    },
    "classes": [
        {"id": 1, "name": "person",
         "attributes": {"role": {"type": "enum", "options": ["pedestrian", "cyclist"]},
                        "age": {"type": "enum", "options": ["adult", "child"]}}},
        {"id": 2, "name": "car",
         "attributes": {"state": {"type": "enum", "options": ["moving", "parked"]},
                        "age": {"type": "enum", "options": ["adult", "child"]}}},
        {"id": 3, "name": "sign"},
    ],
}
INSIDE = (0.5, 0.5, 0.1, 0.1)


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def _config(tmp_path, schema=SCHEMA) -> LabelConfig:
    path = tmp_path / "labels.yaml"
    path.write_text(yaml.safe_dump(schema, sort_keys=False), encoding="utf-8")
    return LabelConfig.from_yaml(path)


def _select(combo: QComboBox, text: str) -> None:
    idx = combo.findText(text, Qt.MatchFlag.MatchContains)
    assert idx >= 0, text
    combo.setCurrentIndex(idx)


def test_universal_fields_are_the_schemas_universal_attrs(tmp_path, app):
    dialog = LabelEditDialog(None, _config(tmp_path), bbox=INSIDE, is_new=True)

    assert list(dialog._universal_widgets) == ["occlusion", "truncation", "lighting"]
    assert isinstance(dialog._universal_widgets["lighting"], QComboBox)
    assert isinstance(dialog._universal_widgets["truncation"], QCheckBox)
    dialog.deleteLater()


def test_a_schema_without_occlusion_or_truncation_gets_no_such_fields(tmp_path, app):
    schema = dict(SCHEMA, universal_attrs={"lighting": {"type": "enum", "options": ["day", "night"]}})
    # A box at the image edge: there is no truncation attribute to suggest
    dialog = LabelEditDialog(None, _config(tmp_path, schema), bbox=(0.05, 0.5, 0.1, 0.1), is_new=True)

    assert list(dialog._universal_widgets) == ["lighting"]
    _select(dialog._class_combo, "sign")
    assert dialog.get_attributes() == {}  # nothing set, nothing invented
    dialog.deleteLater()


def test_a_new_box_at_the_image_edge_is_suggested_truncated(tmp_path, app):
    dialog = LabelEditDialog(None, _config(tmp_path), bbox=(0.05, 0.5, 0.1, 0.1), is_new=True)
    _select(dialog._class_combo, "sign")

    # Enums start unset (not saved); only the edge hint fills truncation
    assert dialog.get_attributes() == {"truncation": True}
    dialog.deleteLater()


def test_get_attributes_returns_the_full_dict(tmp_path, app):
    ann = Annotation(class_id="1", bbox=INSIDE, attributes={
        "occlusion": "partial", "truncation": False, "role": "cyclist", "age": "child", "note": "blurry",
    })
    dialog = LabelEditDialog(None, _config(tmp_path), annotation=ann)

    assert dialog.get_attributes() == ann.attributes
    dialog.deleteLater()


def test_a_bool_nobody_set_is_not_saved(tmp_path, app):
    # Saved as False, an untouched checkbox would read as a value a person confirmed
    # (attribute propagation would neither fill it nor stop flagging it)
    dialog = LabelEditDialog(None, _config(tmp_path), bbox=INSIDE, is_new=True)
    _select(dialog._class_combo, "sign")
    truncation = dialog._universal_widgets["truncation"]
    assert truncation.checkState() == Qt.CheckState.PartiallyChecked
    assert dialog.get_attributes() == {}

    truncation.setCheckState(Qt.CheckState.Unchecked)
    assert dialog.get_attributes() == {"truncation": False}
    truncation.setCheckState(Qt.CheckState.PartiallyChecked)  # back to unset: the key goes
    assert dialog.get_attributes() == {}
    dialog.deleteLater()


def test_an_unset_placeholder_removes_the_key(tmp_path, app):
    ann = Annotation(class_id="1", bbox=INSIDE,
                     attributes={"occlusion": "partial", "role": "cyclist", "age": "child"})
    dialog = LabelEditDialog(None, _config(tmp_path), annotation=ann)

    dialog._universal_widgets["occlusion"].setCurrentIndex(0)
    dialog._class_attr_widgets["role"].setCurrentIndex(0)

    assert dialog.get_attributes() == {"age": "child"}
    dialog.deleteLater()


def test_removing_a_key_in_the_dialog_removes_it_on_disk(tmp_path, app):
    svc = LabelService()
    schema = tmp_path / "labels.yaml"
    schema.write_text(yaml.safe_dump(SCHEMA), encoding="utf-8")
    svc.load_config(schema)
    ds = make_dataset(tmp_path / "ds", ["b0"])
    loader = DatasetLoader(str(ds))
    assert loader.load_dataset()
    svc.open(ds, loader)
    ann_id = svc.add_manual("b0", "visible", "1", INSIDE, {"role": "cyclist", "age": "child"})
    (ann,) = svc.annotations("b0", "visible")

    dialog = LabelEditDialog(None, svc.config, annotation=ann)
    dialog._class_attr_widgets["role"].setCurrentIndex(0)
    assert svc.edit("b0", "visible", ann_id, attributes=dialog.get_attributes())
    dialog.deleteLater()

    reopened = LabelService()
    reopened.load_config(schema)
    reopened.open(ds, loader)
    (stored,) = reopened.annotations("b0", "visible")
    assert stored.attributes == {"age": "child"}


def test_a_class_change_drops_the_attributes_the_new_class_does_not_define(tmp_path, app):
    ann = Annotation(class_id="1", bbox=INSIDE, attributes={
        "occlusion": "heavy", "role": "cyclist", "age": "child", "note": "blurry",
    })
    dialog = LabelEditDialog(None, _config(tmp_path), annotation=ann)

    _select(dialog._class_combo, "car")
    # role is person-only; age is shared with car; universal and free keys stay
    assert dialog.get_attributes() == {"occlusion": "heavy", "age": "child", "note": "blurry"}

    _select(dialog._class_combo, "sign")
    assert dialog.get_attributes() == {"occlusion": "heavy", "note": "blurry"}
    dialog.deleteLater()


def test_advanced_yaml_shows_only_keys_the_schema_does_not_define(tmp_path, app):
    ann = Annotation(class_id="1", bbox=INSIDE, attributes={
        "occlusion": "none", "role": "cyclist", "state": "parked", "note": "blurry",
    })
    dialog = LabelEditDialog(None, _config(tmp_path), annotation=ann)

    # state belongs to another class: neither a field nor advanced text, so it is dropped
    assert yaml.safe_load(dialog._advanced_text.toPlainText()) == {"note": "blurry"}
    assert dialog._advanced_group.isChecked()
    assert "state" not in dialog.get_attributes()
    dialog.deleteLater()


def test_advanced_yaml_holds_no_detection_metadata(tmp_path, app):
    # A label file written by 0.11.2 kept the detection metadata among the attributes
    ann = Annotation.from_dict({
        "id": 1, "class_id": "1", "bbox": list(INSIDE), "source": "reviewed",
        "attributes": {"role": "cyclist", "model": "gdino", "model_version": "4.46",
                       "raw_label": "person", "confidence": 0.8},
    })
    dialog = LabelEditDialog(None, _config(tmp_path), annotation=ann)

    assert dialog._advanced_text.toPlainText() == ""
    assert not dialog._advanced_group.isChecked()
    assert dialog._confidence_label.text() == "0.80"  # the score is shown read-only
    assert dialog.get_attributes() == {"role": "cyclist"}
    dialog.deleteLater()


def test_advanced_yaml_edits_are_saved_and_an_emptied_text_removes_its_keys(tmp_path, app):
    ann = Annotation(class_id="3", bbox=INSIDE, attributes={"note": "blurry", "extra": 2})
    dialog = LabelEditDialog(None, _config(tmp_path), annotation=ann)

    dialog._advanced_text.setPlainText("note: sharp\n# extra: 2\n")
    assert dialog.get_attributes() == {"note": "sharp"}
    dialog._advanced_text.setPlainText("")
    assert dialog.get_attributes() == {}
    dialog.deleteLater()


@pytest.mark.parametrize("text", ["note: [unclosed", "- a list", "role: cyclist", "state: parked"])
def test_invalid_advanced_yaml_keeps_the_dialog_open(tmp_path, app, monkeypatch, text):
    warnings = []
    monkeypatch.setattr("PyQt6.QtWidgets.QMessageBox.warning",
                        lambda _parent, title, message: warnings.append(message))
    ann = Annotation(class_id="1", bbox=INSIDE, attributes={"role": "pedestrian"})
    dialog = LabelEditDialog(None, _config(tmp_path), annotation=ann)

    dialog._advanced_text.setPlainText(text)
    dialog.accept()

    # Invalid text or a schema key (own field, or another class's) is refused, never ignored
    assert len(warnings) == 1
    assert dialog.result() != LabelEditDialog.DialogCode.Accepted
    with pytest.raises(ValueError):
        dialog.get_attributes()
    dialog.deleteLater()


def test_without_a_schema_every_attribute_is_advanced_yaml(tmp_path, app):
    ann = Annotation(class_id="7", bbox=INSIDE, attributes={"occlusion": "heavy", "note": "x"})
    dialog = LabelEditDialog(None, None, annotation=ann)

    assert dialog._universal_widgets == {}
    assert yaml.safe_load(dialog._advanced_text.toPlainText()) == ann.attributes
    assert dialog.get_attributes() == ann.attributes
    dialog.deleteLater()


@pytest.mark.parametrize("typed, expected", [
    ("Person", "1"), ("2: car", "2"), ("3", "3"), ("bicycle", None), ("  ", None),
])
def test_the_dialog_returns_the_class_id_the_answer_names(tmp_path, app, typed, expected):
    """The workflow stores the dialog's class_id as it is: the dialog resolves it
    (LabelConfig.resolve_class) and refuses an answer that names no class."""
    dialog = LabelEditDialog(None, _config(tmp_path), bbox=INSIDE, is_new=True)
    dialog._class_combo.setEditText(typed)
    assert dialog.get_class_id() == expected
    dialog.deleteLater()


def test_without_a_schema_the_dialog_returns_the_typed_class(tmp_path, app):
    dialog = LabelEditDialog(None, None, bbox=INSIDE, is_new=True)
    dialog._class_combo.setEditText(" 7 ")
    assert dialog.get_class_id() == "7"
    dialog.deleteLater()


def test_the_corner_labels_are_not_cut(tmp_path, app):
    """The P1/P2 rows size their labels to the text (no fixed pixel widths that cut it)."""
    dialog = LabelEditDialog(None, _config(tmp_path), bbox=INSIDE, is_new=True)
    dialog.show()
    app.processEvents()
    labels = [label for label in dialog.findChildren(QLabel)
              if label.text() in ("P1 (top-left):", "P2 (bottom-right):", "x:", "y:")]
    assert len(labels) == 6
    for label in labels:
        assert label.width() >= label.sizeHint().width(), label.text()
    dialog.close()
