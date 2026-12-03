"""``source`` and ``confidence`` are annotation fields, never schema attributes.

Workspace schemas up to 1.1.0 declared them as universal attributes. The label schema
leaves them out when it loads, so the label dialog builds no field for them and a box a
person draws or edits is saved without them; a label file that holds one of them without
any detector metadata (written by 0.12.0) reads back with no machine origin.
"""
import pytest
import yaml

pytest.importorskip("PyQt6")
from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from backend.dataset_loader import DatasetLoader  # noqa: E402
from backend.services.labels.label_service import LabelService  # noqa: E402
from backend.services.labels.label_storage import LabelStorage  # noqa: E402
from backend.services.labels.label_types import Annotation, LabelConfig  # noqa: E402
from frontend.widgets.label_edit_dialog import LabelEditDialog  # noqa: E402
from viewer_harness import make_dataset  # noqa: E402

# The universal attributes of the 1.1.0 workspace schemas (DatasetUMH, Bremen)
OLD_SCHEMA = {
    "schema_version": "1.1.0",
    "universal_attrs": {
        "source": {"type": "enum", "options": ["auto", "reviewed", "manual"]},
        "confidence": {"type": "float", "range": [0, 1]},
        "occlusion": {"type": "enum", "options": ["none", "partial", "heavy"]},
    },
    "classes": [
        {"id": 1, "name": "person",
         "attributes": {"role": {"type": "enum", "options": ["pedestrian", "cyclist"]},
                        "confidence": {"type": "float"}}},
    ],
}
INSIDE = (0.5, 0.5, 0.1, 0.1)


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def schema_path(tmp_path):
    path = tmp_path / "labels_config.yaml"
    path.write_text(yaml.safe_dump(OLD_SCHEMA, sort_keys=False), encoding="utf-8")
    return path


def _service(schema_path, ds):
    svc = LabelService()
    svc.load_config(schema_path)
    loader = DatasetLoader(str(ds))
    assert loader.load_dataset()
    svc.open(ds, loader)
    return svc


def _assert_hand_made(ann: Annotation, attributes) -> None:
    assert ann.attributes == attributes
    assert ann.provenance.suggestion is None
    assert "suggestion" not in ann.to_dict().get("provenance", {})


def test_an_old_schema_loads_without_its_annotation_fields_as_attributes(schema_path):
    config = LabelConfig.from_yaml(schema_path)

    assert list(config.universal_attrs) == ["occlusion"]
    assert list(config.classes["1"].attributes) == ["role"]


def test_new_and_edited_hand_made_labels_are_saved_without_source_or_confidence(tmp_path, app, schema_path):
    ds = make_dataset(tmp_path / "ds", ["b0"])
    svc = _service(schema_path, ds)

    # A new box: the dialog has no source/confidence field, nothing is saved for them
    dialog = LabelEditDialog(None, svc.config, bbox=INSIDE, is_new=True)
    assert set(dialog._universal_widgets) == {"occlusion"}
    dialog._class_combo.setCurrentIndex(dialog._class_combo.findText("person", Qt.MatchFlag.MatchContains))
    new_id = svc.add_manual("b0", "visible", dialog.get_class_id(), INSIDE, dialog.get_attributes())
    dialog.deleteLater()

    # An existing hand-made box edited with OK and nothing changed
    old_id = svc.add_manual("b0", "visible", "1", INSIDE, {"role": "cyclist"})
    existing = next(a for a in svc.annotations("b0", "visible") if a.annotation_id == old_id)
    dialog = LabelEditDialog(None, svc.config, annotation=existing)
    assert svc.edit("b0", "visible", old_id, class_id=dialog.get_class_id(),
                    attributes=dialog.get_attributes(), reviewed=dialog.get_reviewed_attrs())
    dialog.deleteLater()

    reopened = _service(schema_path, ds)
    stored = {a.annotation_id: a for a in reopened.annotations("b0", "visible")}
    _assert_hand_made(stored[new_id], {})
    _assert_hand_made(stored[old_id], {"role": "cyclist"})
    raw = yaml.safe_load(LabelStorage(ds).label_path("visible", "b0").read_text(encoding="utf-8"))
    for ann in raw["annotations"]:
        assert {"source", "confidence"}.isdisjoint(ann.get("attributes", {}))


@pytest.mark.parametrize("stray", [
    {"attributes": {"confidence": 0.0}},
    {"attributes": {"confidence": 0.0, "source": "manual", "role": "cyclist"}},
    {"confidence": 0.0},
])
def test_a_stray_confidence_or_source_reads_back_without_a_suggestion(tmp_path, stray):
    """Written by 0.12.0 with a 1.1.0 schema: a score alone is no evidence of a detection."""
    ds = make_dataset(tmp_path / "ds", ["b0"])
    label_file = LabelStorage(ds).label_path("visible", "b0")
    label_file.parent.mkdir(parents=True, exist_ok=True)
    box = {"class_id": "1", "bbox": list(INSIDE), "source": "manual", "id": 1, **stray}
    label_file.write_text(yaml.safe_dump({"annotations": [box]}), encoding="utf-8")

    (ann,) = LabelStorage(ds).load("visible", "b0").annotations

    _assert_hand_made(ann, {"role": "cyclist"} if "role" in stray.get("attributes", {}) else {})
    assert Annotation.from_dict(ann.to_dict()).to_dict() == ann.to_dict()


def test_legacy_detector_metadata_still_becomes_the_suggestion():
    """The 0.11.2 shape (model, model_version, raw_label, confidence) migrates as before."""
    ann = Annotation.from_dict({
        "class_id": "1", "bbox": list(INSIDE), "source": "reviewed", "id": 1, "confidence": 0.7,
        "attributes": {"model": "grounding-dino-base", "model_version": "4.57.1", "raw_label": "person",
                       "confidence": 0.7, "role": "cyclist"},
    })

    assert ann.attributes == {"role": "cyclist"}
    suggestion = ann.provenance.suggestion
    assert (suggestion.model, suggestion.runtime, suggestion.phrase) == ("grounding-dino-base", "4.57.1", "person")
    assert suggestion.score == pytest.approx(0.7)


@pytest.mark.parametrize("text", ["confidence: 0.9", "source: auto\nnote: x"])
def test_the_advanced_yaml_refuses_source_and_confidence(app, schema_path, monkeypatch, text):
    warnings = []
    monkeypatch.setattr("PyQt6.QtWidgets.QMessageBox.warning",
                        lambda _parent, title, message: warnings.append(message))
    dialog = LabelEditDialog(None, LabelConfig.from_yaml(schema_path), annotation=Annotation(class_id="1", bbox=INSIDE))

    dialog._advanced_text.setPlainText(text)
    dialog.accept()

    assert len(warnings) == 1 and "fields of the label" in warnings[0]
    assert dialog.result() != LabelEditDialog.DialogCode.Accepted
    dialog.deleteLater()

    # Without a schema too: they are never attributes
    dialog = LabelEditDialog(None, None, annotation=Annotation(class_id="1", bbox=INSIDE))
    dialog._advanced_text.setPlainText(text)
    with pytest.raises(ValueError, match="fields of the label"):
        dialog.get_attributes()
    dialog.deleteLater()
