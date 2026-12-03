"""Attribute propagation between adjacent frames (propagate_to_neighbours).

Boxes are matched by IoU on synthetic boxes; the image reads are recorded and return no
image, so the optical-flow fallback never matches, except in the test that feeds it a
shifted texture. A person's value is never overwritten: a contradiction is only flagged.
"""
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from backend.dataset_loader import DatasetLoader
from backend.services.collection import Collection
from backend.services.labels.attribute_propagator import PropagationResult, propagate_to_neighbours
from backend.services.labels.detection.base import ClassMapper, DetectionModel, DetectionResult, ModelInfo
from backend.services.labels.label_service import LabelService
from backend.services.labels.label_storage import LabelStorage
from backend.services.labels.label_types import Annotation
from common.provenance import ORIGIN_CLI
from viewer_harness import make_dataset

SCHEMA = {
    "schema_version": "2.0.0",
    "universal_attrs": {
        "occlusion": {"type": "enum", "options": ["none", "partial", "heavy"]},
        "truncation": {"type": "bool"},
    },
    "classes": [
        {"id": 1, "name": "person",
         "attributes": {"role": {"type": "enum", "options": ["pedestrian", "cyclist"]},
                        "age": {"type": "enum", "options": ["adult", "child"]}}},
        {"id": 2, "name": "car"},
    ],
}
BASES = ["b0", "b1", "b2"]
X = (0.2, 0.2, 0.1, 0.1)
Y = (0.8, 0.2, 0.1, 0.1)
Z = (0.5, 0.8, 0.1, 0.1)


def _open(svc: LabelService, root: Path, source) -> list:
    """Open *source* on *svc*; image reads are recorded and return no image."""
    svc.open(root, source)
    reads = []
    svc.read_image = lambda base, channel, *, gray=False: reads.append((base, channel, gray))
    return reads


def _service(tmp_path) -> LabelService:
    svc = LabelService()
    schema = tmp_path / "labels.yaml"
    schema.write_text(yaml.safe_dump(SCHEMA), encoding="utf-8")
    svc.load_config(schema)
    ds = make_dataset(tmp_path / "ds", BASES)
    loader = DatasetLoader(str(ds))
    assert loader.load_dataset()
    _open(svc, ds, loader)
    return svc


def _person(svc, base, bbox, **attrs) -> int:
    return svc.add_manual(base, "visible", "1", bbox, attrs)


def _by_id(svc, base):
    return {a.annotation_id: a for a in svc.annotations(base, "visible")}


def _count_writes(monkeypatch) -> list:
    """Record the (channel, base) of every label file write."""
    writes = []
    original = LabelStorage.write
    monkeypatch.setattr(LabelStorage, "write",
                        lambda self, *args: writes.append(args[:2]) or original(self, *args))
    return writes


def test_an_empty_key_is_filled_and_marked_suggested(tmp_path):
    svc = _service(tmp_path)
    _person(svc, "b0", X, role="cyclist")
    target = _person(svc, "b1", X, age="adult")

    result = propagate_to_neighbours(svc, "b1", "visible", BASES)

    assert result == PropagationResult({"b1": 1, "b0": 1}, {})  # b0 gets b1's age in turn
    ann = _by_id(svc, "b1")[target]
    assert ann.attributes == {"age": "adult", "role": "cyclist"}
    assert ann.suggested_attrs == ["role"]  # waits for a person to confirm it
    assert ann.attr_conflicts == {}
    assert "⚠" not in svc.describe(ann)


def test_a_person_value_is_never_overwritten_and_the_conflict_is_recorded(tmp_path):
    svc = _service(tmp_path)
    _person(svc, "b0", X, role="cyclist")
    target = _person(svc, "b1", X, role="pedestrian")

    result = propagate_to_neighbours(svc, "b1", "visible", BASES)

    assert result == PropagationResult({}, {"b1": 1, "b0": 1})  # flagged on both sides
    ann = _by_id(svc, "b1")[target]
    assert ann.attributes == {"role": "pedestrian"} and ann.suggested_attrs == []
    assert ann.attr_conflicts == {"role": {"value": "cyclist", "from": "b0"}}
    assert svc.describe(ann).endswith("⚠")
    stored = yaml.safe_load(LabelStorage(tmp_path / "ds").label_path("visible", "b1").read_text())
    assert stored["annotations"][0]["attr_conflicts"] == {"role": {"value": "cyclist", "from": "b0"}}
    # The same contradiction found again is not recorded (nor written) again
    assert propagate_to_neighbours(svc, "b1", "visible", BASES) == PropagationResult({}, {})


def test_a_frame_contradicted_by_both_neighbours_is_flagged_once_and_not_rewritten(tmp_path, monkeypatch):
    svc = _service(tmp_path)
    _person(svc, "b0", X, role="cyclist")
    target = _person(svc, "b1", X, role="pedestrian")
    _person(svc, "b2", X, role="cyclist")
    first = propagate_to_neighbours(svc, "b1", "visible", BASES)
    assert first.conflicts == {"b0": 1, "b1": 1, "b2": 1}
    stored = dict(_by_id(svc, "b1")[target].attr_conflicts)
    writes = _count_writes(monkeypatch)

    for base in ("b1", "b2", "b0", "b1", "b2"):  # browsing back and forth around b1
        assert propagate_to_neighbours(svc, base, "visible", BASES) == PropagationResult({}, {})

    assert writes == []
    assert _by_id(svc, "b1")[target].attr_conflicts == stored


def test_saving_the_reviewed_keys_clears_their_marks_and_the_conflict_is_not_flagged_again(
    tmp_path, monkeypatch,
):
    svc = _service(tmp_path)
    _person(svc, "b0", X, role="cyclist", age="child")
    target = _person(svc, "b1", X, role="pedestrian")
    propagate_to_neighbours(svc, "b1", "visible", BASES)
    ann = _by_id(svc, "b1")[target]
    assert ann.suggested_attrs == ["age"] and set(ann.attr_conflicts) == {"role"}

    assert svc.edit("b1", "visible", target, attributes=dict(ann.attributes), reviewed=["age", "role"])

    ann = _by_id(svc, "b1")[target]
    assert ann.attributes == {"role": "pedestrian", "age": "child"}
    assert ann.suggested_attrs == [] and ann.open_conflicts() == {}
    assert "⚠" not in svc.describe(ann)
    # The neighbour still disagrees: the reviewed contradiction is remembered, not flagged again
    writes = _count_writes(monkeypatch)
    assert propagate_to_neighbours(svc, "b1", "visible", BASES) == PropagationResult({}, {})
    assert writes == [] and _by_id(svc, "b1")[target].open_conflicts() == {}


def test_changing_a_contradicted_value_drops_or_keeps_the_conflict_as_reviewed(tmp_path):
    svc = _service(tmp_path)
    _person(svc, "b0", X, role="cyclist")
    target = _person(svc, "b1", X, role="pedestrian")
    propagate_to_neighbours(svc, "b1", "visible", BASES)

    # The person agrees with the neighbour: nothing is left to check
    assert svc.edit("b1", "visible", target, attributes={"role": "cyclist"}, reviewed=["role"])
    assert _by_id(svc, "b1")[target].attr_conflicts == {}
    # Changed later without the mark shown: a new contradiction is flagged again
    assert svc.edit("b1", "visible", target, attributes={"role": "pedestrian"})
    assert propagate_to_neighbours(svc, "b1", "visible", BASES).conflicts == {"b1": 1}
    assert svc.describe(_by_id(svc, "b1")[target]).endswith("⚠")


class _PersonDetector(DetectionModel):
    """Proposes one person at X with the given attributes (no model)."""

    def __init__(self, **attrs):
        self.attrs = attrs

    def detect(self, image, confidence_threshold=None):
        return [DetectionResult(class_id=1, class_name="person", bbox=X, confidence=0.9, attributes=self.attrs)]

    def get_model_info(self):
        return ModelInfo(name="fake", version="0", source="test", confidence_threshold=0.3, key="fake")

    @property
    def supported_class_ids(self):
        return [1]

    @property
    def class_names(self):
        return {1: "person"}


def _suggest_person(svc, base, **attrs):
    """Store a pending person suggestion at X on *base*, as a detector run does."""
    svc.set_detector(_PersonDetector(**attrs), ClassMapper(model_to_schema={1: 1}))
    svc.suggest_once(base, "visible", origin=ORIGIN_CLI)


def test_a_pending_suggestion_is_never_a_target(tmp_path):
    svc = _service(tmp_path)
    _person(svc, "b0", X, role="cyclist", age="adult")
    _suggest_person(svc, "b1", role="pedestrian")

    assert propagate_to_neighbours(svc, "b1", "visible", BASES) == PropagationResult({}, {})
    (pending,) = svc.pending("b1", "visible")
    assert pending.attributes == {"role": "pedestrian"}
    assert svc.annotations("b1", "visible") == []


def test_a_pending_suggestion_is_never_a_donor(tmp_path):
    svc = _service(tmp_path)
    _suggest_person(svc, "b0", role="cyclist")
    target = _person(svc, "b1", X)

    assert propagate_to_neighbours(svc, "b1", "visible", BASES) == PropagationResult({}, {})
    assert _by_id(svc, "b1")[target].attributes == {}


def test_a_donors_suggested_value_is_not_propagated(tmp_path):
    svc = _service(tmp_path)
    donor = _person(svc, "b0", X, age="adult")
    svc.fill_attributes("b0", "visible", {donor: {"role": "cyclist"}}, {})  # machine-filled
    target = _person(svc, "b1", X)

    result = propagate_to_neighbours(svc, "b1", "visible", BASES)

    assert result.filled == {"b1": 1}
    assert _by_id(svc, "b1")[target].attributes == {"age": "adult"}  # the confirmed key only


def test_universal_attrs_are_not_propagated(tmp_path):
    svc = _service(tmp_path)
    _person(svc, "b0", X, occlusion="heavy", truncation=True)
    target = _person(svc, "b1", X)

    assert propagate_to_neighbours(svc, "b1", "visible", BASES) == PropagationResult({}, {})
    assert _by_id(svc, "b1")[target].attributes == {}


def test_collection_neighbours_across_a_child_boundary_are_skipped(tmp_path):
    svc = _service(tmp_path)
    col = tmp_path / "col"
    make_dataset(col / "a", ["a0", "a1"])
    make_dataset(col / "c", ["c0"])
    collection = Collection(col)
    assert collection.discover_children()
    _open(svc, col, collection)
    ordered = ["a/a0", "a/a1", "c/c0"]
    _person(svc, "a/a0", X, role="cyclist")
    target = _person(svc, "a/a1", X)
    _person(svc, "c/c0", X, age="child")
    other = _person(svc, "c/c0", Y)

    result = propagate_to_neighbours(svc, "a/a1", "visible", ordered)

    assert result == PropagationResult({"a/a1": 1}, {})
    assert _by_id(svc, "a/a1")[target].attributes == {"role": "cyclist"}  # not c/c0's age
    assert _by_id(svc, "c/c0")[other].attributes == {}
    assert propagate_to_neighbours(svc, "c/c0", "visible", ordered) == PropagationResult({}, {})


def test_each_image_is_written_once(tmp_path, monkeypatch):
    svc = _service(tmp_path)
    _person(svc, "b0", X, role="pedestrian")
    _person(svc, "b0", Y)
    _person(svc, "b1", X)
    _person(svc, "b1", Y, role="cyclist")
    _person(svc, "b1", Z)
    _person(svc, "b2", Z, role="cyclist")
    _person(svc, "b2", Y)
    writes = _count_writes(monkeypatch)

    result = propagate_to_neighbours(svc, "b1", "visible", BASES)

    # b1 gets X from b0 and Z from b2; b0 and b2 get Y from b1
    assert result == PropagationResult({"b1": 2, "b0": 1, "b2": 1}, {})
    assert sorted(writes) == [("visible", "b0"), ("visible", "b1"), ("visible", "b2")]


def test_optical_flow_matches_a_moved_box_on_gray_images(tmp_path):
    svc = _service(tmp_path)
    noise = np.random.default_rng(0).integers(0, 255, (128, 128), dtype=np.uint8)
    texture = cv2.normalize(cv2.GaussianBlur(noise, (21, 21), 0), None, 0, 255, cv2.NORM_MINMAX)
    shift = 24  # px to the right: the boxes no longer overlap
    images = {"b0": texture, "b1": np.roll(texture, shift, axis=1)}
    reads = []

    def _read_image(base, channel, *, gray=False):
        reads.append((base, channel, gray))
        return images.get(base)

    svc.read_image = _read_image
    _person(svc, "b0", (0.3, 0.5, 0.15, 0.15), role="cyclist")
    target = _person(svc, "b1", (0.3 + shift / 128, 0.5, 0.15, 0.15))

    result = propagate_to_neighbours(svc, "b1", "visible", ["b0", "b1"])

    assert result.filled == {"b1": 1}
    assert _by_id(svc, "b1")[target].attributes == {"role": "cyclist"}
    assert ("b0", "visible", True) in reads and ("b1", "visible", True) in reads


def test_the_edit_dialog_highlights_suggested_and_conflicting_keys_and_reports_them(tmp_path):
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication
    from frontend.widgets.label_edit_dialog import LabelEditDialog

    app = QApplication.instance() or QApplication([])  # noqa: F841 - kept alive for the dialog
    svc = _service(tmp_path)
    ann = Annotation(class_id="1", bbox=X, attributes={"role": "pedestrian", "age": "child"},
                     suggested_attrs=["age"], attr_conflicts={"role": {"value": "cyclist", "from": "b0"}})

    dialog = LabelEditDialog(None, svc.config, annotation=ann)

    widgets = dialog._class_attr_widgets
    assert LabelEditDialog._SUGGESTED_BG in widgets["age"].styleSheet()
    assert LabelEditDialog._CONFLICT_BG in widgets["role"].styleSheet()
    assert "b0" in widgets["role"].toolTip() and "cyclist" in widgets["role"].toolTip()
    assert dialog.get_attributes()["role"] == "pedestrian"  # the person's value is shown
    assert dialog.get_reviewed_attrs() == ["age", "role"]
    dialog.deleteLater()


def test_the_edit_dialog_reports_only_the_keys_it_highlighted(tmp_path):
    pytest.importorskip("PyQt6")
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import QApplication
    from frontend.widgets.label_edit_dialog import LabelEditDialog

    app = QApplication.instance() or QApplication([])  # noqa: F841 - kept alive for the dialog
    schema = dict(SCHEMA, classes=SCHEMA["classes"] + [
        {"id": 3, "name": "rider", "prompt": ["rider"],  # its own phrase: 'role' options are person's
         "attributes": {"role": {"type": "enum", "options": ["pedestrian", "cyclist"]}}},
    ])
    (tmp_path / "labels.yaml").write_text(yaml.safe_dump(schema), encoding="utf-8")
    svc = LabelService()
    svc.load_config(tmp_path / "labels.yaml")
    ann = Annotation(class_id="1", bbox=X, attributes={"role": "pedestrian", "age": "child"},
                     attr_conflicts={"role": {"value": "cyclist", "from": "b0"},
                                     "age": {"value": "adult", "from": "b2", "reviewed": True}})

    dialog = LabelEditDialog(None, svc.config, annotation=ann)
    widgets = dialog._class_attr_widgets
    assert LabelEditDialog._CONFLICT_BG not in widgets["age"].styleSheet()  # already reviewed
    assert dialog.get_reviewed_attrs() == ["role"]

    dialog._class_combo.setCurrentIndex(dialog._class_combo.findText("rider", Qt.MatchFlag.MatchContains))
    assert "role" in dialog._class_attr_widgets
    assert LabelEditDialog._CONFLICT_BG not in dialog._class_attr_widgets["role"].styleSheet()
    assert dialog.get_reviewed_attrs() == []  # another class: nothing was shown highlighted
    dialog.deleteLater()


def test_the_propagation_toggle_defaults_on_and_is_persisted(tmp_path, monkeypatch):
    pytest.importorskip("PyQt6")
    import viewer_harness as vh

    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    view = vh.open_viewer(monkeypatch, ws)
    try:
        assert view.labelling_workflow.attr_propagation_enabled and view.ui.action_label_propagate_attrs.isChecked()
        view.ui.action_label_propagate_attrs.setChecked(False)
        assert not view.labelling_workflow.attr_propagation_enabled
        assert view.session.cache_service.get_preferences()["label_propagate_attrs"] is False
    finally:
        vh.close_viewer(view)
