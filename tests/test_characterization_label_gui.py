"""Characterization: labelling in the real ImageViewer (offscreen), unaligned and undistorted view.

Pins the GUI labelling flows the labels refactor moves out of image_viewer:

- A box drawn in manual mode is saved at once as a manual label with the drawn box.
- Right-click > Delete removes the box under the cursor, and only that one, at once.
- Right-click > Edit, answered by a stubbed edit dialog, saves the new box and attributes.
- Auto mode runs the (fake) detector on the current image, and the overlay shows its boxes
  as pending review (is_auto=True).
- The overlay label signature changes after a write, so the overlay cache redraws.

With the view unaligned and undistorted, display coordinates are the stored coordinates.
The module-level helpers (_draw, _right_click, _overlay_boxes, _signature) are the only
places that know the current viewer call for each action; adapt them, not the tests, if
the GUI wiring changes.
"""
from pathlib import Path

import pytest
import yaml

pytest.importorskip("PyQt6")

from PyQt6.QtCore import QPoint
from PyQt6.QtWidgets import QMenu, QMessageBox

import viewer_harness as vh
from backend.services.labels.detection.base import (
    ClassMapper, DetectionModel, DetectionResult, ModelInfo,
)
from config import get_config

CHANNEL = "visible"


class _FakeDetector(DetectionModel):
    """Returns fixed detections (no model, no GPU)."""

    def __init__(self, detections):
        self.detections = list(detections)

    def detect(self, image, confidence_threshold=None):
        return list(self.detections)

    def get_model_info(self):
        return ModelInfo(name="fake", version="0", source="test", confidence_threshold=0.3, key="fake")

    @property
    def supported_class_ids(self):
        return [1, 2]

    @property
    def class_names(self):
        return {1: "person", 2: "car"}


PERSON = DetectionResult(class_id=1, class_name="person", bbox=(0.5, 0.5, 0.2, 0.4), confidence=0.9)


@pytest.fixture
def viewer(tmp_path, monkeypatch):
    """Viewer on a workspace with one dataset (b1, b2) and a workspace labels config."""
    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / get_config().labels_config_filename).write_text(yaml.safe_dump({
        "schema_version": "2.0.0",
        "classes": [
            {"id": 1, "name": "person",
             "attributes": {"role": {"type": "enum", "options": ["pedestrian", "cyclist"]}}},
            {"id": 2, "name": "car"},
        ],
    }), encoding="utf-8")
    ds = vh.make_dataset(ws / "ds", ["b1", "b2"])
    vh.prepare_dataset(ds, {})
    view = vh.open_viewer(monkeypatch, ws)
    view._load_dataset(ds)
    view.labelling_workflow.label_input_mode = CHANNEL
    # The flows below are pinned for the plain view: display coords == stored coords.
    assert view._align_mode == "disabled" and not view.view_state.view_rectified
    assert view._current_base() == "b1"
    yield view
    vh.close_viewer(view)


# --- the current viewer call for each action -----------------------------------------

def _draw(viewer, monkeypatch, left, top, right, bottom, answer):
    """Draw a box with the rubber band; the new-label dialog answers ``answer``.

    ``answer`` is the dialog result without the box (its class_id already resolved, as
    the dialog returns it); the box is the one drawn (in display coordinates, centre
    format), unchanged by the user. Returns the box the dialog got.
    """
    from frontend.widgets.label_edit_dialog import LabelEditDialog
    seen = {}

    def _new_annotation(_parent, _config, bbox, **_kwargs):
        seen["bbox"] = bbox
        return {"bbox": bbox, **answer}

    monkeypatch.setattr(LabelEditDialog, "new_annotation", staticmethod(_new_annotation))
    viewer.vis_view.labelBoxDefined.emit(left, top, right, bottom)
    return seen.get("bbox")


def _right_click(viewer, monkeypatch, x, y, entry):
    """Right-click at (x, y) on the visible view and choose the menu entry starting with ``entry``."""
    chosen_texts = []

    def _exec(menu, *_args):
        for action in _all_actions(menu):
            if action.text().startswith(entry):
                chosen_texts.append(action.text())
                return action
        return None

    monkeypatch.setattr(QMenu, "exec", _exec)
    viewer.vis_view.labelDeleteRequested.emit(x, y, QPoint(0, 0))
    return chosen_texts


def _all_actions(menu):
    for action in menu.actions():
        yield action
        if action.menu() is not None:
            yield from _all_actions(action.menu())


def _overlay_boxes(viewer, base):
    """Label boxes the overlay draws for ``base``: (x, y, w, h, is_auto)."""
    return [
        (round(x, 6), round(y, 6), round(w, 6), round(h, 6), is_auto)
        for _display, x, y, w, h, _color, is_auto in viewer._read_label_boxes(base, CHANNEL)
    ]


def _signature(viewer, base):
    return viewer.label_service.overlay_signature(base, CHANNEL)


# --- helpers -------------------------------------------------------------------------

def _label_file(viewer, base) -> Path:
    return Path(viewer.session.dataset_path) / "labels" / CHANNEL / f"{base}.yaml"


def _on_disk(viewer, base):
    """(class_id, bbox, source, role) per annotation, as stored on disk."""
    path = _label_file(viewer, base)
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [
        (a["class_id"], tuple(round(v, 6) for v in a["bbox"]), a["source"],
         (a.get("attributes") or {}).get("role"))
        for a in data["annotations"]
    ]


def _manual_mode(viewer, enabled=True):
    viewer.ui.action_label_manual_mode.setChecked(enabled)
    assert viewer.labelling_workflow.manual_label_mode is enabled


# --- tests ---------------------------------------------------------------------------

def test_drawn_box_is_saved_as_a_manual_label(viewer, monkeypatch):
    _manual_mode(viewer)
    dialog_box = _draw(viewer, monkeypatch, 0.2, 0.3, 0.6, 0.7,
                       {"class_id": "1", "attributes": {"role": "pedestrian"}})

    assert dialog_box == pytest.approx((0.4, 0.5, 0.4, 0.4))
    assert _on_disk(viewer, "b1") == [("1", (0.4, 0.5, 0.4, 0.4), "manual", "pedestrian")]
    assert _overlay_boxes(viewer, "b1") == [(0.4, 0.5, 0.4, 0.4, False)]
    assert not (Path(viewer.session.dataset_path) / "labels" / "lwir").exists()


def test_cancelled_or_zero_area_box_writes_nothing(viewer, monkeypatch):
    from frontend.widgets.label_edit_dialog import LabelEditDialog
    _manual_mode(viewer)
    monkeypatch.setattr(LabelEditDialog, "new_annotation", staticmethod(lambda *a, **k: None))
    viewer.vis_view.labelBoxDefined.emit(0.2, 0.3, 0.6, 0.7)  # dialog cancelled
    assert _draw(viewer, monkeypatch, 0.5, 0.5, 0.5, 0.7, {"class_id": "1"}) is None
    assert not _label_file(viewer, "b1").exists()


def test_right_click_delete_removes_the_box_under_the_cursor(viewer, monkeypatch):
    _manual_mode(viewer)
    _draw(viewer, monkeypatch, 0.1, 0.1, 0.3, 0.3, {"class_id": "1", "attributes": {}})
    _draw(viewer, monkeypatch, 0.6, 0.6, 0.9, 0.9, {"class_id": "2", "attributes": {}})
    assert len(_on_disk(viewer, "b1")) == 2

    assert _right_click(viewer, monkeypatch, 0.75, 0.75, "Delete label")

    assert _on_disk(viewer, "b1") == [("1", (0.2, 0.2, 0.2, 0.2), "manual", None)]
    assert _overlay_boxes(viewer, "b1") == [(0.2, 0.2, 0.2, 0.2, False)]

    assert _right_click(viewer, monkeypatch, 0.2, 0.2, "Delete label")
    assert not _label_file(viewer, "b1").exists()  # the last box removes the file


def test_edit_through_the_dialog_is_saved(viewer, monkeypatch):
    from frontend.widgets.label_edit_dialog import LabelEditDialog
    _manual_mode(viewer)
    _draw(viewer, monkeypatch, 0.2, 0.3, 0.6, 0.7,
          {"class_id": "1", "attributes": {"role": "pedestrian"}})
    seen = {}

    def _edit_annotation(_parent, _config, annotation, **_kwargs):
        seen["bbox"] = annotation.bbox
        return {"class_id": "1", "bbox": (0.5, 0.5, 0.2, 0.2), "attributes": {"role": "cyclist"}}

    monkeypatch.setattr(LabelEditDialog, "edit_annotation", staticmethod(_edit_annotation))
    assert _right_click(viewer, monkeypatch, 0.4, 0.5, "Edit label")

    assert seen["bbox"] == pytest.approx((0.4, 0.5, 0.4, 0.4))  # the dialog shows the stored box
    assert _on_disk(viewer, "b1") == [("1", (0.5, 0.5, 0.2, 0.2), "manual", "cyclist")]
    assert _overlay_boxes(viewer, "b1") == [(0.5, 0.5, 0.2, 0.2, False)]


def _record_warnings(monkeypatch):
    titles = []
    monkeypatch.setattr(QMessageBox, "warning",
                        staticmethod(lambda _parent, title, _text, *a, **k: titles.append(title)))
    return titles


def test_a_damaged_label_file_is_reported_and_left_untouched(viewer, monkeypatch):
    from frontend.widgets.label_edit_dialog import LabelEditDialog
    path = _label_file(viewer, "b1")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("annotations:\n  - id: 1\n    class_id: [unclosed\n", encoding="utf-8")
    damaged = path.read_bytes()
    warnings = _record_warnings(monkeypatch)
    _manual_mode(viewer)
    monkeypatch.setattr(LabelEditDialog, "new_annotation", staticmethod(
        lambda _p, _c, bbox, **_k: {"class_id": "1", "bbox": bbox, "attributes": {}}))
    workflow = viewer.labelling_workflow

    # Called directly: an exception would reach the test instead of the crash handler
    workflow.handle_manual_box_defined(CHANNEL, 0.2, 0.3, 0.6, 0.7)
    workflow.handle_clear_labels_current()

    assert warnings == ["Damaged label file"] * 2
    assert path.read_bytes() == damaged


def test_a_label_file_that_cannot_be_written_is_reported(viewer, monkeypatch):
    from frontend.widgets.label_edit_dialog import LabelEditDialog
    warnings = _record_warnings(monkeypatch)
    monkeypatch.setattr("backend.services.labels.label_storage.save_yaml", lambda *a, **k: False)
    _manual_mode(viewer)
    monkeypatch.setattr(LabelEditDialog, "new_annotation", staticmethod(
        lambda _p, _c, bbox, **_k: {"class_id": "1", "bbox": bbox, "attributes": {}}))

    viewer.labelling_workflow.handle_manual_box_defined(CHANNEL, 0.2, 0.3, 0.6, 0.7)

    assert warnings == ["Label file not saved"]
    assert not _label_file(viewer, "b1").exists()
    assert _overlay_boxes(viewer, "b1") == []  # the disk version wins: nothing was added


def test_auto_mode_shows_detections_as_pending_overlay_boxes(viewer):
    viewer.label_service.set_detector(_FakeDetector([PERSON]), ClassMapper(model_to_schema={1: 1, 2: 2}))
    viewer.ui.action_label_auto_mode.setChecked(True)
    assert viewer.labelling_workflow.auto_label_active

    assert _overlay_boxes(viewer, "b1") == [(0.5, 0.5, 0.2, 0.4, True)]
    assert not _label_file(viewer, "b1").exists()  # pending review is not a label yet
    assert _overlay_boxes(viewer, "b2") == []  # only the current image is detected


def test_label_signature_changes_after_a_write(viewer, monkeypatch):
    from frontend.widgets.label_edit_dialog import LabelEditDialog
    _manual_mode(viewer)
    before = _signature(viewer, "b1")
    other_before = _signature(viewer, "b2")
    _draw(viewer, monkeypatch, 0.2, 0.3, 0.6, 0.7, {"class_id": "1", "attributes": {}})
    after_draw = _signature(viewer, "b1")
    assert after_draw is not None and after_draw != before

    monkeypatch.setattr(
        LabelEditDialog, "edit_annotation",
        staticmethod(lambda *a, **k: {"class_id": "1", "bbox": (0.5, 0.5, 0.2, 0.2), "attributes": {}}),
    )
    _right_click(viewer, monkeypatch, 0.4, 0.5, "Edit label")
    assert _signature(viewer, "b1") not in (before, after_draw)
    assert _signature(viewer, "b2") == other_before  # other images keep theirs


# --- persisted suggestions in the GUI ------------------------------------------------

CAR = DetectionResult(class_id=2, class_name="car", bbox=(0.25, 0.25, 0.1, 0.1), confidence=0.8)


def _write_suggestion(viewer, base, bbox, status="pending"):
    """A suggestion file for ``base`` written by another program (e.g. the autolabel CLI).

    Its run ``r1`` is not in the dataset's run registry (as in a copied file)."""
    path = Path(viewer.session.dataset_path) / "labels" / "suggestions" / f"{base}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({CHANNEL: {"run": "r1", "next_id": 2, "suggestions": [
        {"id": 1, "class_id": "1", "bbox": list(bbox), "score": 0.7, "status": status}]}}), encoding="utf-8")


def _shown(viewer, base):
    """The visible channel's overlay as rendered (cached while its signature holds)."""
    return viewer.overlay_orchestrator.render_pair(base)[1].toImage()


@pytest.mark.parametrize("labelled", [False, True], ids=["unlabelled", "labelled"])
def test_a_suggestion_file_written_outside_the_gui_redraws_the_overlay(viewer, labelled):
    if labelled:
        viewer.label_service.add_manual("b1", CHANNEL, "2", (0.2, 0.2, 0.2, 0.2), {})
    viewer.ui.action_show_labels.setChecked(True)
    viewer.load_current()
    before = _shown(viewer, "b1")

    _write_suggestion(viewer, "b1", (0.6, 0.6, 0.3, 0.3))
    viewer.load_current()

    assert (0.6, 0.6, 0.3, 0.3, True) in _overlay_boxes(viewer, "b1")
    assert _shown(viewer, "b1") != before


def test_auto_mode_shows_stored_suggestions_and_detects_the_others_under_a_gui_run(viewer):
    from backend.services.labels.suggestion_store import SuggestionStore
    calls = []
    detector = _FakeDetector([PERSON])
    detector.detect = lambda image, confidence_threshold=None: calls.append(image) or [PERSON]
    viewer.label_service.set_detector(detector, ClassMapper(model_to_schema={1: 1, 2: 2}))
    _write_suggestion(viewer, "b1", (0.3, 0.3, 0.2, 0.2))

    viewer.ui.action_label_auto_mode.setChecked(True)
    assert calls == []  # b1's stored suggestion is shown as it is
    assert _overlay_boxes(viewer, "b1") == [(0.3, 0.3, 0.2, 0.2, True)]

    viewer.current_index = 1
    viewer.load_current()
    assert len(calls) == 1
    assert _overlay_boxes(viewer, "b2") == [(0.5, 0.5, 0.2, 0.4, True)]
    store = SuggestionStore(Path(viewer.session.dataset_path))
    (run,) = store.runs().values()
    assert (run.origin, run.channel, run.finished) == ("gui", CHANNEL, None)

    viewer.ui.action_label_auto_mode.setChecked(False)  # ends the session's run
    run = store.runs()[run.run_id]
    assert run.finished is not None and (run.images, run.errors) == (1, 0)


def test_right_click_accepts_and_rejects_suggestions(viewer, monkeypatch):
    viewer.label_service.set_detector(_FakeDetector([PERSON, CAR]), ClassMapper(model_to_schema={1: 1, 2: 2}))
    viewer.ui.action_label_auto_mode.setChecked(True)
    assert sorted(_overlay_boxes(viewer, "b1")) == [(0.25, 0.25, 0.1, 0.1, True), (0.5, 0.5, 0.2, 0.4, True)]

    assert _right_click(viewer, monkeypatch, 0.5, 0.5, "✓ Accept label")
    assert _right_click(viewer, monkeypatch, 0.25, 0.25, "✗ Reject label")

    assert _on_disk(viewer, "b1") == [("1", (0.5, 0.5, 0.2, 0.4), "reviewed", None)]
    assert _overlay_boxes(viewer, "b1") == [(0.5, 0.5, 0.2, 0.4, False)]
    assert viewer.label_service.pending("b1", CHANNEL) == []


def test_editing_a_suggestion_accepts_it_with_the_changes(viewer, monkeypatch):
    from frontend.widgets.label_edit_dialog import LabelEditDialog
    viewer.label_service.set_detector(_FakeDetector([PERSON]), ClassMapper(model_to_schema={1: 1, 2: 2}))
    viewer.ui.action_label_auto_mode.setChecked(True)
    seen = {}

    def _edit_annotation(_parent, _config, annotation, **_kwargs):
        seen["bbox"], seen["source"] = annotation.bbox, annotation.source.value
        return {"class_id": "1", "bbox": (0.5, 0.5, 0.2, 0.2), "attributes": {"role": "cyclist"}}

    monkeypatch.setattr(LabelEditDialog, "edit_annotation", staticmethod(_edit_annotation))
    assert _right_click(viewer, monkeypatch, 0.5, 0.5, "Edit label")

    assert seen == {"bbox": pytest.approx((0.5, 0.5, 0.2, 0.4)), "source": "reviewed"}
    assert _on_disk(viewer, "b1") == [("1", (0.5, 0.5, 0.2, 0.2), "reviewed", "cyclist")]
    data = yaml.safe_load(_label_file(viewer, "b1").read_text(encoding="utf-8"))
    assert data["annotations"][0]["provenance"]["suggestion"]["review"] == "edited"
    assert viewer.label_service.pending("b1", CHANNEL) == []


def test_auto_mode_does_not_detect_again_an_image_whose_suggestions_were_all_reviewed(viewer):
    calls = []
    detector = _FakeDetector([PERSON])
    detector.detect = lambda image, confidence_threshold=None: calls.append(image) or [PERSON]
    viewer.label_service.set_detector(detector, ClassMapper(model_to_schema={1: 1, 2: 2}))
    _write_suggestion(viewer, "b1", (0.3, 0.3, 0.2, 0.2), status="rejected")

    viewer.ui.action_label_auto_mode.setChecked(True)

    assert calls == []  # detecting again would drop what was reviewed
    assert viewer.label_service.has_suggestions("b1", CHANNEL)
    assert _overlay_boxes(viewer, "b1") == []


def test_a_covered_suggestion_can_only_be_rejected(viewer, monkeypatch):
    viewer.label_service.add_manual("b1", CHANNEL, "1", (0.5, 0.5, 0.2, 0.4), {})
    viewer.label_service.set_detector(_FakeDetector([PERSON]), ClassMapper(model_to_schema={1: 1, 2: 2}))
    viewer.ui.action_label_auto_mode.setChecked(True)
    assert viewer.label_service.pending("b1", CHANNEL, include_covered=True)[0].status.value == "covered"
    viewer.label_service.show_covered = True  # the debug toggle
    texts = []

    def _exec(menu, *_args):
        texts.extend(action.text() for action in _all_actions(menu))
        return None

    monkeypatch.setattr(QMenu, "exec", _exec)
    viewer.vis_view.labelDeleteRequested.emit(0.5, 0.5, QPoint(0, 0))

    assert not any(text.startswith("✓ Accept label") for text in texts)
    assert any(text.startswith("✗ Reject label") for text in texts)
    assert [text for text in texts if text.startswith("Edit label")] == ["Edit label  (1 overlapping)"]


def test_accepting_a_suggestion_of_an_unknown_run_is_reported(viewer, monkeypatch):
    warnings = _record_warnings(monkeypatch)
    _write_suggestion(viewer, "b1", (0.5, 0.5, 0.2, 0.4))  # run r1 is not in the registry
    _manual_mode(viewer)

    # Accept and Edit (which opens the would-be label first): reported, not raised
    assert _right_click(viewer, monkeypatch, 0.5, 0.5, "✓ Accept label")
    assert _right_click(viewer, monkeypatch, 0.5, 0.5, "Edit label")

    assert warnings == ["Damaged suggestion file"] * 2
    assert not _label_file(viewer, "b1").exists()
    assert [s.status.value for s in viewer.label_service.pending("b1", CHANNEL)] == ["pending"]
