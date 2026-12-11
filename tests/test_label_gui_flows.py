"""Labelling in the real ImageViewer (offscreen) with a stereo-aligned view.

The aligned view shows each image inside padding, so display coordinates differ from the
stored (original image) coordinates. Right-click must pick the box the user sees, and drawn
or edited boxes must be stored in image coordinates.

The alignment itself is faked at OverlayOrchestrator._apply_stereo_alignment (a real
AlignmentTransform, no calibration): the 16x16 image is shown in a 32x16 view, shifted
right by 8 px, so display x = stored x / 2 + 0.25 and display y = stored y.

The tests at the end drive the detection flows with a fake detector on two datasets: the
saved model, dataset switches, detector errors and "Run labelling on dataset…" in the
background (its plan dialog, errors, cancel, redraws, and what waits while it runs).
"""
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("PyQt6")

from PyQt6.QtCore import QPoint
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import QApplication, QCheckBox, QInputDialog, QLabel, QMenu, QMessageBox, QRadioButton

import viewer_harness as vh
from backend.services.labels.detection.base import (
    ClassMapper, DetectionModel, DetectionResult, ModelInfo,
)
from backend.services import dataset_lock
from backend.services.collection import DatasetRef
from backend.services.dataset_lock import LockHolder, LockRefusal, LockSkip
from backend.services.labels.autolabel_runner import AutolabelReport, TargetPlan
from backend.services.labels.label_service import LabelService
from backend.services.labels.suggestion_store import SuggestionStore
from backend.services.overlay_orchestrator import OverlayOrchestrator
from backend.utils.stereo_alignment import AlignmentTransform
from config import get_config
from frontend.services.labelling_workflow import AutolabelRunnable
from frontend.widgets.autolabel_dialog import AutolabelDialog
from frontend.widgets.label_model_dialog import LabelModelDialog
from lock_helpers import hold_in_subprocess

CHANNEL = "visible"


def _fake_alignment(_self, lwir, vis, _mode):
    transform = AlignmentTransform(
        vis_matrix=np.array([[1.0, 0.0, 8.0], [0.0, 1.0, 0.0]]),
        lwir_offset=(8, 0),
        lwir_scale=1.0,
        output_size=(32, 16),
        fov_corners_out=np.array([[8, 0], [24, 0], [24, 16], [8, 16]]),
    )
    out_lwir, out_vis = QPixmap(32, 16), QPixmap(32, 16)
    return out_lwir, out_vis, transform


@pytest.fixture
def viewer(tmp_path, monkeypatch):
    """Viewer on one dataset (b1, b2) with the aligned view on."""
    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / get_config().labels_config_filename).write_text(yaml.safe_dump({
        "schema_version": "2.0.0",
        "classes": [{"id": 1, "name": "person"}, {"id": 2, "name": "car"}],
    }), encoding="utf-8")
    ds = vh.make_dataset(ws / "ds", ["b1", "b2"])
    vh.prepare_dataset(ds, {})
    view = vh.open_viewer(monkeypatch, ws)
    view._load_dataset(ds)
    view.labelling_workflow.label_input_mode = CHANNEL
    monkeypatch.setattr(OverlayOrchestrator, "_apply_stereo_alignment", _fake_alignment)
    view.session.loaded_calibration = replace(  # alignment needs an extrinsic
        view.session.loaded_calibration, extrinsic={"rotation": np.eye(3).tolist()})
    view._set_align_mode("full")
    assert view._align_mode == "full"
    assert view.vis_view.get_pixmap_size() == (32, 16)  # the aligned view is shown
    view.ui.action_label_manual_mode.setChecked(True)
    yield view
    vh.close_viewer(view)


# The overlay prefetcher renders neighbours in the background, which replaces the cached
# aligned pair; the mapping of the shown image must not depend on what was rendered last.
NEIGHBOUR = pytest.mark.parametrize("neighbour_rendered", [False, True], ids=["shown", "after_prefetch"])


def _render_neighbour(viewer, neighbour_rendered):
    if neighbour_rendered:
        viewer.overlay_orchestrator.ensure_cached("b2")  # what OverlayPrefetcher does


def _on_disk(viewer, base="b1"):
    """(class_id, bbox) per annotation, as stored on disk."""
    path = Path(viewer.session.dataset_path) / "labels" / CHANNEL / f"{base}.yaml"
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [(a["class_id"], tuple(round(v, 6) for v in a["bbox"])) for a in data["annotations"]]


def _right_click(viewer, monkeypatch, x, y, entry):
    """Right-click at display (x, y) and choose the entry starting with ``entry``; return the menu texts."""
    texts = []

    def _exec(menu, *_args):
        chosen = None
        for action in menu.actions():
            texts.append(action.text())
            if chosen is None and action.text().startswith(entry):
                chosen = action
        return chosen

    monkeypatch.setattr(QMenu, "exec", _exec)
    viewer.vis_view.labelDeleteRequested.emit(x, y, QPoint(0, 0))
    return texts


@NEIGHBOUR
def test_right_click_in_aligned_view_picks_the_box_the_user_sees(viewer, monkeypatch, neighbour_rendered):
    _render_neighbour(viewer, neighbour_rendered)
    svc = viewer.label_service
    svc.add_manual("b1", CHANNEL, "1", (0.25, 0.5, 0.2, 0.2), {})  # shown at x 0.325..0.425
    svc.add_manual("b1", CHANNEL, "2", (0.4, 0.5, 0.1, 0.2), {})   # stored at x 0.35..0.45
    mapping = viewer.overlay_orchestrator.display_mapping("b1", CHANNEL)
    assert mapping.to_display((0.25, 0.5, 0.2, 0.2)) == pytest.approx((0.375, 0.5, 0.1, 0.2))

    # Display x 0.375 is inside the shown box of "seen" and inside the STORED box of "hidden"
    _right_click(viewer, monkeypatch, 0.375, 0.5, "Delete label")

    assert _on_disk(viewer) == [("2", (0.4, 0.5, 0.1, 0.2))]


@NEIGHBOUR
def test_box_drawn_in_aligned_view_is_stored_in_image_coordinates(viewer, monkeypatch, neighbour_rendered):
    _render_neighbour(viewer, neighbour_rendered)
    from frontend.widgets.label_edit_dialog import LabelEditDialog
    seen = {}

    def _new_annotation(_parent, _config, bbox, **kwargs):
        seen["bbox"], seen["edge_check"] = bbox, kwargs["edge_check"]
        return {"bbox": bbox, "class_id": "1", "attributes": {}}

    monkeypatch.setattr(LabelEditDialog, "new_annotation", staticmethod(_new_annotation))
    viewer.vis_view.labelBoxDefined.emit(0.3, 0.4, 0.4, 0.6)

    assert seen["bbox"] == pytest.approx((0.35, 0.5, 0.1, 0.2))  # the dialog edits what is shown
    assert _on_disk(viewer) == [("1", (0.2, 0.5, 0.2, 0.2))]
    # The truncation hint tests the image edge: display x 0.26 is image x 0.02, at the edge
    assert seen["edge_check"]((0.28, 0.5, 0.04, 0.2))
    assert not seen["edge_check"]((0.5, 0.5, 0.1, 0.2))


def test_box_drawn_on_the_padding_is_not_saved(viewer, monkeypatch):
    from frontend.widgets.label_edit_dialog import LabelEditDialog
    monkeypatch.setattr(
        LabelEditDialog, "new_annotation",
        staticmethod(lambda _p, _c, bbox, **_k: {"bbox": bbox, "class_id": "1", "attributes": {}}),
    )
    viewer.vis_view.labelBoxDefined.emit(0.02, 0.4, 0.2, 0.6)  # left padding only
    assert _on_disk(viewer) == []


@NEIGHBOUR
def test_edit_in_aligned_view_shows_and_stores_the_right_coordinates(viewer, monkeypatch, neighbour_rendered):
    _render_neighbour(viewer, neighbour_rendered)
    from frontend.widgets.label_edit_dialog import LabelEditDialog
    viewer.label_service.add_manual("b1", CHANNEL, "1", (0.25, 0.5, 0.2, 0.2), {})
    seen = {}

    def _edit_annotation(_parent, _config, annotation, **_kwargs):
        seen["bbox"] = annotation.bbox
        return {"class_id": "1", "bbox": (0.5, 0.5, 0.1, 0.2), "attributes": {}}

    monkeypatch.setattr(LabelEditDialog, "edit_annotation", staticmethod(_edit_annotation))
    _right_click(viewer, monkeypatch, 0.375, 0.5, "Edit label")

    assert seen["bbox"] == pytest.approx((0.375, 0.5, 0.1, 0.2))
    assert _on_disk(viewer) == [("1", (0.5, 0.5, 0.2, 0.2))]


@pytest.mark.parametrize("kind", ["suggestion", "label"])
@pytest.mark.parametrize("move_corner", [False, True], ids=["attributes_only", "corner_moved"])
def test_saving_only_new_attributes_keeps_the_exact_box(viewer, monkeypatch, move_corner, kind):
    """The dialog's corners are whole display pixels: rebuilding the box from them would move
    it, so the box changes only when a corner does, for a suggestion (accept_edited) and for
    an existing label (edit) alike."""
    from PyQt6.QtWidgets import QDialog
    from backend.services.labels.label_service import LabelRef
    from common.provenance import ORIGIN_GUI
    from frontend.widgets.label_edit_dialog import LabelEditDialog
    svc = viewer.label_service
    if kind == "suggestion":
        _set_detector(viewer, _FakeDetector())
        svc.suggest_once("b1", CHANNEL, origin=ORIGIN_GUI)
        [item] = svc.pending("b1", CHANNEL)
        ref = LabelRef("suggestion", item.suggestion_id, item)
    else:
        # A box no whole display pixel can give back
        label_id = svc.add_manual("b1", CHANNEL, "1", (0.4137, 0.5291, 0.2173, 0.3319), {})
        [item] = svc.annotations("b1", CHANNEL)
        ref = LabelRef("label", label_id, item)

    def _exec(dialog):
        dialog._advanced_text.setPlainText("note: checked")
        if move_corner:
            dialog._p1_x_spin.setValue(dialog._p1_x_spin.value() - 2)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(LabelEditDialog, "exec", _exec)
    before = tuple(item.bbox)
    viewer.labelling_workflow._edit_item("b1", CHANNEL, ref)

    [label] = svc.annotations("b1", CHANNEL)
    assert label.attributes == {"note": "checked"}
    if move_corner:
        assert label.bbox[0] < before[0] and label.bbox[2] > before[2]
    else:
        assert tuple(label.bbox) == before


def test_mapping_is_recomputed_when_the_aligned_pair_was_never_kept(viewer):
    orch = viewer.overlay_orchestrator
    orch._drop_aligned()  # nothing remembered (e.g. evicted); the mapping still aligns
    mapping = orch.display_mapping("b1", CHANNEL)
    assert mapping.alignment is not None
    assert mapping.to_display((0.25, 0.5, 0.2, 0.2)) == pytest.approx((0.375, 0.5, 0.1, 0.2))


# --- detection flows -------------------------------------------------------------------

PERSON = DetectionResult(class_id=1, class_name="person", bbox=(0.5, 0.5, 0.2, 0.4), confidence=0.9)


class _FakeDetector(DetectionModel):
    """Returns one person per image (no model, no GPU); ``on_detect`` runs before each call."""

    def __init__(self, on_detect=None):
        self.calls = 0
        self.on_detect = on_detect

    def detect(self, image, confidence_threshold=None):
        self.calls += 1
        if self.on_detect:
            self.on_detect(self.calls)
        return [PERSON]

    def get_model_info(self):
        return ModelInfo(name="fake", version="0", source="test", confidence_threshold=0.3, key="fake")

    @property
    def supported_class_ids(self):
        return [1, 2]

    @property
    def class_names(self):
        return {1: "person", 2: "car"}


def _set_detector(viewer, detector):
    viewer.label_service.set_detector(detector, ClassMapper(model_to_schema={1: 1, 2: 2}))


def _no_picker(monkeypatch, picked):
    """Record each opening of the model picker and cancel it."""
    def _ask(*_args, **_kwargs):
        picked.append(True)
        return None
    monkeypatch.setattr(LabelModelDialog, "ask", staticmethod(_ask))


def _status(viewer):
    return viewer.statusBar().currentMessage()


@pytest.fixture
def two_datasets(tmp_path, monkeypatch):
    """Viewer on dataset dsA (a1, a2) of a workspace that also holds dsB (c1, c2); no detector."""
    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / get_config().labels_config_filename).write_text(yaml.safe_dump({
        "schema_version": "2.0.0",
        "classes": [{"id": 1, "name": "person"}, {"id": 2, "name": "car"}],
    }), encoding="utf-8")
    ds_a = vh.make_dataset(ws / "dsA", ["a1", "a2"])
    ds_b = vh.make_dataset(ws / "dsB", ["c1", "c2"])
    vh.prepare_dataset(ds_a, {})
    vh.prepare_dataset(ds_b, {})
    view = vh.open_viewer(monkeypatch, ws)
    view._load_dataset(ds_a)
    view.labelling_workflow.label_input_mode = CHANNEL
    view.labelling_workflow.label_model_path = None  # nothing saved unless a test says so
    yield view, ds_a, ds_b
    vh.close_viewer(view)


def test_detector_error_during_navigation_does_not_escape_load_current(two_datasets):
    viewer, _ds_a, _ds_b = two_datasets

    def _fail(_call):
        raise RuntimeError("CUDA out of memory")

    _set_detector(viewer, _FakeDetector(on_detect=_fail))
    viewer.ui.action_label_auto_mode.setChecked(True)
    viewer.current_index = 1
    viewer.load_current()  # must not raise

    assert viewer.labelling_workflow.auto_label_active  # auto mode stays on: the next image may work
    assert "Auto-detection failed" in _status(viewer) and "CUDA out of memory" in _status(viewer)
    assert viewer.label_service.annotations("a2", CHANNEL) == []


def test_detector_error_on_label_current_is_reported(two_datasets):
    viewer, _ds_a, _ds_b = two_datasets

    def _fail(_call):
        raise RuntimeError("model crashed")

    _set_detector(viewer, _FakeDetector(on_detect=_fail))
    viewer.labelling_workflow.handle_label_current()  # must not raise

    assert "Detection failed" in _status(viewer) and "model crashed" in _status(viewer)


def test_cleared_labels_stay_cleared_after_switching_dataset_and_back(two_datasets):
    viewer, ds_a, ds_b = two_datasets
    viewer.label_service.add_manual("a1", CHANNEL, "1", (0.5, 0.5, 0.2, 0.2), {})
    assert viewer._current_base() == "a1"

    viewer.labelling_workflow.handle_clear_labels_current()
    viewer._load_dataset(ds_b)
    viewer._load_dataset(ds_a)

    assert viewer.label_service.annotations("a1", CHANNEL) == []
    assert not (ds_a / "labels" / CHANNEL / "a1.yaml").exists()


def test_auto_mode_works_after_a_dataset_switch(two_datasets, monkeypatch):
    viewer, _ds_a, ds_b = two_datasets
    picked = []
    _no_picker(monkeypatch, picked)
    _set_detector(viewer, _FakeDetector())
    viewer.ui.action_label_auto_mode.setChecked(True)
    assert viewer.label_service.pending("a1", CHANNEL)

    viewer._load_dataset(ds_b)

    assert viewer.labelling_workflow.auto_label_active and viewer.ui.action_label_auto_mode.isChecked()
    assert viewer._current_base() == "c1"
    assert viewer.label_service.pending("c1", CHANNEL)  # detection ran on the new dataset
    assert picked == []


def test_auto_mode_loads_the_saved_model_without_the_picker(two_datasets, monkeypatch):
    viewer, _ds_a, _ds_b = two_datasets
    picked, loaded = [], []
    _no_picker(monkeypatch, picked)

    def _load_detector(service, model_key, *, file_path=None, confidence_threshold=None):
        loaded.append((model_key, file_path))
        service.set_detector(_FakeDetector(), ClassMapper(model_to_schema={1: 1, 2: 2}))

    monkeypatch.setattr(LabelService, "load_detector", _load_detector)
    viewer.labelling_workflow.label_model_path = "yolo26s"
    viewer.ui.action_label_auto_mode.setChecked(True)

    assert loaded == [("yolo26s", None)]
    assert picked == []
    assert viewer.labelling_workflow.auto_label_active
    assert viewer.label_service.pending("a1", CHANNEL)


def test_saved_weights_file_is_loaded_with_the_model_that_takes_one(two_datasets, monkeypatch, tmp_path):
    viewer, _ds_a, _ds_b = two_datasets
    picked, loaded = [], []
    _no_picker(monkeypatch, picked)
    weights = tmp_path / "custom.pt"
    weights.write_bytes(b"")

    def _load_detector(service, model_key, *, file_path=None, confidence_threshold=None):
        loaded.append((model_key, file_path))
        service.set_detector(_FakeDetector(), ClassMapper(model_to_schema={1: 1, 2: 2}))

    monkeypatch.setattr(LabelService, "load_detector", _load_detector)
    viewer.labelling_workflow.label_model_path = str(weights)
    viewer.labelling_workflow.handle_label_current()

    assert loaded == [("yolo-custom", str(weights))]
    assert picked == []


def test_the_model_dialog_sets_the_detector_and_the_attribute_model(two_datasets, monkeypatch):
    from backend.services.labels.detection.detector_factory import list_available_models

    viewer, _ds_a, _ds_b = two_datasets
    workflow = viewer.labelling_workflow
    spec = next(s for s in list_available_models() if s.key == "yolo26s")
    answers = [(spec, False), (spec, True)]
    monkeypatch.setattr(LabelModelDialog, "ask", staticmethod(lambda *_args, **_kwargs: answers.pop(0)))
    monkeypatch.setattr(LabelService, "load_detector", lambda service, key, **_kwargs: service.set_detector(
        _FakeDetector(), ClassMapper(model_to_schema={1: 1, 2: 2})))

    workflow.handle_configure_label_model()  # detector only
    assert viewer.label_service.attribute_model is None
    assert viewer.session.cache_service.get_preferences()["label_attributes"] is False

    workflow.handle_configure_label_model()  # detector + attributes (recommended)
    assert viewer.label_service.attribute_model.key == "siglip2-so400m"
    assert not viewer.label_service.attribute_model.is_loaded  # loaded by a run that needs it
    prefs = viewer.session.cache_service.get_preferences()
    assert (prefs["label_model"], prefs["label_attributes"]) == ("yolo26s", True)


def test_without_a_usable_gpu_the_person_decides_before_any_model_loads(two_datasets, monkeypatch):
    from common import compute_device

    viewer, _ds_a, _ds_b = two_datasets
    workflow = viewer.labelling_workflow
    picked, loaded, warned = [], [], []
    _no_picker(monkeypatch, picked)
    monkeypatch.setattr(compute_device, "check_compute_device", lambda: compute_device.DeviceCheck(
        cuda=False, nvidia_gpu=True, reason="nvidia-smi: Driver/library version mismatch"))
    monkeypatch.setattr(LabelService, "load_detector", lambda service, key, **_kwargs: loaded.append(key) or
                        service.set_detector(_FakeDetector(), ClassMapper(model_to_schema={1: 1, 2: 2})))
    answers = [QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes]

    def _warning(_parent, _title, text, *_args):
        warned.append(text)
        return answers.pop(0)

    monkeypatch.setattr(QMessageBox, "warning", staticmethod(_warning))
    workflow.label_model_path = "yolo26s"

    workflow.handle_label_current()  # declined: nothing loads, no picker
    assert (loaded, picked) == ([], [])
    assert "version mismatch" in warned[0] and "Go on with the models on the CPU?" in warned[0]
    workflow.handle_label_current()  # accepted: the saved model loads
    workflow.handle_label_current()  # asked once per session
    assert loaded == ["yolo26s"] and len(warned) == 2


def test_picker_opens_when_the_saved_model_fails_and_auto_mode_stays_off(two_datasets, monkeypatch):
    viewer, _ds_a, _ds_b = two_datasets
    picked = []
    _no_picker(monkeypatch, picked)

    def _load_detector(*_args, **_kwargs):
        raise OSError("weights not downloaded")

    monkeypatch.setattr(LabelService, "load_detector", _load_detector)
    viewer.labelling_workflow.label_model_path = "gdino-base"
    viewer.ui.action_label_auto_mode.setChecked(True)

    assert picked == [True]
    assert not viewer.labelling_workflow.auto_label_active
    assert not viewer.ui.action_label_auto_mode.isChecked()


def test_auto_mode_is_turned_off_when_no_detector_can_be_loaded_after_a_switch(two_datasets, monkeypatch):
    viewer, _ds_a, ds_b = two_datasets
    picked = []
    _no_picker(monkeypatch, picked)
    _set_detector(viewer, _FakeDetector())
    viewer.ui.action_label_auto_mode.setChecked(True)
    viewer.label_service.unload_detector()  # e.g. the model was released
    shown = []
    viewer.labelling_workflow.statusMessage.connect(lambda msg, *_args: shown.append(msg))

    viewer._load_dataset(ds_b)

    assert picked == [True]  # nothing saved: the picker was offered once, and cancelled
    assert not viewer.labelling_workflow.auto_label_active
    assert not viewer.ui.action_label_auto_mode.isChecked()
    assert any(msg.startswith("Auto label mode off") for msg in shown)


def _answer_autolabel_dialog(monkeypatch, scope="all"):
    """Answer the "Run labelling on dataset" dialog with *scope*; return the plans it showed."""
    shown = []

    def _ask(_parent, plans, _channel, _model_name, _root=None):
        shown.append(plans)
        return scope, False

    monkeypatch.setattr(AutolabelDialog, "ask", staticmethod(_ask))
    return shown


def _run_label_dataset(viewer):
    """Start "Run labelling on dataset…" and wait until its end is handled."""
    viewer.labelling_workflow.handle_label_dataset()
    vh.wait_until(lambda: not viewer.labelling_workflow.busy)


def _pump_until(condition, timeout=10.0):
    """Deliver queued signals until *condition* holds, while a worker still runs (vh.wait_until
    waits for the pool to be done)."""
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.005)
    assert condition(), "timed out"


def _gated_detector(blocked_call):
    """A detector whose *blocked_call*-th detection sets started and waits for gate."""
    gate, started = threading.Event(), threading.Event()

    def _block(call):
        if call == blocked_call:
            started.set()
            assert gate.wait(10), "the test never released the detector"

    return _FakeDetector(on_detect=_block), gate, started


def test_label_dataset_runs_in_the_background_on_the_scope_the_dialog_gives(two_datasets, monkeypatch):
    viewer, ds_a, _ds_b = two_datasets
    _set_detector(viewer, _FakeDetector())
    viewer.label_service.add_manual("a2", CHANNEL, "2", (0.2, 0.2, 0.1, 0.1), {})
    shown = _answer_autolabel_dialog(monkeypatch, scope="missing")

    _run_label_dataset(viewer)

    [[plan]] = shown
    assert (plan.total, plan.with_suggestions, plan.labelled) == (2, 0, 1)
    assert SuggestionStore(ds_a).bases() == ["a1", "a2"]
    [run] = SuggestionStore(ds_a).runs().values()
    assert (run.origin, run.scope, run.images, run.cancelled) == ("gui", "missing", 2, False)
    assert "Labelling finished for channel visible: 2 image(s) detected" in _status(viewer)
    assert viewer.cancel_controller.active_task() is None
    assert not viewer.progress_tracker.is_busy(get_config().progress_task_label_dataset)


def test_the_dialog_offers_each_scope_with_its_images_and_lists_datasets_in_use(two_datasets):
    viewer, _ds_a, _ds_b = two_datasets
    holder = LockHolder(kind="cli", tool="autolabel_cli", pid=42, host="lab", user="ana", app_version="0")
    plans = [
        TargetPlan(DatasetRef("a", Path("col/a"), None), total=4, to_process=[], with_suggestions=4,
                   outdated=1, labelled=2),
        TargetPlan(DatasetRef("b", Path("col/b"), None), total=9, to_process=[], with_suggestions=0,
                   outdated=0, labelled=0, locked_out=LockSkip(LockRefusal.IN_USE, holder=holder)),
        TargetPlan(DatasetRef("c", Path("col/c"), None), total=5, to_process=[], with_suggestions=0,
                   outdated=0, labelled=0, locked_out=LockSkip(LockRefusal.FOREIGN, holder=holder)),
    ]

    dialog = AutolabelDialog(viewer, plans, CHANNEL, "fake", Path("col"))

    text = dialog.findChild(QLabel).text()
    assert "Images: 4" in text and "With suggestions: 4 (1 from another model" in text
    # b and c are skipped (not counted), each with the wording of its lock state
    assert "b: in use by another program (autolabel_cli (cli) pid 42" in text
    assert "c: marked as open on another computer (autolabel_cli (cli) pid 42" in text
    scopes = {button.text().split(" (")[0]: button for button in dialog.findChildren(QRadioButton)}
    assert not scopes["Images without suggestions"].isEnabled()  # every image of a has some
    assert scopes["Images with suggestions from another model or schema"].isChecked()
    dialog.findChild(QCheckBox).setChecked(True)
    assert dialog.choice() == ("outdated", True)
    dialog.deleteLater()


def test_cancelling_the_dialog_runs_nothing(two_datasets, monkeypatch):
    viewer, ds_a, _ds_b = two_datasets
    detector = _FakeDetector()
    _set_detector(viewer, detector)
    monkeypatch.setattr(AutolabelDialog, "ask", staticmethod(lambda *_args: None))

    viewer.labelling_workflow.handle_label_dataset()

    assert not viewer.labelling_workflow.busy
    assert detector.calls == 0
    assert not (ds_a / "labels").exists()


def test_label_dataset_goes_on_after_a_failing_image_and_reports_it(two_datasets, monkeypatch):
    viewer, _ds_a, _ds_b = two_datasets

    def _fail_first(call):
        if call == 1:
            raise RuntimeError("bad image")

    _set_detector(viewer, _FakeDetector(on_detect=_fail_first))
    _answer_autolabel_dialog(monkeypatch)
    _run_label_dataset(viewer)

    assert not viewer.label_service.pending("a1", CHANNEL)
    assert viewer.label_service.pending("a2", CHANNEL)
    assert "failed on 1 image(s)" in _status(viewer)


class _UnloadableDetector(_FakeDetector):
    """A detector whose weights cannot be loaded (e.g. the GPU is busy training)."""

    def load(self):
        raise RuntimeError("CUDA out of memory")


def test_label_dataset_reports_a_model_that_cannot_load(two_datasets, monkeypatch):
    viewer, _ds_a, _ds_b = two_datasets
    detector = _UnloadableDetector()
    _set_detector(viewer, detector)
    _answer_autolabel_dialog(monkeypatch)

    _run_label_dataset(viewer)  # must not raise

    assert "Labelling of channel visible failed" in _status(viewer)
    assert "CUDA out of memory" in _status(viewer)
    assert detector.calls == 0
    assert not viewer.label_service.pending("a1", CHANNEL)
    assert viewer.cancel_controller.active_task() is None


def test_the_cancel_button_stops_label_dataset_before_the_next_image(two_datasets, monkeypatch):
    viewer, ds_a, _ds_b = two_datasets
    detector, gate, started = _gated_detector(blocked_call=1)
    _set_detector(viewer, detector)
    _answer_autolabel_dialog(monkeypatch)
    viewer.labelling_workflow.handle_label_dataset()
    assert started.wait(10)
    assert viewer.cancel_controller.active_task() == get_config().progress_task_label_dataset

    viewer._handle_cancel_action()  # the progress panel's cancel button
    gate.set()
    vh.wait_until(lambda: not viewer.labelling_workflow.busy)

    assert detector.calls == 1
    assert SuggestionStore(ds_a).bases() == ["a1"]  # the image being detected is kept
    [run] = SuggestionStore(ds_a).runs().values()
    assert (run.images, run.cancelled) == (1, True)
    assert "Labelling cancelled for channel visible: 1 image(s) detected" in _status(viewer)
    assert viewer.cancel_controller.active_task() is None


def test_each_image_is_redrawn_as_its_suggestions_are_written(two_datasets, monkeypatch):
    viewer, _ds_a, _ds_b = two_datasets
    workflow = viewer.labelling_workflow
    detector, gate, started = _gated_detector(blocked_call=2)  # a1 is done, a2 waits
    _set_detector(viewer, detector)
    _answer_autolabel_dialog(monkeypatch)
    assert viewer._current_base() == "a1"
    invalidated, reloads = [], []
    monkeypatch.setattr(workflow, "_invalidate_overlay_cache", lambda *base: invalidated.append(base))
    monkeypatch.setattr(workflow, "_load_current", lambda: reloads.append(True))

    workflow.handle_label_dataset()
    assert started.wait(10)
    _pump_until(lambda: ("a1",) in invalidated)

    assert reloads == [True]  # a1 is the image shown: reloaded while the run goes on
    gate.set()
    vh.wait_until(lambda: not workflow.busy)
    assert ("a2",) in invalidated
    assert len(reloads) == 2  # a2 is not shown: only the end of the run reloads again


def test_navigation_detection_and_a_second_batch_wait_while_label_dataset_runs(two_datasets, monkeypatch):
    viewer, _ds_a, _ds_b = two_datasets
    workflow = viewer.labelling_workflow
    detector, gate, started = _gated_detector(blocked_call=1)
    _set_detector(viewer, detector)
    _answer_autolabel_dialog(monkeypatch)
    workflow.auto_label_active = True  # as if auto mode were on (no detection on enabling)
    workflow.handle_label_dataset()
    assert started.wait(10)

    # Neither auto mode, "Label current", a second batch nor a model change touch the
    # detector the run is using
    viewer.current_index = 1
    viewer.load_current()
    workflow.handle_label_current()
    assert _status(viewer).startswith("Detecting on the current image waits until the labelling")
    workflow.handle_label_dataset()
    assert _status(viewer) == "Labelling of the dataset is already running."
    workflow.handle_configure_label_model()
    assert _status(viewer).startswith("Changing the detection model waits")
    assert detector.calls == 1

    gate.set()
    vh.wait_until(lambda: not workflow.busy)
    assert detector.calls == 2
    assert viewer.label_service.pending("a1", CHANNEL)
    assert viewer.label_service.pending("a2", CHANNEL)


def test_switching_datasets_stops_label_dataset_first(two_datasets, monkeypatch):
    viewer, ds_a, ds_b = two_datasets
    detector, gate, started = _gated_detector(blocked_call=1)
    _set_detector(viewer, detector)
    _answer_autolabel_dialog(monkeypatch)
    viewer.labelling_workflow.handle_label_dataset()
    assert started.wait(10)
    release = threading.Timer(0.2, gate.set)  # the switch waits for the image being detected
    release.start()

    viewer._load_dataset(ds_b)
    vh.wait_until(lambda: not viewer.labelling_workflow.busy)

    assert Path(viewer.session.dataset_path) == ds_b
    assert detector.calls == 1
    assert SuggestionStore(ds_a).bases() == ["a1"]
    [run] = SuggestionStore(ds_a).runs().values()
    assert run.cancelled


def test_label_dataset_waits_for_a_detection_on_the_current_image(two_datasets, monkeypatch):
    # "Label current" processes events before it detects: a "Run labelling on dataset…"
    # handled there must not start a worker on the detector the UI thread is about to use
    viewer, ds_a, _ds_b = two_datasets
    workflow = viewer.labelling_workflow
    messages = []
    workflow.statusMessage.connect(lambda text, _ms: messages.append(text))
    started_inside = []

    def _start_batch(call):
        if call == 1:
            workflow.handle_label_dataset()
            started_inside.append(workflow._batch is not None)

    _set_detector(viewer, _FakeDetector(on_detect=_start_batch))
    _answer_autolabel_dialog(monkeypatch)
    workflow.handle_label_current()

    assert started_inside == [False]
    assert any(m.startswith("Run labelling on dataset waits until the detection") for m in messages)
    assert not workflow.busy
    assert len(SuggestionStore(ds_a).runs()) == 1  # only "Label current"'s own run


def _replace_suggestions(viewer, base):
    """Detect on *base* again (scope all): its pending suggestions get new ids."""
    viewer.labelling_workflow._suggest_in_own_run(base, CHANNEL)


@pytest.mark.parametrize("action", ["accept", "edit", "reject"])
def test_acting_on_a_suggestion_the_run_replaced_redraws_instead_of_failing(two_datasets, monkeypatch, action):
    # A menu or the edit dialog (nested event loops) may stay open on the current image while
    # the background run rewrites its suggestions
    from frontend.widgets.label_edit_dialog import LabelEditDialog
    viewer, _ds_a, _ds_b = two_datasets
    workflow = viewer.labelling_workflow
    _set_detector(viewer, _FakeDetector())
    workflow.handle_label_current()
    [old] = viewer.label_service.pending("a1", CHANNEL)
    ref = next(r for r in viewer.label_service.items_at("a1", CHANNEL, 0.5, 0.5) if r.kind == "suggestion")

    if action == "edit":
        def _edit_annotation(_parent, _config, annotation, **_kwargs):
            _replace_suggestions(viewer, "a1")  # while the dialog is open
            return {"class_id": "1", "bbox": None, "attributes": {}}
        monkeypatch.setattr(LabelEditDialog, "edit_annotation", staticmethod(_edit_annotation))
        workflow._edit_item("a1", CHANNEL, ref)
    else:
        _replace_suggestions(viewer, "a1")
        handler = workflow._accept_suggestion if action == "accept" else workflow._reject_suggestion
        handler("a1", CHANNEL, ref)  # must not raise

    assert "replaced by a newer detection" in _status(viewer)
    assert viewer.label_service.annotations("a1", CHANNEL) == []
    [new] = viewer.label_service.pending("a1", CHANNEL)
    assert new.suggestion_id != old.suggestion_id  # the new suggestion is left to review


def test_label_dataset_refuses_a_schema_file_changed_since_it_was_loaded(two_datasets, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox
    viewer, ds_a, _ds_b = two_datasets
    detector = _FakeDetector()
    _set_detector(viewer, detector)
    shown = _answer_autolabel_dialog(monkeypatch)
    told = []
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *args: told.append(args[2])))
    source = viewer.label_service.config.source_path
    source.write_text(source.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")

    viewer.labelling_workflow.handle_label_dataset()

    assert shown == [] and detector.calls == 0
    assert not viewer.labelling_workflow.busy
    assert told and "changed since it was loaded" in told[0]


def test_a_delete_or_restore_keeps_the_cancel_of_label_dataset(two_datasets, monkeypatch):
    viewer, ds_a, _ds_b = two_datasets
    detector, gate, started = _gated_detector(blocked_call=1)
    _set_detector(viewer, detector)
    _answer_autolabel_dialog(monkeypatch)
    viewer.labelling_workflow.handle_label_dataset()
    assert started.wait(10)

    viewer._bump_signature_epoch()  # what a delete or restore does
    assert viewer.cancel_controller.active_task() == get_config().progress_task_label_dataset
    viewer._handle_cancel_action()
    gate.set()
    vh.wait_until(lambda: not viewer.labelling_workflow.busy)

    assert detector.calls == 1
    [run] = SuggestionStore(ds_a).runs().values()
    assert run.cancelled


def test_stopping_a_run_the_pool_has_not_started_does_not_wait(two_datasets, monkeypatch):
    viewer, ds_a, _ds_b = two_datasets
    workflow = viewer.labelling_workflow
    detector = _FakeDetector()
    _set_detector(viewer, detector)
    _answer_autolabel_dialog(monkeypatch)

    class _BusyPool:  # every slot taken: a run is queued, not started
        queued = []

        def start(self, runnable):
            self.queued.append(runnable)

        def tryTake(self, runnable):
            return runnable in self.queued

    monkeypatch.setattr(workflow, "_thread_pool", _BusyPool())
    workflow.handle_label_dataset()
    assert workflow.busy

    workflow._stop_batch()  # would block forever waiting for a run that never started
    _pump_until(lambda: not workflow.busy)

    assert detector.calls == 0
    assert viewer.cancel_controller.active_task() is None
    assert not (ds_a / "labels").exists()


def _run_returned_before_its_finished_is_handled(viewer, monkeypatch):
    """Start a run and let the worker return, with its queued finished not handled yet."""
    workflow = viewer.labelling_workflow
    _set_detector(viewer, _FakeDetector())
    _answer_autolabel_dialog(monkeypatch)
    workflow.handle_label_dataset()
    runnable = workflow._batch
    runnable.wait()  # the worker returned...
    viewer.thread_pool.waitForDone()  # ...and the pool is done with it (no event processed)
    assert workflow._batch is runnable
    return runnable


def test_switching_datasets_after_the_run_returned_opens_labels_of_the_new_dataset(two_datasets, monkeypatch):
    viewer, ds_a, ds_b = two_datasets
    _run_returned_before_its_finished_is_handled(viewer, monkeypatch)

    viewer._load_dataset(ds_b)  # must not raise (stopping the run takes it back from the pool)
    vh.wait_until(lambda: not viewer.labelling_workflow.busy)

    assert Path(viewer.session.dataset_path) == ds_b
    viewer.label_service.add_manual("c1", CHANNEL, "1", (0.2, 0.2, 0.1, 0.1), {})
    assert (ds_b / "labels" / CHANNEL / "c1.yaml").exists()
    assert not (ds_a / "labels" / CHANNEL / "c1.yaml").exists()


def test_closing_after_the_run_returned_neither_raises_nor_redraws(two_datasets, monkeypatch):
    viewer, _ds_a, _ds_b = two_datasets
    workflow = viewer.labelling_workflow
    _run_returned_before_its_finished_is_handled(viewer, monkeypatch)
    redrawn = []
    monkeypatch.setattr(workflow, "_load_current", lambda: redrawn.append(True))

    workflow.shutdown()  # what closing the window does; must not raise
    _pump_until(lambda: not workflow.busy)

    assert redrawn == []  # a finished delivered while the window closes starts no work
    assert viewer.cancel_controller.active_task() is None


def test_label_dataset_refuses_a_schema_not_loaded_from_a_file(two_datasets, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox
    viewer, _ds_a, _ds_b = two_datasets
    detector = _FakeDetector()
    _set_detector(viewer, detector)
    shown = _answer_autolabel_dialog(monkeypatch)
    told = []
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *args: told.append(args[2])))
    monkeypatch.setattr(viewer.label_service, "_config", replace(viewer.label_service.config, source_path=None))

    viewer.labelling_workflow.handle_label_dataset()

    assert shown == [] and detector.calls == 0
    assert not viewer.labelling_workflow.busy
    assert told and "Load a label schema first" in told[0]


class _RejectingSchemaDetector(_FakeDetector):
    """Schema-dependent (like Grounding DINO) and rejects every schema it is given."""

    def configure_from_schema(self, config):
        raise ValueError("phrase 'person' is used twice")


def _assert_dataset_opened(viewer, ds):
    assert Path(viewer.session.dataset_path) == ds
    assert viewer._current_base() == "c1"
    assert viewer.ui.btn_next.isEnabled() and viewer.ui.btn_goto.isEnabled()


def test_a_rejected_schema_does_not_stop_opening_the_dataset(two_datasets):
    """dsB's own labels_config.yaml gives one phrase to two classes: the dataset opens, a
    'Label schema' message says why, and labelling keeps the previous schema."""
    viewer, _ds_a, ds_b = two_datasets
    previous = viewer.label_service.config
    (ds_b / get_config().labels_config_filename).write_text(yaml.safe_dump({"classes": [
        {"id": 1, "name": "person", "prompt": ["person"]},
        {"id": 2, "name": "rider", "prompt": ["person on a bike", "person"]},
    ]}), encoding="utf-8")
    viewer.test_messages.clear()

    viewer._load_dataset(ds_b)

    _assert_dataset_opened(viewer, ds_b)
    assert [title for title, _text in viewer.test_messages] == ["Label schema"]
    assert "previous schema" in viewer.test_messages[0][1]
    assert viewer.label_service.config is previous
    assert viewer.label_service.is_ready  # labelling works on dsB with the previous schema


def test_a_detector_that_rejects_the_schema_does_not_stop_opening_the_dataset(two_datasets):
    viewer, _ds_a, ds_b = two_datasets
    previous = viewer.label_service.config
    detector = _RejectingSchemaDetector()
    _set_detector(viewer, detector)
    viewer.test_messages.clear()

    viewer._load_dataset(ds_b)

    _assert_dataset_opened(viewer, ds_b)
    assert [title for title, _text in viewer.test_messages] == ["Label schema"]
    assert viewer.label_service.config is previous
    assert viewer.label_service.has_detector


# --- Clear suggestions, labeller name, outdated warning, covered suggestions ------------

CAR = DetectionResult(class_id=2, class_name="car", bbox=(0.2, 0.2, 0.1, 0.1), confidence=0.8)


class _ListDetector(_FakeDetector):
    """Returns the same detections on every image."""

    def __init__(self, results):
        super().__init__()
        self.results = results

    def detect(self, image, confidence_threshold=None):
        self.calls += 1
        return list(self.results)


@pytest.fixture
def reset_labeller():
    """The labeller name is process-wide: leave it unset for the next tests."""
    from common.provenance import set_labeller
    yield
    set_labeller(None)


def _answer_clear_suggestions(monkeypatch, button, *, forget=False):
    """Answer the "Clear suggestions" box with the button starting with *button*."""
    from PyQt6.QtWidgets import QMessageBox

    def _exec(box):
        box.checkBox().setChecked(forget)
        next(b for b in box.buttons() if b.text().startswith(button)).click()
        return 0

    monkeypatch.setattr(QMessageBox, "exec", _exec)


def _statuses(ds, base):
    """Suggestion statuses of *base*'s label channel, by class, as stored."""
    channel = SuggestionStore(ds).load(base).channels.get(CHANNEL)
    return sorted((s.class_id, s.status.value) for s in channel.suggestions) if channel else []


def test_clear_suggestions_keeps_rejections_unless_asked(two_datasets, monkeypatch):
    viewer, ds_a, _ds_b = two_datasets
    workflow = viewer.labelling_workflow
    _set_detector(viewer, _ListDetector([PERSON, CAR]))
    workflow.handle_label_current()
    car = next(s for s in viewer.label_service.pending("a1", CHANNEL) if s.class_id == "2")
    assert viewer.label_service.reject("a1", CHANNEL, car.suggestion_id)
    runs_before = SuggestionStore(ds_a).runs()

    _answer_clear_suggestions(monkeypatch, "Current image")
    workflow.handle_clear_suggestions()

    assert _statuses(ds_a, "a1") == [("2", "rejected")]  # later runs do not propose it again
    assert "Removed 1 suggestion(s) from a1 (rejected and reclassified ones kept)" in _status(viewer)

    _answer_clear_suggestions(monkeypatch, "Current image", forget=True)
    workflow.handle_clear_suggestions()

    assert _statuses(ds_a, "a1") == []
    assert SuggestionStore(ds_a).bases() == []
    assert SuggestionStore(ds_a).runs().keys() == runs_before.keys()  # the run history stays


def test_clear_suggestions_on_every_image_and_cancel(two_datasets, monkeypatch):
    viewer, ds_a, _ds_b = two_datasets
    workflow = viewer.labelling_workflow
    _set_detector(viewer, _FakeDetector())
    workflow._suggest_in_own_run("a1", CHANNEL)
    workflow._suggest_in_own_run("a2", CHANNEL)
    viewer.label_service.add_manual("a2", CHANNEL, "2", (0.2, 0.2, 0.1, 0.1), {})

    _answer_clear_suggestions(monkeypatch, "Cancel")
    workflow.handle_clear_suggestions()
    assert SuggestionStore(ds_a).bases() == ["a1", "a2"]

    _answer_clear_suggestions(monkeypatch, "Every image of the dataset")
    workflow.handle_clear_suggestions()

    assert SuggestionStore(ds_a).bases() == []
    assert len(viewer.label_service.annotations("a2", CHANNEL)) == 1  # labels are not touched
    assert "Removed 2 suggestion(s) from dsA" in _status(viewer)


def test_clear_suggestions_in_auto_mode_does_not_detect_the_image_again(two_datasets, monkeypatch):
    viewer, ds_a, _ds_b = two_datasets
    detector = _FakeDetector()
    _set_detector(viewer, detector)
    viewer.ui.action_label_auto_mode.setChecked(True)
    assert detector.calls == 1

    _answer_clear_suggestions(monkeypatch, "Current image")
    viewer.labelling_workflow.handle_clear_suggestions()

    assert detector.calls == 1
    assert SuggestionStore(ds_a).bases() == []


def test_auto_mode_turned_on_again_detects_a_cleared_image_and_keeps_its_rejections(two_datasets, monkeypatch):
    viewer, ds_a, _ds_b = two_datasets
    detector = _ListDetector([PERSON, CAR])
    _set_detector(viewer, detector)
    auto_mode = viewer.ui.action_label_auto_mode
    auto_mode.setChecked(True)
    car = next(s for s in viewer.label_service.pending("a1", CHANNEL) if s.class_id == "2")
    assert viewer.label_service.reject("a1", CHANNEL, car.suggestion_id)
    _answer_clear_suggestions(monkeypatch, "Current image")
    viewer.labelling_workflow.handle_clear_suggestions()

    auto_mode.setChecked(False)
    auto_mode.setChecked(True)

    assert detector.calls == 2
    assert _statuses(ds_a, "a1") == [("1", "pending"), ("2", "rejected")]  # the car stays rejected


def test_auto_mode_does_not_detect_again_an_image_whose_suggestions_were_rejected(two_datasets):
    viewer, ds_a, _ds_b = two_datasets
    detector = _FakeDetector()
    _set_detector(viewer, detector)
    auto_mode = viewer.ui.action_label_auto_mode
    auto_mode.setChecked(True)
    [person] = viewer.label_service.pending("a1", CHANNEL)
    assert viewer.label_service.reject("a1", CHANNEL, person.suggestion_id)

    auto_mode.setChecked(False)
    auto_mode.setChecked(True)

    assert detector.calls == 1
    assert _statuses(ds_a, "a1") == [("1", "rejected")]


def test_the_gui_runs_prune_the_runs_nothing_cites(two_datasets, monkeypatch):
    viewer, ds_a, _ds_b = two_datasets
    workflow = viewer.labelling_workflow
    _set_detector(viewer, _FakeDetector())
    auto_mode = viewer.ui.action_label_auto_mode
    auto_mode.setChecked(True)  # a1 detected under auto mode's run (scope missing)
    auto_mode.setChecked(False)
    assert [run.scope for run in SuggestionStore(ds_a).runs().values()] == ["missing"]

    workflow.handle_label_current()  # a1 detected again: auto mode's run is cited no more
    workflow.handle_label_current()  # and the first "all" run neither

    # Not pruned after each "Label current" (a prune reads every file of the dataset)
    assert [run.scope for run in SuggestionStore(ds_a).runs().values()] == ["missing", "all", "all"]
    _answer_clear_suggestions(monkeypatch, "Current image", forget=True)
    workflow.handle_clear_suggestions()
    auto_mode.setChecked(True)  # a1 has no suggestions now: detected under a new run
    assert [run.scope for run in SuggestionStore(ds_a).runs().values()] == ["missing", "all", "all", "missing"]
    auto_mode.setChecked(False)  # pruned when auto mode's run ends
    [(session_run, run)] = SuggestionStore(ds_a).runs().items()
    assert run.scope == "missing" and run.finished is not None
    assert SuggestionStore(ds_a).load("a1").channels[CHANNEL].run == session_run


def test_the_gui_does_not_prune_while_label_dataset_runs(two_datasets, monkeypatch):
    # The batch writes the registry and its suggestion files meanwhile, and prunes at its end
    viewer, _ds_a, _ds_b = two_datasets
    workflow = viewer.labelling_workflow
    detector, gate, started = _gated_detector(blocked_call=2)
    _set_detector(viewer, detector)
    workflow.handle_label_current()  # call 1: a run of its own, to prune later
    pruned = []
    monkeypatch.setattr(viewer.label_service, "prune_runs", lambda: pruned.append(1) or 0)
    _answer_autolabel_dialog(monkeypatch)
    workflow.handle_label_dataset()
    assert started.wait(10)  # call 2: the batch detects

    workflow.end_session_runs()  # e.g. auto mode turned off meanwhile
    assert pruned == []
    gate.set()
    _pump_until(lambda: not workflow.busy)
    workflow.end_session_runs()  # the next end of the GUI's runs prunes
    assert pruned == [1]


def _record_run_writes(viewer, monkeypatch, ds):
    """Record, for each end_run and prune_runs of the label service, whether this process
    still held the lock of *ds* when it wrote the run registry."""
    writes = []
    service = viewer.label_service
    for name in ("end_run", "prune_runs"):
        method = getattr(service, name)

        def _recorded(*args, _method=method, _name=name, **kwargs):
            writes.append((_name, ds.resolve() in dataset_lock.held_paths()))
            return _method(*args, **kwargs)

        monkeypatch.setattr(service, name, _recorded)
    return writes


def test_a_dataset_switch_ends_and_prunes_the_runs_while_the_dataset_is_locked(two_datasets, monkeypatch):
    # Auto mode's run and a "Label current" prune deferred to the switch write the registry
    # of the dataset left: before the switch releases its lock (no other process holds it yet)
    viewer, ds_a, ds_b = two_datasets
    _set_detector(viewer, _FakeDetector())
    viewer.ui.action_label_auto_mode.setChecked(True)  # a1 detected under auto mode's run
    viewer.labelling_workflow.handle_label_current()  # a1 detected again: its prune is deferred
    writes = _record_run_writes(viewer, monkeypatch, ds_a)

    viewer._load_dataset(ds_b)

    assert Path(viewer.session.dataset_path) == ds_b
    assert ds_a.resolve() not in dataset_lock.held_paths()
    assert ("end_run", True) in writes and ("prune_runs", True) in writes
    assert all(locked for name, locked in writes if name == "end_run")
    [(session_run, run)] = SuggestionStore(ds_a).runs().items()  # pruned: the cited run is left
    assert run.scope == "all" and run.finished is not None
    assert SuggestionStore(ds_a).load("a1").channels[CHANNEL].run == session_run


def test_a_cancelled_switch_keeps_the_labelling_of_the_open_dataset(two_datasets, monkeypatch):
    viewer, ds_a, ds_b = two_datasets
    workflow = viewer.labelling_workflow
    detector = _FakeDetector()
    _set_detector(viewer, detector)
    viewer.ui.action_label_auto_mode.setChecked(True)  # a1 detected under auto mode's run
    monkeypatch.setattr(QMessageBox, "exec", lambda _box: QMessageBox.StandardButton.Cancel)

    with hold_in_subprocess([ds_b], tool="autolabel_cli"):
        viewer._load_dataset(ds_b)  # 'Dataset in use' -> Cancel

    assert Path(viewer.session.dataset_path) == ds_a
    assert workflow.auto_label_active and viewer.ui.action_label_auto_mode.isChecked()
    viewer.current_index = 1
    viewer.load_current()  # auto mode goes on, under a new run, on the dataset still open
    assert detector.calls == 2
    assert viewer.label_service.pending("a2", CHANNEL)
    runs = SuggestionStore(ds_a).runs()
    assert SuggestionStore(ds_a).load("a2").channels[CHANNEL].run in runs
    assert len(runs) == 2


def test_label_dataset_reports_each_locked_out_dataset_with_its_reason(two_datasets):
    viewer, ds_a, _ds_b = two_datasets
    workflow = viewer.labelling_workflow
    detector = _FakeDetector()
    _set_detector(viewer, detector)
    holder = LockHolder(kind="gui", tool="viewer", pid=7, host="elsewhere", user="ana", app_version="0")
    runnable = AutolabelRunnable(lambda _reporter: AutolabelReport(), CHANNEL, ds_a)
    report = AutolabelReport(locked_out={
        ds_a / "copied": LockSkip(LockRefusal.FOREIGN, holder=holder),
        ds_a / "read_only": LockSkip(LockRefusal.UNAVAILABLE, detail="Read-only file system"),
        ds_a / "busy": LockSkip(LockRefusal.IN_USE),
    })

    workflow._on_batch_finished(runnable, report)

    status = _status(viewer)
    assert "1 dataset skipped, in use by another program: busy" in status
    assert "1 dataset skipped, marked as open on another computer" in status and "copied" in status
    assert "1 dataset skipped, cannot be locked (read-only or no permission): read_only" in status


def test_labeller_name_is_asked_saved_and_stamped(two_datasets, monkeypatch, reset_labeller):
    from common import provenance
    viewer, ds_a, _ds_b = two_datasets
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *_args, **_kwargs: ("  Ana  ", True)))

    viewer.ui.action_label_labeller_name.trigger()

    assert provenance.labeller() == "Ana"
    assert viewer.session.cache_service.get_preferences()["labeller_name"] == "Ana"
    viewer.label_service.add_manual("a1", CHANNEL, "1", (0.5, 0.5, 0.2, 0.2), {})
    stored = yaml.safe_load((ds_a / "labels" / CHANNEL / "a1.yaml").read_text(encoding="utf-8"))
    assert stored["annotations"][0]["provenance"]["created"]["by"] == "Ana"

    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *_args, **_kwargs: ("", True)))
    viewer.labelling_workflow.handle_set_labeller_name()
    assert provenance.labeller() == provenance.default_author()


def test_saved_labeller_name_and_covered_view_apply_on_start(tmp_path, monkeypatch, reset_labeller):
    from backend.services.dataset_session import DatasetSession
    from common import provenance
    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    DatasetSession(app_cache=True).cache_service.set_preferences(
        labeller_name="Bea", show_covered_suggestions=True)

    viewer = vh.open_viewer(monkeypatch, ws)
    try:
        assert provenance.labeller() == "Bea"
        assert viewer.label_service.show_covered
        assert viewer.ui.action_show_covered_suggestions.isChecked()
    finally:
        vh.close_viewer(viewer)


def test_outdated_warning_appears_after_a_schema_change(two_datasets, monkeypatch, tmp_path):
    from PyQt6.QtWidgets import QFileDialog
    from backend.services.overlays.overlay_workflow import OverlayWorkflow
    from frontend.services.labelling_workflow import OUTDATED_SUGGESTIONS_NOTICE
    viewer, _ds_a, _ds_b = two_datasets
    viewer.view_state.show_labels = True
    _set_detector(viewer, _FakeDetector())
    viewer.labelling_workflow.handle_label_current()
    notices = {}
    original_render = OverlayWorkflow.render

    def _render(self, base, channel, pixmap, **kwargs):
        notices[(base, channel)] = kwargs["label_notice"]
        return original_render(self, base, channel, pixmap, **kwargs)

    monkeypatch.setattr(OverlayWorkflow, "render", _render)
    viewer.load_current()
    assert notices[("a1", CHANNEL)] is None

    schema = tmp_path / "new_schema.yaml"
    schema.write_text(yaml.safe_dump({
        "schema_version": "2.0.0",
        "classes": [{"id": 1, "name": "person"}, {"id": 2, "name": "car"}, {"id": 3, "name": "bicycle"}],
    }), encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *_args, **_kwargs: (str(schema), "")))
    notices.clear()
    viewer.labelling_workflow.handle_configure_label_yaml()

    assert notices[("a1", CHANNEL)] == OUTDATED_SUGGESTIONS_NOTICE
    assert notices[("a1", "lwir")] is None  # no suggestions there
    viewer.view_state.show_overlays = False  # an info text: hidden with the info overlay
    assert notices[("a1", CHANNEL)] is None


def test_covered_suggestions_are_drawn_only_with_the_debug_toggle(two_datasets):
    viewer, _ds_a, _ds_b = two_datasets
    viewer.label_service.add_manual("a1", CHANNEL, "1", PERSON.bbox, {})
    # A car detected on the labelled person is another class: it stays pending
    _set_detector(viewer, _ListDetector([PERSON, replace(CAR, bbox=PERSON.bbox)]))
    viewer.labelling_workflow.handle_label_current()

    def _drawn():
        return sorted((display.split(" ")[0], is_auto) for display, *_box, is_auto
                      in viewer._read_label_boxes("a1", CHANNEL))

    assert not viewer.ui.action_show_covered_suggestions.isChecked()  # off by default
    assert _drawn() == [("1:", False), ("2:", True)]

    viewer.ui.action_show_covered_suggestions.setChecked(True)

    assert viewer.label_service.show_covered
    assert _drawn() == [("1:", False), ("1:", True), ("2:", True)]
    assert viewer.view_state.show_labels  # turned on to show them
    assert viewer.session.cache_service.get_preferences()["show_covered_suggestions"] is True


def test_esc_cancels_the_box_being_drawn(viewer, monkeypatch):
    """Esc cancels the box being drawn in manual label mode (as the shortcut list says): the
    rubber band goes and releasing the mouse then adds no box."""
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest

    viewer.labelling_workflow.handle_manual_label_mode_toggle(True)
    view = viewer.vis_view
    boxes = []  # a finished box would open the label dialog: record it instead
    monkeypatch.setattr(viewer.labelling_workflow, "handle_manual_box_defined", lambda *box: boxes.append(box))
    centre = view.viewport().rect().center()
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=centre)
    QTest.mouseMove(view.viewport(), centre + QPoint(5, 5))
    assert view._label_start is not None  # a box is being drawn

    QTest.keyClick(viewer, Qt.Key.Key_Escape)
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=centre + QPoint(5, 5))

    assert view._label_start is None and not view._rubber_band.isVisible()
    assert boxes == []
    assert viewer.statusBar().currentMessage() == "Label selection cancelled."
