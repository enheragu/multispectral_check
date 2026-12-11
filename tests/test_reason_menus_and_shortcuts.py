"""Menu entries and shortcuts that must match what the GUI shows.

- Every per-reason Untag / Delete / Restore submenu (Dataset and Workspace menus) lists
  "Pattern match" like the other reasons.
- Ctrl+Shift+R, shown on the "Re-run calibration detection" context-menu entry, is
  registered and re-runs detection only on a calibration candidate, as the entry does.
- "Run labelling on dataset…" detects on every child dataset when a collection is open,
  and labels of a namespaced base land in that child dataset.
"""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

pytest.importorskip("PyQt6")

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QMainWindow, QWidget

_QAPP = None


def _qapp():
    global _QAPP
    if QApplication.instance() is None:
        try:
            _QAPP = QApplication([])
        except Exception:  # noqa: BLE001 - no Qt platform available
            pytest.skip("No Qt platform available")
    return QApplication.instance()


def _texts(menu):
    return [action.text() for action in menu.actions() if action.text()]


def test_dataset_menu_lists_pattern_match_in_each_per_reason_submenu():
    _qapp()
    from frontend.ui_mainwindow import Ui_MainWindow
    window = QMainWindow()
    ui = Ui_MainWindow()
    ui.setupUi(window)
    assert "Untag pattern-match" in _texts(ui.action_untag_menu)
    assert "Delete pattern-match images" in _texts(ui.action_delete_menu)
    assert "Restore pattern-match" in _texts(ui.action_restore_menu)


class _MenuHost(QMainWindow):
    """Window with the viewer UI; menu handlers are stubs, the menu builder is the real one."""

    def __getattr__(self, name):
        if name.startswith("_handle_") or name == "clear_empty_datasets":
            return lambda *args, **kwargs: None
        if name == "labelling_workflow":
            return SimpleNamespace(handle_workspace_label_report=lambda: None)
        raise AttributeError(name)

    def _safe_standard_icon(self, _icon_type):
        return None


def test_workspace_menu_lists_pattern_match_in_each_per_reason_submenu():
    _qapp()
    from frontend.image_viewer import ImageViewer
    from frontend.ui_mainwindow import Ui_MainWindow
    host = _MenuHost()
    host.ui = Ui_MainWindow()
    host.ui.setupUi(host)
    ImageViewer._setup_workspace_menu(host)

    submenus = {
        action.text(): action.menu()
        for action in host.menu_workspace.actions()
        if action.menu() is not None
    }
    assert "Untag pattern-match…" in _texts(submenus["Untag delete candidates"])
    assert "Delete pattern-match…" in _texts(submenus["Delete marked"])
    assert "Restore pattern-match…" in _texts(submenus["Restore from trash"])


def test_rerun_detection_shortcut_is_registered():
    _qapp()
    from frontend.services.marking_controller import RERUN_DETECTION_SHORTCUT
    from frontend.services.ui_event_handler import UIEventHandler
    widget = QWidget()
    handler = UIEventHandler(widget)
    calls = []
    handler.register_marking_shortcuts(
        toggle_mark=lambda: None,
        toggle_calibration=lambda: None,
        calibration_sequence="Ctrl+Shift+C",
        reason_shortcuts={},
        reason_handler=lambda _reason: None,
        rerun_detection_sequence=RERUN_DETECTION_SHORTCUT,
        rerun_detection=lambda: calls.append("rerun"),
    )
    rerun = [s for s in handler._shortcuts if s.key().toString() == "Ctrl+Shift+R"]
    assert len(rerun) == 1
    assert rerun[0].context() == Qt.ShortcutContext.ApplicationShortcut
    rerun[0].activated.emit()
    assert calls == ["rerun"]


def test_rerun_detection_only_acts_on_calibration_candidates():
    from backend.services.viewer_state import ViewerState
    from common.provenance import ORIGIN_MANUAL
    from frontend.services.marking_controller import MarkingController

    def noop(*_args, **_kwargs):
        return None

    state = ViewerState()
    scheduled = []
    controller = MarkingController(
        parent=None,
        state=state,
        dataset_actions=SimpleNamespace(refuse_if_moving=lambda base: False),  # no Delete by reason runs
        get_current_base=lambda: "b1",
        has_images=lambda: True,
        prev_image=noop,
        next_image=noop,
        invalidate_overlay_cache=noop,
        load_image_pair=noop,
        update_stats=noop,
        update_delete_button=noop,
        mark_cache_dirty=noop,
        status_message=noop,
        schedule_calibration_job=lambda base, force: scheduled.append((base, force)) or True,
        reconcile_filter_state=noop,
        calibration_shortcut="Ctrl+Shift+C",
    )
    controller.rerun_calibration_detection_current()
    assert scheduled == []  # not a candidate: the menu entry is not offered either

    state.set_calibration_candidate("b1", True, origin=ORIGIN_MANUAL)
    controller.rerun_calibration_detection_current()
    assert scheduled == [("b1", True)]  # same call as the context-menu entry (force=True)


def _make_dataset(root, bases):
    for channel in ("lwir", "visible"):
        (root / channel).mkdir(parents=True, exist_ok=True)
        for base in bases:
            cv2.imwrite(str(root / channel / f"{base}.png"), np.full((8, 8, 3), 128, np.uint8))


def test_label_dataset_runs_on_every_child_of_a_collection(tmp_path, monkeypatch):
    """The real viewer on a collection: the background run detects on every image of every
    child dataset (read through the child's loader), stores the suggestions in that child,
    redraws each image under the viewer's name and emits finished with the whole report."""
    import viewer_harness as vh
    from backend.services.labels.detection.base import (
        ClassMapper, DetectionModel, DetectionResult, ModelInfo,
    )
    from backend.services.labels.suggestion_store import SuggestionStore
    from config import get_config
    from frontend.widgets.autolabel_dialog import AutolabelDialog

    class _FakeDetector(DetectionModel):
        """One person per image; keeps each image it was given."""

        def __init__(self):
            self.images = []

        def detect(self, image, confidence_threshold=None):
            self.images.append(image)
            return [DetectionResult(class_id=1, class_name="person", bbox=(0.5, 0.5, 0.2, 0.4), confidence=0.9)]

        def get_model_info(self):
            return ModelInfo(name="fake", version="0", source="test", confidence_threshold=0.3, key="fake")

        @property
        def supported_class_ids(self):
            return [1]

        @property
        def class_names(self):
            return {1: "person"}

    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / get_config().labels_config_filename).write_text(yaml.safe_dump({
        "schema_version": "2.0.0", "classes": [{"id": 1, "name": "person"}],
    }), encoding="utf-8")
    collection = ws / "col"
    _make_dataset(collection / "dsA", ["b1", "b2"])
    _make_dataset(collection / "dsB", ["c1"])
    viewer = vh.open_viewer(monkeypatch, ws)
    try:
        viewer._load_collection(collection)
        assert viewer.session.loader is None  # the case that used to return silently
        workflow = viewer.labelling_workflow
        workflow.label_input_mode = "visible"
        detector = _FakeDetector()
        viewer.label_service.set_detector(detector, ClassMapper(model_to_schema={1: 1}))
        monkeypatch.setattr(AutolabelDialog, "ask", staticmethod(lambda *_args: ("all", False)))
        redrawn = []
        monkeypatch.setattr(workflow, "_invalidate_overlay_cache", lambda *base: redrawn.append(base))
        reports = []
        on_finished = workflow._on_batch_finished
        monkeypatch.setattr(workflow, "_on_batch_finished",
                            lambda runnable, report: (reports.append(report), on_finished(runnable, report)))

        workflow.handle_label_dataset()
        vh.wait_until(lambda: bool(reports))

        [report] = reports
        assert (report.processed, report.errors, report.cancelled, report.locked_out) == (3, [], False, {})
        assert len(detector.images) == 3 and all(image is not None for image in detector.images)
        assert SuggestionStore(collection / "dsA").bases() == ["b1", "b2"]
        assert SuggestionStore(collection / "dsB").bases() == ["c1"]
        assert not (collection / "labels").exists()
        assert viewer.label_service.pending("dsB/c1", "visible")  # shown under the namespaced base
        assert sorted(base for base in redrawn if base) == [("dsA/b1",), ("dsA/b2",), ("dsB/c1",)]
        assert not workflow.busy
    finally:
        vh.close_viewer(viewer)


def test_collection_labels_are_saved_in_the_child_dataset(tmp_path):
    from backend.services.collection import Collection
    from backend.services.labels.label_service import LabelService

    collection = tmp_path / "col"
    _make_dataset(collection / "dsA", ["b1"])
    _make_dataset(collection / "dsB", ["c1"])
    source = Collection(collection)
    assert source.discover_children()
    service = LabelService()
    service.open(collection, source)

    service.add_manual("dsB/c1", "visible", "person", (0.5, 0.5, 0.2, 0.3), {})
    saved = collection / "dsB" / "labels" / "visible" / "c1.yaml"
    assert saved.exists()
    assert [a["class_id"] for a in yaml.safe_load(saved.read_text())["annotations"]] == ["person"]
    assert not (collection / "labels").exists()
