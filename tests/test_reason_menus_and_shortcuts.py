"""Menu entries and shortcuts that must match what the GUI shows.

- Every per-reason Untag / Delete / Restore submenu (Dataset and Workspace menus) lists
  "Pattern match" like the other reasons.
- Ctrl+Shift+R, shown on the "Re-run calibration detection" context-menu entry, is
  registered and re-runs detection only on a calibration candidate, as the entry does.
- "Run labelling on dataset…" goes through the bases of every child dataset when a
  collection is open, and labels of a namespaced base land in that child dataset.
"""
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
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


@pytest.fixture(autouse=True)
def _isolated_global_cache(tmp_path, monkeypatch):
    """session.load_collection() writes the global app cache: keep it in tmp."""
    import backend.utils.cache as cache_mod
    cache_dir = tmp_path / "global_cache"
    monkeypatch.setattr(cache_mod, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(cache_mod, "CACHE_FILE", cache_dir / "cache.yaml")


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
    from frontend.services.marking_controller import MarkingController

    def noop(*_args, **_kwargs):
        return None

    state = ViewerState()
    scheduled = []
    controller = MarkingController(
        parent=None,
        state=state,
        dataset_actions=None,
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

    state.set_calibration_mark("b1", marked=True)
    controller.rerun_calibration_detection_current()
    assert scheduled == [("b1", True)]  # same call as the context-menu entry (force=True)


def _make_dataset(root, bases):
    for channel in ("lwir", "visible"):
        (root / channel).mkdir(parents=True, exist_ok=True)
        for base in bases:
            cv2.imwrite(str(root / channel / f"{base}.png"), np.full((8, 8, 3), 128, np.uint8))


def test_label_dataset_runs_on_every_child_of_a_collection(tmp_path):
    _qapp()
    from backend.services.dataset_session import DatasetSession
    from frontend.image_viewer import ImageViewer

    collection = tmp_path / "col"
    _make_dataset(collection / "dsA", ["b1", "b2"])
    _make_dataset(collection / "dsB", ["c1"])
    session = DatasetSession()
    assert session.load_collection(collection)
    assert session.loader is None  # the case that used to return silently

    loaded = {}
    saved = []

    class _FakeLabelService:
        has_detector = True

        def auto_detect_batch(self, bases, channel, image_loader, progress_callback=None):
            for base in bases:
                loaded[base] = image_loader(base, channel)
            return {base: 1 for base in bases}

        def save_all(self):
            saved.append(True)

    progress = SimpleNamespace(start=lambda *a: None, update=lambda *a: None, finish=lambda *a: None)
    host = SimpleNamespace(
        session=session,
        label_service=_FakeLabelService(),
        _ensure_label_service=lambda: True,
        _handle_configure_label_model=lambda: None,
        _label_channel=lambda: "visible",
        progress_tracker=progress,
        _safe_status_message=lambda *args, **kwargs: None,
        invalidate_overlay_cache=lambda *args: None,
        load_current=lambda: None,
    )

    ImageViewer._handle_label_dataset(host)

    assert sorted(loaded) == ["dsA/b1", "dsA/b2", "dsB/c1"]
    assert all(image is not None for image in loaded.values())  # read through each child loader
    assert saved == [True]


def test_collection_labels_are_saved_in_the_child_dataset(tmp_path):
    from backend.services.labels.label_service import LabelService
    from backend.services.labels.label_types import Annotation, AnnotationSource

    collection = tmp_path / "col"
    _make_dataset(collection / "dsA", ["b1"])
    _make_dataset(collection / "dsB", ["c1"])
    service = LabelService(dataset_path=collection)
    service.set_collection_children({"dsA": collection / "dsA", "dsB": collection / "dsB"})

    service.add_annotation(
        "dsB/c1", "visible",
        Annotation(class_id="person", bbox=(0.5, 0.5, 0.2, 0.3), source=AnnotationSource.MANUAL),
    )
    assert service.save("dsB/c1", "visible")
    assert (collection / "dsB" / "labels" / "visible" / "c1.yaml").exists()
    assert not (collection / "labels").exists()
