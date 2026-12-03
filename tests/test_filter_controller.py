"""Tests for the dataset filter predicate (filter_accepts_base).

Regression: the per-reason delete filters (blurry/motion/manual/…) compared the
unified ``{reason, auto}`` mark dict to a reason string, which is always False, so
"show blurry candidates" (and the other per-reason filters) displayed nothing.
"""
import pytest

from backend.services.filter_modes import (
    FILTER_ALL,
    FILTER_DELETE,
    FILTER_DELETE_BLURRY,
    FILTER_DELETE_MANUAL,
    FILTER_DELETE_MOTION,
)
from backend.services.viewer_state import ViewerState
from common.provenance import sweep_origin
from common.reasons import REASON_BLURRY, REASON_MOTION, REASON_USER

_QAPP = None


def _make_controller(state):
    global _QAPP
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication
    if QApplication.instance() is None:
        try:
            _QAPP = QApplication([])
        except Exception:  # noqa: BLE001 - no Qt platform
            pytest.skip("No Qt platform available")
    from frontend.services.filter_controller import FilterController
    return FilterController(session=None, state=state, ui=None, on_filter_changed=lambda: None)


def _seed(state):
    state.set_mark_reason("blur1", REASON_BLURRY, REASON_BLURRY, origin=sweep_origin("quality"))
    state.set_mark_reason("blur2", REASON_BLURRY, REASON_BLURRY, origin=sweep_origin("quality"))
    state.set_mark_reason("mot1", REASON_MOTION, REASON_MOTION, origin=sweep_origin("quality"))
    state.set_mark_reason("man1", REASON_USER, REASON_USER)


def test_per_reason_delete_filters_match_only_their_reason():
    state = ViewerState()
    _seed(state)
    fc = _make_controller(state)

    fc._filter_mode = FILTER_DELETE_BLURRY
    assert fc.filter_accepts_base("blur1") is True
    assert fc.filter_accepts_base("blur2") is True
    assert fc.filter_accepts_base("mot1") is False
    assert fc.filter_accepts_base("man1") is False
    assert fc.filter_accepts_base("unmarked") is False

    fc._filter_mode = FILTER_DELETE_MOTION
    assert fc.filter_accepts_base("mot1") is True
    assert fc.filter_accepts_base("blur1") is False

    fc._filter_mode = FILTER_DELETE_MANUAL
    assert fc.filter_accepts_base("man1") is True
    assert fc.filter_accepts_base("blur1") is False


def test_filter_all_and_delete_any():
    state = ViewerState()
    _seed(state)
    fc = _make_controller(state)

    fc._filter_mode = FILTER_ALL
    assert fc.filter_accepts_base("anything") is True

    fc._filter_mode = FILTER_DELETE  # any delete candidate, regardless of reason
    assert fc.filter_accepts_base("blur1") is True
    assert fc.filter_accepts_base("man1") is True
    assert fc.filter_accepts_base("unmarked") is False


def test_pattern_filter_matches_named_and_manual_pattern_marks():
    from backend.services.filter_modes import FILTER_DELETE_PATTERN
    from common.reasons import REASON_PATTERN

    state = ViewerState()
    _seed(state)
    state.set_mark_reason("pat1", "pattern:logo", REASON_PATTERN, origin=sweep_origin("patterns"))  # pattern sweep
    state.set_mark_reason("pat2", REASON_PATTERN, REASON_PATTERN)  # P key
    fc = _make_controller(state)

    fc._filter_mode = FILTER_DELETE_PATTERN
    assert fc.filter_accepts_base("pat1") is True
    assert fc.filter_accepts_base("pat2") is True
    assert fc.filter_accepts_base("blur1") is False
    assert fc.filter_accepts_base("unmarked") is False


def test_pattern_filter_is_in_the_view_filter_menu():
    from PyQt6.QtWidgets import QMainWindow
    from frontend.ui_mainwindow import Ui_MainWindow

    _make_controller(ViewerState())  # creates the QApplication
    window = QMainWindow()
    ui = Ui_MainWindow()
    ui.setupUi(window)
    texts = [action.text() for action in ui.menu_filter.actions()]
    assert texts.index("Delete (pattern)") == texts.index("Delete (missing pair)") + 1
    assert ui.action_filter_delete_pattern.isCheckable()


def test_pattern_filter_in_the_real_viewer(tmp_path, monkeypatch):
    import viewer_harness as vh
    from common.reasons import REASON_PATTERN

    vh.isolate_app_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3", "b4"])
    vh.prepare_dataset(ds, {"b2": "pattern:logo", "b3": REASON_BLURRY, "b4": REASON_PATTERN})
    viewer = vh.open_viewer(monkeypatch, workspace)
    try:
        viewer._load_dataset(ds)
        viewer.ui.action_filter_delete_pattern.trigger()  # View › Filter › Delete (pattern)
        vh.wait_for_workers()
        visited = []
        for _ in range(4):  # navigation goes through the filtered images only
            viewer.next_image()
            vh.wait_for_workers()
            visited.append(viewer._current_base())
        assert set(visited) == {"b2", "b4"}
        assert "Pattern match" in viewer.windowTitle()
    finally:
        vh.close_viewer(viewer)


def test_calibration_filters_count_the_detected_channels_per_base(monkeypatch):
    """Each calibration filter reads only the base it is asked about: building the whole
    candidate set per base made a filter reconcile quadratic on a large calibration set."""
    from backend.services.calibration.calibration_entries import ORIGIN_CHESSBOARD
    from backend.services.filter_modes import (
        FILTER_CAL_ANY,
        FILTER_CAL_BOTH,
        FILTER_CAL_MISSING,
        FILTER_CAL_PARTIAL,
    )
    from common.provenance import ORIGIN_MANUAL

    state = ViewerState()
    for base in ("none", "zero", "one", "two"):  # "none" is not detected yet
        assert state.set_calibration_candidate(base, True, origin=ORIGIN_MANUAL)
    for base, results in {"zero": {"lwir": False, "visible": False},
                          "one": {"lwir": True, "visible": False},
                          "two": {"lwir": True, "visible": True}}.items():
        assert state.record_calibration_detection(base, results, None, origin=ORIGIN_CHESSBOARD)
    fc = _make_controller(state)
    monkeypatch.setattr(ViewerState, "calibration_marked",
                        property(lambda self: pytest.fail("whole candidate set built per base")))

    expected = {
        FILTER_CAL_MISSING: {"none", "zero"},
        FILTER_CAL_PARTIAL: {"one"},
        FILTER_CAL_BOTH: {"two"},
        FILTER_CAL_ANY: {"none", "zero", "one", "two"},
    }
    for mode, accepted in expected.items():
        fc._filter_mode = mode
        assert {b for b in ("none", "zero", "one", "two", "plain") if fc.filter_accepts_base(b)} == accepted
