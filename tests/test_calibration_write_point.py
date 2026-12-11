"""Calibration entries through the real viewer: who set an outlier flag decides whether a solve keeps it.

- A view the solver rejected (origin sweep:intrinsic / sweep:stereo) is re-evaluated by the
  next solve, which takes it again; its flag stays until that solve's result is saved and is
  then replaced by the new rejections. A view a person excluded in the outliers dialog stays
  excluded, also through the dialog's "Rerun" (which re-sends every row) and after the dataset
  is reopened.
- A flag written before provenance existed counts as automatic: a saved solve clears it.
- Excluding a view that is not a calibration candidate creates nothing.
- Marking an existing candidate again keeps its has_interp.
"""
from pathlib import Path

import pytest
import yaml

pytest.importorskip("PyQt6")

from PyQt6.QtCore import Qt

import viewer_harness as vh
from backend.services.dataset_session import DatasetSession
from common.provenance import ORIGIN_MANUAL
from config import get_config

BASES = ["b1", "b2", "b3", "b4", "b5"]
BOTH = {"lwir": True, "visible": True}
# A 7x7 grid of corners (the configured pattern), as fractions of an 80x80 image
_GRID = [[0.1 + 0.1 * col, 0.1 + 0.1 * row] for row in range(7) for col in range(7)]
CORNERS = {
    "lwir": _GRID,
    "visible": [[x + 0.01, y] for x, y in _GRID],
    "image_size": {"lwir": [80, 80], "visible": [80, 80]},
}
COLUMN = {"lwir": 5, "visible": 6, "stereo": 7}


def _open(tmp_path, monkeypatch, cache=None):
    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    ds = vh.make_dataset(ws / "ds", BASES)
    vh.prepare_dataset(ds, {})
    if cache is not None:
        (ds / get_config().dataset_cache_filename).write_text(yaml.safe_dump(cache), encoding="utf-8")
    view = vh.open_viewer(monkeypatch, ws)
    view._load_dataset(ds)
    return view


@pytest.fixture
def viewer(tmp_path, monkeypatch):
    """Viewer on b1..b5, every image an automatic candidate detected in both channels."""
    view = _open(tmp_path, monkeypatch)
    for base in BASES:
        view.calibration_workflow.handle_calibration_ready(base, BOTH, CORNERS)
    yield view
    vh.close_viewer(view)


def _outliers(viewer, channel):
    if channel == "stereo":
        return viewer.state.calibration_outliers_extrinsic
    return viewer.state.calibration_outliers_intrinsic[channel]


def _capture_solves(viewer, monkeypatch):
    """Answer the view-cap popups with "use all" and record the samples each solve gets."""
    solved = {"intrinsic": [], "stereo": []}
    monkeypatch.setattr(viewer, "_ask_calibration_view_cap", lambda views: (True, None, None))
    monkeypatch.setattr(viewer, "_ask_view_cap", lambda *args, **kwargs: (True, None, None))
    monkeypatch.setattr(viewer.calibration_solver, "solve",
                        lambda samples, **_: solved["intrinsic"].append({(s.base, s.channel) for s in samples}))
    monkeypatch.setattr(viewer.calibration_extrinsic_solver, "solve",
                        lambda samples, **_: solved["stereo"].append({s.base for s in samples}))
    return solved


def _rerun_from_dialog(viewer, kind, *, exclude=()):
    """Open the outliers dialog, uncheck ``exclude`` [(base, channel)] and press Rerun ``kind``."""
    viewer._open_calibration_outlier_dialog()
    dialog = viewer._outlier_dialog
    for base, channel in exclude:
        rows = [r for r in range(dialog.table.rowCount()) if dialog.table.item(r, 1).text() == base]
        assert len(rows) == 1
        dialog.table.item(rows[0], COLUMN[channel]).setCheckState(Qt.CheckState.Unchecked)
    button = dialog.refresh_intrinsic_btn if kind == "intrinsic" else dialog.refresh_extrinsic_btn
    button.click()
    dialog.reject()


def test_rerun_intrinsic_keeps_a_manual_lwir_exclusion_and_clears_a_solver_one(viewer, monkeypatch):
    solved = _capture_solves(viewer, monkeypatch)
    viewer._handle_calibration_solved({"channels": {"lwir": {"rejected_views": ["b2"]}}})
    assert _outliers(viewer, "lwir") == {"b2"}
    origin = viewer.state.cache_data["calibration"]["b2"]["provenance"]["outlier"]["lwir"]["origin"]
    assert origin == "sweep:intrinsic"

    _rerun_from_dialog(viewer, "intrinsic", exclude=[("b3", "lwir")])

    assert len(solved["intrinsic"]) == 1
    used = solved["intrinsic"][0]
    assert ("b2", "lwir") in used           # the solver's rejection is re-evaluated
    assert ("b3", "lwir") not in used       # the person's exclusion is honoured
    assert ("b3", "visible") in used
    assert _outliers(viewer, "lwir") == {"b2", "b3"}  # nothing saved yet: b2's flag stays

    viewer._handle_calibration_solved({"channels": {"lwir": {"rejected_views": []}}})  # saved
    assert _outliers(viewer, "lwir") == {"b3"}


def test_rerun_stereo_keeps_a_manual_exclusion_and_clears_a_solver_one(viewer, monkeypatch):
    solved = _capture_solves(viewer, monkeypatch)
    viewer._handle_extrinsic_solved({"per_pair_errors": [
        {"base": "b2", "stereo_reproj_error": 9.0, "rejected": True},
        {"base": "b1", "stereo_reproj_error": 0.3, "rejected": False},
    ]})
    assert _outliers(viewer, "stereo") == {"b2"}

    _rerun_from_dialog(viewer, "stereo", exclude=[("b4", "stereo")])

    assert solved["stereo"] == [{"b1", "b2", "b3", "b5"}]
    assert _outliers(viewer, "stereo") == {"b2", "b4"}  # nothing saved yet: b2's flag stays
    assert not _outliers(viewer, "lwir") and not _outliers(viewer, "visible")

    viewer._handle_extrinsic_solved({"per_pair_errors": [{"base": "b1", "rejected": True}]})  # saved
    assert _outliers(viewer, "stereo") == {"b1", "b4"}


def test_a_manual_exclusion_survives_reopening_and_the_next_solve(viewer, monkeypatch):
    _capture_solves(viewer, monkeypatch)
    _rerun_from_dialog(viewer, "intrinsic", exclude=[("b3", "visible")])
    viewer.session.mark_cache_dirty()
    viewer._flush_cache(wait=True)

    reopened = DatasetSession()
    assert reopened.load(Path(viewer.session.dataset_path))
    stamp = reopened.state.cache_data["calibration"]["b3"]["provenance"]["outlier"]["visible"]
    assert stamp["origin"] == ORIGIN_MANUAL
    reopened.state.reset_auto_outliers(("lwir", "visible"))
    assert reopened.state.calibration_outliers_intrinsic["visible"] == {"b3"}


def test_legacy_flags_without_provenance_are_reset_by_a_solve(tmp_path, monkeypatch):
    flagged = {"auto": True, "results": BOTH, "outlier": {"lwir": True, "visible": False, "stereo": True}}
    clean = {"auto": True, "results": BOTH, "outlier": {"lwir": False, "visible": False, "stereo": False}}
    cache = {"calibration": {base: dict(flagged if base in ("b1", "b2") else clean) for base in BASES}}
    view = _open(tmp_path, monkeypatch, cache=cache)
    try:
        for base in BASES:
            view.session.set_corners(base, CORNERS)
        solved = _capture_solves(view, monkeypatch)

        view._handle_compute_calibration_action()
        assert {base for base, channel in solved["intrinsic"][0] if channel == "lwir"} == set(BASES)
        view._handle_calibration_solved({"channels": {"lwir": {"rejected_views": []},
                                                      "visible": {"rejected_views": []}}})
        assert not _outliers(view, "lwir")
        assert _outliers(view, "stereo") == {"b1", "b2"}  # an intrinsic solve leaves stereo alone

        view._handle_compute_extrinsic_action()
        assert solved["stereo"] == [set(BASES)]
        view._handle_extrinsic_solved({"per_pair_errors": []})
        assert not _outliers(view, "stereo")
    finally:
        vh.close_viewer(view)


def test_selecting_outliers_on_a_non_candidate_creates_nothing(viewer):
    viewer.state.set_calibration_candidate("b5", False, origin=ORIGIN_MANUAL)

    viewer._apply_outlier_selection({}, {"lwir": {"b5"}, "stereo": {"b5"}}, origin=ORIGIN_MANUAL, show_status=False)
    viewer._handle_calibration_solved({"channels": {"visible": {"rejected_views": ["b5"]}}})
    viewer._handle_extrinsic_solved({"per_pair_errors": [{"base": "b5", "rejected": True}]})

    assert not viewer.state.is_calibration_marked("b5")
    assert "b5" not in viewer.state.cache_data["calibration"]


def test_marking_an_existing_candidate_again_keeps_has_interp(viewer):
    interpolated = dict(CORNERS, lwir_meta=[1.0, 0.0, 1.0, 1.0])  # one value per corner
    viewer.calibration_workflow.handle_calibration_ready("b1", BOTH, interpolated)
    assert viewer.state.cache_data["calibration"]["b1"]["has_interp"] is True

    assert not viewer.state.set_calibration_candidate("b1", True, origin=ORIGIN_MANUAL)
    assert viewer.state.cache_data["calibration"]["b1"]["has_interp"] is True
    assert viewer.state.is_calibration_auto("b1")
