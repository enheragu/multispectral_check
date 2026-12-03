"""Characterization: calibration candidate flows in the real ImageViewer (offscreen).

Pins what the single calibration write point must keep:

- A chessboard detection on an image that is not a candidate yet
  (CalibrationWorkflow.handle_calibration_ready) makes it an automatic candidate with the
  per-channel detection results, and its corners land in calibration/<base>.yaml.
- A detection with no chessboard on a non-candidate stores nothing.
- Unchecking a channel in the calibration outliers dialog flags that channel as an outlier
  of the candidate when the dialog closes, and only that one; the flag is saved.

Only the state right after these actions is pinned: what a later solve does to a manual
exclusion is not. The module-level helpers (_detected, _exclude_in_outlier_dialog) are the
only places that know the current viewer call for each action.
"""
from pathlib import Path

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import Qt

import viewer_harness as vh
from backend.services.calibration_corners_io import get_corners_file, load_corners
from backend.services.dataset_session import DatasetSession

LWIR_CORNERS = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]
VIS_CORNERS = [[2.0, 1.0], [4.0, 3.0], [6.0, 5.0], [8.0, 7.0]]


@pytest.fixture
def viewer(tmp_path, monkeypatch):
    """Viewer on a dataset b1..b4 with no calibration candidate, showing b1."""
    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    ds = vh.make_dataset(ws / "ds", ["b1", "b2", "b3", "b4"])
    vh.prepare_dataset(ds, {})
    view = vh.open_viewer(monkeypatch, ws)
    view._load_dataset(ds)
    assert view._current_base() == "b1"
    assert not view.state.cache_data["calibration"]
    yield view
    vh.close_viewer(view)


# --- the current viewer call for each action -----------------------------------------

def _detected(viewer, base, results, corners):
    """A chessboard detection job finished for ``base``."""
    viewer.calibration_workflow.handle_calibration_ready(base, results, corners)


def _exclude_in_outlier_dialog(viewer, base, channel):
    """Open Calibration > Outliers, uncheck ``channel`` for ``base`` and close the dialog."""
    viewer._open_calibration_outlier_dialog()
    dialog = viewer._outlier_dialog
    column = {"lwir": 5, "visible": 6, "stereo": 7}[channel]
    rows = [r for r in range(dialog.table.rowCount()) if dialog.table.item(r, 1).text() == base]
    assert len(rows) == 1
    dialog.table.item(rows[0], column).setCheckState(Qt.CheckState.Unchecked)
    dialog.accept()


# --- helpers -------------------------------------------------------------------------

def _save(viewer) -> None:
    viewer.session.mark_cache_dirty()
    viewer._flush_cache(wait=True)


def _saved_calibration(ds: Path):
    """Calibration entries as stored on disk: base -> (auto, results, outlier)."""
    session = DatasetSession()
    assert session.load(ds)
    return {
        base: (entry.get("auto"), entry.get("results"), entry.get("outlier"))
        for base, entry in session.state.cache_data["calibration"].items()
    }


# --- tests ---------------------------------------------------------------------------

def test_detection_on_a_non_candidate_makes_an_automatic_candidate(viewer):
    ds = Path(viewer.session.dataset_path)
    _detected(viewer, "b2", {"lwir": True, "visible": False}, {"lwir": LWIR_CORNERS, "visible": None})

    assert "b2" in viewer.state.calibration_marked
    entry = viewer.state.cache_data["calibration"]["b2"]
    assert entry["auto"] is True
    assert entry["results"] == {"lwir": True, "visible": False}

    _save(viewer)
    assert get_corners_file(ds, "b2").exists()
    corners = load_corners(ds, "b2")
    assert corners["lwir"] == LWIR_CORNERS
    assert corners.get("visible") is None
    assert _saved_calibration(ds) == {
        "b2": (True, {"lwir": True, "visible": False},
               {"lwir": False, "visible": False, "stereo": False}),
    }


def test_detection_without_a_chessboard_on_a_non_candidate_stores_nothing(viewer):
    ds = Path(viewer.session.dataset_path)
    _detected(viewer, "b2", {"lwir": False, "visible": False}, {"lwir": None, "visible": None})
    _save(viewer)

    assert "b2" not in viewer.state.calibration_marked
    assert not get_corners_file(ds, "b2").exists()
    assert _saved_calibration(ds) == {}


def test_outlier_dialog_exclusion_flags_only_that_channel(viewer):
    ds = Path(viewer.session.dataset_path)
    both = {"lwir": True, "visible": True}
    _detected(viewer, "b2", both, {"lwir": LWIR_CORNERS, "visible": VIS_CORNERS})
    _detected(viewer, "b3", both, {"lwir": LWIR_CORNERS, "visible": VIS_CORNERS})

    _exclude_in_outlier_dialog(viewer, "b2", "visible")

    calib = viewer.state.cache_data["calibration"]
    assert calib["b2"]["outlier"] == {"lwir": False, "visible": True, "stereo": False}
    assert calib["b3"]["outlier"] == {"lwir": False, "visible": False, "stereo": False}
    assert viewer.state.calibration_outliers_intrinsic["visible"] == {"b2"}
    assert not viewer.state.calibration_outliers_intrinsic["lwir"]

    _save(viewer)
    saved = _saved_calibration(ds)
    assert saved["b2"] == (True, both, {"lwir": False, "visible": True, "stereo": False})
    assert saved["b3"] == (True, both, {"lwir": False, "visible": False, "stereo": False})
