"""The session, the solvers and the viewer apply the calibration calibration_resolver decides.

- A dataset without calibration files loads the workspace default; its own stale errors cache
  is ignored. A broken default leaves the matrices empty, carries the problem and is shown.
- After a solve the session reloads from disk, so memory matches a reopen.
- An import applies one file's complete calibration as a whole; an incomplete one is refused.
- An extrinsic solve on intrinsics it does not own (default, collection, imported) is refused
  and writes nothing.
- 'Set from current dataset' refuses an inherited calibration; a broken default can be cleared.
- Clearing the default updates an inheriting dataset at once (matrices, status line, undistorted
  view, open report); an imported calibration stays. Closing the dataset clears the status line.
- Every source has one text and one name rule (calibration_source_text / calibration_source_name):
  a default from an unreadable settings file never shows as "None"; an import refreshes an open
  report.
"""
from pathlib import Path
from typing import Dict, Optional

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QFileDialog

import viewer_harness as vh
from backend.services.calibration.calibration_extrinsic_solver import (CalibrationExtrinsicSample,
                                                                       CalibrationExtrinsicSolver)
from backend.services.calibration.calibration_resolver import CalibrationReadError, CalibrationSource
from backend.services.calibration.calibration_views import AdmittedViews
from backend.services.dataset_session import DatasetSession
from backend.services.workspace_config import WorkspaceConfigService
from common.yaml_utils import load_yaml, save_yaml
from config import get_config
from frontend.widgets import style

CONFIG = get_config()
BASES = ["b1", "b2", "b3"]
EXTRINSIC = {"rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
             "translation": [-0.05, 0.0, 0.0], "updated_at": "2026-11-02T08:00:00+00:00"}


def _camera(fx: float) -> Dict:
    return {"camera_matrix": [[fx, 0.0, 8.0], [0.0, fx, 8.0], [0.0, 0.0, 1.0]],
            "distortion": [0.0, 0.0, 0.0, 0.0, 0.0], "image_size": [16, 16]}


def _write_intrinsic(folder: Path, fx: float) -> Path:
    path = folder / CONFIG.calibration_intrinsic_filename
    save_yaml(path, {"channels": {"lwir": _camera(fx), "visible": _camera(fx)},
                     "pattern_size": [9, 6], "updated_at": "2026-11-01T10:00:00Z"})
    return path


def _write_errors(folder: Path) -> None:
    save_yaml(folder / CONFIG.calibration_errors_filename, {
        "channels": {"lwir": {"per_view_errors": {"b1": 0.4}}},
        "stereo": {"per_pair_errors": [{"base": "b1", "stereo_reproj_error": 0.7}]},
    })


def _workspace(ws: Path, calibration: Optional[Dict]) -> None:
    ws.mkdir(parents=True, exist_ok=True)
    save_yaml(ws / CONFIG.workspace_settings_filename, {"version": 1, "calibration": calibration or {}})


def _default_dataset(ws: Path) -> Dict:
    """A dataset 'calib' with both files, set as the workspace default (relative paths)."""
    calib = vh.make_dataset(ws / "calib", BASES)
    _write_intrinsic(calib, 99.0)
    save_yaml(calib / CONFIG.calibration_extrinsic_filename, EXTRINSIC)
    return {"intrinsic_path": f"calib/{CONFIG.calibration_intrinsic_filename}",
            "extrinsic_path": f"calib/{CONFIG.calibration_extrinsic_filename}",
            "source_dataset": "calib"}


BROKEN_DEFAULT = {"intrinsic_path": "/mnt/labelling-machine/calib/calibration_intrinsic.yaml",
                  "extrinsic_path": None, "source_dataset": "calib"}


@pytest.fixture(autouse=True)
def fresh_workspace_service(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    monkeypatch.setattr(WorkspaceConfigService, "_instance", None)


def _session(ds: Path) -> DatasetSession:
    session = DatasetSession()
    assert session.load(ds)
    return session


# ----------------------------------------------------------------------
# Session
# ----------------------------------------------------------------------

def test_a_dataset_without_files_loads_the_default_and_ignores_its_stale_errors(tmp_path):
    ws = tmp_path / "ws"
    _workspace(ws, _default_dataset(ws))
    ds = vh.make_dataset(ws / "ds", BASES)
    _write_errors(ds)  # left from an own calibration that is gone

    session = _session(ds)

    cd = session.state.cache_data
    assert session.loaded_calibration.resolution.source is CalibrationSource.WORKSPACE_DEFAULT
    assert session.loaded_calibration.resolution.source_dataset == "calib"
    assert session.calibration_matrices("lwir")["camera_matrix"][0][0] == 99.0
    assert session.calibration_extrinsic["translation"] == EXTRINSIC["translation"]
    assert cd["reproj_errors"] == {"lwir": {}, "visible": {}} and cd["extrinsic_errors"] == {}


def test_an_own_calibration_reads_its_errors_cache(tmp_path):
    ws = tmp_path / "ws"
    _workspace(ws, _default_dataset(ws))
    ds = vh.make_dataset(ws / "ds", BASES)
    _write_intrinsic(ds, 20.0)
    _write_errors(ds)

    session = _session(ds)
    cd = session.state.cache_data

    assert session.loaded_calibration.resolution.source is CalibrationSource.OWN
    assert session.calibration_matrices("visible")["camera_matrix"][0][0] == 20.0
    assert session.calibration_extrinsic is None  # never mixed with the default's extrinsic
    assert cd["reproj_errors"]["lwir"] == {"b1": 0.4} and cd["extrinsic_errors"] == {"b1": 0.7}


def test_a_broken_default_leaves_the_matrices_empty_with_the_problem(tmp_path):
    ws = tmp_path / "ws"
    _workspace(ws, BROKEN_DEFAULT)
    ds = vh.make_dataset(ws / "ds", BASES)

    session = _session(ds)

    resolution = session.loaded_calibration.resolution
    assert resolution.source is CalibrationSource.WORKSPACE_DEFAULT and resolution.broken
    assert BROKEN_DEFAULT["intrinsic_path"] in resolution.problem
    assert session.loaded_calibration.matrices == {} and session.calibration_extrinsic is None


def test_reload_clears_the_matrices_of_a_calibration_that_is_gone(tmp_path):
    ws = tmp_path / "ws"
    _workspace(ws, None)
    ds = vh.make_dataset(ws / "ds", BASES)
    intrinsic = _write_intrinsic(ds, 20.0)
    session = _session(ds)
    assert session.calibration_matrices("lwir")

    intrinsic.unlink()
    session.reload_calibration()

    assert session.loaded_calibration.resolution.source is CalibrationSource.NONE
    assert session.loaded_calibration.matrices == {}


def test_a_pristine_reset_deletes_the_errors_and_report_caches_and_reloads(tmp_path):
    ws = tmp_path / "ws"
    _workspace(ws, _default_dataset(ws))
    ds = vh.make_dataset(ws / "ds", BASES)
    _write_intrinsic(ds, 20.0)
    _write_errors(ds)
    save_yaml(ds / CONFIG.calibration_report_cache_filename, {"quads": {}})
    session = _session(ds)

    assert session.reset_dataset_pristine()

    for name in (CONFIG.calibration_intrinsic_filename, CONFIG.calibration_errors_filename,
                 CONFIG.calibration_report_cache_filename):
        assert not (ds / name).exists()
    assert session.loaded_calibration.resolution.source is CalibrationSource.WORKSPACE_DEFAULT
    session.reset_state()


def test_an_import_replaces_the_whole_calibration_for_the_session(tmp_path):
    ws = tmp_path / "ws"
    _workspace(ws, None)
    ds = vh.make_dataset(ws / "ds", BASES)
    _write_intrinsic(ds, 20.0)
    _write_errors(ds)
    session = _session(ds)
    assert session.state.cache_data["reproj_errors"]["lwir"] == {"b1": 0.4}
    imported = tmp_path / "other.yaml"
    save_yaml(imported, {"channels": {"lwir": _camera(50.0), "visible": _camera(60.0)},
                         "pattern_size": [9, 6], "extrinsic": EXTRINSIC})

    resolution = session.import_calibration(imported)

    cd = session.state.cache_data
    assert session.loaded_calibration.resolution is resolution
    assert resolution.source is CalibrationSource.IMPORTED
    assert resolution.intrinsic.path == imported.resolve() and resolution.extrinsic.path == imported.resolve()
    assert resolution.extrinsic.solved_at_raw == EXTRINSIC["updated_at"]
    assert session.calibration_matrices("lwir")["camera_matrix"][0][0] == 50.0
    assert session.calibration_matrices("visible")["camera_matrix"][0][0] == 60.0
    assert session.calibration_extrinsic == EXTRINSIC
    # Nothing of the dataset's own calibration is kept: its errors belong to it.
    assert cd["reproj_errors"] == {"lwir": {}, "visible": {}} and cd["extrinsic_errors"] == {}
    assert session.loaded_calibration.pattern_size == (9, 6)
    assert not (ds / CONFIG.calibration_extrinsic_filename).exists()  # session only


@pytest.mark.parametrize("content, missing", [
    ({"channels": {"lwir": _camera(50.0)}, "extrinsic": EXTRINSIC}, ["the visible intrinsics"]),
    ({"channels": {"lwir": _camera(50.0), "visible": _camera(50.0)}}, ["the extrinsic"]),
    ({"lwir": _camera(50.0), "visible": _camera(50.0)},
     ["the lwir intrinsics", "the visible intrinsics", "the extrinsic"]),
])
def test_an_incomplete_import_is_refused_and_changes_nothing(tmp_path, content, missing):
    ws = tmp_path / "ws"
    _workspace(ws, _default_dataset(ws))
    ds = vh.make_dataset(ws / "ds", BASES)
    session = _session(ds)
    before = session.loaded_calibration
    matrices = dict(session.loaded_calibration.matrices)
    imported = tmp_path / "partial.yaml"
    save_yaml(imported, content)

    with pytest.raises(CalibrationReadError) as refused:
        session.import_calibration(imported)

    assert "does not hold a complete calibration" in str(refused.value)
    assert all(part in str(refused.value) for part in missing)
    assert session.loaded_calibration is before
    assert session.loaded_calibration.matrices == matrices
    assert session.calibration_extrinsic["translation"] == EXTRINSIC["translation"]


def test_an_invalid_import_section_is_refused_by_the_calibration_file_parser(tmp_path):
    ws = tmp_path / "ws"
    _workspace(ws, None)
    session = _session(vh.make_dataset(ws / "ds", BASES))
    imported = tmp_path / "bad.yaml"
    no_size = {key: value for key, value in _camera(50.0).items() if key != "image_size"}
    save_yaml(imported, {"channels": {"lwir": _camera(50.0), "visible": no_size}, "extrinsic": EXTRINSIC})

    with pytest.raises(CalibrationReadError, match="channel 'visible' has no image_size"):
        session.import_calibration(imported)
    assert session.loaded_calibration.resolution.source is CalibrationSource.NONE


def test_reload_with_nothing_open_clears_the_calibration(tmp_path):
    ws = tmp_path / "ws"
    _workspace(ws, None)
    ds = vh.make_dataset(ws / "ds", BASES)
    _write_intrinsic(ds, 20.0)
    session = _session(ds)
    session.reset_state()

    assert session.reload_calibration() is None

    assert session.loaded_calibration is None
    assert session.calibration_matrices("lwir") is None and session.calibration_extrinsic is None
    assert "_calibration" not in session.state.cache_data


# ----------------------------------------------------------------------
# Extrinsic solver
# ----------------------------------------------------------------------

def _collection_child(ws: Path) -> Path:
    """A child of a collection whose calibration files are at the collection root."""
    child = vh.make_dataset(ws / "col" / "child", BASES)
    _write_intrinsic(child.parent, 70.0)
    save_yaml(child.parent / CONFIG.calibration_extrinsic_filename, EXTRINSIC)
    return child


@pytest.mark.parametrize("source", [CalibrationSource.WORKSPACE_DEFAULT, CalibrationSource.COLLECTION,
                                    CalibrationSource.IMPORTED])
def test_an_extrinsic_solve_on_intrinsics_it_does_not_own_is_refused_and_writes_nothing(tmp_path, source):
    ws = tmp_path / "ws"
    _workspace(ws, _default_dataset(ws))
    if source is CalibrationSource.COLLECTION:
        ds = _collection_child(ws)
    else:
        ds = vh.make_dataset(ws / "ds", BASES)
    session = _session(ds)
    imported = tmp_path / "imported.yaml"
    expected = {CalibrationSource.WORKSPACE_DEFAULT: "inherited from calib",
                CalibrationSource.COLLECTION: "inherited from col",
                CalibrationSource.IMPORTED: "imported for this session from imported.yaml"}
    if source is CalibrationSource.IMPORTED:
        save_yaml(imported, {"channels": {"lwir": _camera(50.0), "visible": _camera(50.0)}, "extrinsic": EXTRINSIC})
        session.import_calibration(imported)
    assert session.loaded_calibration.resolution.source is source
    solver = CalibrationExtrinsicSolver(session, (9, 6))
    failures = []
    solver.extrinsicFailed.connect(failures.append)
    corners = [[0.1, 0.1]] * 54
    samples = [CalibrationExtrinsicSample(b, corners, corners, (8, 8), (8, 8)) for b in BASES]

    assert solver.solve(samples) is False

    assert len(failures) == 1
    assert expected[source] in failures[0] and "compute its intrinsic calibration first" in failures[0]
    assert not (ds / CONFIG.calibration_extrinsic_filename).exists()
    assert not (ds / CONFIG.calibration_errors_filename).exists()


# ----------------------------------------------------------------------
# Viewer
# ----------------------------------------------------------------------

def _viewer(monkeypatch, ws: Path, ds: Path):
    view = vh.open_viewer(monkeypatch, ws)
    view._load_dataset(ds)
    return view


def _intrinsic_solve_detail(view, monkeypatch) -> str:
    """The text of the Compute calibration confirmation (the view-cap popup) for the open dataset."""
    asked = {}
    monkeypatch.setattr(view, "_ask_view_cap",
                        lambda *args, **kwargs: asked.update(kwargs) or (False, None))
    view._ask_calibration_view_cap({channel: AdmittedViews([None] * 3) for channel in ("lwir", "visible")})
    return asked["detail"]


def test_the_viewer_shows_an_inherited_and_a_broken_calibration(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    _workspace(ws, _default_dataset(ws))
    ds = vh.make_dataset(ws / "ds", BASES)
    view = _viewer(monkeypatch, ws, ds)
    try:
        assert view._status_calibration_label.text() == "Calibration: inherited from calib (workspace default)"
        # The outliers dialog and the Compute calibration confirmation name it the same way
        info = view._build_calibration_info()
        assert info["intrinsic_path"].endswith(" (inherited from calib (workspace default))")
        detail = _intrinsic_solve_detail(view, monkeypatch)
        assert detail.startswith("⚠ This dataset uses the calibration inherited from calib (workspace default). ")

        _workspace(ws, BROKEN_DEFAULT)
        view._load_dataset(ds)

        assert view.session.loaded_calibration.resolution.broken
        assert view.session.loaded_calibration.matrices == {}
        assert view._status_calibration_label.text().startswith(
            "Calibration: inherited from calib (workspace default), cannot be used: ")
        assert BROKEN_DEFAULT["intrinsic_path"] in view._status_calibration_label.toolTip()
    finally:
        vh.close_viewer(view)


def test_an_intrinsic_solve_on_an_inheriting_dataset_matches_a_reopen(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    _workspace(ws, _default_dataset(ws))
    ds = vh.make_dataset(ws / "ds", BASES)
    view = _viewer(monkeypatch, ws, ds)
    try:
        assert view.session.calibration_extrinsic is not None  # the default's

        # What the intrinsic solver writes, then hands to the viewer.
        written = _write_intrinsic(ds, 20.0)
        view._handle_calibration_solved({"channels": {"lwir": _camera(20.0), "visible": _camera(20.0)},
                                         "file_path": str(written)})

        assert view.session.loaded_calibration.resolution.source is CalibrationSource.OWN
        assert view.session.calibration_extrinsic is None
        assert view._status_calibration_label.text() == ""
        reopened = DatasetSession()
        assert reopened.load(ds)
        assert reopened.calibration_extrinsic is None
        assert reopened.loaded_calibration.matrices == view.session.loaded_calibration.matrices
        reopened.reset_state()
    finally:
        vh.close_viewer(view)


def test_set_from_current_refuses_an_inherited_calibration(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    _workspace(ws, _default_dataset(ws))
    ds = vh.make_dataset(ws / "ds", BASES)
    view = _viewer(monkeypatch, ws, ds)
    try:
        before = load_yaml(ws / CONFIG.workspace_settings_filename)

        view._handle_set_workspace_calibration()

        assert load_yaml(ws / CONFIG.workspace_settings_filename) == before
        assert any("inherited from calib" in text for _title, text in view.test_messages)
    finally:
        vh.close_viewer(view)


def test_a_broken_default_can_be_shown_and_cleared(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    _workspace(ws, BROKEN_DEFAULT)
    ds = vh.make_dataset(ws / "ds", BASES)
    view = _viewer(monkeypatch, ws, ds)
    try:
        view._handle_show_workspace_calibration_info()
        _title, info = view.test_messages[-1]
        assert "✗ (missing)" in info and BROKEN_DEFAULT["intrinsic_path"] in info

        label = view._status_calibration_label
        assert style.TEXT_ERROR in label.styleSheet()

        view._handle_clear_workspace_calibration()

        saved = load_yaml(ws / CONFIG.workspace_settings_filename)["calibration"]
        assert saved["intrinsic_path"] is None and saved["source_dataset"] is None
        from backend.services.workspace_config import get_workspace_config_service
        assert get_workspace_config_service().default_calibration_status() == (None, None)
        # The open dataset follows without a reopen: it has no calibration now, and none is broken
        resolution = view.session.loaded_calibration.resolution
        assert resolution.source is CalibrationSource.NONE and not resolution.broken
        assert label.text() == "" and style.TEXT_ERROR not in label.styleSheet()
    finally:
        vh.close_viewer(view)


def test_clearing_the_default_updates_an_inheriting_dataset_without_a_reopen(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    _workspace(ws, _default_dataset(ws))
    ds = vh.make_dataset(ws / "ds", BASES)
    view = _viewer(monkeypatch, ws, ds)
    try:
        view._handle_rectified_toggle(True)
        assert view.view_state.view_rectified
        view._handle_show_calibration_dialog()
        report = view._calibration_report_dialog
        assert report.resolution.source is CalibrationSource.WORKSPACE_DEFAULT

        view._handle_clear_workspace_calibration()

        assert view.session.loaded_calibration.resolution.source is CalibrationSource.NONE
        assert view.session.loaded_calibration.matrices == {} and view.session.calibration_extrinsic is None
        assert view._status_calibration_label.text() == ""
        assert not view.view_state.view_rectified  # nothing left to undistort with
        assert not view.overlay_orchestrator.view_rectified
        assert report.resolution.source is CalibrationSource.NONE
        report.close()
    finally:
        vh.close_viewer(view)


def test_the_undistorted_view_is_one_setting_drawn_once_and_kept_for_the_next_start(tmp_path, monkeypatch):
    """The Undistort toggle lives in one place, the one the images are drawn with: a toggle
    draws the image once, already undistorted, and the setting comes back at the next start."""
    ws = tmp_path / "ws"
    _workspace(ws, None)
    ds = vh.make_dataset(ws / "ds", BASES)
    _write_intrinsic(ds, 99.0)
    view = _viewer(monkeypatch, ws, ds)
    try:
        orchestrator = view.overlay_orchestrator
        render_pair = orchestrator.render_pair
        drawn = []
        monkeypatch.setattr(orchestrator, "render_pair",
                            lambda base: drawn.append(orchestrator.view_rectified) or render_pair(base))
        view._handle_rectified_toggle(True)
        assert drawn == [True]
        assert view.view_state.view_rectified
    finally:
        vh.close_viewer(view)

    view = _viewer(monkeypatch, ws, ds)
    try:
        assert view.view_state.view_rectified and view.overlay_orchestrator.view_rectified
    finally:
        vh.close_viewer(view)


def test_clearing_the_default_keeps_an_imported_calibration(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    _workspace(ws, _default_dataset(ws))
    ds = vh.make_dataset(ws / "ds", BASES)
    view = _viewer(monkeypatch, ws, ds)
    try:
        imported = tmp_path / "imported.yaml"
        save_yaml(imported, {"channels": {"lwir": _camera(50.0), "visible": _camera(50.0)}, "extrinsic": EXTRINSIC})
        view.session.import_calibration(imported)
        matrices = dict(view.session.loaded_calibration.matrices)

        view._handle_clear_workspace_calibration()

        assert view.session.loaded_calibration.resolution.source is CalibrationSource.IMPORTED
        assert view.session.loaded_calibration.matrices == matrices
    finally:
        vh.close_viewer(view)


def test_closing_the_dataset_clears_the_calibration_status(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    _workspace(ws, _default_dataset(ws))
    ds = vh.make_dataset(ws / "ds", BASES)
    view = _viewer(monkeypatch, ws, ds)
    try:
        assert view._status_calibration_label.text() != ""
        other = tmp_path / "other_ws"
        other.mkdir()
        monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                            staticmethod(lambda *args, **kwargs: str(other)))

        view._handle_set_workspace()  # closes the open dataset

        assert view.session.loaded_calibration is None
        assert view._status_calibration_label.text() == ""
        assert view._status_calibration_label.toolTip() == ""
    finally:
        vh.close_viewer(view)


# ----------------------------------------------------------------------
# The calibration-source text (ui_messages.calibration_source_text)
# ----------------------------------------------------------------------

@pytest.mark.parametrize("source", list(CalibrationSource))
def test_every_calibration_source_has_a_text_with_and_without_a_name(source):
    from common.ui_messages import calibration_source_text

    for name in ("calib", None):
        text = calibration_source_text(source.value, name)
        assert text and "None" not in text
        assert calibration_source_text(source.value, name, "why").endswith(", cannot be used: why")
        assert calibration_source_text(source.value, name, broken=True).endswith(", cannot be used")


@pytest.mark.parametrize("source", [CalibrationSource.COLLECTION, CalibrationSource.WORKSPACE_DEFAULT])
def test_the_inherited_header_names_the_source_once_and_never_a_placeholder(source):
    from common.ui_messages import calibration_inherited_header

    header = calibration_inherited_header(source.value, "/mnt/labelling-machine/bremen", "today", "today")
    assert header.count("bremen") == 2  # the source text, then the charts: both with the short name
    assert "/mnt" not in header
    nameless = calibration_inherited_header(source.value, None, "today", "today")
    assert "—" not in nameless and "None" not in nameless


def test_the_source_is_named_the_same_way_everywhere(tmp_path):
    from common.ui_messages import calibration_source_name

    assert calibration_source_name("col/seq") == "col/seq"  # relative to the workspace
    assert calibration_source_name("/mnt/labelling-machine/calib") == "calib"  # outside it
    assert calibration_source_name(".", tmp_path / "ws") == "ws"  # the workspace root itself
    assert calibration_source_name(None) is None and calibration_source_name(".") is None


def test_a_default_set_at_the_workspace_root_is_named_after_the_workspace(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    _write_intrinsic(ws, 99.0)
    save_yaml(ws / CONFIG.calibration_extrinsic_filename, EXTRINSIC)
    _workspace(ws, {"intrinsic_path": CONFIG.calibration_intrinsic_filename,
                    "extrinsic_path": CONFIG.calibration_extrinsic_filename, "source_dataset": "."})
    ds = vh.make_dataset(ws / "ds", BASES)
    view = _viewer(monkeypatch, ws, ds)
    try:
        resolution = view.session.loaded_calibration.resolution
        assert resolution.source is CalibrationSource.WORKSPACE_DEFAULT
        assert view._status_calibration_label.text() == "Calibration: inherited from ws (workspace default)"
    finally:
        vh.close_viewer(view)


def test_a_malformed_workspace_settings_file_never_shows_none(tmp_path, monkeypatch):
    """The settings file cannot be read: the default has no source dataset to name."""
    from frontend.widgets.calibration_check_dialog import CalibrationCheckDialog
    from frontend.widgets.export_dialog import _CALIBRATION_COLUMN, _PATH_ROLE, ExportDialog

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / CONFIG.workspace_settings_filename).write_text("calibration: [unclosed\n", encoding="utf-8")
    ds = vh.make_dataset(ws / "ds", BASES)
    view = _viewer(monkeypatch, ws, ds)
    try:
        resolution = view.session.loaded_calibration.resolution
        assert resolution.source is CalibrationSource.WORKSPACE_DEFAULT and resolution.broken
        assert resolution.source_dataset is None

        status = view._status_calibration_label.text()
        assert status.startswith("Calibration: inherited from the workspace default, cannot be used: ")
        assert "None" not in status

        dialog = ExportDialog(ws)
        cells = {}
        for i in range(dialog.tree.topLevelItemCount()):
            item = dialog.tree.topLevelItem(i)
            cells[Path(item.data(0, _PATH_ROLE)).name] = item.text(_CALIBRATION_COLUMN)
        assert cells["ds"] == "inherited from the workspace default, cannot be used"
        dialog.deleteLater()

        report = CalibrationCheckDialog(None, view.session.loaded_calibration)
        header = "\n".join(text for text, _color in report._header_lines())
        assert header.startswith("Calibration: inherited from the workspace default, cannot be used: ")
        assert "None" not in header
        report.deleteLater()

        view._handle_set_workspace_calibration()  # refused: the calibration is not the dataset's own
        _title, text = view.test_messages[-1]
        assert "inherited from the workspace default" in text and "None" not in text

        # Compute calibration says plainly that the inherited calibration is not in use
        detail = _intrinsic_solve_detail(view, monkeypatch)
        assert detail.startswith("⚠ This dataset has no calibration of its own and cannot use the "
                                 "calibration inherited from the workspace default: ")
        assert "None" not in detail
        assert "None" not in repr(view._build_calibration_info())  # outliers dialog
    finally:
        vh.close_viewer(view)


def test_an_import_refreshes_an_open_report(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    _workspace(ws, _default_dataset(ws))
    ds = vh.make_dataset(ws / "ds", BASES)
    view = _viewer(monkeypatch, ws, ds)
    try:
        view._handle_show_calibration_dialog()
        report = view._calibration_report_dialog
        assert report.resolution.source is CalibrationSource.WORKSPACE_DEFAULT
        imported = tmp_path / "imported.yaml"
        save_yaml(imported, {"channels": {"lwir": _camera(50.0), "visible": _camera(50.0)}, "extrinsic": EXTRINSIC})
        monkeypatch.setattr(QFileDialog, "getOpenFileName",
                            staticmethod(lambda *args, **kwargs: (str(imported), "")))

        view.ui.action_import_calibration.trigger()

        assert report.resolution.source is CalibrationSource.IMPORTED
        assert view._status_calibration_label.text() == "Calibration: imported for this session from imported.yaml"
        report.close()
    finally:
        vh.close_viewer(view)
