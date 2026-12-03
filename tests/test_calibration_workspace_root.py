"""Every caller resolves a dataset's calibration against the same workspace root.

A workspace without a settings file (the service writes one only when a default or a square
size is saved) has no root the resolver can find by itself: the GUI session, the report, the
export and the stereo export all use the GUI's workspace, so calibration files at or above
the workspace root are never used and a collection's files below it are, the same way for all.
A folder in no known workspace has no bound, so a loose collection's children still use its
files, and an import resolves against the same root as a reload.
"""
from pathlib import Path

import pytest

pytest.importorskip("PyQt6")

import viewer_harness as vh
from backend.services.calibration.calibration_resolver import (SQUARE_SIZE_FROM_WORKSPACE, CalibrationSource,
                                                               effective_square_size_mm)
from backend.services.dataset_session import DatasetSession
from backend.services.export.exporter import resolve_export_calibration
from backend.services.stereo_alignment_export import (PARALLAX_SOURCE_AUTO, _child_using_other_calibration,
                                                      export_stereo_alignment)
from backend.services.workspace_config import WorkspaceConfigService, find_workspace_root
from common.yaml_utils import save_yaml
from config import get_config
from frontend.widgets.calibration_check_dialog import CalibrationCheckDialog

CONFIG = get_config()
BASES = ["b1", "b2"]
CAMERA = {"camera_matrix": [[20.0, 0.0, 8.0], [0.0, 20.0, 8.0], [0.0, 0.0, 1.0]],
          "distortion": [0.0, 0.0, 0.0, 0.0, 0.0], "image_size": [16, 16]}
EXTRINSIC = {"rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], "translation": [-0.05, 0.0, 0.0]}


@pytest.fixture(autouse=True)
def fresh_workspace_service(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    monkeypatch.setattr(WorkspaceConfigService, "_instance", None)


def _calibration_files(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    save_yaml(folder / CONFIG.calibration_intrinsic_filename, {"channels": {"lwir": CAMERA, "visible": CAMERA}})
    save_yaml(folder / CONFIG.calibration_extrinsic_filename, EXTRINSIC)


def _workspace_without_settings(tmp_path: Path) -> Path:
    """A workspace with calibration files at its root and in the folder above it, and no settings file."""
    drive = tmp_path / "drive"
    ws = drive / "ws"
    _calibration_files(drive)
    _calibration_files(ws)
    return ws


def test_gui_report_and_export_resolve_the_same_without_a_settings_file(tmp_path, monkeypatch):
    ws = _workspace_without_settings(tmp_path)
    ds = vh.make_dataset(ws / "ds", BASES)
    child = vh.make_dataset(ws / "col" / "child", BASES)
    assert find_workspace_root(child) is None

    view = vh.open_viewer(monkeypatch, ws)
    try:
        for folder in (ds, child):
            view._load_dataset(folder)
            gui = view.session.loaded_calibration.resolution
            report = CalibrationCheckDialog(None, view.session.loaded_calibration).resolution
            export = resolve_export_calibration(folder, ws)

            assert gui.source is CalibrationSource.NONE  # the files at and above the root are not used
            assert report == gui == export

        # A collection's files below the root are used, by every caller alike.
        _calibration_files(ws / "col")
        view._load_dataset(child)
        gui = view.session.loaded_calibration.resolution
        assert gui.source is CalibrationSource.COLLECTION and gui.source_dataset == "col"
        assert CalibrationCheckDialog(None, view.session.loaded_calibration).resolution == gui
        assert resolve_export_calibration(child, ws) == gui
        assert view.session.loaded_calibration.matrices["lwir"]["camera_matrix"] == CAMERA["camera_matrix"]
    finally:
        vh.close_viewer(view)


def test_the_stereo_export_checks_a_collection_s_children_against_the_same_root(tmp_path):
    ws = _workspace_without_settings(tmp_path)
    col = ws / "col"
    children = [vh.make_dataset(col / name, BASES) for name in ("a", "b")]
    session = DatasetSession()
    session.set_workspace_root(ws)
    try:
        assert session.load_collection(col)
        applied = session.loaded_calibration.resolution
        assert applied.source is CalibrationSource.NONE and applied.workspace_root == ws.resolve()
        # Each child resolves as the collection did: none picks the files at the workspace root.
        assert _child_using_other_calibration(applied, children) is None

        # A collection below the root with its own files: its children inherit them.
        _calibration_files(col)
        applied = session.reload_calibration()
        assert applied.source is CalibrationSource.OWN
        assert _child_using_other_calibration(applied, children) is None
        assert _export_alignment(col, session, children)

        # A child with its own files does not share the collection's calibration.
        save_yaml(children[1] / CONFIG.calibration_intrinsic_filename,
                  {"channels": {"lwir": CAMERA, "visible": {**CAMERA, "image_size": [32, 32]}}})
        assert "child 'b' uses another calibration (own" in _child_using_other_calibration(applied, children)
    finally:
        session.reset_state()


def _export_alignment(col: Path, session: DatasetSession, children) -> bool:
    return export_stereo_alignment(
        col, session.loaded_calibration, parallax_h=0.0, parallax_v=0.0,
        parallax_source=PARALLAX_SOURCE_AUTO, apply_parallax=False, reference_depth_m=10.0,
        square_size_mm=None, child_dirs=children)


def test_a_collection_in_no_known_workspace_keeps_its_children_and_its_alignment(tmp_path):
    """A loose calibration collection (opened from the recents, outside the GUI's workspace and
    below no settings file): its children use its files, opened with it or alone, and the
    stereo alignment at its root is written, never refused or removed."""
    ws = tmp_path / "ws"
    ws.mkdir()
    col = tmp_path / "loose" / "col"
    children = [vh.make_dataset(col / name, BASES) for name in ("a", "b")]
    _calibration_files(col)
    assert find_workspace_root(col) is None
    session = DatasetSession()
    session.set_workspace_root(ws)
    try:
        assert session.load_collection(col)
        applied = session.loaded_calibration.resolution
        assert applied.source is CalibrationSource.OWN and applied.workspace_root is None
        assert _child_using_other_calibration(applied, children) is None
        assert _export_alignment(col, session, children)
        assert (col / CONFIG.stereo_alignment_filename).is_file()

        session.reset_state()
        assert session.load(children[0])
        child = session.loaded_calibration.resolution
        assert child.source is CalibrationSource.COLLECTION and child.source_dir == col.resolve()
        assert session.loaded_calibration.matrices["lwir"]["camera_matrix"] == CAMERA["camera_matrix"]
    finally:
        session.reset_state()


def test_a_dataset_outside_the_gui_workspace_resolves_without_it(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    loose = vh.make_dataset(tmp_path / "elsewhere" / "ds", BASES)
    _calibration_files(loose.parent)
    session = DatasetSession()
    session.set_workspace_root(ws)
    try:
        assert session.load(loose)
        resolution = session.loaded_calibration.resolution
        # In no known workspace: nothing bounds the walk, its parent's files are its calibration.
        assert resolution.source is CalibrationSource.COLLECTION and resolution.workspace_root is None
        assert resolution.source_dir == loose.parent.resolve()
    finally:
        session.reset_state()


def test_an_import_resolves_against_the_same_root_as_a_reload(tmp_path):
    """Outside the GUI's workspace but below a settings file, an import keeps that workspace
    (its square size applies) exactly as a reload does."""
    ws = tmp_path / "ws"
    other = tmp_path / "other"
    other.mkdir()
    ws.mkdir()
    save_yaml(other / CONFIG.workspace_settings_filename, {"version": 1, "calibration": {"square_size_mm": 42.0}})
    ds = vh.make_dataset(other / "ds", BASES)
    imported = tmp_path / "calib.yaml"
    save_yaml(imported, {"channels": {"lwir": CAMERA, "visible": CAMERA}, "extrinsic": EXTRINSIC})
    session = DatasetSession()
    session.set_workspace_root(ws)
    try:
        assert session.load(ds)
        assert session.loaded_calibration.resolution.workspace_root == other.resolve()
        assert session.import_calibration(imported).workspace_root == other.resolve()
        assert effective_square_size_mm(session.loaded_calibration) == (42.0, SQUARE_SIZE_FROM_WORKSPACE)
    finally:
        session.reset_state()
