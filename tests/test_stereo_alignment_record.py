""".stereo_alignment.yaml records the calibration applied and where the parallax came from.

- It holds the resolution's record(): an inheriting dataset names the workspace default.
- ``parallax_source`` is ``auto`` until the parallax is fine-tuned in the GUI (Shift+WASD).
- At a collection root it is written only when every child resolves to the same calibration;
  a root file left from when they agreed is removed, and the removal is logged.
- An imported calibration is session-only: the file is neither rewritten nor removed (in the
  viewer too, after an import and a parallax fine-tune).
"""
from pathlib import Path
from typing import Dict

import pytest
import yaml

pytest.importorskip("PyQt6")

import viewer_harness as vh
from backend.services.calibration.calibration_resolver import (load_calibration, load_imported_calibration,
                                                               resolve_calibration)
from backend.services.stereo_alignment_export import (PARALLAX_SOURCE_AUTO, PARALLAX_SOURCE_GUI_FINETUNED,
                                                      export_stereo_alignment)
from backend.services.workspace_config import WorkspaceConfigService
from common.yaml_utils import save_yaml
from config import get_config

CONFIG = get_config()
BASES = ["b1", "b2"]
EXTRINSIC = {"rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
             "translation": [-0.05, 0.0, 0.0]}


def _camera(fx: float) -> Dict:
    return {"camera_matrix": [[fx, 0.0, 8.0], [0.0, fx, 8.0], [0.0, 0.0, 1.0]],
            "distortion": [0.0, 0.0, 0.0, 0.0, 0.0], "image_size": [16, 16]}


def _write_calibration(folder: Path, fx: float) -> None:
    save_yaml(folder / CONFIG.calibration_intrinsic_filename,
              {"channels": {"lwir": _camera(fx), "visible": _camera(fx)}})
    save_yaml(folder / CONFIG.calibration_extrinsic_filename, EXTRINSIC)


def _workspace_with_default(ws: Path) -> None:
    """A workspace whose default calibration is the dataset 'calib'."""
    _write_calibration(vh.make_dataset(ws / "calib", BASES), 99.0)
    save_yaml(ws / CONFIG.workspace_settings_filename, {"version": 1, "calibration": {
        "intrinsic_path": f"calib/{CONFIG.calibration_intrinsic_filename}",
        "extrinsic_path": f"calib/{CONFIG.calibration_extrinsic_filename}",
        "source_dataset": "calib",
    }})


def _export(folder: Path, **kwargs) -> bool:
    return export_stereo_alignment(
        folder, load_calibration(resolve_calibration(folder)), parallax_h=2.0, parallax_v=0.0,
        apply_parallax=True, reference_depth_m=10.0, square_size_mm=30.0, **kwargs,
    )


def _written(folder: Path) -> Dict:
    return yaml.safe_load((folder / CONFIG.stereo_alignment_filename).read_text(encoding="utf-8"))


def test_an_inheriting_dataset_names_the_default_source(tmp_path):
    ws = tmp_path / "ws"
    _workspace_with_default(ws)
    ds = vh.make_dataset(ws / "ds", BASES)

    assert _export(ds, parallax_source=PARALLAX_SOURCE_GUI_FINETUNED)

    written = _written(ds)
    assert written["calibration"]["source"] == "workspace_default"
    assert written["calibration"]["source_dataset"] == "calib"
    assert written["calibration"]["intrinsic"]["file"] == CONFIG.calibration_intrinsic_filename
    assert written["parallax_source"] == PARALLAX_SOURCE_GUI_FINETUNED


def test_a_collection_root_is_written_only_when_its_children_share_its_calibration(tmp_path, monkeypatch):
    from backend.services import stereo_alignment_export

    warnings = []
    monkeypatch.setattr(stereo_alignment_export, "log_warning", lambda msg, prefix="": warnings.append(msg))
    ws = tmp_path / "ws"
    ws.mkdir()
    save_yaml(ws / CONFIG.workspace_settings_filename, {"version": 1})
    col = ws / "col"
    children = [vh.make_dataset(col / name, BASES) for name in ("child1", "child2")]
    _write_calibration(col, 50.0)
    _write_calibration(children[1], 70.0)
    target = col / CONFIG.stereo_alignment_filename

    assert not _export(col, parallax_source=PARALLAX_SOURCE_AUTO, child_dirs=children)
    assert not target.exists()

    for path in children[1].glob("calibration_*.yaml"):
        path.unlink()
    assert _export(col, parallax_source=PARALLAX_SOURCE_AUTO, child_dirs=children)
    assert _written(col)["calibration"]["source"] == "own"  # the collection's own files

    # Once the children differ again, the root file no longer speaks for them: it is removed.
    _write_calibration(children[1], 70.0)
    assert warnings == []
    assert not _export(col, parallax_source=PARALLAX_SOURCE_AUTO, child_dirs=children)
    assert not target.exists()
    assert len(warnings) == 1 and warnings[0].startswith(f"Removed stale {target}: child 'child2'")


def _imported_file(path: Path) -> Path:
    save_yaml(path, {"channels": {"lwir": _camera(80.0), "visible": _camera(80.0)},
                     "extrinsic": {"rotation": EXTRINSIC["rotation"], "translation": [-0.2, 0.01, 0.0]}})
    return path


@pytest.mark.parametrize("as_collection", [False, True], ids=["dataset", "collection"])
def test_an_imported_calibration_leaves_the_file_untouched(tmp_path, as_collection):
    ws = tmp_path / "ws"
    ws.mkdir()
    save_yaml(ws / CONFIG.workspace_settings_filename, {"version": 1})
    if as_collection:
        folder = ws / "col"
        children = [vh.make_dataset(folder / name, BASES) for name in ("child1", "child2")]
    else:
        folder = vh.make_dataset(ws / "ds", BASES)
        children = []
    _write_calibration(folder, 50.0)
    assert _export(folder, parallax_source=PARALLAX_SOURCE_AUTO, child_dirs=children)
    target = folder / CONFIG.stereo_alignment_filename
    before = target.read_bytes()

    imported = load_imported_calibration(_imported_file(tmp_path / "calib.yaml"), folder, ws)
    assert not export_stereo_alignment(
        folder, imported, parallax_h=5.0, parallax_v=1.0, parallax_source=PARALLAX_SOURCE_GUI_FINETUNED,
        apply_parallax=True, reference_depth_m=10.0, square_size_mm=30.0, child_dirs=children,
    )
    assert target.read_bytes() == before


# ----------------------------------------------------------------------
# Viewer
# ----------------------------------------------------------------------

def test_the_viewer_records_the_inherited_calibration_and_the_parallax_source(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    monkeypatch.setattr(WorkspaceConfigService, "_instance", None)
    ws = tmp_path / "ws"
    _workspace_with_default(ws)
    ds = vh.make_dataset(ws / "ds", BASES)
    col = ws / "col"
    children = [vh.make_dataset(col / name, BASES) for name in ("child1", "child2")]
    _write_calibration(children[1], 70.0)  # child1 inherits the default, child2 has its own

    viewer = vh.open_viewer(monkeypatch, ws)
    try:
        viewer._load_dataset(ds)
        vh.wait_for_workers()
        written = _written(ds)
        assert (written["calibration"]["source"], written["calibration"]["source_dataset"]) == (
            "workspace_default", "calib")
        assert written["parallax_source"] == PARALLAX_SOURCE_AUTO

        viewer._align_mode = "fov_focus"
        viewer._adjust_parallax(1.0, 0.0)
        assert _written(ds)["parallax_source"] == PARALLAX_SOURCE_GUI_FINETUNED
        viewer._reset_parallax()
        assert _written(ds)["parallax_source"] == PARALLAX_SOURCE_AUTO

        viewer._load_collection(col)
        vh.wait_for_workers()
        viewer._adjust_parallax(1.0, 0.0)  # refreshes the export of what is open: the collection root
        assert not (col / CONFIG.stereo_alignment_filename).exists()
    finally:
        vh.close_viewer(viewer)


@pytest.mark.parametrize("as_collection", [False, True], ids=["dataset", "collection"])
def test_the_viewer_keeps_the_file_after_an_import(tmp_path, monkeypatch, as_collection):
    from PyQt6.QtWidgets import QFileDialog

    vh.isolate_app_home(tmp_path, monkeypatch)
    monkeypatch.setattr(WorkspaceConfigService, "_instance", None)
    ws = tmp_path / "ws"
    ws.mkdir()
    save_yaml(ws / CONFIG.workspace_settings_filename, {"version": 1})
    if as_collection:
        folder = ws / "col"
        for name in ("child1", "child2"):
            vh.make_dataset(folder / name, BASES)
    else:
        folder = vh.make_dataset(ws / "ds", BASES)
    _write_calibration(folder, 50.0)
    imported = _imported_file(tmp_path / "calib.yaml")
    target = folder / CONFIG.stereo_alignment_filename

    viewer = vh.open_viewer(monkeypatch, ws)
    try:
        (viewer._load_collection if as_collection else viewer._load_dataset)(folder)
        vh.wait_for_workers()
        viewer._export_stereo_alignment_snapshot()
        before = target.read_bytes()

        monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *args, **kwargs: (str(imported), "")))
        viewer._align_mode = "fov_focus"
        viewer.ui.action_import_calibration.trigger()
        assert viewer.session.loaded_calibration.resolution.source.value == "imported"
        viewer._adjust_parallax(1.0, 0.0)
        viewer._export_stereo_alignment_snapshot()

        assert target.read_bytes() == before
    finally:
        vh.close_viewer(viewer)
