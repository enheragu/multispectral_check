"""The export applies the calibration calibration_resolver gives each dataset and records it.

- Each dataset's .export_info.yaml entry carries its CalibrationResolution record; the
  top-level ``calibrations`` map keeps the content of every calibration applied, once.
- A dataset's calibration comes from one level: own intrinsics never take the default's extrinsic.
- A broken calibration a transform needs is a dataset error, not a skip.
- Images that are not the calibrated size are a dataset error when the export uses the
  calibration (a requested transform, or the label projection between channels); a calibration
  nothing uses is left out, as a broken one is, whatever its size. An undistortion that fails is a
  per-image error. Nothing is ever written distorted.
- A corrupt .image_labels.yaml is a dataset error.
- The export dialog shows where each dataset's calibration comes from.
- A dataset reached through a symlink pointing outside the workspace cannot be resolved: the
  dialog still opens and shows it red, and the export reports it as a calibration error.
"""
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import pytest
import yaml

pytest.importorskip("PyQt6")

import viewer_harness as vh
from backend.services.export.exporter import (CALIBRATION_UNUSED, DatasetExportPlan, ExportRequest, ExportResult,
                                              run_export)
from backend.services.export.image_pipeline import TransformParams
from common.yaml_utils import save_yaml
from config import get_config

CONFIG = get_config()
BASES = ["b1", "b2"]
EXTRINSIC = {"rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
             "translation": [-0.05, 0.0, 0.0], "updated_at": "2026-11-02T08:00:00+00:00"}
BROKEN_DEFAULT = {"intrinsic_path": "/mnt/labelling-machine/calib/calibration_intrinsic.yaml",
                  "extrinsic_path": None, "source_dataset": "calib"}
ALIGNED = TransformParams(undistort=True, align_fov=True, parallax=True)


def _camera(fx: float, size=(16, 16)) -> Dict:
    return {"camera_matrix": [[fx, 0.0, 8.0], [0.0, fx, 8.0], [0.0, 0.0, 1.0]],
            "distortion": [0.0, 0.0, 0.0, 0.0, 0.0], "image_size": list(size)}


NO_TRANSFORM = TransformParams(undistort=False, align_fov=False, parallax=False)


def _write_calibration(folder: Path, fx: float, *, extrinsic: bool = True, size=(16, 16)) -> None:
    save_yaml(folder / CONFIG.calibration_intrinsic_filename, {
        "channels": {"lwir": _camera(fx, size), "visible": _camera(fx, size)},
        "updated_at": "2026-11-01T10:00:00Z",
    })
    if extrinsic:
        save_yaml(folder / CONFIG.calibration_extrinsic_filename, EXTRINSIC)


def _workspace(ws: Path, calibration: Optional[Dict]) -> None:
    ws.mkdir(parents=True, exist_ok=True)
    save_yaml(ws / CONFIG.workspace_settings_filename, {"version": 1, "calibration": calibration or {}})


def _default_dataset(ws: Path, fx: float = 99.0, size=(16, 16), extrinsic: bool = True) -> Dict:
    """A dataset 'calib' with its calibration files, to be set as the workspace default."""
    calib = vh.make_dataset(ws / "calib", BASES)
    _write_calibration(calib, fx, size=size, extrinsic=extrinsic)
    return {"intrinsic_path": f"calib/{CONFIG.calibration_intrinsic_filename}",
            "extrinsic_path": f"calib/{CONFIG.calibration_extrinsic_filename}" if extrinsic else None,
            "source_dataset": "calib"}


def _export(ws: Path, out: Path, names: List[str], params: TransformParams = ALIGNED,
            channels=("lwir", "visible")) -> ExportResult:
    request = ExportRequest(
        workspace_path=ws,
        output_dir=out,
        datasets=[DatasetExportPlan(dataset_path=ws / name, relative_path=Path(name)) for name in names],
        channels=channels,
        params=params,
    )
    return run_export(request)


def _info(result: ExportResult) -> Dict:
    return yaml.safe_load((result.output_root / ".export_info.yaml").read_text(encoding="utf-8"))


def _images(result: ExportResult) -> List[str]:
    return sorted(p.relative_to(result.output_root).as_posix() for p in result.output_root.rglob("*.png"))


def test_each_dataset_records_its_own_calibration_and_the_map_keeps_both(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    _workspace(ws, _default_dataset(ws))
    _write_calibration(vh.make_dataset(ws / "own", BASES), 50.0)
    vh.make_dataset(ws / "inherits", BASES)

    result = _export(ws, tmp_path / "out", ["own", "inherits"])

    assert [r.error for r in result.datasets] == [None, None]
    assert result.total_images == 8
    info = _info(result)
    records = {d["path"]: d["calibration"] for d in info["datasets"]}
    assert (records["own"]["source"], records["own"]["source_dataset"]) == ("own", "own")
    assert (records["inherits"]["source"], records["inherits"]["source_dataset"]) == ("workspace_default", "calib")
    assert records["inherits"]["intrinsic"]["file"] == CONFIG.calibration_intrinsic_filename
    assert [d["calibration_not_applied"] for d in info["datasets"]] == [None, None]  # both applied

    calibrations = info["calibrations"]
    assert len(calibrations) == 2
    for record in records.values():
        key = f"{record['intrinsic']['sha256']}+{record['extrinsic']['sha256']}"
        entry = calibrations[key]
        assert set(entry) >= {"lwir", "visible", "extrinsic", "homography_export",
                              "square_size_mm", "square_size_origin"}
        assert entry["homography_export"] is not None
    own_key = f"{records['own']['intrinsic']['sha256']}+{records['own']['extrinsic']['sha256']}"
    assert calibrations[own_key]["lwir"]["camera_matrix"][0][0] == 50.0
    assert "calibration" not in info  # no "first dataset is representative" block


def test_own_intrinsics_never_take_the_default_extrinsic(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    _workspace(ws, _default_dataset(ws))
    _write_calibration(vh.make_dataset(ws / "own", BASES), 50.0, extrinsic=False)

    aligned = _export(ws, tmp_path / "aligned", ["own"])
    report = aligned.datasets[0]
    assert report.skipped_no_calibration and report.error is None
    assert report.calibration["source"] == "own" and report.calibration["extrinsic"] is None
    assert _images(aligned) == []

    undistorted = _export(ws, tmp_path / "undistorted", ["own"],
                          params=TransformParams(undistort=True, align_fov=False, parallax=False))
    assert undistorted.datasets[0].images_lwir == 2
    (key, entry), = _info(undistorted)["calibrations"].items()
    assert key.endswith("+none") and entry["extrinsic"] is None
    assert entry["lwir"]["camera_matrix"][0][0] == 50.0


def test_a_broken_default_needed_by_the_alignment_is_an_error(tmp_path):
    ws = tmp_path / "ws"
    _workspace(ws, BROKEN_DEFAULT)
    vh.make_dataset(ws / "inherits", BASES)

    result = _export(ws, tmp_path / "out", ["inherits"])

    report = result.datasets[0]
    assert not report.skipped_no_calibration
    assert report.error.startswith("calibration: ") and BROKEN_DEFAULT["intrinsic_path"] in report.error
    assert report.calibration["source"] == "workspace_default" and report.calibration["problem"]
    assert _images(result) == []
    assert _info(result)["calibrations"] == {}


def test_images_of_another_size_than_the_calibration_are_a_dataset_error(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    _workspace(ws, _default_dataset(ws, size=(32, 24)))
    vh.make_dataset(ws / "inherits", BASES)

    result = _export(ws, tmp_path / "out", ["inherits"])

    report = result.datasets[0]
    assert report.error.startswith("calibration: ") and "16x16" in report.error and "32x24" in report.error
    assert _images(result) == []


def test_a_calibration_of_another_size_projecting_labels_is_a_dataset_error(tmp_path):
    # No transform requested, but a complete calibration projects the labels between channels.
    ws = tmp_path / "ws"
    ws.mkdir()
    _workspace(ws, _default_dataset(ws, size=(32, 24)))
    vh.make_dataset(ws / "inherits", BASES)

    result = _export(ws, tmp_path / "out", ["inherits"], params=NO_TRANSFORM)

    report = result.datasets[0]
    assert report.error.startswith("calibration: ") and "32x24" in report.error
    assert _images(result) == []


@pytest.fixture
def export_warnings(monkeypatch) -> List[str]:
    from backend.services.export import exporter

    warnings: List[str] = []
    monkeypatch.setattr(exporter, "log_warning", lambda msg, prefix="": warnings.append(msg))
    return warnings


def test_a_calibration_nothing_uses_is_left_out_whatever_its_size(tmp_path, export_warnings):
    # Intrinsics only (no label projection) and no transform requested: its size does not matter.
    ws = tmp_path / "ws"
    ws.mkdir()
    _workspace(ws, _default_dataset(ws, size=(32, 24), extrinsic=False))
    vh.make_dataset(ws / "inherits", BASES)

    result = _export(ws, tmp_path / "out", ["inherits"], params=NO_TRANSFORM)

    report = result.datasets[0]
    assert report.error is None and report.image_errors == 0
    assert report.images_lwir == report.images_visible == 2
    assert report.calibration["source"] == "workspace_default"  # what it resolves to, recorded
    entry = _info(result)["datasets"][0]
    assert entry["calibration"]["problem"] is None
    assert entry["calibration_not_applied"] == CALIBRATION_UNUSED  # and why it was not applied
    assert _info(result)["calibrations"] == {}
    assert export_warnings == [f"inherits: exported without calibration: {CALIBRATION_UNUSED}"]


def test_a_broken_calibration_nothing_needs_is_left_out_the_same_way(tmp_path, export_warnings):
    ws = tmp_path / "ws"
    _workspace(ws, BROKEN_DEFAULT)
    vh.make_dataset(ws / "inherits", BASES)

    result = _export(ws, tmp_path / "out", ["inherits"], params=NO_TRANSFORM)

    report = result.datasets[0]
    assert report.error is None and report.images_lwir == 2
    assert report.calibration["problem"]
    assert _info(result)["datasets"][0]["calibration_not_applied"] == report.calibration["problem"]
    assert _info(result)["calibrations"] == {}
    assert export_warnings == [f"inherits: exported without calibration: {report.calibration['problem']}"]


def test_a_failed_undistortion_is_a_per_image_error_and_writes_nothing(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    _workspace(ws, _default_dataset(ws))
    vh.make_dataset(ws / "inherits", BASES)

    def _fail(*args, **kwargs):
        raise cv2.error("remap failed")

    monkeypatch.setattr(cv2, "remap", _fail)
    result = _export(ws, tmp_path / "out", ["inherits"],
                     params=TransformParams(undistort=True, align_fov=False, parallax=False))

    report = result.datasets[0]
    assert report.error is None
    assert report.image_errors == 4  # 2 pairs x 2 channels
    assert report.images_lwir == report.images_visible == 0
    assert _images(result) == []
    assert _info(result)["datasets"][0]["image_errors"] == 4


def test_a_corrupt_image_labels_file_is_a_dataset_error(tmp_path):
    ws = tmp_path / "ws"
    _workspace(ws, None)
    ds = vh.make_dataset(ws / "ds", BASES)
    (ds / CONFIG.dataset_cache_filename).write_text("marks: {b1: [\n", encoding="utf-8")

    result = _export(ws, tmp_path / "out", ["ds"], params=TransformParams(undistort=False, align_fov=False))

    assert CONFIG.dataset_cache_filename in result.datasets[0].error
    assert _images(result) == []


# ----------------------------------------------------------------------
# Export dialog
# ----------------------------------------------------------------------

def _leaves(dialog) -> Dict[str, object]:
    """The dialog's dataset (leaf) items by folder name."""
    from frontend.widgets.export_dialog import _PATH_ROLE

    leaves = {}

    def _walk(item):
        if item.childCount() == 0:
            leaves[Path(item.data(0, _PATH_ROLE)).name] = item
        for i in range(item.childCount()):
            _walk(item.child(i))

    for i in range(dialog.tree.topLevelItemCount()):
        _walk(dialog.tree.topLevelItem(i))
    return leaves


@pytest.fixture
def qt_app(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)


def test_the_dialog_shows_where_each_calibration_comes_from(tmp_path, qt_app):
    from PyQt6.QtGui import QColor

    from frontend.widgets import style
    from frontend.widgets.export_dialog import ExportDialog

    ws = tmp_path / "ws"
    ws.mkdir()
    _workspace(ws, _default_dataset(ws))
    _write_calibration(vh.make_dataset(ws / "own", BASES), 50.0)
    vh.make_dataset(ws / "inherits", BASES)
    broken_ws = tmp_path / "broken_ws"
    _workspace(broken_ws, BROKEN_DEFAULT)
    vh.make_dataset(broken_ws / "inherits", BASES)

    dialog = ExportDialog(ws)
    leaves = _leaves(dialog)
    assert leaves["own"].text(3) == "own calibration"
    assert leaves["inherits"].text(3) == "inherited from calib (workspace default)"
    assert leaves["calib"].text(3) == "own calibration"
    dialog.deleteLater()

    dialog = ExportDialog(broken_ws)
    item = _leaves(dialog)["inherits"]
    # A short cell; why it cannot be used is in the tooltip
    assert item.text(3) == "inherited from calib (workspace default), cannot be used"
    assert item.foreground(3).color() == QColor(style.TEXT_ERROR)
    assert BROKEN_DEFAULT["intrinsic_path"] in item.toolTip(3)
    plans, excluded = dialog._gather_selected_datasets(ALIGNED, ("lwir", "visible"))
    assert plans == [] and len(excluded) == 1 and "inherits: calibration: " in excluded[0]
    dialog.deleteLater()


def _symlinked_workspace(tmp_path: Path) -> Path:
    """A workspace whose dataset 'linked' is a symlink to a dataset outside it."""
    ws = tmp_path / "ws"
    ws.mkdir()
    _workspace(ws, _default_dataset(ws))
    target = vh.make_dataset(tmp_path / "elsewhere" / "linked", BASES)
    (ws / "linked").symlink_to(target, target_is_directory=True)
    return ws


def test_a_symlinked_dataset_is_a_calibration_error_not_a_crash(tmp_path):
    ws = _symlinked_workspace(tmp_path)

    result = _export(ws, tmp_path / "out", ["linked", "calib"])

    linked, calib = result.datasets
    assert linked.error is not None and linked.error.startswith("calibration: ")
    assert "not inside the workspace" in linked.error
    assert linked.calibration["source"] == "none" and linked.calibration["problem"]
    assert calib.error is None
    assert not any(path.startswith("linked/") for path in _images(result))


def test_the_dialog_opens_with_a_symlinked_dataset_and_shows_it_red(tmp_path, qt_app):
    from PyQt6.QtGui import QColor

    from frontend.widgets import style
    from frontend.widgets.export_dialog import ExportDialog

    ws = _symlinked_workspace(tmp_path)

    dialog = ExportDialog(ws)
    item = _leaves(dialog)["linked"]
    assert item.text(3) == "calibration could not be determined, cannot be used"
    assert item.foreground(3).color() == QColor(style.TEXT_ERROR)
    assert "not inside the workspace" in item.toolTip(3)
    plans, excluded = dialog._gather_selected_datasets(ALIGNED, ("lwir", "visible"))
    assert [plan.relative_path for plan in plans] == [Path("calib")]
    assert len(excluded) == 1 and excluded[0].startswith("linked: calibration: ")
    dialog.deleteLater()
