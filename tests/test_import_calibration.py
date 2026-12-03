"""Calibration > Import calibration data in the real viewer (offscreen).

An imported file replaces the whole calibration of the session: its intrinsics and extrinsic
go where the overlay, the alignment and the stats read them (the session's
loaded_calibration). A file without every channel's intrinsics and the extrinsic is
refused with a message naming what is missing, and the calibration in use stays.
"""
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QFileDialog

import viewer_harness as vh

CAMERA = [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]
DISTORTION = [0.1, -0.05, 0.0, 0.0, 0.0]
ROTATION = np.eye(3).tolist()
TRANSLATION = [0.12, 0.0, 0.0]


@pytest.fixture
def viewer(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    ds = vh.make_dataset(ws / "ds", ["b1", "b2"])
    vh.prepare_dataset(ds, {})
    view = vh.open_viewer(monkeypatch, ws)
    view._load_dataset(ds)
    yield view
    vh.close_viewer(view)


def _import(viewer, monkeypatch, path: Path) -> None:
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        staticmethod(lambda *args, **kwargs: (str(path), "")))
    viewer.ui.action_import_calibration.trigger()


def _camera() -> dict:
    return {"camera_matrix": CAMERA, "distortion": DISTORTION, "image_size": [640, 480]}


def _write_payload(path: Path, *, extrinsic: bool) -> Path:
    payload = {"channels": {"lwir": _camera(), "visible": _camera()}}
    if extrinsic:
        payload["extrinsic"] = {"rotation": ROTATION, "translation": TRANSLATION, "baseline": 0.12}
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_import_applies_the_whole_calibration_of_the_file(viewer, monkeypatch, tmp_path):
    assert viewer.session.calibration_extrinsic is None

    _import(viewer, monkeypatch, _write_payload(tmp_path / "calib.yaml", extrinsic=True))

    session = viewer.session
    assert session.calibration_extrinsic == {"rotation": ROTATION, "translation": TRANSLATION, "baseline": 0.12}
    assert session.calibration_matrices("lwir") == _camera()
    assert session.calibration_matrices("visible") == _camera()
    assert viewer._status_calibration_label.text() == "Calibration: imported for this session from calib.yaml"


def test_import_without_the_extrinsic_is_refused(viewer, monkeypatch, tmp_path):
    before = viewer.session.loaded_calibration
    matrices = dict(viewer.session.loaded_calibration.matrices)

    _import(viewer, monkeypatch, _write_payload(tmp_path / "calib.yaml", extrinsic=False))

    _title, text = viewer.test_messages[-1]
    assert text.startswith("The calibration was not imported:")
    assert "does not hold a complete calibration: it lacks the extrinsic ('extrinsic' section)" in text
    assert viewer.session.loaded_calibration is before
    assert viewer.session.loaded_calibration.matrices == matrices
    assert viewer.session.calibration_extrinsic is None
