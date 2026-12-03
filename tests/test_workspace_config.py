"""Workspace settings (.workspace_config.yaml): kept keys, re-read on change, malformed files untouched."""
import os
from pathlib import Path

import pytest

from backend.services.workspace_config import WorkspaceConfigService, find_workspace_root
from common.yaml_utils import load_yaml, save_yaml
from config import get_config

CONFIG = get_config()


@pytest.fixture
def service(monkeypatch):
    """A fresh service: the singleton of the process is restored after the test."""
    monkeypatch.setattr(WorkspaceConfigService, "_instance", None)
    return WorkspaceConfigService()


def _settings(ws: Path) -> Path:
    return ws / CONFIG.workspace_settings_filename


def _calibration_files(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    intrinsic = folder / CONFIG.calibration_intrinsic_filename
    extrinsic = folder / CONFIG.calibration_extrinsic_filename
    intrinsic.write_text("channels: {}\n")
    extrinsic.write_text("rotation: []\n")
    return intrinsic, extrinsic


def _rewrite(path: Path, data) -> None:
    """Write the file as an external editor would and move its mtime, so the change is seen."""
    before = path.stat().st_mtime_ns if path.exists() else 0
    save_yaml(path, data)
    os.utime(path, ns=(before + 10**9, before + 10**9))


def test_set_default_keeps_square_size_and_unknown_keys_and_stores_relative_paths(tmp_path, service):
    ws = tmp_path / "ws"
    ws.mkdir()
    save_yaml(_settings(ws), {
        "version": 1,
        "calibration": {"intrinsic_path": None, "square_size_mm": 42.0, "note": "kept"},
        "future_section": {"a": 1},
    })
    intrinsic, extrinsic = _calibration_files(ws / "col" / "calib")
    service.set_workspace(ws)

    assert service.set_default_calibration(intrinsic, extrinsic, source_dataset=ws / "col" / "calib")

    saved = load_yaml(_settings(ws))
    assert saved["future_section"] == {"a": 1}
    assert saved["calibration"] == {
        "intrinsic_path": f"col/calib/{CONFIG.calibration_intrinsic_filename}",
        "extrinsic_path": f"col/calib/{CONFIG.calibration_extrinsic_filename}",
        "source_dataset": "col/calib",
        "square_size_mm": 42.0,
        "note": "kept",
    }
    assert service.default_calibration_status() == (service.config.calibration, None)

    assert service.clear_default_calibration()
    cleared = load_yaml(_settings(ws))["calibration"]
    assert cleared["intrinsic_path"] is None and cleared["source_dataset"] is None
    assert cleared["square_size_mm"] == 42.0 and cleared["note"] == "kept"


def test_set_default_requires_the_files_in_one_folder(tmp_path, service):
    ws = tmp_path / "ws"
    intrinsic, _ = _calibration_files(ws / "a")
    _, extrinsic = _calibration_files(ws / "b")
    service.set_workspace(ws)
    with pytest.raises(ValueError):
        service.set_default_calibration(intrinsic, extrinsic, source_dataset=ws / "a")
    with pytest.raises(ValueError):
        service.set_default_calibration(None, None)
    assert not _settings(ws).exists()


def test_an_edit_on_disk_is_read_again(tmp_path, service):
    ws = tmp_path / "ws"
    ws.mkdir()
    save_yaml(_settings(ws), {"version": 1, "calibration": {"square_size_mm": 30.0}})
    service.set_workspace(ws)
    assert service.config.calibration.square_size_mm == 30.0

    _rewrite(_settings(ws), {"version": 1, "calibration": {"square_size_mm": 55.0}})

    assert service.config.calibration.square_size_mm == 55.0


def test_a_malformed_file_reports_a_problem_and_is_never_overwritten(tmp_path, service):
    ws = tmp_path / "ws"
    ws.mkdir()
    _settings(ws).write_text("calibration: [unclosed\n")
    content = _settings(ws).read_bytes()
    intrinsic, extrinsic = _calibration_files(ws / "calib")
    service.set_workspace(ws)

    calib, problem = service.default_calibration_status()
    assert calib is None
    assert problem and str(_settings(ws)) in problem

    assert not service.save()
    assert not service.set_default_calibration(intrinsic, extrinsic, source_dataset=ws / "calib")
    assert not service.clear_default_calibration()
    assert _settings(ws).read_bytes() == content

    # Fixed by hand: read again and usable.
    _rewrite(_settings(ws), {"version": 1, "calibration": {"square_size_mm": 25.0}})
    assert service.default_calibration_status() == (None, None)
    assert service.set_default_calibration(intrinsic, extrinsic, source_dataset=ws / "calib")


def test_a_section_of_the_wrong_type_is_malformed_too(tmp_path, service):
    ws = tmp_path / "ws"
    ws.mkdir()
    save_yaml(_settings(ws), {"version": 1, "calibration": {"square_size_mm": "big"}})
    service.set_workspace(ws)
    calib, problem = service.default_calibration_status()
    assert calib is None and "square_size_mm" in problem
    assert not service.save()


def test_a_broken_default_is_reported_with_its_missing_path(tmp_path, service):
    ws = tmp_path / "ws"
    ws.mkdir()
    missing = "/media/nowhere/DATASETS1/calib/" + CONFIG.calibration_intrinsic_filename
    save_yaml(_settings(ws), {"version": 1, "calibration": {"intrinsic_path": missing, "source_dataset": "calib"}})
    service.set_workspace(ws)

    calib, problem = service.default_calibration_status()
    assert calib is not None and calib.intrinsic_path == Path(missing)
    assert missing in problem

    assert service.clear_default_calibration()  # a broken default can be cleared
    assert service.default_calibration_status() == (None, None)


def test_the_workspace_root_is_the_nearest_folder_with_settings(tmp_path):
    ws = tmp_path / "ws"
    child = ws / "col" / "sub" / "child"
    child.mkdir(parents=True)
    assert find_workspace_root(child) is None
    save_yaml(_settings(ws), {"version": 1})
    assert find_workspace_root(child) == ws.resolve()
    assert find_workspace_root(ws) == ws.resolve()
