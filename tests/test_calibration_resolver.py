"""calibration_resolver: which calibration a dataset uses, read as a whole from one level, never written."""
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple

import pytest

from backend.services.calibration.calibration_resolver import (SQUARE_SIZE_FROM_APP, SQUARE_SIZE_FROM_FILE,
                                                               SQUARE_SIZE_FROM_WORKSPACE, CalibrationReadError,
                                                               CalibrationSource, effective_square_size_mm,
                                                               load_calibration, resolve_calibration)
from backend.services.workspace_config import WorkspaceConfigService
from common.provenance import parse_iso
from common.yaml_utils import save_yaml
from config import get_config

CONFIG = get_config()
CAMERA = {"camera_matrix": [[20.0, 0.0, 8.0], [0.0, 20.0, 8.0], [0.0, 0.0, 1.0]],
          "distortion": [0.0, 0.0, 0.0, 0.0, 0.0], "image_size": [16, 12]}
EXTRINSIC = {"rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
             "translation": [-0.05, 0.0, 0.0], "updated_at": "2026-11-02T08:00:00+00:00"}


def _dataset(path: Path) -> Path:
    for channel in ("lwir", "visible"):
        (path / channel).mkdir(parents=True, exist_ok=True)
    return path


def _intrinsic(folder: Path, *, fx: float = 20.0, updated_at: str = "2026-11-01T10:00:00Z",
               square: Optional[Dict] = None) -> Path:
    camera = dict(CAMERA, camera_matrix=[[fx, 0.0, 8.0], [0.0, fx, 8.0], [0.0, 0.0, 1.0]])
    data = {"channels": {"lwir": camera, "visible": camera}, "pattern_size": [9, 6], "updated_at": updated_at}
    if square is not None:
        data["square_size"] = square
    path = folder / CONFIG.calibration_intrinsic_filename
    save_yaml(path, data)
    return path


def _extrinsic(folder: Path) -> Path:
    path = folder / CONFIG.calibration_extrinsic_filename
    save_yaml(path, EXTRINSIC)
    return path


def _workspace(ws: Path, calibration: Optional[Dict] = None) -> Path:
    ws.mkdir(parents=True, exist_ok=True)
    save_yaml(ws / CONFIG.workspace_settings_filename, {"version": 1, "calibration": calibration or {}})
    return ws


def _default_from(ws: Path, rel: str, *, extrinsic: bool = True) -> Dict:
    folder = _dataset(ws / rel)
    _intrinsic(folder, fx=99.0)
    if extrinsic:
        _extrinsic(folder)
    return {
        "intrinsic_path": f"{rel}/{CONFIG.calibration_intrinsic_filename}",
        "extrinsic_path": f"{rel}/{CONFIG.calibration_extrinsic_filename}" if extrinsic else None,
        "source_dataset": rel,
    }


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_state(root: Path) -> Dict[Path, Tuple[int, int]]:
    return {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in root.rglob("*")}


# ----------------------------------------------------------------------
# Levels
# ----------------------------------------------------------------------

def test_own_files_are_the_source(tmp_path):
    ws = _workspace(tmp_path / "ws")
    ds = _dataset(ws / "dsA")
    intrinsic, extrinsic = _intrinsic(ds), _extrinsic(ds)

    res = resolve_calibration(ds)

    assert res.source is CalibrationSource.OWN and not res.inherited and not res.broken
    assert res.source_dir == ds.resolve() and res.source_dataset == "dsA"
    assert res.intrinsic.path == intrinsic.resolve() and res.intrinsic.sha256 == _sha(intrinsic)
    assert res.extrinsic.path == extrinsic.resolve() and res.extrinsic.sha256 == _sha(extrinsic)
    assert res.intrinsic.solved_at == datetime(2026, 11, 1, 10, 0, tzinfo=timezone.utc)
    assert res.intrinsic.solved_at_raw == "2026-11-01T10:00:00Z"


def test_own_intrinsic_only_never_mixes_in_the_default_extrinsic(tmp_path):
    ws = tmp_path / "ws"
    _workspace(ws, _default_from(ws, "calib"))
    ds = _dataset(ws / "dsA")
    _intrinsic(ds)

    res = resolve_calibration(ds)

    assert res.source is CalibrationSource.OWN
    assert res.intrinsic is not None and res.extrinsic is None
    loaded = load_calibration(res)
    assert loaded.extrinsic is None
    assert loaded.matrices["lwir"]["camera_matrix"][0][0] == 20.0


def test_without_own_files_the_workspace_default_is_used(tmp_path):
    ws = tmp_path / "ws"
    _workspace(ws, _default_from(ws, "col/calib"))
    ds = _dataset(ws / "dsA")

    res = resolve_calibration(ds)

    assert res.source is CalibrationSource.WORKSPACE_DEFAULT and res.inherited
    assert res.source_dataset == "col/calib"
    assert res.source_dir == (ws / "col" / "calib").resolve()
    default_intrinsic = ws / "col" / "calib" / CONFIG.calibration_intrinsic_filename
    assert res.intrinsic.sha256 == _sha(default_intrinsic)
    loaded = load_calibration(res)
    assert loaded.matrices["visible"]["camera_matrix"][0][0] == 99.0
    assert loaded.extrinsic["translation"] == EXTRINSIC["translation"]
    assert loaded.pattern_size == (9, 6)
    assert loaded.image_size == {"lwir": (16, 12), "visible": (16, 12)}


def test_the_default_source_dataset_resolves_to_its_own_files(tmp_path):
    ws = tmp_path / "ws"
    _workspace(ws, _default_from(ws, "calib"))
    res = resolve_calibration(ws / "calib")
    assert res.source is CalibrationSource.OWN and res.source_dataset == "calib"


def test_a_collection_child_uses_the_collection_files_and_its_own_win(tmp_path):
    ws = tmp_path / "ws"
    _workspace(ws, _default_from(ws, "calib"))
    col = ws / "BremenCalibration"
    child1 = _dataset(col / "set1")
    child2 = _dataset(col / "set2")
    _intrinsic(col, fx=50.0)
    _extrinsic(col)
    _intrinsic(child2, fx=70.0)

    res1 = resolve_calibration(child1)
    assert res1.source is CalibrationSource.COLLECTION and res1.inherited
    assert res1.source_dataset == "BremenCalibration"
    assert load_calibration(res1).matrices["lwir"]["camera_matrix"][0][0] == 50.0

    res2 = resolve_calibration(child2)
    assert res2.source is CalibrationSource.OWN and res2.extrinsic is None


def test_the_workspace_root_is_found_from_a_nested_child_without_the_gui_service(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    _workspace(ws, _default_from(ws, "calib"))
    child = _dataset(ws / "col" / "sub" / "child")
    # The GUI's service points to another workspace: the resolver must not read it.
    other = tmp_path / "other"
    _workspace(other, _default_from(other, "elsewhere"))
    monkeypatch.setattr(WorkspaceConfigService, "_instance", None)
    WorkspaceConfigService().set_workspace(other)

    res = resolve_calibration(child)

    assert res.source is CalibrationSource.WORKSPACE_DEFAULT and res.source_dataset == "calib"
    assert resolve_calibration(child, ws) == res


def test_without_a_workspace_root_and_files_the_source_is_none(tmp_path):
    ds = _dataset(tmp_path / "loose" / "dsA")
    res = resolve_calibration(ds)
    assert res.source is CalibrationSource.NONE and not res.broken
    assert res.intrinsic is None and res.extrinsic is None
    loaded = load_calibration(res)
    assert loaded.matrices == {} and loaded.extrinsic is None


def test_a_workspace_without_a_default_gives_none(tmp_path):
    ws = _workspace(tmp_path / "ws")
    assert resolve_calibration(_dataset(ws / "dsA")).source is CalibrationSource.NONE


def test_the_walk_stops_below_the_workspace_root(tmp_path):
    ws = tmp_path / "ws"
    col = ws / "col"
    child = _dataset(col / "child")
    for folder in (tmp_path, ws):
        _intrinsic(folder)
        _extrinsic(folder)

    # No settings file and no root given: no known workspace, nothing bounds the walk and the
    # nearest ancestor with files is the source.
    res = resolve_calibration(child)
    assert res.source is CalibrationSource.COLLECTION and res.source_dir == ws.resolve()
    assert res.workspace_root is None
    # The given root bounds the walk: its own files and those above it are never used.
    res = resolve_calibration(child, ws)
    assert res.source is CalibrationSource.NONE and res.workspace_root == ws.resolve()

    _intrinsic(col, fx=50.0)
    res = resolve_calibration(child, ws)
    assert res.source is CalibrationSource.COLLECTION and res.source_dataset == "col"
    assert resolve_calibration(child).source_dir == col.resolve()


def test_a_dataset_outside_the_given_workspace_is_refused(tmp_path):
    ws = _workspace(tmp_path / "ws")
    with pytest.raises(ValueError):
        resolve_calibration(_dataset(tmp_path / "out"), ws)


# ----------------------------------------------------------------------
# Broken levels never fall through
# ----------------------------------------------------------------------

def test_a_default_with_a_missing_absolute_path_is_broken(tmp_path):
    ws = tmp_path / "ws"
    missing = f"/media/arvc/DATASETS1/calib/{CONFIG.calibration_intrinsic_filename}"
    _workspace(ws, {"intrinsic_path": missing, "extrinsic_path": None, "source_dataset": "calib"})

    res = resolve_calibration(_dataset(ws / "dsA"))

    assert res.source is CalibrationSource.WORKSPACE_DEFAULT and res.broken
    assert missing in res.problem
    assert res.intrinsic is None and res.extrinsic is None
    with pytest.raises(CalibrationReadError):
        load_calibration(res)


def test_default_files_in_two_folders_are_broken(tmp_path):
    ws = tmp_path / "ws"
    a = _dataset(ws / "a")
    b = _dataset(ws / "b")
    _intrinsic(a)
    _extrinsic(b)
    _workspace(ws, {"intrinsic_path": f"a/{CONFIG.calibration_intrinsic_filename}",
                    "extrinsic_path": f"b/{CONFIG.calibration_extrinsic_filename}"})

    res = resolve_calibration(_dataset(ws / "dsA"))

    assert res.source is CalibrationSource.WORKSPACE_DEFAULT and res.broken
    assert res.intrinsic is None and res.extrinsic is None


def test_malformed_own_yaml_is_broken_and_never_falls_back_to_the_default(tmp_path):
    ws = tmp_path / "ws"
    _workspace(ws, _default_from(ws, "calib"))
    ds = _dataset(ws / "dsA")
    (ds / CONFIG.calibration_intrinsic_filename).write_text("channels: [unclosed\n")

    res = resolve_calibration(ds)

    assert res.source is CalibrationSource.OWN and res.broken
    assert res.intrinsic is None and res.extrinsic is None


@pytest.mark.parametrize("name, data", [
    ("intrinsic", {"pattern_size": [9, 6]}),                                       # no channels
    ("intrinsic", {"channels": {"lwir": {"distortion": [0.0]}}}),                  # no camera_matrix
    ("intrinsic", {"channels": {"lwir": CAMERA}, "square_size": {"value": 3, "unit": "in"}}),
    ("extrinsic", {"translation": [0.0, 0.0, 0.0]}),                              # no rotation
    ("extrinsic", {"rotation": EXTRINSIC["rotation"]}),                            # no translation
])
def test_an_incomplete_collection_file_is_broken(tmp_path, name, data):
    ws = tmp_path / "ws"
    _workspace(ws, _default_from(ws, "calib"))
    col = ws / "col"
    child = _dataset(col / "child")
    filename = CONFIG.calibration_intrinsic_filename if name == "intrinsic" else CONFIG.calibration_extrinsic_filename
    save_yaml(col / filename, data)

    res = resolve_calibration(child)

    assert res.source is CalibrationSource.COLLECTION and res.broken
    assert str((col / filename).resolve()) in res.problem


def test_a_malformed_settings_file_breaks_the_default(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / CONFIG.workspace_settings_filename).write_text("calibration: [unclosed\n")
    res = resolve_calibration(_dataset(ws / "dsA"))
    assert res.source is CalibrationSource.WORKSPACE_DEFAULT and res.broken


def test_a_file_changed_after_resolving_is_not_loaded(tmp_path):
    ws = _workspace(tmp_path / "ws")
    ds = _dataset(ws / "dsA")
    _intrinsic(ds)
    res = resolve_calibration(ds)
    _intrinsic(ds, fx=30.0)
    with pytest.raises(CalibrationReadError):
        load_calibration(res)


# ----------------------------------------------------------------------
# Timestamps, square size, record, purity
# ----------------------------------------------------------------------

def test_solver_timestamp_formats_parse_to_the_same_aware_time():
    expected = datetime(2026, 11, 1, 10, 0, 0, tzinfo=timezone.utc)
    for text in ("2026-11-01T10:00:00Z", "2026-11-01T10:00:00+00:00", "2026-11-01T10:00:00+00:00Z",
                 "2026-11-01T11:00:00+01:00", "2026-11-01T10:00:00.000000Z"):
        parsed = parse_iso(text)
        assert parsed == expected and parsed.tzinfo is not None, text
    for garbage in ("yesterday", "", "2026-11-01T10:00:00", "2026-11-01T10:00:00+01:00Z", None, 1700000000):
        assert parse_iso(garbage) is None, garbage


def test_an_unparseable_timestamp_keeps_the_raw_text(tmp_path):
    ws = _workspace(tmp_path / "ws")
    ds = _dataset(ws / "dsA")
    _intrinsic(ds, updated_at="last tuesday")
    res = resolve_calibration(ds)
    assert res.intrinsic.solved_at is None and res.intrinsic.solved_at_raw == "last tuesday"


def test_effective_square_size_follows_file_then_workspace_then_app(tmp_path):
    ws = _workspace(tmp_path / "ws", {"square_size_mm": 42.0})
    ds = _dataset(ws / "dsA")
    _intrinsic(ds, square={"value": 2.5, "unit": "cm"})
    assert effective_square_size_mm(load_calibration(resolve_calibration(ds))) == (25.0, SQUARE_SIZE_FROM_FILE)

    _intrinsic(ds)
    loaded = load_calibration(resolve_calibration(ds))
    assert effective_square_size_mm(loaded) == (42.0, SQUARE_SIZE_FROM_WORKSPACE)

    _workspace(ws)
    assert effective_square_size_mm(loaded) == (CONFIG.chessboard_square_size_mm, SQUARE_SIZE_FROM_APP)


def test_record_has_the_documented_keys(tmp_path):
    ws = tmp_path / "ws"
    _workspace(ws, _default_from(ws, "calib", extrinsic=False))
    record = resolve_calibration(_dataset(ws / "dsA")).record()
    assert set(record) == {"source", "source_dataset", "intrinsic", "extrinsic", "extrinsic_stale", "problem"}
    assert record["source"] == "workspace_default" and record["source_dataset"] == "calib"
    assert set(record["intrinsic"]) == {"file", "solved_at", "sha256"}
    assert record["intrinsic"]["file"] == CONFIG.calibration_intrinsic_filename
    assert record["intrinsic"]["solved_at"] == "2026-11-01T10:00:00+00:00"
    assert record["extrinsic"] is None and record["problem"] is None


def test_resolving_and_loading_write_nothing(tmp_path):
    ws = tmp_path / "ws"
    _workspace(ws, _default_from(ws, "calib"))
    col = ws / "col"
    child = _dataset(col / "child")
    _intrinsic(col)
    standalone = _dataset(ws / "dsA")
    before = _tree_state(tmp_path)

    for ds in (child, standalone, ws / "calib"):
        loaded = load_calibration(resolve_calibration(ds))
        effective_square_size_mm(loaded)

    assert _tree_state(tmp_path) == before
