"""The calibration report shows the calibration a dataset uses, read from its source.

- Inherited (workspace default or ancestor collection): a header names the source and when it
  was solved, the charts come from the source's chessboards, and nothing is written into the
  source: its report cache is used only when fresh and otherwise computed in memory.
- Own: the cache is built in the dataset, keyed by the sha256 of its calibration files.
- Broken: the header shows the problem; matrices, charts and file buttons are hidden.
- Imported / extrinsic_stale: their header line and note. The PDF HTML has the same header.
"""
import html
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

import cv2
import pytest

pytest.importorskip("PyQt6")
np = pytest.importorskip("numpy")

from PyQt6.QtWidgets import QApplication, QLabel, QPushButton, QScrollArea

import viewer_harness as vh
from backend.services.calibration.calibration_report_cache import (build_report_cache, cache_key,
                                                                    load_report_cache, save_report_cache)
from backend.services.calibration.calibration_resolver import (CalibrationSource, load_calibration,
                                                               resolve_calibration)
from backend.services.calibration_corners_io import save_corners
from backend.services.dataset_session import DatasetSession
from backend.services.workspace_config import WorkspaceConfigService
from common.ui_messages import MSG_EXTRINSIC_STALE
from common.yaml_utils import save_yaml
from config import get_config
from frontend.widgets.calibration_check_dialog import CalibrationCheckDialog

CONFIG = get_config()
PATTERN = (7, 6)
SIZE = (640, 480)
FX = 500.0
BASES = ["b1", "b2", "b3"]
EXTRINSIC = {"rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
             "translation": [-2.0, 0.0, 0.0], "baseline": 2.0, "updated_at": "2026-11-02T08:00:00+00:00"}


@pytest.fixture(autouse=True)
def app(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    monkeypatch.setattr(WorkspaceConfigService, "_instance", None)
    return QApplication.instance() or QApplication([])


def _camera() -> Dict:
    return {"camera_matrix": [[FX, 0.0, SIZE[0] / 2], [0.0, FX, SIZE[1] / 2], [0.0, 0.0, 1.0]],
            "distortion": [0.0, 0.0, 0.0, 0.0, 0.0], "image_size": list(SIZE), "samples": 3}


def _board(tilt_deg: float, depth: float) -> List[List[float]]:
    """Normalised corners of the pattern seen by _camera() at a tilt and depth (in squares)."""
    cols, rows = PATTERN
    obj = np.zeros((cols * rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    rvec = np.array([np.radians(tilt_deg), 0.0, 0.0])
    tvec = np.array([-cols / 2, -rows / 2, depth])
    points, _ = cv2.projectPoints(obj, rvec, tvec, np.array(_camera()["camera_matrix"]), np.zeros(5))
    return [[float(x) / SIZE[0], float(y) / SIZE[1]] for x, y in points.reshape(-1, 2)]


def _calibrated_dataset(folder: Path) -> Path:
    """A dataset with both calibration files and the corner files it was solved from."""
    ds = vh.make_dataset(folder, BASES)
    save_yaml(ds / CONFIG.calibration_intrinsic_filename, {
        "channels": {"lwir": _camera(), "visible": _camera()}, "pattern_size": list(PATTERN),
        "square_size": {"value": 30, "unit": "mm"}, "updated_at": "2026-11-01T10:00:00Z"})
    save_yaml(ds / CONFIG.calibration_extrinsic_filename, EXTRINSIC)
    for i, base in enumerate(BASES):
        board = _board(10.0 * i, 20.0 + 5 * i)
        save_corners(ds, base, {"lwir": board, "visible": board})
    return ds


def _workspace(ws: Path, default: Dict) -> None:
    ws.mkdir(parents=True, exist_ok=True)
    save_yaml(ws / CONFIG.workspace_settings_filename, {"version": 1, "calibration": default})


def _default_to(rel: str) -> Dict:
    return {"intrinsic_path": f"{rel}/{CONFIG.calibration_intrinsic_filename}",
            "extrinsic_path": f"{rel}/{CONFIG.calibration_extrinsic_filename}", "source_dataset": rel}


def _report(ds: Path) -> CalibrationCheckDialog:
    session = DatasetSession()
    assert session.load(ds)
    return CalibrationCheckDialog(None, session.loaded_calibration)


def _texts(dialog: CalibrationCheckDialog) -> List[str]:
    return [label.text() for label in dialog.findChildren(QLabel)]


def _header(dialog: CalibrationCheckDialog) -> str:
    return "\n".join(text for text, _color in dialog._header_lines())


def _mtimes(folder: Path) -> Dict[Path, int]:
    return {p: p.stat().st_mtime_ns for p in folder.rglob("*") if p.is_file()}


def test_an_inherited_report_shows_the_source_and_writes_nothing_into_it(tmp_path):
    ws = tmp_path / "ws"
    _workspace(ws, _default_to("calib"))
    calib = _calibrated_dataset(ws / "calib")
    other = vh.make_dataset(ws / "other", BASES)
    before = _mtimes(calib)

    dialog = _report(other)

    header = _header(dialog)
    assert "Inherited" in header and "calib" in header
    assert "charts from calib's chessboard images" in header
    assert any(text.startswith("Inherited") for text in _texts(dialog))
    data = dialog._report_data
    assert len(data["lwir_quads"]) == len(BASES) and len(data["vis_quads"]) == len(BASES)
    assert len(data["lwir_poses"]) == len(BASES)
    # Distances converted with the source's 30 mm squares: the first board is 20 squares away
    assert data["dist_unit"] == "m"
    assert min(p[2] for p in data["lwir_poses"]) == pytest.approx(20 * 0.030, rel=0.05)
    assert not (calib / CONFIG.calibration_report_cache_filename).exists()
    assert not (other / CONFIG.calibration_report_cache_filename).exists()
    assert _mtimes(calib) == before
    # The source, not the open dataset, is the one used
    assert "calib" in dict(dialog._info_rows())["Datasets used"]
    assert "other" not in dict(dialog._info_rows())["Datasets used"]
    assert "Inherited" in html.unescape(dialog._build_pdf_html())


def test_an_inherited_report_uses_a_fresh_source_cache_and_never_rewrites_a_stale_one(tmp_path):
    ws = tmp_path / "ws"
    _workspace(ws, _default_to("calib"))
    calib = _calibrated_dataset(ws / "calib")
    other = vh.make_dataset(ws / "other", BASES)
    cache = calib / CONFIG.calibration_report_cache_filename

    save_report_cache(calib, ("stale", None, None), {"lwir_quads": [], "vis_quads": [], "lwir_poses": [],
                                               "vis_poses": [], "datasets": []})
    stale_mtime = cache.stat().st_mtime_ns
    dialog = _report(other)
    assert len(dialog._report_data["lwir_quads"]) == len(BASES)  # computed in memory
    assert cache.stat().st_mtime_ns == stale_mtime

    quad = [[0.1, 0.1], [0.2, 0.1], [0.2, 0.2], [0.1, 0.2]]
    key = cache_key(dialog.resolution)
    save_report_cache(calib, key, {"lwir_quads": [quad], "vis_quads": [], "lwir_poses": [],
                                   "vis_poses": [], "datasets": []})
    fresh_mtime = cache.stat().st_mtime_ns
    assert _report(other)._report_data["lwir_quads"] == [quad]
    assert cache.stat().st_mtime_ns == fresh_mtime


def test_a_collection_child_charts_the_collection_without_writing_into_it(tmp_path):
    ws = tmp_path / "ws"
    _workspace(ws, {})
    col = ws / "col"
    _calibrated_dataset(col / "seq1")
    # The calibration files live at the collection root; the child datasets have none
    for name in (CONFIG.calibration_intrinsic_filename, CONFIG.calibration_extrinsic_filename):
        (col / "seq1" / name).rename(col / name)
    seq2 = vh.make_dataset(col / "seq2", BASES)

    def outside_seq2() -> Dict[Path, int]:  # opening seq2 writes its own state and lock
        return {p: m for p, m in _mtimes(col).items() if seq2 not in p.parents}

    before = outside_seq2()
    dialog = _report(seq2)

    assert dialog.resolution.source is CalibrationSource.COLLECTION
    assert "Inherited" in _header(dialog) and "col" in _header(dialog)
    assert len(dialog._report_data["lwir_quads"]) == len(BASES)  # seq1's boards
    assert dict(dialog._info_rows())["Datasets used"] == "col (seq1)"
    assert outside_seq2() == before


def test_an_own_report_builds_its_cache_under_the_calibration_hashes(tmp_path):
    ws = tmp_path / "ws"
    _workspace(ws, {})
    ds = _calibrated_dataset(ws / "ds")

    dialog = _report(ds)

    assert dialog.resolution.source is CalibrationSource.OWN
    assert "Inherited" not in _header(dialog)
    cached = load_report_cache(ds, cache_key(dialog.resolution))
    assert cached is not None and len(cached["lwir_quads"]) == len(BASES)
    # Cached in pattern squares: the report converts them with the square size
    assert min(p[2] for p in cached["lwir_poses"]) == pytest.approx(20.0, rel=0.05)


def test_the_cache_the_solver_builds_is_the_one_an_own_report_reads(tmp_path):
    ws = tmp_path / "ws"
    _workspace(ws, {})
    ds = _calibrated_dataset(ws / "ds")
    loaded = load_calibration(resolve_calibration(ds))
    build_report_cache(ds, loaded.matrices, loaded.file_metadata)  # as CalibrationSolver does
    cache = ds / CONFIG.calibration_report_cache_filename
    built = cache.stat().st_mtime_ns

    dialog = _report(ds)

    assert len(dialog._report_data["lwir_quads"]) == len(BASES)
    assert cache.stat().st_mtime_ns == built  # fresh: read, not rebuilt


def test_a_broken_default_shows_the_problem_and_hides_matrices_and_charts(tmp_path):
    ws = tmp_path / "ws"
    _workspace(ws, {"intrinsic_path": "/mnt/labelling-machine/calib/calibration_intrinsic.yaml",
                    "extrinsic_path": None, "source_dataset": "calib"})
    ds = vh.make_dataset(ws / "ds", BASES)
    board = _board(0.0, 20.0)
    save_corners(ds, "b1", {"lwir": board, "visible": board})

    dialog = _report(ds)

    resolution = dialog.resolution
    assert resolution.broken
    header = _header(dialog)
    assert resolution.problem in header and "Set from current dataset" in header
    texts = _texts(dialog)
    assert any(resolution.problem in text for text in texts)
    for heading in ("Chessboard coverage:", "Intrinsic calibration:", "Extrinsic calibration:",
                    "Calibration pattern pose diversity:"):
        assert heading not in texts
    assert dialog._chessboard_coverage_group() is None
    assert "Datasets used" not in dict(dialog._info_rows())  # nothing is used, not the open dataset
    assert "Open calibration files" not in [b.text() for b in dialog.findChildren(QPushButton)]
    pdf = html.unescape(dialog._build_pdf_html())
    assert resolution.problem in pdf
    assert "Chessboard coverage" not in pdf and "Intrinsic calibration" not in pdf


def test_the_pdf_has_the_same_header_as_the_card(tmp_path):
    ws = tmp_path / "ws"
    _workspace(ws, _default_to("calib"))
    _calibrated_dataset(ws / "calib")
    dialog = _report(vh.make_dataset(ws / "other", BASES))

    pdf = dialog._build_pdf_html()
    for text, _color in dialog._header_lines():
        assert html.escape(text) in pdf


def test_imported_and_stale_extrinsic_header_lines(tmp_path):
    ws = tmp_path / "ws"
    _workspace(ws, {})
    ds = vh.make_dataset(ws / "ds", BASES)
    session = DatasetSession()
    assert session.load(ds)
    imported = tmp_path / "other.yaml"
    save_yaml(imported, {"channels": {"lwir": _camera(), "visible": _camera()}, "extrinsic": EXTRINSIC})
    resolution = session.import_calibration(imported)

    dialog = CalibrationCheckDialog(None, session.loaded_calibration)
    assert "Imported for this session from other.yaml; not saved" in _header(dialog)
    assert ("The whole calibration (every channel's intrinsics and the stereo extrinsic) comes from "
            f"{imported.as_posix()}") in _header(dialog)
    assert MSG_EXTRINSIC_STALE not in _header(dialog)

    layout = dialog.layout()
    loaded = session.loaded_calibration
    dialog.refresh_data(replace(loaded, resolution=replace(resolution, extrinsic_stale=True)))
    assert MSG_EXTRINSIC_STALE in _header(dialog)
    # The rebuilt card is laid out in the dialog's own layout (not an orphan one Qt rejects)
    assert dialog.layout() is layout and layout.count() == 2
    scroll = layout.itemAt(0).widget()
    assert isinstance(scroll, QScrollArea) and scroll.widget() is dialog._card
    notes = [label for label in dialog._card.findChildren(QLabel) if label.text() == MSG_EXTRINSIC_STALE]
    assert len(notes) == 1 and scroll.isAncestorOf(notes[0])
