"""Characterization: the sweeps that mark delete candidates, and the workspace by-reason actions.

Pins what the marks consolidation (one write rule, one blur sweep, one pattern sweep) must
keep:

- The GUI pattern sweep (Dataset > Run pattern sweep) marks each unmarked image that matches
  a pattern as an automatic 'pattern:<file name>' mark, and leaves the others unmarked.
- The duplicate sweep (GUI scan and workspace sweep) marks both images of a duplicate pair,
  and the missing-pair sweep marks an image without its other channel; both as automatic.
- QualityScanManager._sweep_ended, fed with fixed metrics, marks the same bases with the
  same reasons as today (MAD thresholds, the motion/sharpness coupling, either channel).
- Workspace > Untag <reason> removes that reason's marks in every dataset of the workspace,
  and keeps the other marks.
- Workspace > Delete <reason> moves only the pairs marked with that reason to to_delete/.

Only unmarked images are swept here: what a sweep does to an image that already has a mark
(manual or of another reason) is not pinned. The module-level helpers (_run_*) are the
only places that know the current call for each sweep or action.
"""
import dataclasses
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import pytest

pytest.importorskip("PyQt6")

import viewer_harness as vh
from backend.services.dataset_session import DatasetSession
from common.reasons import (
    REASON_BLURRY, REASON_DUPLICATE, REASON_MISSING_PAIR, REASON_MOTION, REASON_PATTERN,
)


def _pattern_image() -> np.ndarray:
    image = np.zeros((64, 64, 3), np.uint8)
    image[16:48, 16:48] = 255
    return image


def _write(ds: Path, channel: str, base: str, image: np.ndarray) -> None:
    path = ds / channel / f"{base}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def _copy_pair(ds: Path, source: str, target: str) -> None:
    for channel in ("lwir", "visible"):
        (ds / channel / f"{target}.png").write_bytes((ds / channel / f"{source}.png").read_bytes())


def _saved(ds: Path) -> Dict[str, Tuple[str, bool]]:
    """Marks of a dataset as stored on disk: base -> (reason, auto)."""
    session = DatasetSession()
    assert session.load(ds)
    return {b: (e["reason"], bool(e.get("auto"))) for b, e in session.state.cache_data["marks"].items()}


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


@pytest.fixture
def open_viewer(monkeypatch, workspace):
    viewers = []

    def _open():
        viewer = vh.open_viewer(monkeypatch, workspace)
        viewers.append(viewer)
        return viewer

    yield _open
    for viewer in viewers:
        vh.close_viewer(viewer)


# --- the current call for each sweep or action ---------------------------------------

def _run_gui_pattern_sweep(viewer, monkeypatch, patterns_dir: Path) -> None:
    import frontend.image_viewer as image_viewer_mod
    monkeypatch.setattr(
        image_viewer_mod, "config",
        dataclasses.replace(image_viewer_mod.config, patterns_dir=patterns_dir),
    )
    viewer._handle_run_pattern_scan_action()
    vh.wait_for_workers()


def _run_gui_duplicate_sweep(viewer) -> None:
    """Dataset > Run duplicate sweep; the scan is fed by a timer, so wait for its end signal.

    sweepCompleted comes only after the last image's result is applied (pinned in
    test_duplicate_sweep.py), and the marks do not depend on the order results arrive in;
    one image at a time only keeps the scan order fixed.
    """
    import time
    viewer.signature_manager._queue_runner.max_inflight = 1
    completed = []
    viewer.signature_manager.sweepCompleted.connect(lambda: completed.append(True))
    viewer._handle_run_duplicate_scan_action()
    deadline = time.monotonic() + 30
    while not completed and time.monotonic() < deadline:
        vh.wait_for_workers()
    assert completed, "the duplicate sweep did not finish"


def _run_workspace_sweep(workspace: Path, monkeypatch, **flags) -> None:
    from PyQt6.QtWidgets import QWidget
    from frontend.widgets.workspace_dialog import WorkspacePanel
    vh.answer_dialogs(monkeypatch)  # the summary message box at the end
    options = dict(run_missing=False, run_duplicates=False, run_quality=False,
                   run_patterns=False, delete_marked=False, restore_all=False)
    options.update(flags)
    parent = QWidget()  # keep a reference: the panel is deleted with an unreferenced parent
    panel = WorkspacePanel(parent, workspace, autoload=False)
    panel._start_sweep(**options)
    vh.wait_for_workers()


def _viewer_save(viewer) -> None:
    viewer.session.mark_cache_dirty()
    viewer._flush_cache(wait=True)


# --- pattern, duplicate and missing-pair sweeps --------------------------------------

def test_gui_pattern_sweep_marks_unmarked_matching_images(workspace, open_viewer, monkeypatch, tmp_path):
    patterns_dir = tmp_path / "patterns"
    patterns_dir.mkdir()
    cv2.imwrite(str(patterns_dir / "square.png"), _pattern_image())
    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2"])
    _write(ds, "lwir", "p1", _pattern_image())
    _write(ds, "visible", "p1", _pattern_image())
    _write(ds, "lwir", "p2", np.random.default_rng(7).integers(0, 255, (16, 16, 3), dtype=np.uint8))
    _write(ds, "visible", "p2", _pattern_image())  # one channel is enough
    vh.prepare_dataset(ds, {})
    viewer = open_viewer()
    viewer._load_dataset(ds)

    _run_gui_pattern_sweep(viewer, monkeypatch, patterns_dir)
    _viewer_save(viewer)

    expected = {"p1": ("pattern:square.png", True), "p2": ("pattern:square.png", True)}
    assert _saved(ds) == expected
    assert viewer.state.get_mark_reason("p1") == "pattern:square.png"
    assert viewer.state.cache_data["sweep_flags"]["patterns"] is True


def test_gui_duplicate_sweep_marks_the_repeated_image_and_keeps_the_first_copy(workspace, open_viewer):
    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3", "b4"])
    _copy_pair(ds, "b2", "b3")
    vh.prepare_dataset(ds, {})  # flags the duplicate sweep as done: no scan on open
    viewer = open_viewer()
    viewer._load_dataset(ds)
    assert viewer.state.cache_data["marks"] == {}

    _run_gui_duplicate_sweep(viewer)
    _viewer_save(viewer)

    assert _saved(ds) == {"b3": (REASON_DUPLICATE, True)}  # b2, the first copy, is kept


def test_opening_a_dataset_marks_an_image_without_its_pair(workspace):
    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2"])
    _write(ds, "lwir", "m1", np.zeros((16, 16, 3), np.uint8))
    session = DatasetSession()
    assert session.load(ds)
    assert "m1" in session.get_all_bases()
    assert {b: (e["reason"], e["auto"]) for b, e in session.state.cache_data["marks"].items()} == {
        "m1": (REASON_MISSING_PAIR, True),
    }


def test_workspace_duplicate_and_missing_pair_sweeps_mark_every_dataset(workspace, monkeypatch):
    ds_a = vh.make_dataset(workspace / "dsA", ["a1", "a2", "a3"])
    _copy_pair(ds_a, "a1", "a2")
    ds_b = vh.make_dataset(workspace / "col" / "dsB", ["c1", "c2"])
    _write(ds_b, "visible", "m1", np.zeros((16, 16, 3), np.uint8))
    ds_c = vh.make_dataset(workspace / "col" / "dsC", ["d1", "d2"])
    _copy_pair(ds_c, "d1", "d2")

    _run_workspace_sweep(workspace, monkeypatch, run_missing=True, run_duplicates=True)

    assert _saved(ds_a) == {"a2": (REASON_DUPLICATE, True)}  # the first copy of each is kept
    assert _saved(ds_b) == {"m1": (REASON_MISSING_PAIR, True)}
    assert _saved(ds_c) == {"d2": (REASON_DUPLICATE, True)}
    for ds in (ds_a, ds_b, ds_c):
        session = DatasetSession()
        assert session.load(ds)
        assert session.state.cache_data["sweep_flags"]["duplicates"] is True


# --- blur/motion (QualityScanManager) ------------------------------------------------

def _finalize_quality_marks(records, ds):
    """Run QualityScanManager._sweep_ended on ``records``, with a dataset open at ``ds`` (a
    sweep is never recorded on a dataset without pairs); return (marks, finished counts)."""
    from backend.services.quality.quality_controller import QualityController
    from backend.services.quality.quality_scan_manager import QualityScanManager

    class _Stub:
        def __getattr__(self, _name):
            return lambda *args, **kwargs: None

    session = DatasetSession()
    assert session.load(vh.make_dataset(ds, ["pair"]))
    manager = QualityScanManager(
        parent=None, session=session, controller=QualityController(),
        progress_tracker=_Stub(), cancel_controller=_Stub(),
        task_id="test", max_inflight=8, timer_interval_ms=10,
    )
    finished = []
    manager.finished.connect(lambda blurry, motion: finished.append((blurry, motion)))
    manager._records = list(records)
    manager._sweep_ended(None, [])
    marks = {b: (e["reason"], e["auto"]) for b, e in session.state.cache_data["marks"].items()}
    return marks, finished, session


def test_quality_sweep_end_marks_the_same_bases_as_today(workspace):
    from backend.services.quality.quality_controller import QualityMetrics as M
    from backend.services.quality.quality_scan_manager import QualityRecord as R

    records = [R(f"ok{i}", lwir=M(50.0 + i, 1.2), visible=M(100.0 + i, 1.1 + 0.02 * i)) for i in range(10)]
    records += [
        R("vis_blur", lwir=M(52.0, 1.2), visible=M(20.0, 1.1)),
        R("lwir_blur", lwir=M(10.0, 1.2), visible=M(105.0, 1.1)),
        R("vis_motion", lwir=M(50.0, 1.2), visible=M(60.0, 3.5)),
        R("vis_blur_lwir_motion", lwir=M(45.0, 4.0), visible=M(15.0, 1.1)),  # motion wins
        R("sharp_aniso", lwir=M(55.0, 1.2), visible=M(300.0, 4.0)),  # sharp: never motion
        R("no_vis", lwir=M(12.0, 1.2), visible=M(None, None)),
        R("no_metrics", lwir=M(None, None), visible=M(None, None)),
    ]

    marks, finished, session = _finalize_quality_marks(records, workspace / "ds")

    assert marks == {
        "vis_blur": (REASON_BLURRY, True),
        "lwir_blur": (REASON_BLURRY, True),
        "vis_motion": (REASON_MOTION, True),
        "vis_blur_lwir_motion": (REASON_MOTION, True),
        "no_vis": (REASON_BLURRY, True),
    }
    assert finished == [(3, 2)]
    assert session.state.cache_data["sweep_flags"]["quality"] is True


# --- workspace untag / delete by reason ----------------------------------------------

def _three_datasets(workspace):
    ds_a = vh.make_dataset(workspace / "dsA", ["a1", "a2", "a3"])
    ds_b = vh.make_dataset(workspace / "col" / "dsB", ["b1", "b2"])
    ds_c = vh.make_dataset(workspace / "col" / "dsC", ["c1", "c2"])
    vh.prepare_dataset(ds_a, {"a1": REASON_BLURRY, "a2": REASON_DUPLICATE})
    vh.prepare_dataset(ds_b, {"b1": REASON_BLURRY, "b2": "pattern:square.png"})
    vh.prepare_dataset(ds_c, {"c1": REASON_MOTION})
    return ds_a, ds_b, ds_c


def test_workspace_untag_by_reason_removes_that_reason_in_every_dataset(workspace, open_viewer):
    ds_a, ds_b, ds_c = _three_datasets(workspace)
    viewer = open_viewer()

    viewer._run_workspace_untag_by_reason(REASON_BLURRY, "blurry")

    assert _saved(ds_a) == {"a2": (REASON_DUPLICATE, True)}
    assert _saved(ds_b) == {"b2": ("pattern:square.png", True)}
    assert _saved(ds_c) == {"c1": (REASON_MOTION, True)}

    viewer._run_workspace_untag_by_reason(REASON_PATTERN, "pattern-match")  # pattern:<name> too
    assert _saved(ds_b) == {}
    assert _saved(ds_a) == {"a2": (REASON_DUPLICATE, True)}


def test_workspace_delete_by_reason_moves_only_the_marked_pairs(workspace, open_viewer):
    ds_a, ds_b, ds_c = _three_datasets(workspace)
    viewer = open_viewer()

    viewer._run_workspace_delete_by_reason(REASON_BLURRY, "blurry")

    def _images(ds, folder=""):
        root = ds / folder if folder else ds
        return sorted(
            str(p.relative_to(root)) for channel in ("lwir", "visible")
            for p in (root / channel).glob("*.png")
        )

    assert _images(ds_a) == ["lwir/a2.png", "lwir/a3.png", "visible/a2.png", "visible/a3.png"]
    assert _images(ds_a, "to_delete") == ["lwir/a1.png", "visible/a1.png"]
    assert _images(ds_b) == ["lwir/b2.png", "visible/b2.png"]
    assert _images(ds_b, "to_delete") == ["lwir/b1.png", "visible/b1.png"]
    assert _images(ds_c) == ["lwir/c1.png", "lwir/c2.png", "visible/c1.png", "visible/c2.png"]
    assert not (ds_c / "to_delete").exists()
    assert _saved(ds_a) == {"a2": (REASON_DUPLICATE, True)}  # the other marks stay
    assert _saved(ds_b) == {"b2": ("pattern:square.png", True)}
    assert _saved(ds_c) == {"c1": (REASON_MOTION, True)}
