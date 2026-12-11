"""Audit of the four sweeps (duplicates, missing pairs, blur/motion, patterns).

Each test reproduces a path of the sweeps, run from the Dataset menu (the open dataset or
collection) or from the Workspace menu (every dataset of the workspace, through
batch_operations.run_sweeps_on_session and the workspace sweep worker), on real datasets
written to tmp_path: the faults the audit found, fixed in 0.12.4, and the paths the other
sweep tests did not cover.
"""
import os
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pytest
import yaml

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QWidget

import backend.services.dataset_session as session_mod
import frontend.image_viewer as image_viewer_mod
import viewer_harness as vh
from backend.services.batch_operations import SweepConfig, run_sweeps_on_session
from backend.services.cache_writer import write_cache_payload
from backend.services.collection import Collection
from backend.services.dataset_session import DatasetSession
from backend.services.pattern_sweep import PatternSweepRunnable, match_patterns
from backend.services.patterns.pattern_matcher import PatternMatcher
from backend.services.quality.quality_controller import QualityMetrics
from backend.services.workspace_inspector import invalidate_workspace_cache, scan_workspace
from common.provenance import stamp, sweep_origin
from common.reasons import (REASON_BLURRY, REASON_DUPLICATE, REASON_MISSING_PAIR,
                            REASON_USER)
from config import get_config

THRESHOLD = 0.85
PATTERN = "pattern:square.png"
UNDECODABLE = b"\x89PNG\r\n\x1a\nnot really a png"
NOT_ROOT = pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0,
                              reason="file permissions do not restrict root")


# --- helpers ---------------------------------------------------------------------------

def _square() -> np.ndarray:
    image = np.zeros((64, 64, 3), np.uint8)
    image[16:48, 16:48] = 255
    return image


def _noise(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 255, (64, 64, 3), dtype=np.uint8)


def _write_pair(ds: Path, base: str, lwir: np.ndarray, visible: np.ndarray) -> None:
    for channel, image in (("lwir", lwir), ("visible", visible)):
        (ds / channel).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(ds / channel / f"{base}.png"), image)


def _copy_pair(ds: Path, source: str, target: str) -> None:
    for channel in ("lwir", "visible"):
        (ds / channel / f"{target}.png").write_bytes((ds / channel / f"{source}.png").read_bytes())


def _patterns_dir(root: Path, *, with_template: bool = True) -> Path:
    folder = root / "patterns"
    folder.mkdir(parents=True, exist_ok=True)
    if with_template:
        cv2.imwrite(str(folder / "square.png"), _square())
    return folder


def _matcher(patterns_dir: Path) -> PatternMatcher:
    matcher = PatternMatcher(patterns_dir, threshold=THRESHOLD)
    matcher.load()
    return matcher


def _session(ds: Path, *, collection: bool = False) -> DatasetSession:
    session = DatasetSession()
    assert (session.load_collection(ds) if collection else session.load(ds))
    return session


def _marks(session: DatasetSession) -> Dict[str, Tuple[str, bool]]:
    return {b: (e["reason"], bool(e["auto"])) for b, e in session.state.cache_data["marks"].items()}


def _saved_entry(ds: Path) -> dict:
    return yaml.safe_load((ds / get_config().dataset_cache_filename).read_text(encoding="utf-8")) or {}


def _use_patterns_dir(monkeypatch, patterns_dir: Path) -> None:
    """Point the app's config (viewer and workspace worker) to ``patterns_dir``."""
    import dataclasses
    import frontend.widgets.workspace_dialog as dialog_mod

    patched = dataclasses.replace(get_config(), patterns_dir=patterns_dir)
    monkeypatch.setattr(image_viewer_mod, "config", patched)
    monkeypatch.setattr(dialog_mod, "get_config", lambda: patched)


def _run_workspace_panel_sweep(tmp_path, monkeypatch, workspace: Path, **flags) -> List[str]:
    """Workspace › Detect delete candidates through the panel; returns the summaries shown."""
    from frontend.widgets.workspace_dialog import WorkspacePanel

    vh.isolate_app_home(tmp_path, monkeypatch)
    vh.wait_for_workers()  # nothing left from an earlier panel reports into this one's messages
    messages = vh.answer_dialogs(monkeypatch)
    options = dict(run_missing=False, run_duplicates=False, run_quality=False,
                   run_patterns=False, delete_marked=False, restore_all=False)
    options.update(flags)
    parent = QWidget()  # keep a reference: the panel is deleted with an unreferenced parent
    panel = WorkspacePanel(parent, workspace, autoload=False)
    panel._start_sweep(**options)
    vh.wait_for_workers()
    parent.deleteLater()
    return [text for title, text in messages if title == "Workspace sweep"]


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


@pytest.fixture
def viewer_on(monkeypatch, workspace):
    """Open the real viewer on the workspace; closed at the end of the test."""
    viewers = []

    def _open():
        viewer = vh.open_viewer(monkeypatch, workspace)
        viewers.append(viewer)
        statuses = []
        monkeypatch.setattr(viewer, "_safe_status_message",
                            lambda text, *args, **kwargs: statuses.append(text))
        viewer.test_statuses = statuses
        return viewer

    yield _open
    for viewer in viewers:
        vh.close_viewer(viewer)


def _capture_pattern_runnable(viewer, monkeypatch) -> PatternSweepRunnable:
    """Dataset › Run pattern sweep, with its runnable kept out of the pool: the test decides
    when its result arrives."""
    captured = []
    real_pool = viewer.thread_pool

    class _Pool:
        def start(self, runnable, *args):
            if isinstance(runnable, PatternSweepRunnable):
                captured.append(runnable)
                return
            real_pool.start(runnable, *args)

        def __getattr__(self, name):
            return getattr(real_pool, name)

    monkeypatch.setattr(viewer, "thread_pool", _Pool())
    viewer._handle_run_pattern_scan_action()
    monkeypatch.setattr(viewer, "thread_pool", real_pool)
    assert len(captured) == 1, "the pattern sweep did not start"
    return captured[0]


def _run_gui_duplicate_sweep(viewer) -> List[str]:
    """Dataset › Run duplicate sweep, one image at a time (results in index order)."""
    ends: List[str] = []
    manager = viewer.signature_manager
    manager._queue_runner.max_inflight = 1
    manager.sweepCompleted.connect(lambda: ends.append("completed"))
    manager.sweepFailed.connect(ends.append)
    viewer._handle_run_duplicate_scan_action()
    vh.wait_until(lambda: ends)
    vh.wait_for_workers()
    return ends


# =======================================================================================
# Pattern sweep: an image that cannot be decoded
# =======================================================================================

def test_workspace_pattern_sweep_with_an_undecodable_image_is_incomplete(tmp_path):
    ds = tmp_path / "ds"
    _write_pair(ds, "n1", _noise(1), _noise(2))
    _write_pair(ds, "p1", _square(), _square())
    _write_pair(ds, "bad", _square(), _square())
    for channel in ("lwir", "visible"):
        (ds / channel / "bad.png").write_bytes(UNDECODABLE)
    session = _session(ds)

    result = run_sweeps_on_session(
        session, SweepConfig(run_patterns=True, matcher=_matcher(_patterns_dir(tmp_path))))

    assert _marks(session) == {"p1": (PATTERN, True)}  # the other images are still marked
    assert session.state.cache_data["sweep_flags"]["patterns"] is False
    assert not result.success and "bad" in (result.error or "")


def test_dataset_menu_pattern_sweep_with_an_undecodable_image_is_not_recorded(workspace, viewer_on, monkeypatch):
    ds = workspace / "ds"
    _write_pair(ds, "n1", _noise(1), _noise(2))
    _write_pair(ds, "p1", _square(), _square())
    _write_pair(ds, "bad", _noise(3), _noise(4))
    (ds / "visible" / "bad.png").write_bytes(UNDECODABLE)
    vh.prepare_dataset(ds, {})
    _use_patterns_dir(monkeypatch, _patterns_dir(workspace.parent))
    viewer = viewer_on()
    viewer._load_dataset(ds)

    viewer._handle_run_pattern_scan_action()
    vh.wait_for_workers()

    assert viewer.state.get_mark_reason("p1") == PATTERN
    assert viewer.state.cache_data["sweep_flags"]["patterns"] is False


# =======================================================================================
# Missing-pair sweep
# =======================================================================================

@NOT_ROOT
def test_a_channel_folder_that_cannot_be_read_tags_no_pair_as_missing(tmp_path, monkeypatch):
    workspace = tmp_path / "ws"
    ds = vh.make_dataset(workspace / "ds", ["b1", "b2", "b3"])
    os.chmod(ds / "visible", 0)  # a permission problem, a mount that went away...
    try:
        _run_workspace_panel_sweep(tmp_path, monkeypatch, workspace, run_missing=True)
    finally:
        os.chmod(ds / "visible", 0o755)

    assert vh.saved_marks(ds) == {}


def test_a_missing_pair_tag_goes_when_the_pair_is_complete_again(tmp_path):
    ds = vh.make_dataset(tmp_path / "ds", ["b1", "b2"])
    visible_b2 = (ds / "visible" / "b2.png").read_bytes()
    (ds / "visible" / "b2.png").unlink()  # say the copy of visible/ was still running
    session = _session(ds)
    assert _marks(session) == {"b2": (REASON_MISSING_PAIR, True)}
    write_cache_payload(session.snapshot_cache_payload())
    session.reset_state()
    (ds / "visible" / "b2.png").write_bytes(visible_b2)  # the copy ended

    session = _session(ds)
    run_sweeps_on_session(session, SweepConfig(run_missing=True))

    assert _marks(session) == {}


def test_missing_pair_sweep_keeps_manual_tags_and_overrides(tmp_path):
    """A person's tag is never replaced, and an automatic tag a person removed is not set again."""
    ds = vh.make_dataset(tmp_path / "ds", ["b1"])
    for base in ("m1", "m2", "m3"):
        cv2.imwrite(str(ds / "lwir" / f"{base}.png"), _noise(5))
    session = _session(ds)
    assert _marks(session) == {b: (REASON_MISSING_PAIR, True) for b in ("m1", "m2", "m3")}
    session.state.set_mark_reason("m1", REASON_BLURRY, REASON_USER)  # replaced by hand
    session.state.set_mark_reason("m2", None, REASON_USER)  # removed by hand: an override
    session.mark_cache_dirty()
    write_cache_payload(session.snapshot_cache_payload())
    session.reset_state()

    session = _session(ds)
    run_sweeps_on_session(session, SweepConfig(run_missing=True))

    assert _marks(session) == {"m1": (REASON_BLURRY, False), "m3": (REASON_MISSING_PAIR, True)}
    assert session.state.cache_data["marks"]["m3"]["provenance"]["origin"] == sweep_origin("missing")
    assert session.state.cache_data["sweep_flags"]["missing"] is True


# =======================================================================================
# Workspace sweep: what the summary says
# =======================================================================================

@NOT_ROOT
def test_workspace_sweep_names_a_dataset_it_could_not_open(tmp_path, monkeypatch):
    workspace = tmp_path / "ws"
    vh.make_dataset(workspace / "good", ["g1", "g2"])
    broken = vh.make_dataset(workspace / "broken", ["b1", "b2"])
    (broken / "lidar").mkdir()
    (broken / "lidar" / "b1.bin").write_bytes(b"\0")
    os.chmod(broken / "lidar", 0o300)  # can be entered, not listed: the workspace walk skips it
    try:
        summaries = _run_workspace_panel_sweep(tmp_path, monkeypatch, workspace, run_missing=True)
    finally:
        os.chmod(broken / "lidar", 0o755)

    assert len(summaries) == 1
    assert "broken" in summaries[0]


def test_workspace_sweep_does_not_count_a_skipped_dataset_as_processed(tmp_path, monkeypatch):
    from lock_helpers import hold_in_subprocess

    workspace = tmp_path / "ws"
    vh.make_dataset(workspace / "free", ["f1", "f2"])
    held = vh.make_dataset(workspace / "held", ["h1", "h2"])
    with hold_in_subprocess([held]):
        summaries = _run_workspace_panel_sweep(tmp_path, monkeypatch, workspace, run_missing=True)

    assert len(summaries) == 1
    assert "held" in summaries[0]  # named as skipped
    assert "Processed 1 dataset(s)." in summaries[0]


def test_workspace_sweep_skips_and_names_a_dataset_whose_cache_cannot_be_read(tmp_path, monkeypatch):
    workspace = tmp_path / "ws"
    vh.make_dataset(workspace / "good", ["g1", "g2"])
    bad = vh.make_dataset(workspace / "bad", ["b1"])
    cv2.imwrite(str(bad / "lwir" / "orphan.png"), _noise(3))
    cache = bad / get_config().dataset_cache_filename
    cache.write_text("<<<<<<< HEAD\nnote: kept\n", encoding="utf-8")

    summaries = _run_workspace_panel_sweep(tmp_path, monkeypatch, workspace, run_missing=True,
                                           run_duplicates=True)

    assert cache.read_text(encoding="utf-8") == "<<<<<<< HEAD\nnote: kept\n"
    assert len(summaries) == 1 and "bad" in summaries[0]
    assert vh.saved_sweep_flag(workspace / "good", "missing") is True


# =======================================================================================
# Sweep flags of a collection
# =======================================================================================

def _flag_done(ds: Path, *sweeps: str) -> None:
    session = _session(ds)
    for sweep in sweeps:
        session.mark_sweep_done(sweep)
    write_cache_payload(session.snapshot_cache_payload())
    session.reset_state()


def test_collection_row_shows_a_sweep_done_only_when_every_child_did_it(tmp_path):
    workspace = tmp_path / "ws"
    swept = vh.make_dataset(workspace / "col" / "a", ["a1", "a2"])
    vh.make_dataset(workspace / "col" / "b", ["b1", "b2"])
    _flag_done(swept, "duplicates", "quality", "patterns")
    collection = Collection(workspace / "col")
    assert collection.discover_children()
    collection.aggregate_from_children()
    assert collection.sweep_flags["duplicates"] is False  # the open collection: not done

    invalidate_workspace_cache(workspace)
    rows = {info.name: info for info in scan_workspace(workspace)}
    row = rows["col"]
    assert row.is_collection
    assert (row.stats.sweep_duplicates_done, row.stats.sweep_quality_done,
            row.stats.sweep_patterns_done) == (False, False, False)


def test_workspace_sweep_flags_a_nested_collection_as_its_children(tmp_path, monkeypatch):
    """Datasets at any depth of a collection are swept one by one; the open collection then
    shows every sweep that went through all of them as done."""
    workspace = tmp_path / "ws"
    deep = vh.make_dataset(workspace / "col" / "day1" / "cam" / "run1", ["r1", "r2", "r3"])
    _copy_pair(deep, "r1", "r2")
    other = vh.make_dataset(workspace / "col" / "day2", ["d1", "d2"])
    cv2.imwrite(str(other / "visible" / "only_vis.png"), _noise(9))

    _run_workspace_panel_sweep(tmp_path, monkeypatch, workspace, run_missing=True, run_duplicates=True)

    collection = _session(workspace / "col", collection=True)
    assert _marks(collection) == {
        "day1/cam/run1/r2": (REASON_DUPLICATE, True),  # r1, the first copy, is kept
        "day2/only_vis": (REASON_MISSING_PAIR, True),
    }
    flags = collection.state.cache_data["sweep_flags"]
    assert flags["duplicates"] is True and flags["missing"] is True
    assert flags["quality"] is False and flags["patterns"] is False


# =======================================================================================
# Blur/motion sweep on a collection
# =======================================================================================

# Two datasets of one collection: 'sharp' has 20 ordinary images, 'soft' 6 images from a softer
# camera. Each dataset on its own marks nothing (uniform, or below the 12-image minimum).
_SHARP = {f"s{i:02d}": 100.0 + i for i in range(20)}
_SOFT = {f"t{i}": 40.0 + i for i in range(6)}


def _stub_quality(monkeypatch):
    sharpness = {**_SHARP, **_SOFT}

    def fake(source, base, channel):
        return QualityMetrics(sharpness[base.rsplit("/", 1)[-1]], 1.1)

    monkeypatch.setattr(session_mod, "measure_quality", fake)


def test_quality_sweep_on_a_collection_judges_each_dataset_on_its_own(tmp_path, monkeypatch):
    col = tmp_path / "col"
    vh.make_dataset(col / "sharp", sorted(_SHARP))
    vh.make_dataset(col / "soft", sorted(_SOFT))
    _stub_quality(monkeypatch)

    per_dataset = {}
    for child in ("sharp", "soft"):
        session = _session(col / child)
        assert session.run_quality_sweep() == (0, 0)
        per_dataset.update({f"{child}/{b}": m for b, m in _marks(session).items()})
        session.reset_state()
    assert per_dataset == {}

    collection = _session(col, collection=True)
    collection.run_quality_sweep()
    assert _marks(collection) == per_dataset


# =======================================================================================
# Pattern sweep without any pattern template
# =======================================================================================

def test_pattern_sweep_without_templates_gives_the_same_flag_from_both_menus(workspace, viewer_on, monkeypatch,
                                                                              tmp_path):
    from_dataset_menu = vh.make_dataset(workspace / "dsA", ["a1", "a2"])
    from_workspace_menu = vh.make_dataset(tmp_path / "ws2" / "dsB", ["b1", "b2"])
    vh.prepare_dataset(from_dataset_menu, {})
    _use_patterns_dir(monkeypatch, _patterns_dir(tmp_path, with_template=False))
    viewer = viewer_on()
    viewer._load_dataset(from_dataset_menu)
    viewer._handle_run_pattern_scan_action()
    vh.wait_for_workers()
    assert any(text.startswith("Pattern sweep not run: no pattern template") for text in viewer.test_statuses)

    _run_workspace_panel_sweep(tmp_path, monkeypatch, tmp_path / "ws2", run_patterns=True)

    assert (viewer.state.cache_data["sweep_flags"]["patterns"]
            == vh.saved_sweep_flag(from_workspace_menu, "patterns"))


def test_workspace_pattern_sweep_without_templates_says_it_did_not_run(tmp_path, monkeypatch):
    workspace = tmp_path / "ws"
    vh.make_dataset(workspace / "ds", ["b1", "b2"])
    _use_patterns_dir(monkeypatch, _patterns_dir(tmp_path, with_template=False))

    summaries = _run_workspace_panel_sweep(tmp_path, monkeypatch, workspace, run_patterns=True)

    assert len(summaries) == 1
    assert "pattern" in summaries[0].lower()


# =======================================================================================
# Dataset menu sweeps while the dataset changes under them
# =======================================================================================

def test_pattern_sweep_finishing_after_a_restore_is_not_recorded_as_done(workspace, viewer_on, monkeypatch):
    ds = workspace / "ds"
    _write_pair(ds, "n1", _noise(1), _noise(2))
    _write_pair(ds, "p1", _square(), _square())
    _write_pair(ds, "t1", _square(), _square())  # matches too, but it is in the trash
    vh.prepare_dataset(ds, {"t1": REASON_BLURRY}, trash=["t1"])
    _use_patterns_dir(monkeypatch, _patterns_dir(workspace.parent))
    viewer = viewer_on()
    viewer._load_dataset(ds)
    runnable = _capture_pattern_runnable(viewer, monkeypatch)

    viewer.dataset_actions.restore_images()  # Dataset › Restore from trash › Restore all
    assert "t1" in viewer.session.get_all_bases()
    runnable.run()  # the sweep, started before the restore, ends now
    vh.wait_for_workers()

    assert viewer.state.get_mark_reason("p1") == PATTERN
    assert viewer.state.cache_data["sweep_flags"]["patterns"] is False


def test_pattern_sweep_finishing_after_a_delete_tags_no_trashed_pair(workspace, viewer_on, monkeypatch):
    ds = workspace / "ds"
    _write_pair(ds, "n1", _noise(1), _noise(2))
    _write_pair(ds, "p1", _square(), _square())
    _write_pair(ds, "p2", _square(), _square())
    vh.prepare_dataset(ds, {"p2": REASON_BLURRY})
    patterns = _patterns_dir(workspace.parent)
    _use_patterns_dir(monkeypatch, patterns)
    viewer = viewer_on()
    viewer._load_dataset(ds)
    runnable = _capture_pattern_runnable(viewer, monkeypatch)
    # The sweep goes through every image now (p2 included) ...
    matched, complete = match_patterns(viewer.session.image_source, viewer.session.get_all_bases(),
                                       _matcher(patterns))
    assert matched == {"p1": "square.png", "p2": "square.png"} and complete

    viewer.dataset_actions.delete_marked_images()  # ... while p2 goes to the trash
    assert "p2" not in viewer.session.get_all_bases()
    runnable.signals.finished.emit(matched, complete)  # and its result arrives afterwards
    vh.wait_for_workers()

    assert viewer.state.get_mark_reason("p1") == PATTERN
    assert "p2" not in viewer.state.cache_data["marks"]


def test_opening_another_dataset_cancels_the_pattern_sweep(workspace, viewer_on, monkeypatch):
    first = workspace / "first"
    _write_pair(first, "p1", _square(), _square())
    vh.prepare_dataset(first, {})
    second = vh.prepare_dataset(vh.make_dataset(workspace / "second", ["s1"]), {})
    _use_patterns_dir(monkeypatch, _patterns_dir(workspace.parent))
    viewer = viewer_on()
    viewer._load_dataset(first)
    runnable = _capture_pattern_runnable(viewer, monkeypatch)

    viewer._load_dataset(second)

    assert runnable._cancelled


def test_dataset_menu_duplicate_sweep_compares_fresh_signatures_only(workspace, viewer_on):
    ds = vh.make_dataset(workspace / "ds", ["b1", "b2", "b3", "b4"])
    _copy_pair(ds, "b1", "b2")
    vh.prepare_dataset(ds, {})  # flagged: no duplicate sweep starts on open
    viewer = viewer_on()
    viewer._load_dataset(ds)
    assert _run_gui_duplicate_sweep(viewer) == ["completed"]
    assert _marks(viewer.session) == {"b2": (REASON_DUPLICATE, True)}

    viewer.session.untag_by_reason(None)  # Dataset › Untag delete candidates › Untag all
    _write_pair(ds, "b2", _noise(21), _noise(22))  # b2 replaced: no longer a copy of b1
    fresh = _session(ds)  # a sweep from fresh signatures (the Workspace menu's) finds no duplicate
    assert fresh.run_duplicate_sweep() == 0
    fresh.reset_state()
    assert _run_gui_duplicate_sweep(viewer) == ["completed"]

    assert _marks(viewer.session) == {}


def test_blur_sweep_stopped_by_a_restore_says_so(workspace, viewer_on):
    ds = vh.make_dataset(workspace / "ds", [f"b{i}" for i in range(6)])
    vh.prepare_dataset(ds, {"b5": REASON_BLURRY}, trash=["b5"])
    viewer = viewer_on()
    viewer._load_dataset(ds)
    vh.wait_for_workers()
    viewer._handle_run_quality_scan()
    assert viewer.quality_manager._progress_started  # running
    before = len(viewer.test_statuses)

    viewer.dataset_actions.restore_images()
    vh.wait_for_workers()

    assert not viewer.quality_manager._progress_started  # it was stopped ...
    assert viewer.state.cache_data["sweep_flags"]["quality"] is False
    assert any("Quality sweep" in text for text in viewer.test_statuses[before:])  # ... and said so


def test_opening_a_dataset_whose_cache_cannot_be_read_writes_no_conflict_copy(workspace, viewer_on):
    ds = vh.make_dataset(workspace / "ds", ["b1", "b2", "b3"])
    cache = ds / get_config().dataset_cache_filename
    cache.write_text("<<<<<<< HEAD\nnote: kept\n", encoding="utf-8")
    viewer = viewer_on()
    viewer._load_dataset(ds)
    vh.wait_until(lambda: not viewer.signature_manager._progress_started)
    vh.wait_for_workers()

    assert cache.read_text(encoding="utf-8") == "<<<<<<< HEAD\nnote: kept\n"
    assert sorted(p.name for p in ds.iterdir() if p.name.startswith(cache.name)) == [cache.name]


# =======================================================================================
# A person's tags, re-runs, cancel and the one operation at a time
# =======================================================================================

@pytest.mark.parametrize("as_collection", [False, True], ids=["dataset", "collection"])
def test_sweeps_keep_manual_tags_and_never_retag_what_a_person_untagged(tmp_path, monkeypatch, as_collection):
    """Duplicates, blur/motion and patterns, on a dataset or an open collection: a manual tag
    is never replaced, and an automatic tag removed by hand is not set again."""
    root = tmp_path / "col" if as_collection else tmp_path
    ds = root / "ds"
    _write_pair(ds, "d1", _noise(1), _noise(2))
    _copy_pair(ds, "d1", "d2")
    _write_pair(ds, "d3", _noise(3), _noise(4))
    _copy_pair(ds, "d3", "d4")
    _write_pair(ds, "p1", _square(), _square())
    _write_pair(ds, "p2", _noise(5), _square())
    prefix = "ds/" if as_collection else ""
    target = root if as_collection else ds
    matcher = _matcher(_patterns_dir(tmp_path))
    config = SweepConfig(run_duplicates=True, run_quality=True, run_patterns=True, matcher=matcher)

    first = _session(target, collection=as_collection)
    run_sweeps_on_session(first, config)
    assert _marks(first) == {f"{prefix}{b}": (r, True) for b, r in {  # d1 and d3, the first copies, kept
        "d2": REASON_DUPLICATE, "d4": REASON_DUPLICATE, "p1": PATTERN, "p2": PATTERN}.items()}
    state = first.state
    state.set_mark_reason(f"{prefix}d2", None, REASON_USER)  # untagged by hand
    state.set_mark_reason(f"{prefix}p1", None, REASON_USER)
    state.set_mark_reason(f"{prefix}d4", REASON_BLURRY, REASON_USER)  # replaced by hand
    first.mark_cache_dirty()
    if as_collection:
        first.distribute_to_children()
    else:
        write_cache_payload(first.snapshot_cache_payload())
    first.reset_state()

    again = _session(target, collection=as_collection)
    run_sweeps_on_session(again, config)

    assert _marks(again) == {f"{prefix}{b}": m for b, m in {
        "d4": (REASON_BLURRY, False), "p2": (PATTERN, True)}.items()}
    assert again.state.cache_data["overrides"] == {f"{prefix}d2", f"{prefix}p1", f"{prefix}d4"}


def test_running_the_workspace_sweeps_again_changes_no_tag(tmp_path, monkeypatch):
    workspace = tmp_path / "ws"
    ds = workspace / "ds"
    _write_pair(ds, "d1", _noise(1), _noise(2))
    _copy_pair(ds, "d1", "d2")
    _write_pair(ds, "p1", _square(), _square())
    cv2.imwrite(str(ds / "lwir" / "orphan.png"), _noise(3))
    _use_patterns_dir(monkeypatch, _patterns_dir(tmp_path))
    flags = dict(run_missing=True, run_duplicates=True, run_quality=True, run_patterns=True)

    _run_workspace_panel_sweep(tmp_path, monkeypatch, workspace, **flags)
    first = _saved_entry(ds)
    _run_workspace_panel_sweep(tmp_path, monkeypatch, workspace, **flags)
    second = _saved_entry(ds)

    assert {b: m["reason"] for b, m in first["marks"].items()} == {
        "d2": REASON_DUPLICATE, "p1": PATTERN, "orphan": REASON_MISSING_PAIR}
    assert second["marks"] == first["marks"]  # same tags, same provenance: nothing re-stamped
    assert second["sweep_flags"] == first["sweep_flags"] == {
        "duplicates": True, "missing": True, "quality": True, "patterns": True}


def test_a_cancelled_workspace_sweep_frees_the_guard_and_runs_again(tmp_path, monkeypatch):
    from frontend.widgets.workspace_dialog import WorkspacePanel

    vh.isolate_app_home(tmp_path, monkeypatch)
    messages = vh.answer_dialogs(monkeypatch)
    workspace = tmp_path / "ws"
    datasets = [vh.make_dataset(workspace / f"ds{i}", ["b1", "b2"]) for i in range(3)]
    parent = QWidget()
    panel = WorkspacePanel(parent, workspace, autoload=False)
    options = dict(run_missing=False, run_duplicates=True, run_quality=False, run_patterns=False,
                   delete_marked=False, restore_all=False)

    try:
        panel._start_sweep(**options)
        assert panel.operation_guard.running is not None
        panel._start_sweep(**options)  # refused: one data operation at a time
        assert [title for title, _text in messages] == ["Operation in progress"]
        panel._cancel_sweep()
        vh.wait_for_workers()
        assert panel.operation_guard.running is None  # the cancelled sweep ended: the guard is free
        assert not [text for title, text in messages if title == "Workspace sweep"]  # no summary

        panel._start_sweep(**options)
        vh.wait_for_workers()
        assert [title for title, _text in messages].count("Workspace sweep") == 1
        assert all(vh.saved_sweep_flag(ds) for ds in datasets)
    finally:
        vh.wait_for_workers()
        parent.deleteLater()


def test_workspace_sweep_summary_names_an_incomplete_dataset_by_its_place(tmp_path, monkeypatch):
    workspace = tmp_path / "ws"
    vh.make_dataset(workspace / "colA" / "day1", ["a1", "a2"])
    bad = vh.make_dataset(workspace / "colB" / "day1", ["b1", "b2"])
    (bad / "visible" / "b2.png").write_bytes(UNDECODABLE)

    summaries = _run_workspace_panel_sweep(tmp_path, monkeypatch, workspace, run_duplicates=True)

    assert len(summaries) == 1
    assert "colB/day1: Duplicate sweep incomplete" in summaries[0]


def test_a_dataset_without_pairs_gets_the_same_flags_from_both_menus(tmp_path, monkeypatch):
    """No sweep goes through a dataset without pairs: its flag stays unset from either menu,
    and its collection shows the sweep done once its other children did it."""
    workspace = tmp_path / "ws"
    vh.make_dataset(workspace / "col" / "a", ["a1", "a2"])
    empty = vh.prepare_dataset(vh.make_dataset(workspace / "col" / "b", ["b1"]), {"b1": REASON_BLURRY},
                               trash=["b1"])
    assert vh.saved_sweep_flag(empty, "quality") is False
    _run_workspace_panel_sweep(tmp_path, monkeypatch, workspace, run_quality=True)
    assert vh.saved_sweep_flag(workspace / "col" / "a", "quality") is True
    from_workspace_menu = vh.saved_sweep_flag(empty, "quality")

    collection = _session(workspace / "col", collection=True)
    assert collection.state.cache_data["sweep_flags"]["quality"] is True  # its child with pairs did it
    collection.run_quality_sweep()
    collection.distribute_to_children()
    collection.reset_state()
    from_dataset_menu = vh.saved_sweep_flag(empty, "quality")

    assert from_workspace_menu is False and from_dataset_menu is False


def test_opening_a_collection_tags_its_missing_pairs_as_opening_the_dataset_does(tmp_path):
    col = tmp_path / "col"
    child = vh.make_dataset(col / "a", ["a1", "a2"])
    cv2.imwrite(str(child / "lwir" / "orphan.png"), _noise(3))
    vh.make_dataset(col / "b", ["b1"])

    alone = _session(child)
    assert _marks(alone) == {"orphan": (REASON_MISSING_PAIR, True)}
    alone.reset_state()  # not saved: the collection reads the child as it is on disk

    collection = _session(col, collection=True)
    assert _marks(collection) == {"a/orphan": (REASON_MISSING_PAIR, True)}


# =======================================================================================
# Dataset menu status messages
# =======================================================================================

def test_duplicate_sweep_status_message_is_in_english(workspace, viewer_on):
    ds = vh.make_dataset(workspace / "ds", ["b1", "b2", "b3"])
    vh.prepare_dataset(ds, {})
    viewer = viewer_on()
    viewer._load_dataset(ds)
    before = len(viewer.test_statuses)

    assert _run_gui_duplicate_sweep(viewer) == ["completed"]

    started = [text for text in viewer.test_statuses[before:] if "duplicate" in text.lower()]
    assert started and not any(word in text for text in started for word in (" en ", "imagen", "Buscando"))


def test_pattern_sweep_status_counts_agree(workspace, viewer_on, monkeypatch):
    ds = workspace / "ds"
    _write_pair(ds, "n1", _noise(1), _noise(2))
    _write_pair(ds, "p1", _square(), _square())
    _write_pair(ds, "p2", _square(), _square())
    vh.prepare_dataset(ds, {})
    _use_patterns_dir(monkeypatch, _patterns_dir(workspace.parent))
    viewer = viewer_on()
    viewer._load_dataset(ds)

    def last_pattern_status() -> str:
        return [text for text in viewer.test_statuses if text.startswith("Pattern sweep")][-1]

    viewer._handle_run_pattern_scan_action()
    vh.wait_for_workers()
    assert last_pattern_status() == "Pattern sweep: 2 match(es) (scanned 3); square.png: 2"

    viewer._handle_run_pattern_scan_action()  # again: the same two images match, no tag changes
    vh.wait_for_workers()

    status = last_pattern_status()
    assert status.endswith("; square.png: 2")
    assert int(status.split(": ")[1].split(" ")[0]) == 2  # the two matches listed after it


def test_a_sweep_stopped_by_an_error_is_reported_and_only_completed_sweeps_are_recorded(tmp_path, monkeypatch):
    """A bug in one sweep of a Workspace run: the summary names the dataset, the sweep that
    completed before it is recorded and saved, the failed one and those after it are not."""
    workspace = tmp_path / "ws"
    ds = vh.make_dataset(workspace / "ds", ["b1", "b2", "b3"])
    _copy_pair(ds, "b1", "b2")
    _use_patterns_dir(monkeypatch, _patterns_dir(tmp_path))

    def broken(*_args, **_kwargs):
        raise RuntimeError("a bug in the blur/motion sweep")

    monkeypatch.setattr(session_mod, "measure_quality", broken)
    summaries = _run_workspace_panel_sweep(tmp_path, monkeypatch, workspace, run_duplicates=True,
                                           run_quality=True, run_patterns=True)

    assert len(summaries) == 1
    assert "ds: a bug in the blur/motion sweep" in summaries[0]
    entry = _saved_entry(ds)
    assert {b: m["reason"] for b, m in entry["marks"].items()} == {"b2": REASON_DUPLICATE}
    assert entry["sweep_flags"]["duplicates"] is True
    assert entry["sweep_flags"]["quality"] is False and entry["sweep_flags"]["patterns"] is False


# =======================================================================================
# Decisions of 0.12.4: a whole channel missing, collections, counts
# =======================================================================================

def test_a_dataset_without_images_in_one_channel_tags_no_pair_and_the_workspace_sweep_names_it(
        tmp_path, monkeypatch):
    """Every pair would look incomplete (say the copy of visible/ has not run yet): none is
    tagged, the missing-pair sweep is not recorded there, and the summary says why."""
    workspace = tmp_path / "ws"
    half = vh.make_dataset(workspace / "half", ["h1", "h2"])
    for image in (half / "visible").iterdir():
        image.unlink()
    whole = vh.make_dataset(workspace / "whole", ["w1"])
    cv2.imwrite(str(whole / "lwir" / "orphan.png"), _noise(3))

    summaries = _run_workspace_panel_sweep(tmp_path, monkeypatch, workspace, run_missing=True)

    assert vh.saved_marks(half) == {}
    assert vh.saved_sweep_flag(half, "missing") is False
    assert vh.saved_marks(whole) == {"orphan": REASON_MISSING_PAIR}
    assert vh.saved_sweep_flag(whole, "missing") is True
    assert len(summaries) == 1
    assert "half: incomplete dataset (no image in visible/)" in summaries[0]


def test_opening_a_dataset_without_one_channel_folder_tags_nothing_and_says_so(workspace, viewer_on):
    import shutil
    from common.ui_messages import TITLE_DATASET_INCOMPLETE

    ds = vh.make_dataset(workspace / "ds", ["b1", "b2"])
    shutil.rmtree(ds / "visible")
    viewer = viewer_on()
    viewer._load_dataset(ds)
    vh.wait_for_workers()

    assert viewer.state.cache_data["marks"] == {}
    assert [title for title, _text in viewer.test_messages] == [TITLE_DATASET_INCOMPLETE]
    assert "ds: no image in visible/" in viewer.test_messages[0][1]


def test_a_collection_tags_and_records_the_missing_pairs_of_its_complete_children(tmp_path):
    col = tmp_path / "col"
    whole = vh.make_dataset(col / "a", ["a1"])
    cv2.imwrite(str(whole / "lwir" / "orphan.png"), _noise(3))
    half = vh.make_dataset(col / "b", ["b1", "b2"])
    for image in (half / "visible").iterdir():
        image.unlink()

    collection = _session(col, collection=True)
    assert _marks(collection) == {"a/orphan": (REASON_MISSING_PAIR, True)}
    assert collection.incomplete_datasets() == {half: ["no image in visible/"]}
    collection.run_missing_pair_sweep()
    collection.distribute_to_children()
    collection.reset_state()

    assert vh.saved_sweep_flag(whole, "missing") is True
    assert vh.saved_sweep_flag(half, "missing") is False


@NOT_ROOT
def test_a_folder_that_cannot_be_entered_does_not_stop_the_workspace_sweep(tmp_path, monkeypatch):
    """With Python 3.12, checking for lwir/ inside a folder that cannot be entered raises:
    such a folder is not looked into, as a subfolder that cannot be listed is not."""
    workspace = tmp_path / "ws"
    good = vh.make_dataset(workspace / "good", ["g1", "g2"])
    locked = vh.make_dataset(workspace / "locked", ["l1"])
    os.chmod(locked, 0)
    try:
        summaries = _run_workspace_panel_sweep(tmp_path, monkeypatch, workspace, run_missing=True)
    finally:
        os.chmod(locked, 0o755)

    assert len(summaries) == 1 and "Processed 1 dataset(s)." in summaries[0]
    assert vh.saved_sweep_flag(good, "missing") is True


def test_opening_a_collection_drops_the_entries_of_pairs_no_longer_there(tmp_path):
    """As opening one of its datasets does (DatasetSession.load)."""
    col = tmp_path / "col"
    child = vh.prepare_dataset(vh.make_dataset(col / "a", ["a1", "a2"]),
                               {"a1": REASON_BLURRY, "a2": REASON_BLURRY})
    for channel in ("lwir", "visible"):
        (child / channel / "a2.png").unlink()  # removed outside the app
    vh.make_dataset(col / "b", ["b1"])
    alone = _session(child)
    assert _marks(alone) == {"a1": (REASON_BLURRY, True)}
    alone.reset_state()  # not saved: the collection reads the child as it is on disk

    collection = _session(col, collection=True)

    assert _marks(collection) == {"a/a1": (REASON_BLURRY, True)}


def test_a_collection_sweep_records_each_child_it_went_through_whole(tmp_path):
    """Dataset menu on a collection: a child with an image that cannot be read keeps its flag
    unset, the others get theirs, as the Workspace sweep does dataset by dataset."""
    col = tmp_path / "col"
    good = vh.make_dataset(col / "a", ["a1", "a2"])
    bad = vh.make_dataset(col / "b", ["b1", "b2"])
    (bad / "visible" / "b2.png").write_bytes(UNDECODABLE)
    collection = _session(col, collection=True)

    failed: List[str] = []
    collection.run_duplicate_sweep(failed_bases=failed)

    assert failed == ["b/b2"]
    assert collection.state.cache_data["sweep_flags"]["duplicates"] is False  # not every child did it
    collection.distribute_to_children()
    collection.reset_state()
    assert vh.saved_sweep_flag(good, "duplicates") is True
    assert vh.saved_sweep_flag(bad, "duplicates") is False


def test_dataset_menu_blur_sweep_on_a_collection_records_each_child_it_went_through_whole(workspace, viewer_on):
    good = vh.prepare_dataset(vh.make_dataset(workspace / "col" / "a", ["a1", "a2"]), {})
    bad = vh.prepare_dataset(vh.make_dataset(workspace / "col" / "b", ["b1", "b2"]), {})
    (bad / "visible" / "b2.png").write_bytes(UNDECODABLE)
    viewer = viewer_on()
    viewer._load_collection(workspace / "col")

    viewer._handle_run_quality_scan()
    vh.wait_until(lambda: not viewer.quality_manager._progress_started)
    vh.wait_for_workers()
    viewer._flush_cache(wait=True)

    assert any("Quality sweep incomplete" in text for text in viewer.test_statuses)
    assert viewer.state.cache_data["sweep_flags"]["quality"] is False
    assert vh.saved_sweep_flag(good, "quality") is True
    assert vh.saved_sweep_flag(bad, "quality") is False


def test_collection_row_leaves_out_a_child_without_pairs(tmp_path):
    workspace = tmp_path / "ws"
    swept = vh.make_dataset(workspace / "col" / "a", ["a1"])
    vh.prepare_dataset(vh.make_dataset(workspace / "col" / "b", ["b1"]), {"b1": REASON_BLURRY}, trash=["b1"])
    _flag_done(swept, "duplicates", "quality")

    invalidate_workspace_cache(workspace)
    rows = {info.name: info for info in scan_workspace(workspace)}

    assert rows["col"].stats.sweep_duplicates_done is True  # its only child with pairs did it
    assert rows["col"].stats.sweep_quality_done is True
    assert rows["col"].stats.sweep_patterns_done is False


def test_sweeps_run_again_count_everything_they_find(tmp_path, monkeypatch):
    """A sweep counts every image it finds among those in the dataset, tagged or not: run
    again, it gives the same counts (the first copy of a duplicate is not counted)."""
    ds = tmp_path / "ds"
    for i in range(14):
        _write_pair(ds, f"s{i:02d}", _noise(i), _noise(100 + i))
    _copy_pair(ds, "s00", "s01")
    _write_pair(ds, "p1", _square(), _square())
    sharpness = {f"s{i:02d}": 100.0 + i for i in range(14)}
    sharpness["p1"] = 1.0
    monkeypatch.setattr(session_mod, "measure_quality",
                        lambda source, base, channel: QualityMetrics(sharpness[base], 1.1))
    matcher = _matcher(_patterns_dir(tmp_path))
    session = _session(ds)

    def run() -> tuple:
        return (session.run_duplicate_sweep(), session.run_quality_sweep(), session.run_pattern_sweep(matcher))

    first = run()
    assert _marks(session) == {"s01": (REASON_DUPLICATE, True), "p1": (REASON_BLURRY, True)}
    assert first == run() == (1, (1, 0), 1)  # p1 matches its pattern, though tagged blurry


# =======================================================================================
# Tags left by older versions or by an earlier state of the files (code review of 0.12.4)
# =======================================================================================

def test_a_full_duplicate_sweep_takes_back_the_tags_of_first_copies(tmp_path):
    """Versions before 0.12.4 tagged both copies: a sweep through every image keeps only the
    repeat's tag, so Delete marked keeps a copy. A person's tag stays."""
    ds = vh.make_dataset(tmp_path / "ds", ["b1", "b2", "b3", "b4"])
    _copy_pair(ds, "b1", "b2")
    _copy_pair(ds, "b3", "b4")
    vh.prepare_dataset(ds, {"b1": REASON_DUPLICATE, "b2": REASON_DUPLICATE})  # automatic, as 0.12.3 left them
    session = _session(ds)
    session.state.set_mark_reason("b3", REASON_DUPLICATE, REASON_DUPLICATE)  # by hand

    assert session.run_duplicate_sweep() == 2

    assert _marks(session) == {"b2": (REASON_DUPLICATE, True), "b3": (REASON_DUPLICATE, False),
                               "b4": (REASON_DUPLICATE, True)}


def test_dataset_menu_duplicate_sweep_takes_back_the_tags_of_first_copies(workspace, viewer_on):
    ds = vh.make_dataset(workspace / "ds", ["b1", "b2", "b3"])
    _copy_pair(ds, "b1", "b2")
    vh.prepare_dataset(ds, {"b1": REASON_DUPLICATE, "b2": REASON_DUPLICATE, "b3": REASON_DUPLICATE})
    viewer = viewer_on()
    viewer._load_dataset(ds)

    assert _run_gui_duplicate_sweep(viewer) == ["completed"]

    assert _marks(viewer.session) == {"b2": (REASON_DUPLICATE, True)}  # b3 is no copy at all


def test_an_incomplete_dataset_loses_its_automatic_missing_pair_tags(tmp_path):
    """Tags set while visible/ was being copied: every pair looks incomplete, so none of the
    automatic tags can be trusted; a person's tag stays."""
    ds = vh.make_dataset(tmp_path / "ds", ["b1", "b2", "b3"])
    for image in (ds / "visible").iterdir():
        image.unlink()
    session = _session(ds)
    # The file as an older version left it: b1 and b2 tagged by its missing-pair sweep
    session.state.apply_auto_marks({"b1": REASON_MISSING_PAIR, "b2": REASON_MISSING_PAIR},
                                   stamp(sweep_origin("missing")))
    session.state.set_mark_reason("b3", REASON_MISSING_PAIR, REASON_MISSING_PAIR)  # by hand
    session.mark_cache_dirty()
    write_cache_payload(session.snapshot_cache_payload())
    session.reset_state()

    session = _session(ds)

    assert _marks(session) == {"b3": (REASON_MISSING_PAIR, False)}


def test_only_the_missing_pair_sweep_reports_an_incomplete_dataset(tmp_path, monkeypatch):
    workspace = tmp_path / "ws"
    half = vh.make_dataset(workspace / "half", ["h1", "h2"])
    for image in (half / "visible").iterdir():
        image.unlink()

    summaries = _run_workspace_panel_sweep(tmp_path, monkeypatch, workspace, run_duplicates=True)

    assert len(summaries) == 1 and "incomplete" not in summaries[0]


def test_a_dataset_swept_but_not_saved_keeps_its_counts_in_the_summary(tmp_path, monkeypatch):
    workspace = tmp_path / "ws"
    ds = vh.make_dataset(workspace / "ds", ["b1", "b2"])
    _copy_pair(ds, "b1", "b2")

    def disk_full(payload):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(session_mod, "write_cache_payload", disk_full)
    summaries = _run_workspace_panel_sweep(tmp_path, monkeypatch, workspace, run_duplicates=True)

    assert len(summaries) == 1
    assert "Processed 1 dataset(s)." in summaries[0] and "Duplicates: 1" in summaries[0]
    assert "ds: not saved: [Errno 28] No space left on device" in summaries[0]
