"""One pattern sweep: the session sweep (workspace/batch) and the GUI runnable share the matching
loop (match_patterns) and the marking (DatasetSession.apply_pattern_matches).

- Both paths give the same marks on the same dataset, 'pattern:<file name>' as automatic marks.
- A manual mark on an image that matches a pattern is kept.
- Cancelling stops the loop before the next image; the marks found so far are kept and the
  sweep is not recorded as done.
- The session sweep also works on a collection.
- The shared loop draws no progress bar: the session sweep reports through its reporter.
- A cancelled GUI sweep that finishes late does not clear the next sweep's progress/cancel.
- A GUI sweep whose cancel entry was dropped mid-run (cancel_controller.clear()) still
  removes its progress bar when it finishes.
- The workspace batch runner advances the per-dataset reporter during the pattern sweep.
"""
import shutil
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import pytest

pytest.importorskip("PyQt6")

from backend.services.dataset_session import DatasetSession
from backend.services.pattern_sweep import PatternSweepRunnable, match_patterns
from backend.services.patterns.pattern_matcher import PatternMatcher
from common.provenance import stamp, sweep_origin
from common.reasons import REASON_USER

THRESHOLD = 0.85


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


@pytest.fixture
def patterns_dir(tmp_path):
    folder = tmp_path / "patterns"
    folder.mkdir()
    cv2.imwrite(str(folder / "square.png"), _square())
    return folder


@pytest.fixture
def dataset(tmp_path):
    """p1 and p2 match square.png (p2 by its visible image only); m1 matches too but gets a
    manual mark; n1 and n2 match nothing."""
    ds = tmp_path / "ds"
    _write_pair(ds, "n1", _noise(1), _noise(2))
    _write_pair(ds, "p1", _square(), _square())
    _write_pair(ds, "m1", _square(), _square())
    _write_pair(ds, "n2", _noise(3), _noise(4))
    _write_pair(ds, "p2", _noise(5), _square())
    return ds


def _session(ds: Path) -> DatasetSession:
    session = DatasetSession()
    assert session.load(ds)
    assert session.state.set_mark_reason("m1", REASON_USER, REASON_USER)  # manual
    return session


def _matcher(patterns_dir: Path) -> PatternMatcher:
    matcher = PatternMatcher(patterns_dir, threshold=THRESHOLD)
    assert matcher.load() == 1
    return matcher


def _marks(session: DatasetSession) -> Dict[str, Tuple[str, bool]]:
    return {b: (e["reason"], bool(e["auto"])) for b, e in session.state.cache_data["marks"].items()}


def _run_runnable(runnable: PatternSweepRunnable):
    finished, failed = [], []
    runnable.signals.finished.connect(lambda matched, complete: finished.append((matched, complete)))
    runnable.signals.failed.connect(failed.append)
    runnable.run()
    assert failed == []
    assert len(finished) == 1
    return finished[0]


EXPECTED = {
    "p1": ("pattern:square.png", True),
    "m1": (REASON_USER, False),
    "p2": ("pattern:square.png", True),
}


def test_session_and_gui_paths_give_the_same_marks(dataset, patterns_dir, tmp_path):
    copy = tmp_path / "ds_copy"
    shutil.copytree(dataset, copy)

    session_sweep = _session(dataset)
    assert session_sweep.run_pattern_sweep(_matcher(patterns_dir)) == 3  # every match, m1 (tagged by hand) too

    runnable_session = _session(copy)
    runnable = PatternSweepRunnable(runnable_session.image_source, runnable_session.get_all_bases(),
                                    patterns_dir=patterns_dir, threshold=THRESHOLD)
    matched, complete = _run_runnable(runnable)
    assert matched == {"p1": "square.png", "m1": "square.png", "p2": "square.png"}
    assert complete is True
    assert runnable_session.apply_pattern_matches(matched, stamp(sweep_origin("patterns"))) == 2

    assert _marks(session_sweep) == EXPECTED  # the manual mark on m1 is kept
    assert _marks(runnable_session) == EXPECTED
    for session in (session_sweep, runnable_session):
        assert session.cache_dirty
    # apply_pattern_matches only marks: the code that runs the sweep records it (the GUI's is
    # pinned below), so the session fed by the runnable has no flag yet
    assert session_sweep.state.cache_data["sweep_flags"]["patterns"] is True
    assert runnable_session.state.cache_data["sweep_flags"]["patterns"] is False


def test_cancel_stops_the_loop_before_the_next_image(dataset, patterns_dir):
    session = _session(dataset)
    bases = session.get_all_bases()
    seen = []

    matched, complete = match_patterns(session.image_source, bases, _matcher(patterns_dir),
                                       cancel_check=lambda: len(seen) >= 2,
                                       on_progress=lambda done, total, base: seen.append(base))

    assert seen == bases[:2]
    assert matched == {b: "square.png" for b in bases[:2] if b in ("p1", "m1", "p2")}
    assert complete is False


def test_a_cancel_after_the_last_image_still_completes_the_sweep(dataset, patterns_dir):
    """Completion comes from the loop itself: a cancel request that arrives once every image
    was matched (e.g. the workspace cancel flag) does not undo the sweep flag."""
    session = _session(dataset)
    checks = []

    def _cancel_once_every_image_was_checked() -> bool:
        checks.append(True)
        return len(checks) > len(session.get_all_bases())

    assert session.run_pattern_sweep(_matcher(patterns_dir),
                                     cancel_check=_cancel_once_every_image_was_checked) == 3
    assert session.state.cache_data["sweep_flags"]["patterns"] is True


class _FakeReporter:
    def __init__(self, cancel_after=None):
        self.advanced = 0
        self._cancel_after = cancel_after

    def is_cancelled(self) -> bool:
        return self._cancel_after is not None and self.advanced >= self._cancel_after

    def advance(self, n: int = 1, suffix: str = "") -> None:
        self.advanced += n


def test_session_sweep_reports_through_its_reporter_and_draws_no_bar_of_its_own(
        dataset, patterns_dir, monkeypatch):
    """The session sweep runs inside the workspace's NestedProgress: the shared loop must not
    open a tqdm bar of its own (it would draw over the outer bar)."""
    import backend.services.pattern_sweep as pattern_sweep_mod

    def _no_bar(*args, **kwargs):
        raise AssertionError("match_patterns opened a tqdm bar")

    monkeypatch.setattr(pattern_sweep_mod, "tqdm", _no_bar)
    session = _session(dataset)
    reporter = _FakeReporter()
    assert session.run_pattern_sweep(_matcher(patterns_dir), reporter=reporter) == 3
    assert reporter.advanced == len(session.get_all_bases())
    assert session.state.cache_data["sweep_flags"]["patterns"] is True


def test_session_sweep_stops_when_its_reporter_is_cancelled(dataset, patterns_dir):
    session = _session(dataset)
    reporter = _FakeReporter(cancel_after=1)
    assert session.run_pattern_sweep(_matcher(patterns_dir), reporter=reporter) == 1  # m1, found (tagged by hand)
    assert reporter.advanced == 1
    assert session.state.cache_data["sweep_flags"]["patterns"] is False


def test_cancelled_session_sweep_keeps_its_marks_but_is_not_done(dataset, patterns_dir):
    session = _session(dataset)
    assert session.get_all_bases() == ["m1", "n1", "n2", "p1", "p2"]
    checks = []

    def _cancel_after_four_images() -> bool:
        checks.append(True)
        return len(checks) > 4

    assert session.run_pattern_sweep(_matcher(patterns_dir), cancel_check=_cancel_after_four_images) == 2  # m1, p1
    assert _marks(session) == {"m1": (REASON_USER, False), "p1": ("pattern:square.png", True)}
    assert session.state.cache_data["sweep_flags"]["patterns"] is False


def test_cancelled_runnable_reports_an_incomplete_sweep(dataset, patterns_dir):
    session = _session(dataset)
    runnable = PatternSweepRunnable(session.image_source, session.get_all_bases(),
                                    patterns_dir=patterns_dir, threshold=THRESHOLD)
    runnable.cancel()
    matched, complete = _run_runnable(runnable)
    assert (matched, complete) == ({}, False)

    assert session.apply_pattern_matches(matched, stamp(sweep_origin("patterns"))) == 0
    assert session.state.cache_data["sweep_flags"]["patterns"] is False


def test_session_sweep_marks_the_images_of_a_collection(tmp_path, patterns_dir):
    collection = tmp_path / "col"
    _write_pair(collection / "dsA", "a1", _square(), _square())
    _write_pair(collection / "dsA", "a2", _noise(1), _noise(2))
    _write_pair(collection / "dsB", "b1", _noise(3), _square())
    session = DatasetSession()
    assert session.load_collection(collection)
    assert session.loaded_kind == "collection"

    assert session.run_pattern_sweep(_matcher(patterns_dir)) == 2
    marked = {b.rsplit("/", 1)[-1]: e["reason"] for b, e in session.state.cache_data["marks"].items()}
    assert marked == {"a1": "pattern:square.png", "b1": "pattern:square.png"}
    assert session.state.cache_data["sweep_flags"]["patterns"] is True


def test_gui_cancel_button_stops_the_pattern_sweep(tmp_path, monkeypatch, patterns_dir, dataset):
    """Dataset > Run pattern sweep registers with the cancel button; cancelling it keeps the
    sweep from being recorded as done."""
    import dataclasses

    import frontend.image_viewer as image_viewer_mod
    import viewer_harness as vh
    from config import get_config

    vh.isolate_app_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    shutil.copytree(dataset, workspace / "dsA")
    vh.prepare_dataset(workspace / "dsA", {})
    viewer = vh.open_viewer(monkeypatch, workspace)
    try:
        viewer._load_dataset(workspace / "dsA")
        monkeypatch.setattr(image_viewer_mod, "config",
                            dataclasses.replace(image_viewer_mod.config, patterns_dir=patterns_dir))
        started = []
        monkeypatch.setattr(viewer.thread_pool, "start", started.append)  # run it by hand below

        viewer._handle_run_pattern_scan_action()
        task_id = get_config().progress_task_patterns
        (runnable,) = started
        assert viewer.cancel_controller.active_task() == task_id
        viewer._handle_cancel_action()
        runnable.run()

        assert viewer.cancel_controller.active_task() is None
        assert viewer.state.cache_data["marks"] == {}
        assert viewer.state.cache_data["sweep_flags"]["patterns"] is False
    finally:
        vh.close_viewer(viewer)


def test_a_cancelled_sweep_finishing_late_leaves_the_next_sweep_alone(
        tmp_path, monkeypatch, patterns_dir, dataset):
    """Cancel a pattern sweep, start a new one, then let the cancelled one finish: the new
    sweep keeps its progress bar and its cancel entry."""
    import dataclasses

    import frontend.image_viewer as image_viewer_mod
    import viewer_harness as vh
    from config import get_config

    vh.isolate_app_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    shutil.copytree(dataset, workspace / "dsA")
    vh.prepare_dataset(workspace / "dsA", {})
    viewer = vh.open_viewer(monkeypatch, workspace)
    try:
        viewer._load_dataset(workspace / "dsA")
        monkeypatch.setattr(image_viewer_mod, "config",
                            dataclasses.replace(image_viewer_mod.config, patterns_dir=patterns_dir))
        started = []
        monkeypatch.setattr(viewer.thread_pool, "start", started.append)
        finished_tasks = []
        real_finish = viewer.progress_tracker.finish
        monkeypatch.setattr(viewer.progress_tracker, "finish",
                            lambda task: (finished_tasks.append(task), real_finish(task)))
        task_id = get_config().progress_task_patterns

        viewer._handle_run_pattern_scan_action()
        viewer._handle_cancel_action()
        viewer._handle_run_pattern_scan_action()
        first, second = started
        finished_tasks.clear()

        first.run()  # the cancelled sweep finishes late
        assert finished_tasks == []
        assert viewer.cancel_controller.handler_for(task_id) == second.cancel

        second.run()
        assert finished_tasks == [task_id]
        assert viewer.cancel_controller.active_task() is None
        assert viewer.state.cache_data["sweep_flags"]["patterns"] is True
    finally:
        vh.close_viewer(viewer)


def test_gui_sweep_finishes_its_bar_after_the_cancel_controller_was_cleared(
        tmp_path, monkeypatch, patterns_dir, dataset):
    """A delete or restore during the sweep clears the cancel controller
    (_bump_signature_epoch): the sweep still removes its progress bar when it finishes."""
    import dataclasses

    import frontend.image_viewer as image_viewer_mod
    import viewer_harness as vh
    from config import get_config

    vh.isolate_app_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    shutil.copytree(dataset, workspace / "dsA")
    vh.prepare_dataset(workspace / "dsA", {})
    viewer = vh.open_viewer(monkeypatch, workspace)
    try:
        viewer._load_dataset(workspace / "dsA")
        monkeypatch.setattr(image_viewer_mod, "config",
                            dataclasses.replace(image_viewer_mod.config, patterns_dir=patterns_dir))
        started = []
        monkeypatch.setattr(viewer.thread_pool, "start", started.append)
        task_id = get_config().progress_task_patterns

        viewer._handle_run_pattern_scan_action()
        (runnable,) = started
        assert viewer.progress_tracker.is_busy(task_id)
        viewer._bump_signature_epoch()  # clears the cancel controller mid-sweep
        assert viewer.cancel_controller.handler_for(task_id) is None
        runnable.run()

        assert not viewer.progress_tracker.is_busy(task_id)
        assert viewer.cancel_controller.active_task() is None
        assert viewer.state.cache_data["sweep_flags"]["patterns"] is True
    finally:
        vh.close_viewer(viewer)


def test_workspace_batch_runner_advances_the_dataset_reporter(dataset, patterns_dir):
    from backend.services.batch_operations import SweepConfig, run_sweeps_on_session

    session = _session(dataset)
    reporter = _FakeReporter()
    result = run_sweeps_on_session(
        session, SweepConfig(run_patterns=True, matcher=_matcher(patterns_dir)), reporter=reporter)

    assert result.success
    assert result.patterns == 3  # every match, m1 (tagged by hand) too
    assert reporter.advanced == len(session.get_all_bases())
    assert session.state.cache_data["sweep_flags"]["patterns"] is True
