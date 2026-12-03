"""Tests for the backend progress reporter and nested progress positions."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from backend.services.progress_reporter import NestedProgress, NullReporter, ProgressReporter


def test_on_progress_receives_start_and_advance():
    calls = []
    reporter = ProgressReporter(use_tqdm=False, on_progress=lambda c, t, l: calls.append((c, t, l)))
    reporter.start(3, "Scanning")
    reporter.advance()
    reporter.advance(2, suffix="done")
    reporter.finish()
    assert calls == [(0, 3, "Scanning"), (1, 3, ""), (3, 3, "done")]


def test_tqdm_bar_uses_unit_position_and_leave():
    reporter = ProgressReporter(unit="dataset", position=2, leave=True)
    reporter.start(4, "Workspace")
    bar = reporter._tqdm
    assert bar is not None
    assert bar.unit == "dataset"
    assert abs(bar.pos) == 2  # tqdm stores fixed positions negated
    assert bar.leave is True
    reporter.finish()
    assert reporter._tqdm is None


def test_cancel_check_is_unchanged():
    flag = {"cancel": False}
    reporter = ProgressReporter(use_tqdm=False, cancel_check=lambda: flag["cancel"])
    assert reporter.is_cancelled() is False
    flag["cancel"] = True
    assert reporter.is_cancelled() is True
    assert ProgressReporter(use_tqdm=False).is_cancelled() is False


def test_null_reporter_is_silent_but_cancellable():
    reporter = NullReporter(cancel_check=lambda: True)
    reporter.start(10, "x")
    reporter.advance(5)
    reporter.finish()
    assert reporter._tqdm is None
    assert reporter.is_cancelled() is True


def test_nested_progress_hands_out_distinct_positions_and_releases_them():
    slots = 3
    progress = NestedProgress(6, "Workspace", slots=slots, use_tqdm=False)
    barrier = Barrier(slots)
    seen = []

    def work(_):
        with progress.child(2, "ds") as reporter:
            seen.append(reporter._position)
            barrier.wait(timeout=5)  # all slots held at once
            reporter.advance(2)
        progress.advance()

    with ThreadPoolExecutor(max_workers=slots) as pool:
        list(pool.map(work, range(slots)))

    assert sorted(seen) == [1, 2, 3]
    assert 0 not in seen  # position 0 belongs to the outer bar
    # All released: the pool can hand them out again.
    assert [progress.acquire_position() for _ in range(slots)] == [1, 2, 3]
    with pytest.raises(RuntimeError):
        progress.acquire_position()
    progress.finish()


def test_nested_progress_releases_position_on_error():
    progress = NestedProgress(1, "Workspace", slots=1, use_tqdm=False)
    with pytest.raises(ValueError):
        with progress.child(1, "ds"):
            raise ValueError("boom")
    assert progress.acquire_position() == 1


def test_nested_progress_outer_callback_and_cancel_propagate():
    calls = []
    flag = {"cancel": False}
    progress = NestedProgress(
        2, "Workspace", slots=2, use_tqdm=False,
        cancel_check=lambda: flag["cancel"],
        on_progress=lambda c, t, l: calls.append((c, t, l)),
    )
    with progress.child(5, "ds") as reporter:
        assert reporter.is_cancelled() is False
        flag["cancel"] = True
        assert reporter.is_cancelled() is True
    assert progress.is_cancelled() is True
    progress.advance()
    progress.finish()
    assert calls == [(0, 2, "Workspace"), (1, 2, "")]


def test_tqdm_format_defaults_are_unchanged():
    reporter = ProgressReporter()
    reporter.start(4, "Scan")
    bar = reporter._tqdm
    assert bar.ncols == 100
    assert bar.bar_format is None
    assert bar.mininterval == 0.1
    reporter.finish()


def test_suffix_does_not_force_a_redraw(monkeypatch):
    reporter = ProgressReporter()
    reporter.start(4, "Scan")
    calls = []
    monkeypatch.setattr(reporter._tqdm, "set_postfix_str", lambda s, refresh=True: calls.append(refresh))
    reporter.advance(suffix="dups: 1")
    assert calls == [False]  # update() redraws, subject to mininterval
    reporter.finish()


def test_nested_progress_passes_the_bar_format_to_outer_and_child_bars():
    fmt = "{desc} {percentage:3.0f}%|{bar:30}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]"
    progress = NestedProgress(
        2, "Workspace", slots=1, ncols=120, bar_format=fmt,
        child_mininterval=0.5, child_miniters=1,
    )
    assert progress.outer._tqdm.ncols == 120
    assert progress.outer._tqdm.bar_format == fmt
    assert progress.outer._tqdm.mininterval == 0.1  # outer bar keeps the default
    label = "CameraCalibrationDFKIPattern/mult_01-07-2026_16h42m"  # 51 chars, real workspace
    with progress.child(1500, label) as reporter:
        bar = reporter._tqdm
        assert (bar.ncols, bar.bar_format, bar.mininterval, bar.miniters) == (120, fmt, 0.5, 1)
        bar.n = 120
        line = bar.format_meter(**bar.format_dict)
        assert len(line.split("|")[1]) == 30  # fixed-width bar, as before the refactor
        assert len(line) <= 120 and line.endswith("]")  # not cut, no rate/postfix
        assert "120/1500" in line
    progress.finish()
