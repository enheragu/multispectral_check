"""Duplicate sweep on datasets and collections.

Each signature task reads its images through the source captured when it was scheduled (the
collection for namespaced bases), a base is compared with the bases of the same collection
child within the duplicate window, whatever order the results arrive in, and the 'duplicates'
sweep flag is recorded only for a sweep in which every image was processed: a cancelled sweep,
or one where an image fails (including a file that exists but cannot be decoded), leaves it
unset. The session sweep skips a failed image and keeps, and saves, the marks of the others.
"""
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import QThreadPool, QTimer
from PyQt6.QtWidgets import QApplication

import backend.services.dataset_session as session_mod
import backend.services.signatures.signature_controller as controller_mod
import viewer_harness as vh
from backend.dataset_loader import DatasetLoader
from backend.services.cache_writer import CacheFlushRunnable, write_cache_payload
from backend.services.dataset_session import DatasetSession
from backend.services.overlay_orchestrator import OverlayOrchestrator
from backend.services.signatures.signature_controller import SignatureController
from common.provenance import stamp, sweep_origin
from common.reasons import REASON_DUPLICATE, REASON_MISSING_PAIR

# Fake signature per image name: equal values are duplicates, different ones are not.
# f1 and f2 are duplicates inside child 'a'; g1 equals a/f3, but lives in child 'b'.
_SIGNATURE_VALUE = {"f1": 10, "f2": 10, "f3": 120, "g1": 120, "g2": 240}


def _fake_signature(path):
    if path is None:
        return None
    return bytes([_SIGNATURE_VALUE[Path(path).stem]]) * 16


def _by_path(fake):
    """Adapt a fake signature of an image path to image_signature(source, base, channel)."""
    return lambda source, base, channel: fake(source.get_image_path(base, channel))


@pytest.fixture
def collection(tmp_path, monkeypatch):
    """ws/col with children 'a' (f1, f2, f3) and 'b' (g1, g2); no child has a cache yet."""
    vh.isolate_app_home(tmp_path, monkeypatch)
    col = tmp_path / "ws" / "col"
    vh.make_dataset(col / "a", ["f1", "f2", "f3"])
    vh.make_dataset(col / "b", ["g1", "g2"])
    return col


def _run_gui_sweep(viewer, *, on_ready=None, max_inflight: int = 1):
    """Run Dataset > Run duplicate sweep, *max_inflight* images at a time; return the end signals."""
    ends = []
    manager = viewer.signature_manager
    manager._queue_runner.max_inflight = max_inflight
    manager.sweepCompleted.connect(lambda: ends.append("completed"))
    manager.sweepFailed.connect(lambda summary: ends.append(summary))
    if on_ready:
        manager.signatureReady.connect(on_ready)
    viewer._handle_run_duplicate_scan_action()
    vh.wait_until(lambda: ends)
    vh.wait_for_workers()
    return ends


def test_collection_gui_sweep_marks_duplicates_within_one_child(collection, monkeypatch):
    import backend.services.collection as collection_mod
    import frontend.image_viewer as viewer_mod

    errors = []
    for module in (viewer_mod, collection_mod):
        monkeypatch.setattr(module, "log_error", lambda msg, *args, **kwargs: errors.append(msg))
    monkeypatch.setattr(controller_mod, "image_signature", _by_path(_fake_signature))
    viewer = vh.open_viewer(monkeypatch, collection.parent)
    try:
        viewer._load_collection(collection)
        assert vh.saved_sweep_flag(collection / "a") is False

        assert _run_gui_sweep(viewer) == ["completed"]

        # Every image of every child got both signatures, read through the collection
        signatures = viewer.session.state.signatures
        assert sorted(signatures) == ["a/f1", "a/f2", "a/f3", "b/g1", "b/g2"]
        assert all(bucket["lwir"] and bucket["visible"] for bucket in signatures.values())
        marks = viewer.session.state.cache_data["marks"]
        assert {b: e["reason"] for b, e in marks.items()} == {
            "a/f1": REASON_DUPLICATE,
            "a/f2": REASON_DUPLICATE,
        }
    finally:
        vh.close_viewer(viewer)

    # The completed sweep reached every child, with the marks of its own images, without errors
    assert errors == []
    assert vh.saved_marks(collection / "a") == {"f1": REASON_DUPLICATE, "f2": REASON_DUPLICATE}
    assert vh.saved_marks(collection / "b") == {}
    assert vh.saved_sweep_flag(collection / "a") is True
    assert vh.saved_sweep_flag(collection / "b") is True


def test_cancelled_gui_sweep_leaves_the_flag_unset(collection, monkeypatch):
    monkeypatch.setattr(controller_mod, "image_signature", _by_path(_fake_signature))
    viewer = vh.open_viewer(monkeypatch, collection.parent)
    try:
        viewer._load_collection(collection)
        ends = _run_gui_sweep(viewer, on_ready=lambda *_: viewer.signature_manager.cancel_all())
        assert len(ends) == 1 and "cancelled" in ends[0]
        assert viewer.session.state.cache_data["sweep_flags"]["duplicates"] is False
        viewer.session.mark_cache_dirty()
        viewer._flush_cache(wait=True)
    finally:
        vh.close_viewer(viewer)

    assert vh.saved_sweep_flag(collection / "a") is False
    assert vh.saved_sweep_flag(collection / "b") is False


def test_gui_sweep_with_a_failed_image_leaves_the_flag_unset(collection, monkeypatch):
    def failing_signature(path):
        if path is not None and Path(path).stem == "g1":
            raise OSError("unreadable image")
        return _fake_signature(path)

    monkeypatch.setattr(controller_mod, "image_signature", _by_path(failing_signature))
    viewer = vh.open_viewer(monkeypatch, collection.parent)
    try:
        viewer._load_collection(collection)
        ends = _run_gui_sweep(viewer)
        assert len(ends) == 1 and "1 of 5 image(s) failed (b/g1)" in ends[0]
        assert viewer.session.state.cache_data["sweep_flags"]["duplicates"] is False
        viewer.session.mark_cache_dirty()
        viewer._flush_cache(wait=True)
    finally:
        vh.close_viewer(viewer)

    # The images that did get their signatures are still marked
    assert vh.saved_marks(collection / "a") == {"f1": REASON_DUPLICATE, "f2": REASON_DUPLICATE}
    assert vh.saved_sweep_flag(collection / "a") is False
    assert vh.saved_sweep_flag(collection / "b") is False


def test_gui_sweep_finds_a_pair_whose_earlier_frame_finishes_last(collection, monkeypatch):
    """Results are applied in completion order: a/f2 is applied before a/f1 and the pair is still found."""
    f2_emitted = threading.Event()
    real_run = controller_mod.SignatureTask.run

    def run(task):
        real_run(task)
        if task.base == "a/f2":
            f2_emitted.set()  # its result is queued to the GUI thread before a/f1's

    def slow_f1(path):
        if path is not None and Path(path).stem == "f1":
            # No assert here: an AssertionError is a bug, not a failed image, and would
            # escape the task. The sweep started by opening the collection also reads
            # a/f1 and waits out the timeout; the order checked below catches a real miss.
            f2_emitted.wait(10)
        return _fake_signature(path)

    applied = []
    monkeypatch.setattr(controller_mod.SignatureTask, "run", run)
    monkeypatch.setattr(controller_mod, "image_signature", _by_path(slow_f1))
    viewer = vh.open_viewer(monkeypatch, collection.parent)
    try:
        viewer._load_collection(collection)
        on_ready = lambda index, base, *_: applied.append(base)  # noqa: E731
        assert _run_gui_sweep(viewer, on_ready=on_ready, max_inflight=4) == ["completed"]
        assert applied.index("a/f2") < applied.index("a/f1")
        marks = viewer.session.state.cache_data["marks"]
        assert {b: e["reason"] for b, e in marks.items()} == {
            "a/f1": REASON_DUPLICATE,
            "a/f2": REASON_DUPLICATE,
        }
    finally:
        f2_emitted.set()
        vh.close_viewer(viewer)


def test_apply_order_does_not_change_the_pairs_found(collection, monkeypatch):
    session = DatasetSession()
    assert session.load_collection(collection)
    bases = session.get_all_bases()
    # Latest frame first, then backwards: every base meets its neighbours only after them
    for idx in reversed(range(len(bases))):
        sig = _fake_signature(Path(bases[idx]))
        session.apply_signatures(idx, sig, sig, stamp(sweep_origin("duplicates")))
    marks = session.state.cache_data["marks"]
    assert {b: e["reason"] for b, e in marks.items()} == {
        "a/f1": REASON_DUPLICATE,
        "a/f2": REASON_DUPLICATE,
    }


def _dataset_with_corrupt_and_missing_images(root: Path) -> Path:
    """b1..b3 plus 'orphan' (LWIR only: a missing pair); visible/b2.png exists but is not an image."""
    ds = vh.make_dataset(root, ["b1", "b2", "b3"])
    cv2.imwrite(str(ds / "lwir" / "orphan.png"), np.zeros((16, 16, 3), dtype=np.uint8))
    (ds / "visible" / "b2.png").write_bytes(b"\x89PNG\r\n\x1a\nnot really a png")
    return ds


def test_session_sweep_fails_on_an_undecodable_image_but_not_on_a_missing_one(tmp_path):
    ds = _dataset_with_corrupt_and_missing_images(tmp_path / "ds")
    # b3 duplicates b1: found although b2, between them, cannot be read
    for channel in ("lwir", "visible"):
        (ds / channel / "b3.png").write_bytes((ds / channel / "b1.png").read_bytes())
    session = DatasetSession()
    assert session.load(ds)
    assert "orphan" in session.get_all_bases()
    failed = []
    assert session.run_duplicate_sweep(failed_bases=failed) == 1
    assert failed == ["b2"]
    assert session.state.cache_data["sweep_flags"]["duplicates"] is False
    # The marks found in the other images are kept and saved
    assert session.cache_dirty
    write_cache_payload(session.snapshot_cache_payload())
    assert vh.saved_marks(ds) == {"b1": REASON_DUPLICATE, "b3": REASON_DUPLICATE, "orphan": REASON_MISSING_PAIR}
    assert vh.saved_sweep_flag(ds) is False

    # Without the corrupt file, the missing visible image of 'orphan' is no failure
    cv2.imwrite(str(ds / "visible" / "b2.png"), np.full((16, 16, 3), 9, dtype=np.uint8))
    session = DatasetSession()
    assert session.load(ds)
    failed = []
    session.run_duplicate_sweep(failed_bases=failed)
    assert failed == []
    assert session.state.cache_data["sweep_flags"]["duplicates"] is True


def test_gui_sweep_reports_an_undecodable_image_as_failed(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    ds = _dataset_with_corrupt_and_missing_images(workspace / "ds")
    viewer = vh.open_viewer(monkeypatch, workspace)
    try:
        ends = []
        viewer.signature_manager.sweepCompleted.connect(lambda: ends.append("completed"))
        viewer.signature_manager.sweepFailed.connect(ends.append)
        viewer._load_dataset(ds)  # no sweep recorded yet: opening it starts one
        vh.wait_until(lambda: ends)
        assert len(ends) == 1 and "1 of 4 image(s) failed (b2)" in ends[0]
        assert viewer.session.state.cache_data["sweep_flags"]["duplicates"] is False
    finally:
        vh.close_viewer(viewer)
    assert vh.saved_sweep_flag(ds) is False


def test_session_sweep_on_a_collection(collection, monkeypatch):
    monkeypatch.setattr(session_mod, "image_signature", _by_path(_fake_signature))
    session = DatasetSession()
    assert session.load_collection(collection)

    # Cancelled after the first image: no flag
    calls = []
    session.run_duplicate_sweep(cancel_check=lambda: bool(calls.append(1)) or len(calls) > 1)
    assert session.state.cache_data["sweep_flags"]["duplicates"] is False

    # Complete: same-child duplicates only, and the flag reaches every child
    assert session.run_duplicate_sweep() == 1  # a/f2, marked with a/f1
    marks = session.state.cache_data["marks"]
    assert {b: e["reason"] for b, e in marks.items()} == {
        "a/f1": REASON_DUPLICATE,
        "a/f2": REASON_DUPLICATE,
    }
    assert session.state.cache_data["sweep_flags"]["duplicates"] is True
    session.distribute_to_children()  # a collection writes its children
    assert vh.saved_marks(collection / "a") == {"f1": REASON_DUPLICATE, "f2": REASON_DUPLICATE}
    assert vh.saved_marks(collection / "b") == {}
    assert vh.saved_sweep_flag(collection / "a") is True
    assert vh.saved_sweep_flag(collection / "b") is True


def test_queued_tasks_read_the_source_they_were_scheduled_with(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    a = vh.make_dataset(tmp_path / "a", ["f1", "f2"])
    b = vh.make_dataset(tmp_path / "b", ["g1"])
    loaders = {}
    for name, path in (("a", a), ("b", b)):
        loaders[name] = DatasetLoader(str(path))
        assert loaders[name].load_dataset()
    read = []
    monkeypatch.setattr(controller_mod, "image_signature",
                        _by_path(lambda path: read.append(path) or _fake_signature(path)))
    controller = SignatureController(QThreadPool.globalInstance(), max_concurrent=1)
    ready = []
    controller.itemReady.connect(lambda index, base, lwir, vis: ready.append(base))

    # One task runs at a time: a/f2 is created after b/g1 was scheduled, and must still
    # read child a.
    for item in ((0, "f1", loaders["a"]), (1, "f2", loaders["a"]), (2, "g1", loaders["b"])):
        assert controller.schedule(item)
    vh.wait_until(lambda: len(ready) == 3)

    assert sorted(read) == sorted(
        root / channel / f"{base}.png"
        for root, base in ((a, "f1"), (a, "f2"), (b, "g1"))
        for channel in ("lwir", "visible")
    )


def test_base_with_a_dot_is_compared_and_shows_its_reprojection_error(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)  # the overlay renders QPixmaps
    ds = tmp_path / "ds"
    image = np.full((16, 16, 3), 77, dtype=np.uint8)
    for channel in ("lwir", "visible"):
        (ds / channel).mkdir(parents=True)
        for base in ("1733412345.023456", "1733412345.123456"):
            cv2.imwrite(str(ds / channel / f"{base}.png"), image)
    session = DatasetSession()
    assert session.load(ds)

    assert session.run_duplicate_sweep() == 1
    assert session.state.get_mark_reason("1733412345.023456") == REASON_DUPLICATE
    assert session.state.get_mark_reason("1733412345.123456") == REASON_DUPLICATE

    # The overlay shows the error read for this base (explicit keys, not a dotted path).
    session.state.cache_data["reproj_errors"]["lwir"]["1733412345.123456"] = 0.42
    rendered = []

    class _RecordingWorkflow:
        def render(self, base, channel, pixmap, **kwargs):
            rendered.append((channel, kwargs["calibration_errors"]))
            return pixmap

    orchestrator = OverlayOrchestrator(
        _RecordingWorkflow(), None, session, session.state,
        get_label_boxes=lambda base, channel: [],
        get_label_signature=lambda base, channel: None,
        get_label_notice=lambda base, channel: None,
        get_error_thresholds=lambda: {},
        is_view_rectified=lambda: False,
    )
    orchestrator.render_pair("1733412345.123456")
    assert rendered == [("lwir", {"lwir": 0.42, "visible": None}),
                        ("visible", {"lwir": 0.42, "visible": None})]


def test_sweep_flag_survives_an_older_background_flush(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    ds = vh.make_dataset(workspace / "ds", ["b1", "b2"])
    vh.prepare_dataset(ds, {})  # flag set on disk, so opening it starts no sweep

    # Background flushes wait for the gate: a stale flush still running when the sweep
    # completes writes after any direct write the completion would make.
    gate = threading.Event()
    real_run = CacheFlushRunnable.run

    def gated_run(runnable):
        gate.wait(10)
        real_run(runnable)

    monkeypatch.setattr(CacheFlushRunnable, "run", gated_run)
    viewer = vh.open_viewer(monkeypatch, workspace)
    try:
        viewer._load_dataset(ds)
        vh.wait_for_workers()
        viewer.session.state.cache_data["sweep_flags"]["duplicates"] = False
        viewer.session.mark_cache_dirty()
        stale = viewer.session.snapshot_cache_payload()
        viewer._dispatch_cache_flush(stale)
        QTimer.singleShot(200, gate.set)

        viewer._handle_signature_sweep_completed()
        gate.set()
        vh.wait_for_workers()
        assert vh.saved_sweep_flag(ds) is True
    finally:
        gate.set()
        vh.close_viewer(viewer)


def test_gui_sweep_progress_bar_follows_the_completed_images(tmp_path, monkeypatch):
    """The bar advances with every finished image, not only while the first ones are queued."""
    vh.isolate_app_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    bases = [f"h{i:02d}" for i in range(12)]
    ds = vh.make_dataset(workspace / "ds", bases)
    vh.prepare_dataset(ds, {})  # flag set on disk, so opening it starts no sweep
    monkeypatch.setattr(controller_mod, "image_signature",
                        _by_path(lambda path: None if path is None else Path(path).stem.encode() * 4))
    viewer = vh.open_viewer(monkeypatch, workspace)
    try:
        viewer._load_dataset(ds)
        vh.wait_for_workers()
        manager = viewer.signature_manager
        tracker = manager.progress_tracker
        values = []
        real_update = tracker.update

        def recording_update(task_id, value, total=None):
            if task_id == manager.task_id:
                values.append(value)
            real_update(task_id, value, total)

        monkeypatch.setattr(tracker, "update", recording_update)

        assert _run_gui_sweep(viewer, max_inflight=3) == ["completed"]
    finally:
        vh.close_viewer(viewer)

    assert values == sorted(values)
    assert values[-1] >= len(bases) - 1


def test_gui_sweep_completes_after_the_last_image_is_applied(tmp_path, monkeypatch):
    """sweepCompleted comes after every image's result: scheduling the last queued image does
    not end the sweep before that image is scanned."""
    vh.isolate_app_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    ds = vh.make_dataset(workspace / "ds", ["f1", "f2", "f3", "g1", "g2"])
    vh.prepare_dataset(ds, {})  # flag set on disk, so opening it starts no sweep
    monkeypatch.setattr(controller_mod, "image_signature", _by_path(_fake_signature))
    viewer = vh.open_viewer(monkeypatch, workspace)
    try:
        viewer._load_dataset(ds)
        vh.wait_for_workers()
        events = []
        manager = viewer.signature_manager
        manager.signatureReady.connect(lambda index, base, *_: events.append(base))
        manager.sweepCompleted.connect(lambda: events.append("completed"))

        assert _run_gui_sweep(viewer) == ["completed"]  # one image at a time: the last one is scheduled alone

        assert events[-1] == "completed" and events.count("completed") == 1
        assert sorted(events[:-1]) == ["f1", "f2", "f3", "g1", "g2"]
    finally:
        vh.close_viewer(viewer)


def test_gui_sweep_waits_for_an_image_still_scanned_on_demand(tmp_path, monkeypatch):
    """The sweep reaching an image the viewer is still scanning on demand (the current image)
    is refused by the controller, and the sweep still ends only after that image's result."""
    vh.isolate_app_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    ds = vh.make_dataset(workspace / "ds", ["f1", "f2", "f3", "g1", "g2"])
    vh.prepare_dataset(ds, {})  # flag set on disk, so opening it starts no sweep
    gate = threading.Event()

    def gated_signature(path):
        if path is not None and Path(path).stem == "g2":
            gate.wait(10)
        return _fake_signature(path)

    monkeypatch.setattr(controller_mod, "image_signature", _by_path(gated_signature))
    viewer = vh.open_viewer(monkeypatch, workspace)
    app = QApplication.instance()
    try:
        viewer._load_dataset(ds)
        vh.wait_for_workers()
        events = []
        manager = viewer.signature_manager
        manager._queue_runner.max_inflight = 1
        manager.signatureReady.connect(lambda index, base, *_: events.append(base))
        manager.sweepCompleted.connect(lambda: events.append("completed"))
        manager.sweepFailed.connect(events.append)

        viewer._handle_run_duplicate_scan_action()
        assert manager.schedule_index(4) == "g2"  # the viewer scans the current image (g2)

        def run_until(condition):
            # Deliver signals without waiting for every worker: g2's worker holds on the gate
            deadline = time.monotonic() + 30
            while not condition() and time.monotonic() < deadline:
                QThreadPool.globalInstance().waitForDone(20)
                app.processEvents()
            assert condition(), "timed out"

        # The sweep has scanned the others and tried g2 (refused: it is still running)
        scanned = lambda: [event for event in events if event != "completed"]
        run_until(lambda: len(scanned()) == 4 and manager._queue_runner.queued_count == 0)
        assert events == scanned()  # no end yet: g2 is still being scanned
        gate.set()
        run_until(lambda: "completed" in events or len(events) > 5)
        vh.wait_for_workers()

        assert events[-2:] == ["g2", "completed"] and events.count("completed") == 1
        assert sorted(events[:-1]) == ["f1", "f2", "f3", "g1", "g2"]
    finally:
        gate.set()
        vh.close_viewer(viewer)


def _raising_signature(exc):
    def _signature(source, base, channel):
        raise exc
    return _signature


# The task-level classification (failed vs crashed vs cancelled) of the GUI sweep is pinned
# once for both GUI sweeps in test_pair_channel_task.
@pytest.mark.parametrize("exc", [ValueError("cannot decode"), OSError("unreadable image")])
def test_session_sweep_counts_an_unreadable_image_as_failed(tmp_path, monkeypatch, exc):
    ds = vh.make_dataset(tmp_path / "ds", ["f1", "f2"])
    monkeypatch.setattr(session_mod, "image_signature", _raising_signature(exc))

    session = DatasetSession()
    assert session.load(ds)
    failed_bases = []
    session.run_duplicate_sweep(failed_bases=failed_bases)
    assert failed_bases == ["f1", "f2"]


def test_session_sweep_lets_a_programming_error_propagate(tmp_path, monkeypatch):
    ds = vh.make_dataset(tmp_path / "ds", ["f1", "f2"])
    bug = AttributeError("'NoneType' object has no attribute 'shape'")
    monkeypatch.setattr(session_mod, "image_signature", _raising_signature(bug))

    session = DatasetSession()
    assert session.load(ds)
    with pytest.raises(AttributeError):
        session.run_duplicate_sweep()


def test_gui_sweep_stopped_by_a_programming_error_counts_no_failed_image(collection, monkeypatch):
    """As in the session's sweep, a bug stops the GUI sweep: it is not reported as a failed
    image, the sweep ends as not done, and the bug itself goes to the crash handler (here
    caught at the task, so it does not escape the worker thread of the test)."""
    def buggy_signature(path):
        if path is not None and Path(path).stem == "g1":
            raise AttributeError("'NoneType' object has no attribute 'shape'")
        return _fake_signature(path)

    escaped = []
    real_run = controller_mod.SignatureTask.run

    def run(task):
        try:
            real_run(task)
        except AttributeError as exc:
            escaped.append((task.base, str(exc)))

    monkeypatch.setattr(controller_mod.SignatureTask, "run", run)
    monkeypatch.setattr(controller_mod, "image_signature", _by_path(buggy_signature))
    viewer = vh.open_viewer(monkeypatch, collection.parent)
    try:
        viewer._load_collection(collection)
        vh.wait_until(lambda: not viewer.signature_manager._progress_started)  # the sweep at open
        escaped.clear()
        failed = []
        viewer.signature_manager.signatureFailed.connect(lambda base, message: failed.append(base))

        ends = _run_gui_sweep(viewer)

        assert escaped == [("b/g1", "'NoneType' object has no attribute 'shape'")]
        assert failed == []
        assert len(ends) == 1 and "stopped by an internal error" in ends[0]
        assert "failed" not in ends[0]
        assert viewer.session.state.cache_data["sweep_flags"]["duplicates"] is False
    finally:
        vh.close_viewer(viewer)

