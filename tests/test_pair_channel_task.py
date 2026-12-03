"""PairChannelTask classifies the outcome of one image once, for both GUI sweeps.

The duplicate sweep's SignatureTask and the blur/motion sweep's QualityTask run the same
PairChannelTask.run: only an image that cannot be read (ValueError, OSError) is a failed image;
any other exception is a bug, reported as "crashed" (never as a failed image) and re-raised for
the crash handler; a cancelled task reports nothing but its end. Every task frees its slot
("finished"). The manager- and session-level behaviour of each sweep is pinned in
test_duplicate_sweep and test_quality_parity.
"""
import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QApplication

import backend.services.quality.quality_controller as quality_mod
import backend.services.signatures.signature_controller as signature_mod
from backend.services.dataset_session import DatasetSession
from viewer_harness import make_dataset

_QAPP = None  # keep a reference: an unreferenced QApplication is collected at once

# (task class, module of the per-channel function it calls, that function's name)
TASKS = [
    pytest.param(signature_mod.SignatureTask, signature_mod, "image_signature", id="signature"),
    pytest.param(quality_mod.QualityTask, quality_mod, "measure_quality", id="quality"),
]


@pytest.fixture(autouse=True)
def _app():
    global _QAPP
    _QAPP = QApplication.instance() or QApplication([])


@pytest.fixture
def source(tmp_path):
    session = DatasetSession()
    assert session.load(make_dataset(tmp_path / "ds", ["f1"]))
    return session.image_source


def _run(task_class, source):
    """Run the task of f1 in this thread; return (failed, crashed, completed, finished, task)."""
    task = task_class(7, 0, "f1", source)
    failed, crashed, completed, finished = [], [], [], []
    task.signals.failed.connect(lambda epoch, base, message: failed.append((epoch, base, message)))
    task.signals.crashed.connect(lambda epoch, base: crashed.append((epoch, base)))
    task.signals.completed.connect(lambda *args: completed.append(args))
    task.signals.finished.connect(finished.append)
    return failed, crashed, completed, finished, task


def _raising(exc):
    def compute(source, base, channel):
        raise exc
    return compute


@pytest.mark.parametrize("task_class, module, name", TASKS)
def test_both_results_are_reported_together(task_class, module, name, source, monkeypatch):
    monkeypatch.setattr(module, name, lambda source, base, channel: f"{base}:{channel}")
    failed, crashed, completed, finished, task = _run(task_class, source)
    task.run()
    assert completed == [(7, 0, "f1", "f1:lwir", "f1:visible")]
    assert failed == [] and crashed == [] and finished == [task]


@pytest.mark.parametrize("exc", [ValueError("cannot decode"), OSError("unreadable image")])
@pytest.mark.parametrize("task_class, module, name", TASKS)
def test_an_unreadable_image_is_a_failed_image(task_class, module, name, source, monkeypatch, exc):
    monkeypatch.setattr(module, name, _raising(exc))
    failed, crashed, completed, finished, task = _run(task_class, source)
    task.run()
    assert failed == [(7, "f1", str(exc))] and crashed == []
    assert completed == [] and finished == [task]


@pytest.mark.parametrize("task_class, module, name", TASKS)
def test_a_programming_error_is_a_crash_and_propagates(task_class, module, name, source, monkeypatch):
    monkeypatch.setattr(module, name, _raising(AttributeError("'NoneType' object has no attribute 'shape'")))
    failed, crashed, completed, finished, task = _run(task_class, source)
    with pytest.raises(AttributeError):
        task.run()
    assert crashed == [(7, "f1")] and failed == []
    assert completed == [] and finished == [task]


@pytest.mark.parametrize("task_class, module, name", TASKS)
def test_a_cancelled_task_reports_nothing_but_its_end(task_class, module, name, source, monkeypatch):
    computed = []
    monkeypatch.setattr(module, name, lambda source, base, channel: computed.append(channel))
    failed, crashed, completed, finished, task = _run(task_class, source)
    task.cancel()
    task.run()
    assert computed == []
    assert failed == [] and crashed == [] and completed == [] and finished == [task]
