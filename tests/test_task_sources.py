"""Per-base background tasks resolve images through their source (dataset loader or collection).

CalibrationTask and QualityTask take the source captured when they are created and the full
base, so collections whose child keys and bases contain '/' read the right files: the
collection resolves the namespaced base (Collection.resolve), not a split on the first '/'.
"""
import time

import pytest

from PyQt6.QtCore import QThreadPool
from PyQt6.QtWidgets import QApplication

import backend.utils.calibration as calib_mod
from backend.dataset_loader import DatasetLoader
from backend.services.calibration.calibration_controller import CalibrationController, CalibrationTask
from backend.services.collection import Collection
from backend.services.dataset_session import DatasetSession
from backend.services.quality import quality_controller as quality_mod
from backend.services.quality.quality_controller import QualityController, QualityMetrics
from backend.services.quality.quality_scan_manager import QualityScanManager
from common.reasons import REASON_BLURRY
from viewer_harness import isolate_app_home, make_dataset


@pytest.fixture
def nested(tmp_path, monkeypatch):
    """col/a/b (child key 'a/b') with nested bases seq1/*, and col/c with flat bases."""
    isolate_app_home(tmp_path, monkeypatch)
    col = tmp_path / "col"
    make_dataset(col / "a" / "b", ["seq1/blurry"] + [f"seq1/ok{i}" for i in range(7)])
    make_dataset(col / "c", [f"ok{i}" for i in range(7)])
    return col


def test_analyze_base_raises_when_a_channel_is_missing(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["b1"])
    loader = DatasetLoader(str(ds))
    assert loader.load_dataset()
    (ds / "visible" / "b1.png").unlink()
    with pytest.raises(FileNotFoundError):
        calib_mod.analyze_base(loader, "b1", (7, 7))


def test_the_session_image_source_is_the_open_collection_or_dataset_loader(nested, tmp_path):
    session = DatasetSession()
    assert session.image_source is None

    assert session.load_collection(nested)
    assert isinstance(session.image_source, Collection) and session.image_source is session.collection

    assert session.load(make_dataset(tmp_path / "ds", ["b1"]))
    assert isinstance(session.image_source, DatasetLoader) and session.image_source is session.loader


def test_detection_task_resolves_a_nested_collection_base(nested, monkeypatch):
    seen = []
    real_read = DatasetLoader.read_image

    def spy_read(loader, base, channel, *, gray=False):
        seen.append(loader.get_image_path(base, channel))
        return real_read(loader, base, channel, gray=gray)

    monkeypatch.setattr(DatasetLoader, "read_image", spy_read)
    monkeypatch.setattr(calib_mod, "detect_chessboard_in_image",
                        lambda image, pattern_size, cancel=None: (True, [[0.0, 0.0]], None, (16, 16)))

    class _Session:
        loader = None
        collection = Collection(nested)
        image_source = collection

    assert _Session.collection.discover_children()
    controller = CalibrationController(_Session(), (7, 7))
    task = controller._create_task("a/b/seq1/ok0")
    assert isinstance(task, CalibrationTask) and task.source is _Session.collection

    events = []
    task.signals.completed.connect(lambda e, b, res, cor: events.append((b, dict(res))))
    task.signals.failed.connect(lambda e, b, msg: events.append(("failed", msg)))
    task.run()

    assert seen == [
        nested / "a" / "b" / "lwir" / "seq1" / "ok0.png",
        nested / "a" / "b" / "visible" / "seq1" / "ok0.png",
    ]
    assert events == [("a/b/seq1/ok0", {"lwir": True, "visible": True})]


def test_collection_quality_sweep_marks_namespaced_bases(nested, monkeypatch):
    measured = []

    def fake_measure(source, base: str, channel: str) -> QualityMetrics:
        path = source.get_image_path(base, channel)
        measured.append(path)
        lap = 5.0 if path.stem == "blurry" else 100.0
        return QualityMetrics(laplacian_var=lap, anisotropy=1.1)

    monkeypatch.setattr(quality_mod, "measure_quality", fake_measure)

    class _Stub:
        def __getattr__(self, _):
            return lambda *a, **k: None

    # Each dataset is judged on its own (at least 12 images): five more for a/b
    make_dataset(nested / "a" / "b", [f"seq1/more{i}" for i in range(5)])
    session = DatasetSession()
    assert session.load_collection(nested)
    manager = QualityScanManager(
        parent=None,
        session=session,
        controller=QualityController(),
        progress_tracker=_Stub(),
        cancel_controller=_Stub(),
        task_id="test",
        max_inflight=4,
        timer_interval_ms=1,
    )
    finished = []
    manager.finished.connect(lambda blurry, motion: finished.append((blurry, motion)))
    assert manager.prime(force=True) == ("queued", 20)

    app = QApplication.instance()
    deadline = time.monotonic() + 30
    while not finished and time.monotonic() < deadline:
        QThreadPool.globalInstance().waitForDone(50)
        app.processEvents()

    assert finished == [(1, 0)]
    assert len(measured) == 40  # both channels of every pair were read
    assert nested / "a" / "b" / "lwir" / "seq1" / "blurry.png" in measured
    marks = session.state.cache_data["marks"]
    assert {b: e["reason"] for b, e in marks.items()} == {"a/b/seq1/blurry": REASON_BLURRY}
