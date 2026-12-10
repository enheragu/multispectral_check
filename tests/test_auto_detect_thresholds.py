"""Detection thresholds: per-class min_confidence in LabelService.suggest (read back as
pending suggestions, recorded on the run) and explicit thresholds reaching the detectors
(fake detector / fake YOLO model / fake image source, no model loading)."""
import numpy as np
import yaml

from backend.services.labels.detection.base import (
    ClassMapper, DetectionModel, DetectionResult, ModelInfo,
)
from backend.services.labels.label_service import LabelService
from backend.services.labels.suggestion_store import SuggestionStore
from common.provenance import ORIGIN_CLI


class _FakeDetector(DetectionModel):
    """Returns fixed detections above the threshold it is called with."""

    def __init__(self, default_thr, dets):
        self.default_thr = default_thr
        self.dets = dets
        self.called_with = None

    def detect(self, image, confidence_threshold=None):
        self.called_with = confidence_threshold
        thr = self.default_thr if confidence_threshold is None else confidence_threshold
        return [d for d in self.dets if d.confidence >= thr]

    def get_model_info(self):
        return ModelInfo(name="fake", version="0", source="test", confidence_threshold=self.default_thr,
                         key="fake")

    @property
    def supported_class_ids(self):
        return [1, 2, 3]

    @property
    def class_names(self):
        return {1: "person", 2: "car", 3: "bench"}


class _FakeSource:
    """Image source of the dataset: every base reads as a black frame."""

    def read_image(self, base, channel):
        return np.zeros((10, 10, 3), np.uint8)


def _service(tmp_path, classes):
    cfg = tmp_path / "labels.yaml"
    cfg.write_text(yaml.safe_dump({"schema_version": "2.0.0", "classes": classes}))
    (tmp_path / "ds").mkdir()
    svc = LabelService()
    svc.load_config(cfg)
    svc.open(tmp_path / "ds", _FakeSource())
    return svc


def _det(cid, conf):
    return DetectionResult(class_id=cid, class_name=str(cid), bbox=(0.5, 0.5, 0.1, 0.2), confidence=conf)


def _suggest(svc, base="img"):
    """Suggest on *base* under a run of its own; return the pending suggestions and the run."""
    svc.suggest_once(base, "visible", origin=ORIGIN_CLI)
    (run,) = SuggestionStore(svc._root).runs().values()
    return svc.pending(base, "visible"), run


def test_class_min_confidence_can_be_below_detector_default(tmp_path):
    svc = _service(tmp_path, [
        {"id": 1, "name": "person", "min_confidence": 0.25},
        {"id": 2, "name": "car", "min_confidence": 0.40},
        {"id": 3, "name": "bench"},
    ])
    det = _FakeDetector(0.30, [_det(1, 0.27), _det(2, 0.35), _det(3, 0.27), _det(3, 0.32)])
    svc.set_detector(det, ClassMapper(model_to_schema={1: 1, 2: 2, 3: 3}))

    pending, run = _suggest(svc)

    assert det.called_with == 0.25
    kept = sorted((s.class_id, round(s.score, 2)) for s in pending)
    # person kept at 0.27 (own min 0.25), car dropped (0.35 < 0.40),
    # bench without min uses the detector default 0.30
    assert kept == [("1", 0.27), ("3", 0.32)]
    assert run.thresholds == {"default": 0.30, "classes": {"1": 0.25, "2": 0.40}}


def test_without_class_minimums_detector_default_applies(tmp_path):
    svc = _service(tmp_path, [{"id": 1, "name": "person"}])
    det = _FakeDetector(0.30, [_det(1, 0.27), _det(1, 0.31)])
    svc.set_detector(det, ClassMapper(model_to_schema={1: 1}))

    pending, _run = _suggest(svc)

    # The detector always gets an explicit threshold (its own default here)
    assert det.called_with == 0.30
    assert [round(s.score, 2) for s in pending] == [0.31]


def test_explicit_zero_threshold_is_passed_through(tmp_path):
    """A detector default of 0 (e.g. --threshold 0) is a threshold, not 'unset'."""
    svc = _service(tmp_path, [{"id": 1, "name": "person"}])
    det = _FakeDetector(0.0, [_det(1, 0.02), _det(1, 0.31)])
    svc.set_detector(det, ClassMapper(model_to_schema={1: 1}))

    pending, _run = _suggest(svc)

    assert det.called_with == 0.0
    assert sorted(round(s.score, 2) for s in pending) == [0.02, 0.31]


class _FakeYoloModel:
    """Stands in for the ultralytics model: records the conf it is called with."""

    def __init__(self):
        self.conf = None

    def __call__(self, image, conf, verbose):
        self.conf = conf
        return []


def test_yolo_uses_explicit_zero_threshold():
    from backend.services.labels.detection.yolov8 import YoloV8Detector

    yolo = YoloV8Detector("fake.pt", confidence_threshold=0.25)
    yolo._model = _FakeYoloModel()
    image = np.zeros((10, 10, 3), np.uint8)

    yolo.detect(image, 0.0)
    assert yolo._model.conf == 0.0
    yolo.detect(image)
    assert yolo._model.conf == 0.25


def test_class_min_confidence_can_differ_per_channel(tmp_path):
    """min_confidence {visible: x, lwir: y}: each run uses its channel's minimum and records it;
    a channel left out uses the detector default."""
    svc = _service(tmp_path, [
        {"id": 1, "name": "person", "min_confidence": 0.30},
        {"id": 2, "name": "car", "min_confidence": {"visible": 0.25, "lwir": 0.45}},
        {"id": 3, "name": "bench", "min_confidence": {"visible": 0.26}},
    ])
    det = _FakeDetector(0.35, [_det(1, 0.32), _det(2, 0.30), _det(2, 0.50), _det(3, 0.28), _det(3, 0.40)])
    svc.set_detector(det, ClassMapper(model_to_schema={1: 1, 2: 2, 3: 3}))

    svc.suggest_once("a", "visible", origin=ORIGIN_CLI)
    visible_called = det.called_with
    svc.suggest_once("b", "lwir", origin=ORIGIN_CLI)
    runs = {run.channel: run for run in SuggestionStore(svc._root).runs().values()}

    assert visible_called == 0.25 and det.called_with == 0.30
    kept = {ch: sorted((s.class_id, round(s.score, 2)) for s in svc.pending(base, ch))
            for base, ch in (("a", "visible"), ("b", "lwir"))}
    # visible: person 0.32 >= 0.30, car 0.30 and 0.50 >= 0.25, bench 0.28 and 0.40 >= 0.26
    assert kept["visible"] == [("1", 0.32), ("2", 0.3), ("2", 0.5), ("3", 0.28), ("3", 0.4)]
    # lwir: car needs 0.45, bench has no lwir minimum and uses the detector default 0.35
    assert kept["lwir"] == [("1", 0.32), ("2", 0.5), ("3", 0.4)]
    assert runs["visible"].thresholds == {"default": 0.35, "classes": {"1": 0.30, "2": 0.25, "3": 0.26}}
    assert runs["lwir"].thresholds == {"default": 0.35, "classes": {"1": 0.30, "2": 0.45}}
