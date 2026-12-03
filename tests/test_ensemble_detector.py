"""EnsembleDetector thresholds and fusion, and detector identity from the factory
(fake sub-detectors; the factory only builds detectors, no model is loaded)."""
import numpy as np
import pytest

from backend.services.labels.detection.base import (
    COCO_BICYCLE, SCHEMA_CYCLE, SCHEMA_PERSON,
    ClassMapper, DetectionModel, DetectionResult, ModelInfo,
    detection_to_suggestion, get_default_coco_mapper,
)
from backend.services.labels.detection.detector_factory import create_detector
from backend.services.labels.detection.ensemble_detector import EnsembleDetector
from backend.services.labels.label_types import ClassDefinition, LabelConfig

_IMAGE = np.zeros((10, 10, 3), np.uint8)


class _Fake(DetectionModel):
    """Returns fixed detections and records the threshold it was called with."""

    def __init__(self, name, default_thr, detections):
        self.name, self.default_thr, self.detections = name, default_thr, detections
        self.called_with = "not called"

    def detect(self, image, confidence_threshold=None):
        self.called_with = confidence_threshold
        return list(self.detections)

    def get_model_info(self):
        return ModelInfo(name=self.name, version="0", source="test",
                         confidence_threshold=self.default_thr)

    @property
    def supported_class_ids(self):
        return [d.class_id for d in self.detections]

    @property
    def class_names(self):
        return {d.class_id: d.class_name for d in self.detections}


def _identity(*ids):
    return ClassMapper(model_to_schema={i: i for i in ids})


def test_default_threshold_is_the_lowest_sub_model_default():
    gdino, yolo = _Fake("gdino", 0.30, []), _Fake("yolo", 0.25, [])
    ensemble = EnsembleDetector([(gdino, _identity(1)), (yolo, get_default_coco_mapper())], key="ens")

    info = ensemble.get_model_info()
    assert info.confidence_threshold == 0.25
    assert info.key == "ens"
    assert info.revision is None and info.runtime is None  # sub-models not loaded

    ensemble.detect(_IMAGE)
    assert gdino.called_with == 0.25 and yolo.called_with == 0.25


def test_run_threshold_reaches_every_sub_model():
    gdino, yolo = _Fake("gdino", 0.30, []), _Fake("yolo", 0.25, [])
    ensemble = EnsembleDetector([(gdino, _identity(1)), (yolo, get_default_coco_mapper())])

    ensemble.detect(_IMAGE, 0.4)
    assert gdino.called_with == 0.4 and yolo.called_with == 0.4
    ensemble.detect(_IMAGE, 0.0)
    assert gdino.called_with == 0.0 and yolo.called_with == 0.0


def test_overlapping_same_class_boxes_merge_with_noisy_or_confidence():
    a = DetectionResult(class_id=0, class_name="person", bbox=(0.5, 0.5, 0.2, 0.4), confidence=0.6)
    b = DetectionResult(class_id=0, class_name="person", bbox=(0.51, 0.5, 0.2, 0.4), confidence=0.8)
    far = DetectionResult(class_id=0, class_name="person", bbox=(0.1, 0.1, 0.05, 0.05), confidence=0.5)
    mapper = ClassMapper({0: 1})
    ensemble = EnsembleDetector([(_Fake("m1", 0.3, [a, far]), mapper), (_Fake("m2", 0.3, [b]), mapper)])

    results = sorted(ensemble.detect(_IMAGE), key=lambda r: r.confidence)
    assert len(results) == 2
    merged = results[1]
    # The higher-confidence box wins; confidences fuse with noisy-OR
    assert merged.bbox == (0.51, 0.5, 0.2, 0.4)
    assert merged.confidence == pytest.approx(1 - 0.4 * 0.2)
    assert merged.attributes["source_models"] == ["m1", "m2"]
    assert results[0].bbox == far.bbox


def test_fusion_keeps_phrase_and_mapper_inferred_attributes():
    bbox = (0.5, 0.5, 0.2, 0.4)
    # GDINO already outputs schema ids; YOLO outputs COCO ids whose mapper infers attributes.
    gdino = _Fake("gdino", 0.30, [
        DetectionResult(class_id=SCHEMA_CYCLE, class_name="cycle", bbox=bbox, confidence=0.5,
                        attributes={"role": "parked"}, phrase="bike"),
        DetectionResult(class_id=SCHEMA_PERSON, class_name="person", bbox=(0.1, 0.1, 0.05, 0.1),
                        confidence=0.6, attributes={"perceived_gender": "female"}, phrase="woman"),
    ])
    yolo = _Fake("yolo", 0.25, [
        DetectionResult(class_id=COCO_BICYCLE, class_name="bicycle", bbox=(0.51, 0.5, 0.2, 0.4),
                        confidence=0.8, phrase="bicycle"),
    ])
    ensemble = EnsembleDetector([
        (gdino, _identity(SCHEMA_CYCLE, SCHEMA_PERSON)), (yolo, get_default_coco_mapper()),
    ])

    results = {r.class_id: r for r in ensemble.detect(_IMAGE)}
    assert set(results) == {SCHEMA_CYCLE, SCHEMA_PERSON}

    fused = results[SCHEMA_CYCLE]
    # The best member (YOLO) gives the phrase and its mapper's inferred attribute
    assert fused.phrase == "bicycle"
    assert fused.attributes["propulsion"] == "bicycle"
    assert fused.attributes["source_models"] == ["gdino", "yolo"]
    assert fused.confidence == pytest.approx(1 - 0.5 * 0.2)

    single = results[SCHEMA_PERSON]
    assert single.phrase == "woman"
    assert single.attributes["perceived_gender"] == "female"

    # Downstream (identity mapper) the phrase goes to its own field, not to the attributes
    suggestion = detection_to_suggestion(fused, _identity(SCHEMA_CYCLE), suggestion_id=1)
    assert suggestion.phrase == "bicycle"
    assert "raw_label" not in suggestion.attributes
    assert suggestion.attributes["propulsion"] == "bicycle"


def test_detector_attributes_win_over_mapper_inferred_ones():
    yolo = _Fake("yolo", 0.25, [
        DetectionResult(class_id=COCO_BICYCLE, class_name="bicycle", bbox=(0.5, 0.5, 0.2, 0.4),
                        confidence=0.8, attributes={"propulsion": "electric"}, phrase="bicycle"),
    ])
    (result,) = EnsembleDetector([(yolo, get_default_coco_mapper())]).detect(_IMAGE)
    assert result.attributes["propulsion"] == "electric"


def _schema():
    return LabelConfig(
        schema_version="2.0.0", dataset_meta={}, universal_attrs={},
        classes={"1": ClassDefinition.from_dict({"id": 1, "name": "person", "prompt": ["person"]})},
    )


def test_factory_sets_model_identity_without_loading():
    gdino, _ = create_detector("gdino-tiny", label_config=_schema())
    info = gdino.get_model_info()
    assert (info.key, info.model_id) == ("gdino-tiny", "IDEA-Research/grounding-dino-tiny")
    assert not gdino.is_loaded

    yolo, _ = create_detector("yolo26s")
    assert (yolo.get_model_info().key, yolo.get_model_info().model_id) == ("yolo26s", "yolo26s.pt")

    ensemble, _ = create_detector("ensemble-gdino-yolo26", label_config=_schema())
    info = ensemble.get_model_info()
    assert info.key == "ensemble-gdino-yolo26"
    assert info.model_id == "IDEA-Research/grounding-dino-base+yolo26l.pt"
    assert info.confidence_threshold == 0.25  # min(GDINO 0.30, YOLO 0.25)
    assert not ensemble.is_loaded


def test_factory_takes_no_image_size():
    with pytest.raises(TypeError):
        create_detector("yolo26s", image_size=(1920, 1080))
