"""Tests for label storage and persistence (LabelStorage).

Focus on the data-integrity rules that would silently corrupt a dataset if they
broke: round-trip persistence, AUTO annotations never being written to disk, the
label file being removed when nothing persistent remains, and update_annotation
not editing the wrong box on an unknown id (regression).
"""
from backend.services.labels.label_storage import LabelStorage
from backend.services.labels.label_types import Annotation, AnnotationSource


def _ann(class_id="person", bbox=(0.5, 0.5, 0.2, 0.3), source=AnnotationSource.MANUAL, **attrs):
    return Annotation(class_id=class_id, bbox=bbox, source=source, attributes=dict(attrs))


def test_manual_annotation_round_trips(tmp_path):
    storage = LabelStorage(tmp_path)
    labels = storage.load_labels("lwir", "img")
    labels.add_annotation(_ann("person", (0.4, 0.6, 0.2, 0.3), occluded=True))
    assert storage.save_labels("lwir", "img")

    # Fresh instance -> reads from disk, not memory cache.
    loaded = LabelStorage(tmp_path).load_labels("lwir", "img")
    assert len(loaded.annotations) == 1
    a = loaded.annotations[0]
    assert a.class_id == "person"
    assert tuple(a.bbox) == (0.4, 0.6, 0.2, 0.3)
    assert a.attributes.get("occluded") is True


def test_auto_annotations_are_not_persisted(tmp_path):
    storage = LabelStorage(tmp_path)
    labels = storage.load_labels("visible", "b1")
    labels.add_annotation(_ann("person", source=AnnotationSource.MANUAL))
    labels.add_annotation(_ann("car", (0.1, 0.1, 0.1, 0.1), source=AnnotationSource.AUTO))
    storage.save_labels("visible", "b1")

    loaded = LabelStorage(tmp_path).load_labels("visible", "b1")
    assert len(loaded.annotations) == 1
    assert loaded.annotations[0].class_id == "person"
    assert loaded.annotations[0].source == AnnotationSource.MANUAL


def test_reviewed_annotation_is_persisted(tmp_path):
    storage = LabelStorage(tmp_path)
    labels = storage.load_labels("visible", "b1")
    labels.add_annotation(_ann("dog", source=AnnotationSource.REVIEWED))
    storage.save_labels("visible", "b1")

    loaded = LabelStorage(tmp_path).load_labels("visible", "b1")
    assert len(loaded.annotations) == 1
    assert loaded.annotations[0].source == AnnotationSource.REVIEWED


def test_only_auto_writes_no_file(tmp_path):
    storage = LabelStorage(tmp_path)
    labels = storage.load_labels("visible", "b1")
    labels.add_annotation(_ann("car", source=AnnotationSource.AUTO))
    storage.save_labels("visible", "b1")

    assert not (tmp_path / "labels" / "visible" / "b1.yaml").exists()
    assert LabelStorage(tmp_path).load_labels("visible", "b1").is_empty()


def test_update_annotation_unknown_id_returns_false_and_touches_nothing(tmp_path):
    storage = LabelStorage(tmp_path)
    labels = storage.load_labels("visible", "b1")
    aid = labels.add_annotation(_ann("person"))

    # Regression: an unknown id must NOT fall back to a positional edit.
    assert storage.update_annotation("visible", "b1", aid + 999, class_id="WRONG") is False
    assert labels.get_annotation(aid).class_id == "person"


def test_update_annotation_valid_id_persists(tmp_path):
    storage = LabelStorage(tmp_path)
    labels = storage.load_labels("visible", "b1")
    aid = labels.add_annotation(_ann("person", (0.5, 0.5, 0.2, 0.2)))

    assert storage.update_annotation("visible", "b1", aid, bbox=(0.1, 0.2, 0.3, 0.4)) is True
    storage.save_labels("visible", "b1")

    loaded = LabelStorage(tmp_path).load_labels("visible", "b1")
    assert tuple(loaded.annotations[0].bbox) == (0.1, 0.2, 0.3, 0.4)
