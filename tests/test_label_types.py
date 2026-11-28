"""Pure-model tests for label_types (Annotation / ImageLabels)."""
import pytest

from backend.services.labels.label_types import Annotation, AnnotationSource, ImageLabels


def _ann(class_id="person", bbox=(0.5, 0.5, 0.2, 0.2), source=AnnotationSource.MANUAL):
    return Annotation(class_id=class_id, bbox=bbox, source=source)


def _labels():
    return ImageLabels(image_file="lwir_x.png", channel="lwir")


def test_get_corners_normalized():
    a = _ann(bbox=(0.5, 0.4, 0.2, 0.1))  # xc, yc, w, h
    corners = a.get_corners_normalized()
    expected = (
        (0.4, 0.35),  # top-left
        (0.6, 0.35),  # top-right
        (0.6, 0.45),  # bottom-right
        (0.4, 0.45),  # bottom-left
    )
    for got, exp in zip(corners, expected):
        assert got == pytest.approx(exp)


def test_is_empty():
    labels = _labels()
    assert labels.is_empty()
    labels.add_annotation(_ann())
    assert not labels.is_empty()


def test_count_by_source_and_mark_all_reviewed():
    labels = _labels()
    labels.add_annotation(_ann(source=AnnotationSource.AUTO))
    labels.add_annotation(_ann(source=AnnotationSource.AUTO))
    labels.add_annotation(_ann(source=AnnotationSource.MANUAL))

    counts = labels.count_by_source()
    assert counts[AnnotationSource.AUTO] == 2
    assert counts[AnnotationSource.MANUAL] == 1
    assert counts[AnnotationSource.REVIEWED] == 0
    assert len(labels.get_pending_review()) == 2

    assert labels.mark_all_reviewed() == 2
    counts = labels.count_by_source()
    assert counts[AnnotationSource.AUTO] == 0
    assert counts[AnnotationSource.REVIEWED] == 2
    assert labels.get_pending_review() == []


def test_find_annotation_at_returns_smallest_containing_box():
    labels = _labels()
    labels.add_annotation(_ann("big", bbox=(0.5, 0.5, 0.8, 0.8)))    # x,y in [0.1, 0.9]
    labels.add_annotation(_ann("small", bbox=(0.5, 0.5, 0.2, 0.2)))  # x,y in [0.4, 0.6]

    # Inside both -> the smaller-area box wins.
    assert labels.find_annotation_at(0.5, 0.5).class_id == "small"
    # Inside only the big box.
    assert labels.find_annotation_at(0.5, 0.85).class_id == "big"
    # Outside both.
    assert labels.find_annotation_at(0.95, 0.95) is None
