"""Tests for the export label pipeline (bbox crop re-normalization + assembly)."""
import pytest

from backend.services.export.image_pipeline import TransformParams
from backend.services.export.label_pipeline import _apply_affine_crop, build_exported_labels
from backend.services.labels.label_types import Annotation, AnnotationSource, ImageLabels


def test_affine_crop_full_frame_is_identity():
    bbox = (0.5, 0.5, 0.2, 0.3)
    assert _apply_affine_crop(bbox, (640, 480), (0, 0, 640, 480)) == pytest.approx(bbox)


def test_affine_crop_right_half_renormalizes():
    # A box centered at x=0.75 in the full frame sits at the centre of the right
    # half, and its width doubles relative to the half-width crop.
    out = _apply_affine_crop((0.75, 0.5, 0.2, 0.2), (640, 480), (320, 0, 320, 480))
    assert out == pytest.approx((0.5, 0.5, 0.4, 0.2))


def test_affine_crop_box_outside_crop_returns_none():
    assert _apply_affine_crop((0.1, 0.1, 0.1, 0.1), (640, 480), (320, 0, 320, 480)) is None


def test_build_exported_labels_keeps_own_persistent_drops_auto():
    own = ImageLabels(image_file="lwir_x.png", channel="lwir")
    own.add_annotation(Annotation("person", (0.5, 0.5, 0.2, 0.3), source=AnnotationSource.MANUAL))
    own.add_annotation(Annotation("car", (0.3, 0.3, 0.1, 0.1), source=AnnotationSource.AUTO))

    out = build_exported_labels(
        target_channel="lwir",
        target_image_file="lwir_x.png",
        target_image_size=(640, 480),
        own_native_size=(640, 480),
        other_native_size=None,
        own_labels=own,
        other_labels=None,
        calib=None,  # no projection of the other channel
        params=TransformParams(align_fov=False),
        both_channels_selected=False,
    )

    # AUTO is not exported; the MANUAL box passes through unchanged (full-frame crop).
    assert len(out.annotations) == 1
    a = out.annotations[0]
    assert a.class_id == "person"
    assert tuple(a.bbox) == pytest.approx((0.5, 0.5, 0.2, 0.3))
    assert out.channel == "lwir"
