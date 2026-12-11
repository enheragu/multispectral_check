"""Box geometry helpers in bbox_transform (normalised centre-format boxes)."""
import numpy as np
import pytest

from backend.services.labels.bbox_transform import (
    BoxMappingError,
    bbox_area,
    bbox_contains,
    bbox_corners,
    bbox_from_corners,
    bbox_iou,
    bbox_to_xyxy,
    bbox_touches_edge,
    map_box,
)
from config import get_config


def test_bbox_to_xyxy_and_area():
    assert bbox_to_xyxy((0.5, 0.4, 0.2, 0.4)) == pytest.approx((0.4, 0.2, 0.6, 0.6))
    assert bbox_area((0.5, 0.4, 0.2, 0.4)) == pytest.approx(0.08)


def test_bbox_iou():
    box = (0.5, 0.5, 0.2, 0.2)
    assert bbox_iou(box, box) == pytest.approx(1.0)
    # Disjoint and edge-touching boxes do not overlap
    assert bbox_iou(box, (0.9, 0.9, 0.1, 0.1)) == 0.0
    assert bbox_iou(box, (0.7, 0.5, 0.2, 0.2)) == 0.0
    # Shifted by half a width: intersection 0.1*0.2, union 2*0.04 - 0.02
    assert bbox_iou(box, (0.6, 0.5, 0.2, 0.2)) == pytest.approx(0.02 / 0.06)
    # Nested box: IoU is the area ratio
    assert bbox_iou(box, (0.5, 0.5, 0.1, 0.1)) == pytest.approx(0.25)
    # Degenerate boxes give 0, not a division error
    assert bbox_iou((0.5, 0.5, 0.0, 0.0), (0.5, 0.5, 0.0, 0.0)) == 0.0


def test_bbox_contains_includes_border():
    box = (0.5, 0.5, 0.2, 0.2)
    assert bbox_contains(box, 0.5, 0.5)
    assert bbox_contains(box, 0.4, 0.6)
    assert not bbox_contains(box, 0.39, 0.5)
    assert not bbox_contains(box, 0.5, 0.61)


def test_corners_round_trip():
    box = (0.3, 0.6, 0.2, 0.1)
    corners = bbox_corners(box)
    # top-left, top-right, bottom-right, bottom-left
    assert corners[0] == pytest.approx((0.2, 0.55))
    assert corners[1] == pytest.approx((0.4, 0.55))
    assert corners[2] == pytest.approx((0.4, 0.65))
    assert corners[3] == pytest.approx((0.2, 0.65))
    assert bbox_from_corners(corners) == pytest.approx(box)
    # Any point cloud gives its enclosing box
    assert bbox_from_corners([(0.1, 0.9), (0.5, 0.2), (0.3, 0.4)]) == pytest.approx((0.3, 0.55, 0.4, 0.7))


def test_bbox_touches_edge_uses_config_margin():
    margin = get_config().label_edge_truncation_margin
    assert not bbox_touches_edge((0.5, 0.5, 0.2, 0.2))
    # Left edge within the margin counts; just past it does not
    assert bbox_touches_edge((margin / 2 + 0.1, 0.5, 0.2, 0.2))
    assert not bbox_touches_edge((margin * 2 + 0.1, 0.5, 0.2, 0.2))
    # Right, top and bottom edges
    assert bbox_touches_edge((0.95, 0.5, 0.1, 0.2))
    assert bbox_touches_edge((0.5, 0.05, 0.2, 0.1))
    assert bbox_touches_edge((0.5, 0.95, 0.2, 0.1))


def test_map_box_scales_clamps_and_bounds_bent_edges():
    identity = lambda pixels: pixels  # noqa: E731
    # Same-size images: the box is unchanged
    assert map_box((0.5, 0.5, 0.2, 0.2), identity, (100, 50), (100, 50)) == pytest.approx((0.5, 0.5, 0.2, 0.2))
    # +20 px in x on a 100 px wide target: box clipped at the right edge
    shift = lambda pixels: pixels + (20.0, 0.0)  # noqa: E731
    assert map_box((0.8, 0.5, 0.2, 0.2), shift, (100, 100), (100, 100)) == pytest.approx((0.95, 0.5, 0.1, 0.2))
    # Entirely outside the target image -> None; a mapping without a finite answer is an error
    assert map_box((0.5, 0.5, 0.2, 0.2), lambda pixels: pixels + (500.0, 0.0), (100, 100), (100, 100)) is None
    with pytest.raises(BoxMappingError):
        map_box((0.5, 0.5, 0.2, 0.2), lambda pixels: pixels * np.nan, (100, 100), (100, 100))
    # An edge bent outwards in its middle (as a lens bends it) widens the box: not only the corners count
    bulge = lambda pixels: pixels + np.column_stack(  # noqa: E731
        [10.0 * np.sin(np.pi * (pixels[:, 1] - 40.0) / 20.0) * (pixels[:, 0] > 59.0), np.zeros(len(pixels))])
    assert map_box((0.5, 0.5, 0.2, 0.2), bulge, (100, 100), (100, 100)) == pytest.approx((0.55, 0.5, 0.3, 0.2))