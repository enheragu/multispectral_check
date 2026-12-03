"""DisplayMapping: stored (original image) boxes <-> boxes in the displayed view."""
import numpy as np
import pytest

from backend.services.labels.bbox_transform import DisplayMapping
from backend.utils.stereo_alignment import AlignmentTransform

SIZE = (640, 480)
CAMERA = [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]
DISTORTION = [-0.25, 0.08, 0.001, -0.0005, 0.0]


def _alignment(**overrides):
    """Visible: scaled by 0.5 and shifted by (40, 30); LWIR: cropped, scaled by 0.5 and shifted.

    Output 400x300, so the image sits inside green padding on every side.
    """
    params = dict(
        vis_matrix=np.array([[0.5, 0.0, 40.0], [0.0, 0.5, 30.0]], dtype=np.float64),
        lwir_offset=(40, 30),
        lwir_scale=0.5,
        output_size=(400, 300),
        fov_corners_out=np.array([[0, 0], [400, 0], [400, 300], [0, 300]]),
        lwir_crop_offset=(0, 0),
    )
    params.update(overrides)
    return AlignmentTransform(**params)


def test_plain_view_is_the_identity():
    box = (0.3, 0.4, 0.2, 0.1)
    for mapping in (
        DisplayMapping("visible", SIZE),
        DisplayMapping("visible", None, rectified=True, camera_matrix=CAMERA, distortion=DISTORTION),
        DisplayMapping("lwir", SIZE, rectified=True),  # rectified without intrinsics shows the raw image
    ):
        assert mapping.is_identity
        assert mapping.to_display(box) == box
        assert mapping.to_original(box) == box


def test_undistort_round_trip():
    mapping = DisplayMapping("visible", SIZE, rectified=True, camera_matrix=CAMERA, distortion=DISTORTION)
    assert not mapping.is_identity
    # Centred on the principal point a box stays a rectangle; elsewhere a small box (about a
    # point) is used, since the enclosing box of a bent rectangle grows
    for box in ((0.5, 0.5, 0.4, 0.3), (0.2, 0.3, 0.003, 0.003), (0.8, 0.7, 0.004, 0.006)):
        shown = mapping.to_display(box)
        assert shown is not None and shown != pytest.approx(box, abs=1e-3)  # the view does move it
        assert mapping.to_original(shown) == pytest.approx(box, abs=1e-3)


def test_undistort_matches_the_points_the_view_draws():
    """Box corners go through the same undistortion as the image (cv2.undistortPoints)."""
    import cv2

    mapping = DisplayMapping("visible", SIZE, rectified=True, camera_matrix=CAMERA, distortion=DISTORTION)
    cam, dist = np.array(CAMERA), np.array(DISTORTION)
    new_cam, _ = cv2.getOptimalNewCameraMatrix(cam, dist, SIZE, 1, SIZE)
    corner = np.array([[[0.1 * 640, 0.2 * 480]]])
    expected = cv2.undistortPoints(corner, cam, dist, P=new_cam).reshape(2)
    assert mapping.points_to_display([(0.1, 0.2)])[0] == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize("channel", ["visible", "lwir"])
def test_alignment_round_trip(channel):
    mapping = DisplayMapping(channel, SIZE, alignment=_alignment())
    box = (0.25, 0.5, 0.2, 0.4)
    shown = mapping.to_display(box)
    # x: (0.25 * 640 * 0.5 + 40) / 400 = 0.3, w: 0.2 * 640 * 0.5 / 400 = 0.16
    assert shown == pytest.approx((0.3, 0.5, 0.16, 0.32))
    assert mapping.to_original(shown) == pytest.approx(box)


def test_alignment_with_undistort_round_trip():
    alignment = _alignment(lwir_crop_offset=(12, 9))
    for channel in ("visible", "lwir"):
        mapping = DisplayMapping(
            channel, SIZE, rectified=True, camera_matrix=CAMERA, distortion=DISTORTION, alignment=alignment,
        )
        box = (0.5, 0.5, 0.3, 0.2)  # centred on the principal point: stays a rectangle
        assert mapping.to_original(mapping.to_display(box)) == pytest.approx(box, abs=1e-3)


def test_box_out_of_view_gives_none():
    # fov_focus-like crop: the output shows only the middle of the image
    crop = _alignment(vis_matrix=np.array([[1.0, 0.0, -160.0], [0.0, 1.0, -120.0]]), output_size=(320, 240))
    mapping = DisplayMapping("visible", SIZE, alignment=crop)
    assert mapping.to_display((0.1, 0.1, 0.1, 0.1)) is None  # in the cropped-away corner
    # Partly in view: clamped to the view
    assert mapping.to_display((0.25, 0.5, 0.1, 0.1)) == pytest.approx((0.05, 0.5, 0.1, 0.2))

    # A box drawn on the padding around the image is not on the image
    padded = DisplayMapping("visible", SIZE, alignment=_alignment())
    assert padded.to_original((0.03, 0.5, 0.04, 0.2)) is None


def test_touches_edge_tests_the_image_edge_not_the_view_edge():
    mapping = DisplayMapping("visible", SIZE, alignment=_alignment())
    # Image spans x in [0.1, 0.9] and y in [0.1, 0.9] of the 400x300 view
    at_image_edge = (0.15, 0.5, 0.1, 0.2)  # left side at 0.1: the image's left edge
    inside = (0.5, 0.5, 0.2, 0.2)
    assert mapping.touches_edge(at_image_edge)
    assert not mapping.touches_edge(inside)
    assert not mapping.touches_edge((0.03, 0.5, 0.04, 0.2))  # only padding: not on the image


@pytest.mark.parametrize("channel", ["visible", "lwir"])
def test_aligned_and_unaligned_views_undistort_the_same_way(channel):
    """The aligned view undistorts with the same code and precision (float64) as the plain
    rectified view: an alignment that changes nothing gives the very same points."""
    identity = _alignment(
        vis_matrix=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), lwir_offset=(0, 0), lwir_scale=1.0,
        output_size=SIZE,
    )
    intrinsics = dict(rectified=True, camera_matrix=CAMERA, distortion=DISTORTION)
    plain = DisplayMapping(channel, SIZE, **intrinsics)
    aligned = DisplayMapping(channel, SIZE, alignment=identity, **intrinsics)
    points = [(0.05, 0.07), (0.5, 0.5), (0.93, 0.81), (0.2, 0.95)]

    expected = plain.points_to_display(points)
    assert expected.dtype == np.float64
    assert np.array_equal(aligned.points_to_display(points), expected)
    box = (0.21, 0.33, 0.004, 0.006)
    assert aligned.to_display(box) == plain.to_display(box)
