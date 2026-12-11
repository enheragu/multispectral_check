"""Every consumer of the visible<->LWIR projection takes the same homography.

The viewer (image alignment and projected "[P]" labels), the export (images and labels) and the
``.stereo_alignment.yaml`` snapshot map pixels between the channels of one calibration. On a
calibration with the shape of DatasetUMH's (LWIR 640x480 with a strong barrel distortion, visible
1600x1200, a small rotation and a translation with a depth component) these tests check that they
all use ``StereoGeometry.homography`` with the plane at the reference depth (10 m), the
fine-tuning offset where the GUI applies it, and the plane at infinity with the parallax off (that
one is still the v0.12.2 matrix, pinned below). Boxes take both lenses' distortion into account,
checked against OpenCV alone, and the export undistorts them with their image.
"""
import copy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

pytest.importorskip("PyQt6")

from backend.services.calibration.calibration_resolver import load_calibration, resolve_calibration
from backend.services.calibration.channel_projection import ChannelProjection, StereoGeometry
from backend.services.export.exporter import _resolve_per_dataset_params
from backend.services.export.image_pipeline import TransformParams, compute_export_homography
from backend.services.export.label_pipeline import build_exported_labels
from backend.services.labels.bbox_transform import map_box
from backend.services.labels.label_types import Annotation, AnnotationSource, ImageLabels
from common.yaml_utils import save_yaml
from config import get_config

CONFIG = get_config()

ROTATION = [[0.9999260010113278, -0.002023945005783392, -0.011995672057355957],
            [0.0019759456617798044, 0.999990000136666, -0.004011890503564093],
            [0.012003671948023221, 0.0039878908315623, 0.9999200010933273]]
INTRINSIC = {
    "channels": {
        "lwir": {"camera_matrix": [[530.0, 0.0, 318.0], [0.0, 531.0, 244.0], [0.0, 0.0, 1.0]],
                 "distortion": [-0.31, 0.12, 0.001, -0.0005, 0.0], "image_size": [640, 480]},
        "visible": {"camera_matrix": [[1410.0, 0.0, 802.0], [0.0, 1412.0, 596.0], [0.0, 0.0, 1.0]],
                    "distortion": [-0.08, 0.05, 0.0002, 0.0001, 0.0], "image_size": [1600, 1200]},
    },
    "square_size": {"value": 60.0, "unit": "mm"},
}
EXTRINSIC = {"rotation": ROTATION, "translation": [0.45, 0.01, 2.2]}  # chessboard squares
SIZES = {"lwir": (640, 480), "visible": (1600, 1200)}
SQUARE_MM = 60.0
DEPTH_M = CONFIG.default_parallax_depth_m
OFFSET = (3.0, -2.0)

# The plane at infinity: what v0.12.2 gave with the parallax off.
H_LWIR_TO_VISIBLE_NO_PARALLAX = [[2.6783445402420507, 0.0006488248375864169, -66.8499337813671],
                                 [0.01876268633104733, 2.663583169733679, -65.59329640770028],
                                 [2.2648437637780118e-05, 7.510152225164522e-06, 0.9908853207815731]]
BOX = (0.42, 0.55, 0.08, 0.3)


@pytest.fixture
def calib(tmp_path):
    folder = tmp_path / "ds"
    folder.mkdir()
    save_yaml(folder / CONFIG.calibration_intrinsic_filename, INTRINSIC)
    save_yaml(folder / CONFIG.calibration_extrinsic_filename, EXTRINSIC)
    return load_calibration(resolve_calibration(folder))


@pytest.fixture
def geometry(calib):
    return StereoGeometry.from_calibration(calib, SQUARE_MM)


def _close(actual, expected):
    return np.allclose(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float), rtol=1e-9, atol=1e-9)


def test_the_plane_at_infinity_is_the_v0_12_2_one(geometry):
    assert _close(geometry.homography("lwir"), H_LWIR_TO_VISIBLE_NO_PARALLAX)


def test_export_maps_through_the_reference_plane(calib, geometry):
    params = _resolve_per_dataset_params(TransformParams(), calib, SQUARE_MM)
    assert params.square_size_mm == SQUARE_MM
    for source in ("lwir", "visible"):
        assert _close(compute_export_homography(calib, params, source_is_lwir=(source == "lwir")),
                      geometry.homography(source, depth_m=DEPTH_M))
    off = _resolve_per_dataset_params(TransformParams(parallax=False), calib, SQUARE_MM)
    assert _close(compute_export_homography(calib, off, source_is_lwir=True), H_LWIR_TO_VISIBLE_NO_PARALLAX)
    # Without a square size the reference depth cannot be used: the plane at infinity.
    unknown = _resolve_per_dataset_params(TransformParams(), calib, None)
    assert _close(compute_export_homography(calib, unknown, source_is_lwir=True), H_LWIR_TO_VISIBLE_NO_PARALLAX)


def _orchestrator(calib, *, apply_parallax=True, offset=OFFSET, rectified=False):
    from backend.services.dataset_session import DatasetSession
    from backend.services.overlay_orchestrator import OverlayOrchestrator

    class _Session:  # the session's calibration accessors over the loaded calibration
        calibration_matrices = DatasetSession.calibration_matrices
        calibration_extrinsic = DatasetSession.calibration_extrinsic

        def __init__(self):
            self.loaded_calibration = calib

        def get_original_image_size(self, _base, channel):
            return SIZES[channel]

        def get_image_path(self, _base, _channel):
            return None   # no files: no point cloud either

    workflow = SimpleNamespace(invalidate=lambda base=None: None)
    orchestrator = OverlayOrchestrator(
        workflow, None, _Session(), None, get_label_boxes=lambda *a: [], get_label_signature=lambda *a: (),
        get_label_notice=lambda *a: None, get_error_thresholds=dict, is_view_rectified=lambda: rectified,
    )
    orchestrator.set_parallax_offset(*offset)
    orchestrator.set_apply_parallax_correction(apply_parallax)
    return orchestrator


def test_viewer_projected_labels_match_the_export(calib, geometry):
    orchestrator = _orchestrator(calib, offset=(0.0, 0.0))
    params = replace(_resolve_per_dataset_params(TransformParams(), calib, SQUARE_MM), undistort=False)
    colour = object()
    for source, target in (("lwir", "visible"), ("visible", "lwir")):
        shown = orchestrator._project_labels([("person", *BOX, colour, False)], source, target, "b1")
        other = ImageLabels(image_file="b1.png", channel=source)
        other.add_annotation(Annotation("person", BOX, source=AnnotationSource.MANUAL))
        exported = build_exported_labels(
            target_channel=target, target_image_file="b1.png", target_image_size=SIZES[target],
            own_native_size=SIZES[target], other_native_size=SIZES[source], own_labels=None, other_labels=other,
            calib=calib, params=params)
        assert _close(shown[0][1:5], exported.annotations[0].bbox) and shown[0][6] is True


def test_viewer_projected_labels_use_the_fine_tuning(calib, geometry):
    orchestrator = _orchestrator(calib)
    colour = object()
    for source, target in (("lwir", "visible"), ("visible", "lwir")):
        shown = orchestrator._project_labels([("person", *BOX, colour, False)], source, target, "b1")
        expected = ChannelProjection(geometry, DEPTH_M, OFFSET).project_box(source, BOX, SIZES[source], SIZES[target])
        assert _close(shown[0][1:5], expected)


@pytest.mark.parametrize("mode, function", [("full", "align_fov_with_padding"), ("fov_focus", "align_fov_crop"),
                                            ("max_overlap", "align_max_overlap")])
def test_viewer_image_alignment(calib, geometry, monkeypatch, mode, function):
    from backend.services import overlay_orchestrator as module

    seen = []

    def _capture(lwir, vis, homography, lwir_size, vis_size, **_rectified_with):
        seen.append((np.asarray(homography), lwir_size, vis_size))
        return lwir, vis, None

    monkeypatch.setattr(module, function, _capture)
    orchestrator = _orchestrator(calib)
    orchestrator._apply_stereo_alignment("lwir-pixmap", "vis-pixmap", mode)
    orchestrator._apply_stereo_alignment("lwir-pixmap", "vis-pixmap", mode)  # the cached one
    assert len(seen) == 2
    for homography, lwir_size, vis_size in seen:
        assert _close(homography, geometry.homography("lwir", depth_m=DEPTH_M, offset=OFFSET))
        assert (lwir_size, vis_size) == (SIZES["lwir"], SIZES["visible"])

    orchestrator.set_apply_parallax_correction(False)
    orchestrator._apply_stereo_alignment("lwir-pixmap", "vis-pixmap", mode)
    assert _close(seen[-1][0], H_LWIR_TO_VISIBLE_NO_PARALLAX)


def test_the_alignment_snapshot_records_the_viewer_homography(calib, geometry):
    from backend.services.stereo_alignment_export import PARALLAX_SOURCE_GUI_FINETUNED, export_stereo_alignment

    dataset = Path(calib.resolution.dataset_dir)
    cases = ((True, SQUARE_MM, geometry.homography("lwir", depth_m=DEPTH_M, offset=OFFSET), DEPTH_M),
             (False, SQUARE_MM, H_LWIR_TO_VISIBLE_NO_PARALLAX, None),
             (True, None, geometry.homography("lwir", offset=OFFSET), None))
    for apply, square, expected, plane in cases:
        assert export_stereo_alignment(
            dataset, calib, parallax_offset=OFFSET, parallax_source=PARALLAX_SOURCE_GUI_FINETUNED,
            apply_parallax=apply, reference_depth_m=DEPTH_M, square_size_mm=square,
        )
        written = yaml.safe_load((dataset / CONFIG.stereo_alignment_filename).read_text(encoding="utf-8"))
        assert _close(written["homography_lwir_to_visible"], expected)
        assert written["parallax_correction"]["plane_depth_m"] == plane
        assert written["parallax_correction"]["offset_px"] == ({"h": 3.0, "v": -2.0} if apply else {"h": 0.0, "v": 0.0})
        assert written["calibration_size"] == {"lwir": [640, 480], "visible": [1600, 1200]}


def _outline(bbox, size):
    """Pixels along the sides of a normalized box in an image of ``size``."""
    width, height = size
    x1, x2 = (bbox[0] - bbox[2] / 2) * width, (bbox[0] + bbox[2] / 2) * width
    y1, y2 = (bbox[1] - bbox[3] / 2) * height, (bbox[1] + bbox[3] / 2) * height
    steps = np.linspace(0.0, 1.0, 41)
    xs, ys = x1 + steps * (x2 - x1), y1 + steps * (y2 - y1)
    return np.concatenate([np.column_stack([xs, np.full_like(xs, y1)]), np.column_stack([xs, np.full_like(xs, y2)]),
                           np.column_stack([np.full_like(ys, x1), ys]), np.column_stack([np.full_like(ys, x2), ys])])


def _enclosing(pixels, size):
    width, height = size
    (x1, y1), (x2, y2) = np.clip(pixels.min(axis=0), 0, size), np.clip(pixels.max(axis=0), 0, size)
    return np.array([(x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height])


def _through_the_plane_with_opencv(source, bbox, depth_m):
    """A box of ``source``'s raw image in the other channel's raw image, computed with OpenCV and the
    calibration constants alone: the rays of its outline, their points on the plane at ``depth_m``
    in front of the source camera, projected through the target camera and its lens."""
    target = "visible" if source == "lwir" else "lwir"
    camera = {ch: np.asarray(INTRINSIC["channels"][ch]["camera_matrix"]) for ch in SIZES}
    lens = {ch: np.asarray(INTRINSIC["channels"][ch]["distortion"]) for ch in SIZES}
    rotation = np.asarray(ROTATION)
    translation = np.asarray(EXTRINSIC["translation"]) * SQUARE_MM / 1000.0
    if source == "visible":
        rotation, translation = rotation.T, -rotation.T @ translation
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)
    rays = cv2.undistortPointsIter(_outline(bbox, SIZES[source]).reshape(-1, 1, 2), camera[source], lens[source],
                                   None, None, criteria).reshape(-1, 2)
    points = np.column_stack([rays * depth_m, np.full(len(rays), depth_m)]) @ rotation.T + translation
    pixels, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), camera[target], lens[target])
    return _enclosing(pixels.reshape(-1, 2), SIZES[target])


@pytest.mark.parametrize("source, bbox", [
    ("lwir", (0.86, 0.84, 0.12, 0.2)),      # in the LWIR's corner, where its lens bends most
    ("visible", (0.92, 0.88, 0.03, 0.06)),   # lands in the LWIR's corner
])
def test_projected_boxes_take_both_lenses_into_account(geometry, source, bbox):
    target = "visible" if source == "lwir" else "lwir"
    expected = _through_the_plane_with_opencv(source, bbox, DEPTH_M)
    projected = ChannelProjection(geometry, DEPTH_M).project_box(source, bbox, SIZES[source], SIZES[target])
    scale = np.array(SIZES[target] * 2, dtype=float)
    assert np.abs((np.asarray(projected) - expected) * scale).max() < 0.5        # pixels
    # The homography alone on the raw images (what the app did before) misses by pixels there
    homography = geometry.homography(source, depth_m=DEPTH_M)
    raw_only = map_box(bbox, lambda pixels: cv2.perspectiveTransform(pixels.reshape(-1, 1, 2), homography).reshape(-1, 2),
                       SIZES[source], SIZES[target])
    assert np.abs((np.asarray(raw_only) - expected) * scale).max() > 4.0


def _paint_and_export(tmp_path, channel, rectangle):
    """Export one ``channel`` image, black but for a white ``rectangle`` (x1, y1, x2, y2 inclusive
    pixels) labelled with its box, undistorted. Returns (exported image, exported box, raw box)."""
    from backend.services.export.exporter import DatasetExportPlan, ExportRequest, run_export

    intrinsic = copy.deepcopy(INTRINSIC)
    # A pincushion visible lens: its undistorted image has a black border, which the export crops
    intrinsic["channels"]["visible"]["distortion"] = [0.12, 0.0, 0.0, 0.0, 0.0]
    ws = tmp_path / "ws"
    ds = ws / "ds"
    for ch, (width, height) in SIZES.items():
        image = np.zeros((height, width, 3), dtype=np.uint8)
        if ch == channel:
            cv2.rectangle(image, rectangle[:2], rectangle[2:], (255, 255, 255), -1)
        (ds / ch).mkdir(parents=True)
        cv2.imwrite(str(ds / ch / "b1.png"), image)
    save_yaml(ds / CONFIG.calibration_intrinsic_filename, intrinsic)
    save_yaml(ds / CONFIG.calibration_extrinsic_filename, EXTRINSIC)
    width, height = SIZES[channel]
    x1, y1, x2, y2 = rectangle[0], rectangle[1], rectangle[2] + 1, rectangle[3] + 1
    raw_box = [(x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height]
    (ds / "labels" / channel).mkdir(parents=True)
    (ds / "labels" / channel / "b1.yaml").write_text(yaml.safe_dump({
        "image_file": "b1.png", "channel": channel,
        "annotations": [{"class_id": "1", "bbox": raw_box, "source": "manual", "id": 1}]}))
    params = TransformParams(undistort=True, align_fov=False, parallax=False)
    request = ExportRequest(workspace_path=ws, output_dir=tmp_path / "out",
                            datasets=[DatasetExportPlan(dataset_path=ds, relative_path=Path("ds"))],
                            channels=(channel,), params=params)
    out = run_export(request).output_root / "ds"
    image = cv2.imread(str(out / channel / "b1.png"), cv2.IMREAD_GRAYSCALE)
    label = yaml.safe_load((out / "labels" / channel / "b1.yaml").read_text())
    return image, np.asarray(label["annotations"][0]["bbox"]), np.asarray(raw_box)


@pytest.mark.parametrize("channel, rectangle", [
    ("lwir", (470, 340, 600, 450)),         # barrel lens
    ("visible", (1300, 950, 1480, 1100)),   # pincushion lens: the image is cropped
])
def test_exported_boxes_are_undistorted_and_cropped_with_their_image(tmp_path, channel, rectangle):
    image, exported, raw = _paint_and_export(tmp_path, channel, rectangle)
    height, width = image.shape
    ys, xs = np.nonzero(image > 127)
    painted = np.array([(xs.min() + xs.max() + 1) / 2 / width, (ys.min() + ys.max() + 1) / 2 / height,
                        (xs.max() + 1 - xs.min()) / width, (ys.max() + 1 - ys.min()) / height])
    scale = np.array([width, height, width, height], dtype=float)
    assert np.abs((exported - painted) * scale).max() < 1.5                    # pixels
    assert np.abs((raw - painted) * scale).max() > 5.0                         # the raw box is off there
    if channel == "visible":
        assert (width, height) != SIZES["visible"]                             # the black border was cropped
