"""Adversarial checks of the dataset export and the label projection (export audit, 2026-12-10).

The exported labels are the training data: a box lost, invented, shifted or paired with another
image does not show in the app, it shows as a worse model. These tests build small synthetic
datasets and check the export end to end against values computed apart:

- Geometry: a planar scene at the reference depth (10 m) is rendered into both raw images with
  the calibration's own lens model (OpenCV only), each object labelled in ONE channel. After an
  aligned export (undistorted or not, up- or downsampled) every exported image carries every
  object once, native or projected, on its painted pixels.
- Round trip: undistorting and distorting a raw pixel, and projecting a box to the other channel
  and back, give it back.
- Silent failures: an image that cannot be read or written, a label file or ``.export_info.yaml``
  that cannot be written, an export into a folder holding an older export.
- Pairing: each exported image is the file of its own base (timestamp-like names, collections
  whose children repeat bases, subfolders, the '<channel>_' file prefix); a trashed pair stays out;
  two exports give the same files.
- Viewer = export: the Max-overlap view draws LWIR labels where the LWIR image shows the object,
  and the rectified view's projected boxes are the export's.

Each failure the audit found has its test here (xfail(strict) until the third round of fixes,
which made them pass), next to the tests of how each was fixed.
"""
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pytest
import yaml

pytest.importorskip("PyQt6")

import viewer_harness as vh
from backend.services.calibration.calibration_resolver import load_calibration, resolve_calibration
from backend.services.calibration.channel_projection import ChannelProjection, StereoGeometry
from backend.services.export import exporter
from backend.services.export.exporter import (DatasetExportPlan, ExportFolderError, ExportRequest, ExportResult,
                                              run_export)
from backend.services.export.image_pipeline import (RESOLUTION_DOWNSAMPLE, RESOLUTION_UPSAMPLE, TransformParams,
                                                    transform_aligned_pair)
from backend.services.labels.bbox_transform import BoxMappingError
from backend.services.labels.label_storage import LabelStorage
from backend.services.labels.label_types import Annotation, AnnotationSource
from common.yaml_utils import save_yaml
from config import get_config

CONFIG = get_config()

# A calibration with the shape of DatasetUMH's (strong LWIR barrel lens, a visible camera ~2.66x
# the LWIR's focal length, a small rotation and a translation with a depth component), at half the
# resolution so that every image stays small.
SIZES = {"lwir": (320, 240), "visible": (800, 600)}
CAMERA = {"lwir": [[265.0, 0.0, 159.0], [0.0, 265.5, 122.0], [0.0, 0.0, 1.0]],
          "visible": [[705.0, 0.0, 401.0], [0.0, 706.0, 298.0], [0.0, 0.0, 1.0]]}
LENS = {"lwir": [-0.31, 0.12, 0.001, -0.0005, 0.0], "visible": [-0.08, 0.05, 0.0002, 0.0001, 0.0]}
ROTATION = [[0.9999260010113278, -0.002023945005783392, -0.011995672057355957],
            [0.0019759456617798044, 0.999990000136666, -0.004011890503564093],
            [0.012003671948023221, 0.0039878908315623, 0.9999200010933273]]
TRANSLATION_SQUARES = [0.45, 0.01, 2.2]
SQUARE_MM = 60.0
INTRINSIC = {"channels": {ch: {"camera_matrix": CAMERA[ch], "distortion": LENS[ch], "image_size": list(SIZES[ch])}
                          for ch in SIZES},
             "square_size": {"value": SQUARE_MM, "unit": "mm"}}
EXTRINSIC = {"rotation": ROTATION, "translation": TRANSLATION_SQUARES}
DEPTH_M = CONFIG.default_parallax_depth_m

# Objects of the scene: rectangles on the plane at DEPTH_M in front of the LWIR camera, in its
# normalized coordinates (x/z, y/z), and the channel each one is labelled in.
OBJECTS = {
    "a": ((-0.35, -0.10, -0.15, 0.25), "visible"),   # left of centre
    "b": ((0.12, 0.05, 0.36, 0.33), "lwir"),         # lower right, where the LWIR lens bends
    "c": ((0.40, -0.40, 0.50, -0.28), "visible"),    # top-right corner of the overlap
}
CLASS_OF = {"a": "person", "b": "car", "c": "cycle"}

_UNDISTORT_EXACT = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)


# ── synthetic data ───────────────────────────────────────────────────────


def _plane_coordinates(channel: str) -> np.ndarray:
    """(h, w, 2) LWIR-normalized coordinates of the plane point each raw pixel of ``channel`` sees."""
    width, height = SIZES[channel]
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    pixels = np.column_stack([u.ravel(), v.ravel()]).reshape(-1, 1, 2)
    rays = cv2.undistortPointsIter(pixels, np.asarray(CAMERA[channel]), np.asarray(LENS[channel]), None, None,
                                   _UNDISTORT_EXACT).reshape(-1, 2)
    if channel == "visible":
        rotation = np.asarray(ROTATION)
        translation = np.asarray(TRANSLATION_SQUARES) * SQUARE_MM / 1000.0   # X_vis = R X_lwir + T
        directions = np.column_stack([rays, np.ones(len(rays))]) @ rotation   # rows: R^T d
        offset = rotation.T @ translation                                     # R^T T
        scale = (DEPTH_M + offset[2]) / directions[:, 2]
        points = directions * scale[:, None] - offset
        rays = points[:, :2] / points[:, 2:3]
    return rays.reshape(height, width, 2)


def _render(channel: str, objects: Dict[str, Tuple]) -> Tuple[np.ndarray, Dict[str, Tuple[float, ...]]]:
    """The raw image of ``channel`` (black, the objects white) and each object's painted box."""
    plane = _plane_coordinates(channel)
    width, height = SIZES[channel]
    image = np.zeros((height, width, 3), dtype=np.uint8)
    boxes = {}
    for name, ((x1, y1, x2, y2), _) in objects.items():
        mask = (plane[..., 0] >= x1) & (plane[..., 0] <= x2) & (plane[..., 1] >= y1) & (plane[..., 1] <= y2)
        image[mask] = 255
        boxes[name] = _painted_box(mask)
    return image, boxes


def _painted_box(mask: np.ndarray) -> Tuple[float, float, float, float]:
    """Normalized (cx, cy, w, h) of the pixels set in ``mask`` (pixel edges, as labels are drawn)."""
    height, width = mask.shape
    ys, xs = np.nonzero(mask)
    x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    return ((x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height)


def _write_calibration(ds: Path, intrinsic: Optional[Dict] = INTRINSIC, extrinsic: Optional[Dict] = EXTRINSIC) -> None:
    if intrinsic is not None:
        save_yaml(ds / CONFIG.calibration_intrinsic_filename, intrinsic)
    if extrinsic is not None:
        save_yaml(ds / CONFIG.calibration_extrinsic_filename, extrinsic)


def _scene_dataset(tmp_path: Path) -> Tuple[Path, Dict[str, Dict[str, Tuple[float, ...]]]]:
    """A calibrated dataset with one pair, base b1, showing OBJECTS; each object labelled in its channel.
    Returns (dataset, {channel: {object: painted raw box}})."""
    ds = tmp_path / "ws" / "ds"
    painted = {}
    for channel in SIZES:
        image, painted[channel] = _render(channel, OBJECTS)
        (ds / channel).mkdir(parents=True)
        assert cv2.imwrite(str(ds / channel / "b1.png"), image)
    _write_calibration(ds)
    storage = LabelStorage(ds)
    for name, (_, channel) in OBJECTS.items():
        storage.add(channel, "b1", Annotation(CLASS_OF[name], painted[channel][name], source=AnnotationSource.MANUAL,
                                              attributes={"note": name}))
    return ds, painted


def _blank_dataset(root: Path, bases: Sequence[str], *, calibrated: bool = True) -> Path:
    """Black pairs of the calibrated sizes."""
    for channel, (width, height) in SIZES.items():
        (root / channel).mkdir(parents=True, exist_ok=True)
        for base in bases:
            path = root / channel / f"{base}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            assert cv2.imwrite(str(path), np.zeros((height, width, 3), dtype=np.uint8))
    if calibrated:
        _write_calibration(root)
    return root


def _box(bbox=(0.5, 0.5, 0.2, 0.3), class_id: str = "person") -> Annotation:
    return Annotation(class_id, tuple(bbox), source=AnnotationSource.MANUAL)


def _export(ds: Path, out: Path, *, channels=("lwir", "visible"), params: Optional[TransformParams] = None,
            replace_previous: bool = False) -> ExportResult:
    return run_export(ExportRequest(
        workspace_path=ds.parent, output_dir=out,
        datasets=[DatasetExportPlan(dataset_path=ds, relative_path=Path(ds.name))],
        channels=tuple(channels), params=params or TransformParams(undistort=False, align_fov=False),
        replace_previous=replace_previous))


def _files(root: Path) -> List[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def _labels(out_ds: Path, channel: str, base: str) -> List[Dict]:
    path = out_ds / CONFIG.labels_dir / channel / f"{base}.yaml"
    if not path.exists():
        return []
    return yaml.safe_load(path.read_text(encoding="utf-8"))["annotations"]


# ── geometry: an aligned export of a rendered scene ─────────────────────


def _aligned_params(undistort: bool, resolution: str) -> TransformParams:
    return TransformParams(undistort=undistort, align_fov=True, parallax=True, resolution_mode=resolution)


def _native_crops(ds: Path, params: TransformParams) -> Dict[str, Tuple[int, int, int, int]]:
    """The (x, y, w, h) of each channel's native frame (undistorted with ``undistort``) the aligned
    export keeps: the only value the checks below take from the code under test."""
    calib = load_calibration(resolve_calibration(ds))
    pair = transform_aligned_pair(cv2.imread(str(ds / "lwir" / "b1.png")), cv2.imread(str(ds / "visible" / "b1.png")),
                                  calib=calib, params=exporter._resolve_per_dataset_params(params, calib, SQUARE_MM))
    return {"lwir": pair.lwir_crop_in_native, "visible": pair.vis_crop_in_native}


ALIGNED_CASES = pytest.mark.parametrize("undistort, resolution", [
    (True, RESOLUTION_UPSAMPLE), (False, RESOLUTION_UPSAMPLE), (True, RESOLUTION_DOWNSAMPLE), (False, RESOLUTION_DOWNSAMPLE),
], ids=["undistorted-upsample", "raw-upsample", "undistorted-downsample", "raw-downsample"])


@ALIGNED_CASES
def test_an_aligned_export_puts_every_object_once_on_its_pixels(tmp_path, undistort, resolution):
    """Each exported image gets each object once (native or projected), with its class and attributes,
    over the white pixels the export wrote: no side cuts into the object by more than 1.5 native
    pixels of the channel, and none overshoots by more than 4 LWIR pixels (10.6 visible ones). The
    overshoot is the enclosing of a box through the LWIR lens: the raw box's empty corners, pushed
    outward by the undistortion (~3 LWIR px for object b, lower right). test_aligned_export_boxes_are_
    the_opencv_ones pins the exact values; the bug this guards against moved visible->LWIR boxes by
    ~10 px at this resolution."""
    ds, _ = _scene_dataset(tmp_path)
    params = _aligned_params(undistort, resolution)
    result = _export(ds, tmp_path / "out", params=params)
    report = result.datasets[0]
    assert report.error is None and report.image_errors == 0 and report.label_errors == 0
    assert report.parallax_depth_m == DEPTH_M and report.labels_total == 2 * len(OBJECTS)
    out = result.output_root / "ds"
    crops = _native_crops(ds, params)

    for channel in SIZES:
        image = cv2.imread(str(out / channel / "b1.png"), cv2.IMREAD_GRAYSCALE)
        count, components, _, _ = cv2.connectedComponentsWithStats((image > 127).astype(np.uint8))
        painted = [_painted_box(components == index) for index in range(1, count)]
        assert len(painted) == len(OBJECTS)
        exported = _labels(out, channel, "b1")
        assert sorted(ann["attributes"]["note"] for ann in exported) == sorted(OBJECTS)   # each object once
        scale = np.array(crops[channel][2:] * 2, dtype=float)
        for ann in exported:
            name = ann["attributes"]["note"]
            assert ann["class_id"] == CLASS_OF[name]
            projected = OBJECTS[name][1] != channel
            assert ann["attributes"].get("projected_from") == (OBJECTS[name][1] if projected else None)
            box = np.asarray(_xyxy(ann["bbox"]))
            target = np.asarray(_xyxy(min(painted, key=lambda p: np.abs(np.asarray(_xyxy(p)) - box).sum())))
            # positive: the label reaches beyond the painted pixels on that side
            overshoot = (np.array([target[0] - box[0], target[1] - box[1], box[2] - target[2], box[3] - target[3]])
                         * scale)
            lwir_pixel = 1.0 if channel == "lwir" else CAMERA["visible"][0][0] / CAMERA["lwir"][0][0]
            assert overshoot.min() > -1.5 and overshoot.max() < 4.0 * lwir_pixel, (channel, name, overshoot)


def _outline(bbox, size, points: int = 101) -> np.ndarray:
    width, height = size
    x1, y1, x2, y2 = _xyxy(bbox)
    steps = np.linspace(0.0, 1.0, points)
    xs, ys = (x1 + steps * (x2 - x1)) * width, (y1 + steps * (y2 - y1)) * height
    return np.concatenate([np.column_stack([xs, np.full_like(xs, y1 * height)]),
                           np.column_stack([xs, np.full_like(xs, y2 * height)]),
                           np.column_stack([np.full_like(ys, x1 * width), ys]),
                           np.column_stack([np.full_like(ys, x2 * width), ys])])


def _expected_with_opencv(bbox, source: str, target: str, undistort: bool, crop) -> np.ndarray:
    """The exported (x1, y1, x2, y2) of a ``source`` raw box in ``target``'s exported image, with
    OpenCV and the calibration constants alone: its outline undistorted (source == target) or taken
    through the plane at DEPTH_M (cv2.undistortPointsIter, the plane, cv2.projectPoints with the
    target's lens, or none when the export undistorts), clamped to the image, then to the crop."""
    camera = {ch: np.asarray(CAMERA[ch]) for ch in SIZES}
    lens = {ch: np.asarray(LENS[ch]) for ch in SIZES}
    pixels = _outline(bbox, SIZES[source]).reshape(-1, 1, 2)
    if source == target:
        mapped = (cv2.undistortPointsIter(pixels, camera[source], lens[source], None, camera[source], _UNDISTORT_EXACT)
                  if undistort else pixels).reshape(-1, 2)
    else:
        rotation = np.asarray(ROTATION)
        translation = np.asarray(TRANSLATION_SQUARES) * SQUARE_MM / 1000.0
        if source == "visible":
            rotation, translation = rotation.T, -rotation.T @ translation
        rays = cv2.undistortPointsIter(pixels, camera[source], lens[source], None, None, _UNDISTORT_EXACT).reshape(-1, 2)
        points = np.column_stack([rays * DEPTH_M, np.full(len(rays), DEPTH_M)]) @ rotation.T + translation
        target_lens = np.zeros(5) if undistort else lens[target]
        mapped = cv2.projectPoints(points, np.zeros(3), np.zeros(3), camera[target], target_lens)[0].reshape(-1, 2)
    width, height = SIZES[target]
    x1, y1 = np.clip(mapped.min(axis=0), 0, (width, height))
    x2, y2 = np.clip(mapped.max(axis=0), 0, (width, height))
    cx, cy, cw, ch = crop
    x1, y1, x2, y2 = max(x1, cx), max(y1, cy), min(x2, cx + cw), min(y2, cy + ch)
    return np.array([(x1 - cx) / cw, (y1 - cy) / ch, (x2 - cx) / cw, (y2 - cy) / ch])


@ALIGNED_CASES
def test_aligned_export_boxes_are_the_opencv_ones(tmp_path, undistort, resolution):
    """Every exported box, native or projected, equals the one OpenCV gives from the stored label
    within 0.25 native pixels (map_box samples 9 points per side, OpenCV here 101)."""
    ds, painted = _scene_dataset(tmp_path)
    params = _aligned_params(undistort, resolution)
    out = _export(ds, tmp_path / "out", params=params).output_root / "ds"
    crops = _native_crops(ds, params)
    for target in SIZES:
        scale = np.array(crops[target][2:] * 2, dtype=float)
        for ann in _labels(out, target, "b1"):
            name = ann["attributes"]["note"]
            source = OBJECTS[name][1]
            expected = _expected_with_opencv(painted[source][name], source, target, undistort, crops[target])
            assert np.abs((np.asarray(_xyxy(ann["bbox"])) - expected) * scale).max() < 0.25, (target, name)


def _xyxy(box) -> Tuple[float, float, float, float]:
    cx, cy, w, h = box
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


# ── round trips ─────────────────────────────────────────────────────────


@pytest.fixture
def geometry(tmp_path):
    ds = _blank_dataset(tmp_path / "ds", [])
    return StereoGeometry.from_calibration(load_calibration(resolve_calibration(ds)), SQUARE_MM)


def _grid(channel: str) -> np.ndarray:
    width, height = SIZES[channel]
    u, v = np.meshgrid(np.linspace(0, width, 17), np.linspace(0, height, 13))
    return np.column_stack([u.ravel(), v.ravel()])


@pytest.mark.parametrize("channel", ["lwir", "visible"])
def test_distorting_an_undistorted_pixel_gives_it_back_up_to_the_image_corners(geometry, channel):
    """The labels of an undistorted export and every projected box go through this pair."""
    raw = _grid(channel)
    back = geometry.distort(channel, geometry.undistort(channel, raw), SIZES[channel])
    assert np.abs(back - raw).max() < 0.01     # pixels


@pytest.mark.parametrize("source", ["lwir", "visible"])
def test_a_pixel_projected_there_and_back_comes_back(geometry, source):
    """The point mapping inside ChannelProjection.project_box (undistort, plane, distort), both ways,
    over the source pixels that land inside the other image."""
    target = "visible" if source == "lwir" else "lwir"

    def through(src, pixels):
        dst = "visible" if src == "lwir" else "lwir"
        undistorted = geometry.undistort(src, pixels)
        mapped = cv2.perspectiveTransform(undistorted.reshape(-1, 1, 2), geometry.homography(src, depth_m=DEPTH_M))
        return geometry.distort(dst, mapped.reshape(-1, 2), SIZES[dst])

    raw = _grid(source)
    there = through(source, raw)
    # Strictly inside: a point beyond the target's view is clamped onto its border (distort)
    inside = np.all((there >= 1.0) & (there <= np.asarray(SIZES[target]) - 1.0), axis=1)
    assert inside.sum() > len(raw) // 2
    assert np.abs(through(target, there[inside]) - raw[inside]).max() < 0.1     # pixels


@pytest.mark.parametrize("source", ["lwir", "visible"])
@pytest.mark.parametrize("bbox", [(0.5, 0.5, 0.2, 0.3), (0.8, 0.78, 0.12, 0.16), (0.2, 0.25, 0.1, 0.2)])
def test_a_box_projected_there_and_back_still_holds_the_original(geometry, source, bbox):
    """A box only grows on a round trip (the enclosing of its bent sides, twice): it never loses
    part of the object. The growth stays under 3 LWIR pixels a side (8 visible pixels)."""
    target = "visible" if source == "lwir" else "lwir"
    projection = ChannelProjection(geometry, DEPTH_M)
    there = projection.project_box(source, bbox, SIZES[source], SIZES[target])
    back = projection.project_box(target, there, SIZES[target], SIZES[source])
    width, height = SIZES[source]
    original, returned = np.asarray(_xyxy(bbox)), np.asarray(_xyxy(back))
    growth = np.array([original[0] - returned[0], original[1] - returned[1],
                       returned[2] - original[2], returned[3] - original[3]]) * (width, height, width, height)
    assert growth.min() > -0.05 and growth.max() < (3.0 if source == "lwir" else 8.0), growth


# ── labels lost without a word ───────────────────────────────────────────


def test_lwir_export_does_not_drop_visible_labels_silently_when_the_visible_image_does_not_decode(tmp_path):
    ds = _blank_dataset(tmp_path / "ws" / "ds", ["b1"])
    LabelStorage(ds).add("visible", "b1", _box())
    (ds / "visible" / "b1.png").write_bytes(b"\x89PNG truncated")     # listed, but cv2 cannot decode it

    result = _export(ds, tmp_path / "out", channels=("lwir",))

    report = result.datasets[0]
    assert report.images_lwir == 1                                     # the LWIR image is exported...
    projected = [ann for ann in _labels(result.output_root / "ds", "lwir", "b1")
                 if ann["attributes"].get("projected_from") == "visible"]
    # ...so its visible label must be in it, or the report must say it is not
    assert projected or report.label_errors or report.image_errors or report.error


@pytest.mark.parametrize("case", ["aligned, lwir does not decode", "aligned, visible missing", "lwir only, lwir does not decode"])
def test_an_image_left_out_because_it_cannot_be_read_is_reported(tmp_path, case):
    ds = _blank_dataset(tmp_path / "ws" / "ds", ["b1", "b2"])
    LabelStorage(ds).add("lwir", "b2", _box())
    if "missing" in case:
        (ds / "visible" / "b2.png").unlink()
    else:
        (ds / "lwir" / "b2.png").write_bytes(b"\x89PNG truncated")
    aligned = case.startswith("aligned")
    params = TransformParams(undistort=False, align_fov=aligned, parallax=True)

    result = _export(ds, tmp_path / "out", channels=("lwir", "visible") if aligned else ("lwir",), params=params)

    report = result.datasets[0]
    assert report.images_lwir == 1                                     # b2 (and its label) is not in the export
    assert report.image_errors > 0 or report.error


def test_a_label_whose_projection_fails_is_counted_and_the_others_exported(tmp_path, monkeypatch):
    ds = _blank_dataset(tmp_path / "ws" / "ds", ["b1"])
    storage = LabelStorage(ds)
    storage.add("lwir", "b1", _box(class_id="own"))
    storage.add("visible", "b1", _box(class_id="other"))

    def _fails(*_args, **_kwargs):
        raise BoxMappingError("synthetic failure")

    monkeypatch.setattr(ChannelProjection, "project_box", _fails)
    result = _export(ds, tmp_path / "out", channels=("lwir",))

    report = result.datasets[0]
    assert report.images_lwir == 1 and report.labels_total == 1 and report.label_errors == 1
    assert [ann["class_id"] for ann in _labels(result.output_root / "ds", "lwir", "b1")] == ["own"]


# ── writes that fail ─────────────────────────────────────────────────────


def test_an_image_that_cannot_be_written_is_reported(tmp_path, monkeypatch):
    ds = _blank_dataset(tmp_path / "ws" / "ds", ["b1", "b2"], calibrated=False)
    LabelStorage(ds).add("lwir", "b2", _box())
    real_imwrite = cv2.imwrite
    monkeypatch.setattr(cv2, "imwrite", lambda path, image, *a: False if "b2" in str(path) else real_imwrite(path, image, *a))

    result = _export(ds, tmp_path / "out")

    report = result.datasets[0]
    assert report.images_lwir == report.images_visible == 1
    assert report.image_errors > 0 or report.error


def test_a_label_file_that_cannot_be_written_is_reported(tmp_path, monkeypatch):
    ds = _blank_dataset(tmp_path / "ws" / "ds", ["b1"], calibrated=False)
    LabelStorage(ds).add("lwir", "b1", _box())
    real_save = exporter.save_yaml
    monkeypatch.setattr(exporter, "save_yaml",
                        lambda path, *a, **k: False if CONFIG.labels_dir in Path(path).parts else real_save(path, *a, **k))

    result = _export(ds, tmp_path / "out", channels=("lwir",))

    report = result.datasets[0]
    assert report.images_lwir == 1 and not _labels(result.output_root / "ds", "lwir", "b1")
    assert report.labels_total == 0 and (report.label_errors or report.error)


def test_an_export_info_that_cannot_be_written_is_reported(tmp_path, monkeypatch):
    ds = _blank_dataset(tmp_path / "ws" / "ds", ["b1"], calibrated=False)
    real_save = exporter.save_yaml
    monkeypatch.setattr(exporter, "save_yaml",
                        lambda path, *a, **k: False if Path(path).name == ".export_info.yaml" else real_save(path, *a, **k))
    try:
        result = _export(ds, tmp_path / "out")
    except Exception:
        return                                                             # reported
    assert (result.output_root / ".export_info.yaml").is_file()


# ── an export into the folder of an older one ────────────────────────────


def test_a_failed_image_write_leaves_no_partial_file(tmp_path, monkeypatch):
    ds = _blank_dataset(tmp_path / "ws" / "ds", ["b1"], calibrated=False)

    def _partial(path, *_args):
        Path(path).write_bytes(b"half an image")
        return False

    monkeypatch.setattr(cv2, "imwrite", _partial)
    result = _export(ds, tmp_path / "out", channels=("lwir",))

    assert result.datasets[0].image_errors == 1 and result.total_images == 0
    assert _files(result.output_root) == [".export_info.yaml"]


@pytest.mark.parametrize("change", ["label removed", "image marked for deletion"])
def test_exporting_again_into_the_same_folder_leaves_no_stale_file(tmp_path, change):
    ds = _blank_dataset(tmp_path / "ws" / "ds", ["b1", "b2"], calibrated=False)
    storage = LabelStorage(ds)
    storage.add("lwir", "b1", _box())
    first = _export(ds, tmp_path / "out", channels=("lwir",))
    stale_label = first.output_root / "ds" / CONFIG.labels_dir / "lwir" / "b1.yaml"
    assert stale_label.is_file()

    if change == "label removed":
        storage.clear("lwir", "b1")
    else:
        (ds / CONFIG.dataset_cache_filename).write_text(yaml.safe_dump(
            {"marks": {"b1": {"reason": "blurry", "auto": False}}}), encoding="utf-8")
    try:
        second = _export(ds, tmp_path / "out", channels=("lwir",))
    except Exception:
        return                                                             # refused: fine
    assert second.output_root == first.output_root
    assert not stale_label.exists()
    if change == "image marked for deletion":
        assert not (second.output_root / "ds" / "lwir" / "b1.png").exists()


def test_replacing_an_earlier_export_deletes_its_outputs_and_nothing_else(tmp_path):
    ds = _blank_dataset(tmp_path / "ws" / "ds", ["b1", "b2"], calibrated=False)
    storage = LabelStorage(ds)
    storage.add("lwir", "b1", _box())
    storage.add("visible", "b2", _box())
    root = _export(ds, tmp_path / "out").output_root
    kept = ["notes.txt", "ds/lwir/README.txt", "ds/extra/x.png", "ds/labels/notes.txt"]
    for name in kept:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("the user's", encoding="utf-8")
    storage.clear("lwir", "b1")
    for channel in SIZES:
        (ds / channel / "b2.png").unlink()
    before = _files(root)

    with pytest.raises(ExportFolderError):                              # not without asking
        _export(ds, tmp_path / "out")
    assert _files(root) == before

    second = _export(ds, tmp_path / "out", replace_previous=True)

    assert second.output_root == root
    assert _files(root) == sorted(kept + [".export_info.yaml", "ds/lwir/b1.png", "ds/visible/b1.png"])
    assert all((root / name).read_text(encoding="utf-8") == "the user's" for name in kept)


def test_a_folder_that_holds_no_earlier_export_is_refused_untouched(tmp_path):
    ds = _blank_dataset(tmp_path / "ws" / "ds", ["b1"], calibrated=False)
    folder = tmp_path / "out" / "ws_export"
    (folder / "ds" / "lwir").mkdir(parents=True)
    (folder / "ds" / "lwir" / "b1.png").write_bytes(b"someone else's")

    with pytest.raises(ExportFolderError):
        _export(ds, tmp_path / "out", replace_previous=True)
    assert _files(folder) == ["ds/lwir/b1.png"]


@pytest.mark.parametrize("info", ["datasets: [\n", "datasets: 3\n", "datasets:\n- path: ../../ws/ds\n"],
                         ids=["unreadable", "no dataset list", "a dataset outside the export"])
def test_an_earlier_export_that_cannot_be_trusted_is_left_alone(tmp_path, info):
    """Nothing is deleted when its .export_info.yaml does not read or names a folder outside it
    (here the source dataset itself)."""
    ds = _blank_dataset(tmp_path / "ws" / "ds", ["b1"], calibrated=False)
    folder = tmp_path / "out" / "ws_export"
    (folder / "ds" / "lwir").mkdir(parents=True)
    (folder / "ds" / "lwir" / "b1.png").write_bytes(b"exported")
    (folder / ".export_info.yaml").write_text(info, encoding="utf-8")
    sources = _files(ds)

    with pytest.raises(ExportFolderError):
        _export(ds, tmp_path / "out", replace_previous=True)
    assert _files(folder) == [".export_info.yaml", "ds/lwir/b1.png"] and _files(ds) == sources


def test_the_dialog_asks_before_replacing_an_earlier_export(tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox
    from frontend.widgets.export_dialog import ExportDialog

    vh.isolate_app_home(tmp_path, monkeypatch)
    messages = vh.answer_dialogs(monkeypatch)
    ds = _blank_dataset(tmp_path / "ws" / "ds", ["b1"], calibrated=False)
    _export(ds, tmp_path / "out")
    answers = []
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda _parent, title, *_a: answers.pop(0)))
    dialog = ExportDialog(tmp_path / "ws")
    try:
        dialog.cb_undistort.setChecked(False)
        dialog.cb_align.setChecked(False)
        dialog.output_edit.setText(str(tmp_path / "out"))
        answers.append(QMessageBox.StandardButton.Yes)
        assert dialog._build_request().replace_previous is True
        answers.append(QMessageBox.StandardButton.Cancel)
        assert dialog._build_request() is None

        (tmp_path / "other" / "ws_export").mkdir(parents=True)
        (tmp_path / "other" / "ws_export" / "mine.txt").write_text("x", encoding="utf-8")
        dialog.output_edit.setText(str(tmp_path / "other"))
        assert dialog._build_request() is None and "not empty" in messages[-1][1]
    finally:
        dialog.deleteLater()


# ── an export that stops before the end leaves a folder that can be replaced ──

INFO, MARKER = ".export_info.yaml", ".export_in_progress.yaml"   # the record and the marker of an export


def _fail_export_info(monkeypatch):
    real_save = exporter.save_yaml
    monkeypatch.setattr(exporter, "save_yaml", lambda path, *a, **k: (
        False if Path(path).name == INFO else real_save(path, *a, **k)))


def _fail_opening_datasets(monkeypatch):
    def unreadable(path):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(exporter, "_open_dataset", unreadable)


@pytest.mark.parametrize("stop", [_fail_export_info, _fail_opening_datasets],
                         ids=["its .export_info.yaml cannot be written", "a dataset cannot be read"])
def test_an_export_that_stops_before_its_info_can_be_replaced(tmp_path, monkeypatch, stop):
    """It used to leave its images and labels without a .export_info.yaml (the earlier one
    deleted first): every later export refused the folder, to be deleted by hand."""
    ds = _blank_dataset(tmp_path / "ws" / "ds", ["b1"], calibrated=False)
    LabelStorage(ds).add("lwir", "b1", _box())
    root = _export(ds, tmp_path / "out").output_root
    (root / "notes.txt").write_text("the user's", encoding="utf-8")
    with monkeypatch.context() as patched:
        stop(patched)
        with pytest.raises((exporter.ExportError, OSError)):
            _export(ds, tmp_path / "out", replace_previous=True)

    assert not (root / INFO).exists()                                  # never looks complete
    folder = exporter.export_folder(tmp_path / "out", ds.parent)
    assert folder.previous is None and folder.dataset_paths() == ["ds"]
    with pytest.raises(ExportFolderError):                              # replaced only on request
        _export(ds, tmp_path / "out")
    _export(ds, tmp_path / "out", replace_previous=True)
    assert _files(root) == [".export_info.yaml", "ds/labels/lwir/b1.yaml", "ds/lwir/b1.png",
                            "ds/visible/b1.png", "notes.txt"]


def test_the_marker_lists_the_export_before_any_output_and_goes_with_the_info(tmp_path):
    ds = _blank_dataset(tmp_path / "ws" / "ds", ["b1"], calibrated=False)
    seen = []

    def progress(_message, _current, _total):
        marker = tmp_path / "out" / "ws_export" / MARKER
        seen.append((yaml.safe_load(marker.read_text(encoding="utf-8")) if marker.is_file() else None,
                     sorted(p.name for p in marker.parent.rglob("*.png"))))

    run_export(ExportRequest(workspace_path=ds.parent, output_dir=tmp_path / "out",
                             datasets=[DatasetExportPlan(dataset_path=ds, relative_path=Path("ds"))],
                             channels=("lwir",), params=TransformParams(undistort=False, align_fov=False)),
               progress=progress)

    marker, images = seen[0]                                            # the first dataset starts
    assert marker is not None and images == []
    assert marker["datasets"] == [{"path": "ds"}] and marker["generated"]["at"]
    assert not (tmp_path / "out" / "ws_export" / MARKER).exists()


def test_a_folder_with_both_records_loses_the_outputs_of_both(tmp_path):
    ds = _blank_dataset(tmp_path / "ws" / "ds", ["b1"], calibrated=False)
    root = _export(ds, tmp_path / "out").output_root
    (root / "other" / "lwir").mkdir(parents=True)                       # an export of "other" stopped there
    (root / "other" / "lwir" / "x1.png").write_bytes(b"exported")
    assert save_yaml(root / MARKER, {"datasets": [{"path": "other"}]})

    _export(ds, tmp_path / "out", replace_previous=True)

    assert _files(root) == [".export_info.yaml", "ds/lwir/b1.png", "ds/visible/b1.png"]


@pytest.mark.parametrize("named", ["../../ws/ds", "link"], ids=["a .. path", "a symbolic link"])
def test_a_marker_that_names_a_folder_outside_the_export_is_left_alone(tmp_path, named):
    ds = _blank_dataset(tmp_path / "ws" / "ds", ["b1"], calibrated=False)
    root = _export(ds, tmp_path / "out").output_root
    (root / "link").symlink_to(ds, target_is_directory=True)
    assert save_yaml(root / MARKER, {"datasets": [{"path": named}]})
    exported, sources = _files(root), _files(ds)

    with pytest.raises(ExportFolderError):
        _export(ds, tmp_path / "out", replace_previous=True)
    assert _files(root) == exported and _files(ds) == sources


def test_the_dialog_says_the_export_to_replace_is_incomplete(tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox
    from frontend.widgets.export_dialog import ExportDialog

    vh.isolate_app_home(tmp_path, monkeypatch)
    messages = vh.answer_dialogs(monkeypatch)
    ds = _blank_dataset(tmp_path / "ws" / "ds", ["b1"], calibrated=False)
    with monkeypatch.context() as patched:
        _fail_export_info(patched)
        with pytest.raises(exporter.ExportError):
            _export(ds, tmp_path / "out")
    asked = []
    monkeypatch.setattr(QMessageBox, "question", staticmethod(
        lambda _parent, title, text, *_a: asked.append((title, text)) or QMessageBox.StandardButton.Yes))
    dialog = ExportDialog(tmp_path / "ws")
    try:
        dialog.cb_undistort.setChecked(False)
        dialog.cb_align.setChecked(False)
        dialog.output_edit.setText(str(tmp_path / "out"))
        request = dialog._build_request()
    finally:
        dialog.deleteLater()
    assert messages == [] and request.replace_previous is True             # not refused,
    assert len(asked) == 1 and "incomplete" in asked[0][0].lower() and "incomplete export" in asked[0][1]  # said


# ── pairing: each exported image is its base's file ──────────────────────


def test_each_exported_image_is_the_file_of_its_own_base(tmp_path):
    ds = tmp_path / "ws" / "ds"
    bases = [str(n) for n in range(100, 116)] + [f"{n}.5" for n in range(100, 116)]   # timestamp-like names
    for channel in SIZES:
        (ds / channel).mkdir(parents=True)
        for index, base in enumerate(bases):
            assert cv2.imwrite(str(ds / channel / f"{base}.png"), np.full((8, 8), index, dtype=np.uint8))

    result = _export(ds, tmp_path / "out", channels=("lwir",))

    out = result.output_root / "ds" / "lwir"
    wrong = [base for index, base in enumerate(bases)
             if int(cv2.imread(str(out / f"{base}.png"), cv2.IMREAD_GRAYSCALE)[0, 0]) != index]
    assert wrong == []


def test_a_base_is_found_by_its_whole_name(tmp_path):
    """No pattern: a base with glob characters finds its file, a timestamp-like base never takes
    the file of a longer one, and a nested base never the file of another subfolder."""
    from backend.dataset_loader import DatasetLoader

    ds = tmp_path / "ds"
    for name in ("img[1].png", "100.5.png", "lwir_seq/b2.png", "seq/lwir_b3.PNG"):
        (ds / "lwir" / name).parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(ds / "lwir" / name), np.zeros((8, 8), dtype=np.uint8))
    loader = DatasetLoader(str(ds))
    assert loader.load_dataset()
    assert loader.image_bases == ["100.5", "img[1]", "lwir_seq/b2", "seq/b3"]
    for base in loader.image_bases:
        path = loader.get_image_path(base, "lwir")
        assert path is not None and path.is_file(), base
    assert loader.get_image_path("img[1]", "lwir").name == "img[1].png"
    assert loader.get_image_path("100", "lwir") is None
    assert loader.get_image_path("seq/b2", "lwir") is None          # lwir_seq/b2.png is base "lwir_seq/b2"


# ── metadata ─────────────────────────────────────────────────────────────


def test_parallax_depth_is_recorded_only_when_the_channels_were_mapped(tmp_path):
    ds = _blank_dataset(tmp_path / "ws" / "ds", ["b1"], calibrated=False)
    _write_calibration(ds, extrinsic=None)

    result = _export(ds, tmp_path / "out", channels=("lwir",), params=TransformParams(undistort=True, align_fov=False))

    report = result.datasets[0]
    assert report.error is None and report.images_lwir == 1
    info = yaml.safe_load((result.output_root / ".export_info.yaml").read_text(encoding="utf-8"))
    assert info["datasets"][0]["parallax_depth_m"] is None


# ── the dialog's summary ─────────────────────────────────────────────────


def test_the_dialog_warns_about_images_exported_without_their_labels(tmp_path, monkeypatch):
    from frontend.widgets.export_dialog import ExportDialog
    from backend.services.export.exporter import DatasetReport

    vh.isolate_app_home(tmp_path, monkeypatch)
    messages = vh.answer_dialogs(monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    dialog = ExportDialog(ws)
    try:
        result = ExportResult(output_root=tmp_path / "out", total_images=4, total_labels=3,
                              datasets=[DatasetReport(relative_path="ds", images_lwir=2, images_visible=2,
                                                      labels_total=3, label_errors=1)])
        dialog._on_finished(result)
        shown = dialog.progress_msg.text() + " ".join(text for _, text in messages)
        assert "label" in shown.replace(f"{result.total_labels} labels", "").lower()
    finally:
        dialog.deleteLater()


# ── the viewer's Max-overlap view ────────────────────────────────────────


def test_max_overlap_view_draws_lwir_boxes_on_the_lwir_pixels(tmp_path, monkeypatch):
    from backend.utils.stereo_alignment import _array_to_pixmap, _pixmap_to_array, align_max_overlap

    vh.isolate_app_home(tmp_path, monkeypatch)
    # The full DatasetUMH-like sizes, no lens (the raw view): only the alignment is under test
    camera = {"lwir": np.array([[530.0, 0.0, 318.0], [0.0, 531.0, 244.0], [0.0, 0.0, 1.0]]),
              "visible": np.array([[1410.0, 0.0, 802.0], [0.0, 1412.0, 596.0], [0.0, 0.0, 1.0]])}
    sizes = {"lwir": (640, 480), "visible": (1600, 1200)}
    geometry = StereoGeometry(camera, {ch: np.zeros(5) for ch in camera}, sizes, np.asarray(ROTATION),
                              np.asarray(TRANSLATION_SQUARES) * SQUARE_MM / 1000.0)
    lwir = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(lwir, (400, 380), (499, 439), (255, 255, 255), -1)      # pixels 400..499 x 380..439
    vis = np.zeros((1200, 1600, 3), dtype=np.uint8)

    aligned_lwir, _, transform = align_max_overlap(_array_to_pixmap(lwir), _array_to_pixmap(vis),
                                                   geometry.homography("lwir", depth_m=DEPTH_M), sizes["lwir"], sizes["visible"])
    shown = _pixmap_to_array(aligned_lwir)
    ys, xs = np.nonzero(shown[..., :3].min(axis=2) > 127)
    drawn = transform.transform_lwir_points_from_original(np.array([[400.0, 380.0], [500.0, 440.0]]))
    shown_corners = np.array([[xs.min(), ys.min()], [xs.max() + 1, ys.max() + 1]], dtype=float)
    assert np.abs(drawn - shown_corners).max() < 2.0                      # display pixels


def test_rectified_view_projected_boxes_match_the_undistorted_export(tmp_path):
    """The DatasetUMH-like calibration of test_channel_projection at full size. The rectified view
    keeps the whole image (getOptimalNewCameraMatrix, alpha 1) and the export the camera matrix:
    both are pinhole images of the same undistorted rays, so the viewer's box is brought to the
    export's frame exactly (an affine map) and must match within 1 LWIR pixel."""
    import test_channel_projection as tcp
    from backend.services.export.label_pipeline import build_exported_labels
    from backend.services.labels.label_types import ImageLabels

    folder = tmp_path / "ds"
    folder.mkdir()
    save_yaml(folder / CONFIG.calibration_intrinsic_filename, tcp.INTRINSIC)
    save_yaml(folder / CONFIG.calibration_extrinsic_filename, tcp.EXTRINSIC)
    calib = load_calibration(resolve_calibration(folder))
    orchestrator = tcp._orchestrator(calib, offset=(0.0, 0.0))
    orchestrator.set_view_rectified(True)
    params = exporter._resolve_per_dataset_params(TransformParams(undistort=True, align_fov=False), calib, tcp.SQUARE_MM)
    width, height = tcp.SIZES["lwir"]
    camera = np.asarray(tcp.INTRINSIC["channels"]["lwir"]["camera_matrix"])
    lens = np.asarray(tcp.INTRINSIC["channels"]["lwir"]["distortion"])
    view_camera, _ = cv2.getOptimalNewCameraMatrix(camera, lens, (width, height), 1, (width, height))

    bbox = (0.88, 0.85, 0.1, 0.12)                                       # lands in the LWIR's lower right
    (shown,) = orchestrator._project_labels([("person", *bbox, object(), False)], "visible", "lwir", "b1")
    displayed = shown[1:5]                                               # drawn as it is: display coordinates
    corners = np.array([_xyxy(displayed)[:2], _xyxy(displayed)[2:]]) * (width, height)
    viewer = ((corners - view_camera[:2, 2]) / np.diag(view_camera)[:2] * np.diag(camera)[:2] + camera[:2, 2]).ravel()

    other = ImageLabels(image_file="b1.png", channel="visible")
    other.add_annotation(_box(bbox))
    (exported,) = build_exported_labels(
        target_channel="lwir", target_image_file="b1.png", target_image_size=(width, height),
        own_native_size=(width, height), other_native_size=tcp.SIZES["visible"], own_labels=None,
        other_labels=other, calib=calib, params=params).annotations
    export = np.asarray(_xyxy(exported.bbox)) * (width, height, width, height)
    assert np.abs(viewer - export).max() < 1.0, viewer - export


def _full_size_calibration(tmp_path: Path):
    """test_channel_projection's DatasetUMH-like calibration at full size."""
    import test_channel_projection as tcp

    folder = tmp_path / "calib"
    folder.mkdir()
    save_yaml(folder / CONFIG.calibration_intrinsic_filename, tcp.INTRINSIC)
    save_yaml(folder / CONFIG.calibration_extrinsic_filename, tcp.EXTRINSIC)
    return tcp, load_calibration(resolve_calibration(folder))


@pytest.mark.parametrize("rectified", [False, True], ids=["raw view", "rectified view"])
def test_max_overlap_view_keeps_the_export_crop_and_draws_the_exported_labels(tmp_path, monkeypatch, rectified):
    """Viewer = export: the Max overlap view crops what the aligned export keeps (both computed
    by max_overlap_crop, the rectified view in the export's undistorted frame), so a projected
    label is drawn where the export puts it (within one pixel of the export's image), and in the
    raw view the shown size and a native label are the export's too, and an edited box goes back
    unchanged."""
    from backend.services.export.label_pipeline import build_exported_labels
    from backend.services.labels.label_types import ImageLabels
    from backend.utils.calibration import undistort_pixmap
    from backend.utils.stereo_alignment import _array_to_pixmap, align_max_overlap

    vh.isolate_app_home(tmp_path, monkeypatch)
    tcp, calib = _full_size_calibration(tmp_path)
    params = exporter._resolve_per_dataset_params(
        TransformParams(undistort=rectified, align_fov=True, parallax=True), calib, tcp.SQUARE_MM)
    black = {ch: np.zeros((h, w, 3), dtype=np.uint8) for ch, (w, h) in tcp.SIZES.items()}
    pair = transform_aligned_pair(black["lwir"], black["visible"], calib=calib, params=params)

    orchestrator = tcp._orchestrator(calib, offset=(0.0, 0.0))
    orchestrator.set_view_rectified(rectified)
    geometry = StereoGeometry.from_calibration(calib, tcp.SQUARE_MM)
    pixmaps = {ch: _array_to_pixmap(image) for ch, image in black.items()}
    if rectified:
        pixmaps = {ch: undistort_pixmap(pm, geometry.camera_matrix[ch], geometry.distortion[ch])
                   for ch, pm in pixmaps.items()}
    shown_lwir, _, transform = align_max_overlap(
        pixmaps["lwir"], pixmaps["visible"], geometry.homography("lwir", depth_m=DEPTH_M), tcp.SIZES["lwir"],
        tcp.SIZES["visible"],
        rectified_with={ch: (geometry.camera_matrix[ch], geometry.distortion[ch]) for ch in tcp.SIZES} if rectified
        else None)
    assert transform is not None
    mapping = orchestrator._display_mapping("b1", "lwir", transform)
    out_w, out_h = pair.output_size

    bbox = (0.62, 0.7, 0.1, 0.12)
    (shown,) = orchestrator._project_labels([("person", *bbox, object(), False)], "visible", "lwir", "b1", mapping)
    other = ImageLabels(image_file="b1.png", channel="visible")
    other.add_annotation(_box(bbox))
    (exported,) = build_exported_labels(
        target_channel="lwir", target_image_file="b1.png", target_image_size=pair.output_size,
        own_native_size=tcp.SIZES["lwir"], other_native_size=tcp.SIZES["visible"], own_labels=None,
        other_labels=other, calib=calib, params=params, own_crop_in_native=pair.lwir_crop_in_native).annotations
    scale = np.array([out_w, out_h, out_w, out_h], dtype=float)
    assert np.abs((np.asarray(_xyxy(shown[1:5])) - np.asarray(_xyxy(exported.bbox))) * scale).max() < 1.0

    if not rectified:
        assert (shown_lwir.width(), shown_lwir.height()) == pair.output_size
        native = ImageLabels(image_file="b1.png", channel="lwir")
        native.add_annotation(_box(bbox))
        (own,) = build_exported_labels(
            target_channel="lwir", target_image_file="b1.png", target_image_size=pair.output_size,
            own_native_size=tcp.SIZES["lwir"], other_native_size=None, own_labels=native, other_labels=None,
            calib=calib, params=params, own_crop_in_native=pair.lwir_crop_in_native).annotations
        drawn = mapping.to_display(bbox)
        assert np.abs((np.asarray(_xyxy(drawn)) - np.asarray(_xyxy(own.bbox))) * scale).max() < 1e-6
        assert mapping.to_original(drawn) == pytest.approx(bbox, abs=1e-6)


def test_the_viewer_logs_a_box_it_cannot_project_and_draws_the_others(tmp_path, monkeypatch):
    from backend.services import overlay_orchestrator as module

    tcp, calib = _full_size_calibration(tmp_path)
    orchestrator = tcp._orchestrator(calib)
    real = ChannelProjection.project_box
    warnings = []

    def _fails_on_cars(self, source, bbox, *args, **kwargs):
        if tuple(bbox) == (0.3, 0.3, 0.1, 0.1):
            raise BoxMappingError("synthetic failure")
        return real(self, source, bbox, *args, **kwargs)

    monkeypatch.setattr(ChannelProjection, "project_box", _fails_on_cars)
    monkeypatch.setattr(module, "log_warning", lambda message, *_: warnings.append(message))
    shown = orchestrator._project_labels([("car", 0.3, 0.3, 0.1, 0.1, object(), False),
                                          ("person", *tcp.BOX, object(), False)], "visible", "lwir", "b1")
    assert [label[0] for label in shown] == ["person"]
    assert len(warnings) == 1 and "'car'" in warnings[0]


# ── determinism, trash, collections ──────────────────────────────────────


def test_exporting_twice_gives_the_same_files(tmp_path):
    ds, _ = _scene_dataset(tmp_path)
    params = _aligned_params(True, RESOLUTION_UPSAMPLE)
    roots = [_export(ds, tmp_path / name, params=params).output_root for name in ("one", "two")]
    files = [{p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()} for root in roots]
    assert set(files[0]) == set(files[1])
    info = [yaml.safe_load(f[".export_info.yaml"]) for f in files]
    for entry in info:
        del entry["generated"]                                          # who and when: differs by design
    assert info[0] == info[1]
    assert {k: v for k, v in files[0].items() if k != ".export_info.yaml"} == \
           {k: v for k, v in files[1].items() if k != ".export_info.yaml"}


def test_a_trashed_pair_and_its_labels_stay_out_of_the_export(tmp_path):
    from backend.dataset_loader import DatasetLoader

    ds = _blank_dataset(tmp_path / "ws" / "ds", ["b1", "b2"], calibrated=False)
    storage = LabelStorage(ds)
    storage.add("lwir", "b1", _box(class_id="kept"))
    storage.add("visible", "b2", _box(class_id="trashed"))
    loader = DatasetLoader(str(ds))
    assert loader.load_dataset() and loader.delete_entry("b2", {"reason": "blurry", "auto": False})
    assert (ds / CONFIG.to_delete_dir).is_dir()

    result = _export(ds, tmp_path / "out")

    out = result.output_root / "ds"
    exported = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert exported == ["labels/lwir/b1.yaml", "lwir/b1.png", "visible/b1.png"]
    assert result.total_labels == 1


def test_collection_children_with_the_same_bases_keep_their_own_images_and_labels(tmp_path, monkeypatch):
    """Plans built by the dialog over a collection; bases repeat across children, live in
    subfolders, and use the '<channel>_' file prefix. Every exported image is its own file (each
    source image has its own grey level) and carries its own label (class = child and base)."""
    from frontend.widgets.export_dialog import ExportDialog

    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    sources = {}
    level = 10
    for child in ("d1", "d2"):
        ds = ws / "coll" / child
        for channel in SIZES:
            for base, name in (("b1", "b1.png"), ("seq/b2", "seq/b2.png"), ("b3", f"{channel}_b3.png")):
                path = ds / channel / name
                path.parent.mkdir(parents=True, exist_ok=True)
                assert cv2.imwrite(str(path), np.full((8, 8), level, dtype=np.uint8))
                sources[(child, channel, base)] = level
                level += 10
        storage = LabelStorage(ds)
        for base in ("b1", "seq/b2", "b3"):
            storage.add("lwir", base, _box(class_id=f"{child}:{base}"))

    dialog = ExportDialog(ws)
    try:
        plans, excluded = dialog._gather_selected_datasets(TransformParams(undistort=False, align_fov=False),
                                                           ("lwir", "visible"))
    finally:
        dialog.deleteLater()
    assert excluded == [] and sorted(p.relative_path.as_posix() for p in plans) == ["coll/d1", "coll/d2"]
    result = run_export(ExportRequest(workspace_path=ws, output_dir=tmp_path / "out", datasets=plans,
                                      channels=("lwir", "visible"),
                                      params=TransformParams(undistort=False, align_fov=False)))

    assert result.total_images == len(sources) and result.total_labels == 6
    for (child, channel, base), level in sources.items():
        out = result.output_root / "coll" / child
        image = cv2.imread(str(out / channel / f"{base}.png"), cv2.IMREAD_GRAYSCALE)
        assert image is not None and int(image[0, 0]) == level, (child, channel, base)
        if channel == "lwir":
            (ann,) = _labels(out, "lwir", base)
            assert ann["class_id"] == f"{child}:{base}"
            data = yaml.safe_load((out / CONFIG.labels_dir / "lwir" / f"{base}.yaml").read_text(encoding="utf-8"))
            assert data["image_file"] == f"lwir/{base}.png"
