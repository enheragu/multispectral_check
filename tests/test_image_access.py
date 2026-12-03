"""Image reading and image size through DatasetLoader, Collection and DatasetSession.

image_size reads only the file header and must give the size of the image the viewer shows
(QPixmap, which does not apply the EXIF orientation); read_image decodes the same pixels. Every
reader of dataset images (chessboard detection, quality metrics, duplicate signatures, pattern
matching, label detection and attribute propagation) goes through source.read_image, so a tagged JPEG gives the same corners, metrics and
signatures as an untagged one. Only the pattern templates, which belong to no dataset, are read
by path (read_image_file), under the same rule.
"""
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import QApplication

from backend.dataset_loader import DatasetLoader
from backend.services.collection import Collection
from backend.services.dataset_session import DatasetSession
from backend.services.labels.attribute_propagator import propagate_to_neighbours
from backend.services.labels.detection.base import ClassMapper, DetectionModel, ModelInfo
from backend.services.labels.label_service import LabelService
from backend.services.pattern_sweep import PatternSweepRunnable
from backend.services.patterns.pattern_matcher import PatternMatcher, _read_template
from backend.services.quality.quality_controller import QualityTask, measure_quality
from backend.services.signatures.signature_controller import SignatureTask
from backend.utils.calibration import analyze_base
from backend.utils.duplicates import image_signature
from common.provenance import ORIGIN_CLI

SRC = Path(__file__).resolve().parent.parent / "src"

EXIF_ORIENTATION_TAG = 0x0112
ROTATE_90_CW = 6


def _write(path: Path, width: int, height: int, *, exif_orientation: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.random.default_rng(0).integers(0, 255, (height, width, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    if exif_orientation:
        exif = Image.Exif()
        exif[EXIF_ORIENTATION_TAG] = exif_orientation
        image.save(path, exif=exif)
    else:
        image.save(path)


def _cv2_size(path: Path) -> tuple:
    height, width = cv2.imread(str(path)).shape[:2]
    return width, height


@pytest.fixture
def dataset(tmp_path):
    """png, jpg, lwir_-prefixed and nested bases; 'only_lwir' has no visible image."""
    ds = tmp_path / "ds"
    _write(ds / "lwir" / "png1.png", 64, 48)
    _write(ds / "visible" / "png1.png", 120, 90)
    _write(ds / "lwir" / "jpg1.jpg", 40, 30)
    _write(ds / "visible" / "jpg1.JPG", 80, 60)
    _write(ds / "lwir" / "lwir_pre1.png", 32, 24)
    _write(ds / "visible" / "visible_pre1.png", 66, 44)
    _write(ds / "lwir" / "seq1" / "n1.png", 50, 20)
    _write(ds / "visible" / "seq1" / "n1.png", 70, 30)
    _write(ds / "lwir" / "only_lwir.png", 16, 12)
    return ds


@pytest.fixture
def loader(dataset):
    loader = DatasetLoader(str(dataset))
    assert loader.load_dataset()
    return loader


def test_image_size_equals_the_size_cv2_reads(loader):
    assert sorted(loader.image_bases) == ["jpg1", "only_lwir", "png1", "pre1", "seq1/n1"]
    for base in ("png1", "jpg1", "pre1", "seq1/n1"):
        for channel in ("lwir", "visible"):
            path = loader.get_image_path(base, channel)
            assert loader.image_size(base, channel) == _cv2_size(path), (base, channel)


def test_missing_channel_gives_none(loader):
    assert loader.image_size("only_lwir", "visible") is None
    assert loader.read_image("only_lwir", "visible") is None
    assert loader.image_size("only_lwir", "lwir") == (16, 12)


def test_read_image_decodes_color_and_gray(loader):
    color = loader.read_image("seq1/n1", "visible")
    gray = loader.read_image("seq1/n1", "visible", gray=True)
    assert color.shape == (30, 70, 3)
    assert gray.shape == (30, 70)
    assert np.array_equal(color, cv2.imread(str(loader.get_image_path("seq1/n1", "visible"))))


def test_image_size_follows_a_rewritten_file(loader, dataset):
    path = dataset / "lwir" / "png1.png"
    assert loader.image_size("png1", "lwir") == (64, 48)
    _write(path, 20, 10)
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    assert loader.image_size("png1", "lwir") == (20, 10)


def test_exif_rotated_jpg_matches_what_the_viewer_shows(tmp_path):
    app = QApplication.instance() or QApplication([])  # QPixmap needs a live application
    ds = tmp_path / "ds"
    _write(ds / "lwir" / "r1.jpg", 200, 100, exif_orientation=ROTATE_90_CW)
    _write(ds / "visible" / "r1.jpg", 200, 100, exif_orientation=ROTATE_90_CW)
    loader = DatasetLoader(str(ds))
    assert loader.load_dataset()
    path = loader.get_image_path("r1", "visible")
    assert cv2.imread(str(path)).shape[:2] == (200, 100)  # the tag is live: plain imread rotates

    shown = QPixmap(str(path))
    assert (shown.width(), shown.height()) == (200, 100)
    assert loader.image_size("r1", "visible") == (200, 100)
    assert loader.read_image("r1", "visible").shape == (100, 200, 3)
    assert loader.read_image("r1", "visible", gray=True).shape == (100, 200)
    assert cv2.imread(str(path), cv2.IMREAD_UNCHANGED).shape[:2] == (100, 200)  # exporter read
    assert app is not None


def _write_board(path: Path, *, exif_orientation: int = 0) -> None:
    """A 7x7-corner chessboard off-centre in a 600x400 JPEG, so a rotated read moves the corners."""
    sq_px = 40
    img = np.full((400, 600), 255, np.uint8)
    for r in range(8):
        for c in range(8):
            if (r + c) % 2 == 0:
                img[40 + r * sq_px:40 + (r + 1) * sq_px, 60 + c * sq_px:60 + (c + 1) * sq_px] = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(img).convert("RGB")
    if exif_orientation:
        exif = Image.Exif()
        exif[EXIF_ORIENTATION_TAG] = exif_orientation
        image.save(path, quality=95, exif=exif)
    else:
        image.save(path, quality=95)


def test_exif_tag_does_not_change_detections_or_metrics(tmp_path):
    for name, orientation in (("plain", 0), ("tagged", ROTATE_90_CW)):
        for channel in ("lwir", "visible"):
            _write_board(tmp_path / name / channel / "b1.jpg", exif_orientation=orientation)
    loaders = {}
    for name in ("plain", "tagged"):
        loaders[name] = DatasetLoader(str(tmp_path / name))
        assert loaders[name].load_dataset()

    plain_results, plain_corners, _ = analyze_base(loaders["plain"], "b1", (7, 7))
    tagged_results, tagged_corners, _ = analyze_base(loaders["tagged"], "b1", (7, 7))
    assert plain_results == tagged_results == {"lwir": True, "visible": True}
    assert tagged_corners["image_size"] == {"lwir": (600, 400), "visible": (600, 400)}
    for channel in ("lwir", "visible"):
        np.testing.assert_allclose(tagged_corners[channel], plain_corners[channel])

    for channel in ("lwir", "visible"):
        assert measure_quality(loaders["tagged"], "b1", channel) == measure_quality(loaders["plain"], "b1", channel)
        assert image_signature(loaders["tagged"], "b1", channel) == image_signature(loaders["plain"], "b1", channel)
    plain_path = loaders["plain"].get_image_path("b1", "visible")
    tagged_path = loaders["tagged"].get_image_path("b1", "visible")
    assert np.array_equal(_read_template(tagged_path), _read_template(plain_path))


def test_collection_delegates_through_resolve(tmp_path):
    col_dir = tmp_path / "col"
    _write(col_dir / "grp" / "dsA" / "lwir" / "seq1" / "c1.png", 30, 20)
    _write(col_dir / "grp" / "dsA" / "visible" / "seq1" / "c1.png", 60, 40)
    _write(col_dir / "dsB" / "lwir" / "b1.png", 10, 8)
    _write(col_dir / "dsB" / "visible" / "b2.png", 10, 8)  # b1 has no visible image
    col = Collection(col_dir)
    assert col.discover_children()

    assert col.image_size("grp/dsA/seq1/c1", "visible") == (60, 40)
    assert col.read_image("grp/dsA/seq1/c1", "lwir", gray=True).shape == (20, 30)
    assert col.image_size("dsB/b1", "lwir") == (10, 8)
    assert col.image_size("dsB/b1", "visible") is None
    assert col.image_size("zz/b1", "lwir") is None
    assert col.read_image("zz/b1", "lwir") is None


def test_session_original_image_size_delegates(loader, dataset, tmp_path):
    session = DatasetSession()
    assert session.get_original_image_size("png1", "lwir") is None  # nothing loaded
    assert session.load(dataset)
    assert session.get_original_image_size("seq1/n1", "visible") == (70, 30)
    assert session.get_original_image_size("only_lwir", "visible") is None

    col_dir = tmp_path / "col"
    _write(col_dir / "a" / "b" / "lwir" / "x1.png", 30, 20)
    _write(col_dir / "a" / "b" / "visible" / "x1.png", 60, 40)
    _write(col_dir / "c" / "lwir" / "y1.png", 30, 20)
    _write(col_dir / "c" / "visible" / "y1.png", 30, 20)
    collection_session = DatasetSession()
    assert collection_session.load_collection(col_dir)
    assert collection_session.get_original_image_size("a/b/x1", "visible") == (60, 40)


# --- Every reader of dataset images goes through source.read_image ---

def _record_reads(monkeypatch):
    """Record each DatasetLoader.read_image call (Collection.read_image delegates to it) and each
    cv2.imread call, so a reader that decodes a dataset image by itself shows up as an extra decode."""
    reads, decodes = [], []
    real_read, real_imread = DatasetLoader.read_image, cv2.imread

    def read_image(loader, base, channel, *, gray=False):
        reads.append((base, channel, gray))
        return real_read(loader, base, channel, gray=gray)

    def imread(*args, **kwargs):
        decodes.append(args[0])
        return real_imread(*args, **kwargs)

    monkeypatch.setattr(DatasetLoader, "read_image", read_image)
    monkeypatch.setattr(cv2, "imread", imread)
    return reads, decodes


@pytest.fixture
def reader_setup(tmp_path):
    """A loaded dataset and session with pairs b1, b2, and a patterns folder with one template."""
    ds = tmp_path / "ds"
    for base in ("b1", "b2"):
        for channel in ("lwir", "visible"):
            _write(ds / channel / f"{base}.png", 32, 24)
    loader = DatasetLoader(str(ds))
    assert loader.load_dataset()
    session = DatasetSession()
    assert session.load(ds)
    patterns_dir = tmp_path / "patterns"
    _write(patterns_dir / "noise.png", 32, 24)
    return loader, session, patterns_dir


def _both(bases, gray):
    return sorted((base, channel, gray) for base in bases for channel in ("lwir", "visible"))


def _loaded_matcher(patterns_dir):
    matcher = PatternMatcher(patterns_dir, threshold=1.1)  # never matches: every channel is read
    assert matcher.load() == 1
    return matcher


class _NoDetections(DetectionModel):
    """Detector that finds nothing (only the image read matters here)."""

    def detect(self, image, confidence_threshold=None):
        return []

    def get_model_info(self):
        return ModelInfo(name="none", version="0", source="test", confidence_threshold=0.3, key="none")

    @property
    def supported_class_ids(self):
        return [1]

    @property
    def class_names(self):
        return {1: "person"}


def _label_service(loader) -> LabelService:
    """LabelService on the loader's dataset, with a one-class schema and a fake detector."""
    root = Path(loader.root_dir)
    schema = root.parent / "labels.yaml"
    schema.write_text(
        "schema_version: '2.0.0'\n"
        "classes:\n"
        "  - id: 1\n"
        "    name: person\n"
        "    attributes: {role: {type: enum, options: [pedestrian, cyclist]}}\n",
        encoding="utf-8",
    )
    service = LabelService()
    service.load_config(schema)
    service.open(root, loader)
    service.set_detector(_NoDetections(), ClassMapper(model_to_schema={1: 1}))
    return service


def _suggest_on_b1(loader):
    """Suggest on b1 under a run of its own, as "Run labelling on current" does."""
    _label_service(loader).suggest_once("b1", "visible", origin=ORIGIN_CLI)


def _propagate_between_far_boxes(loader):
    """b1 and b2 each hold a person too far apart for an IoU match: the optical-flow
    step reads both frames."""
    service = _label_service(loader)
    service.add_manual("b1", "visible", "1", (0.2, 0.5, 0.1, 0.1), {"role": "cyclist"})
    service.add_manual("b2", "visible", "1", (0.8, 0.5, 0.1, 0.1), {})
    propagate_to_neighbours(service, "b1", "visible", ["b1", "b2"])


READERS = {
    "label detection": (lambda loader, session, patterns: _suggest_on_b1(loader),
                        [("b1", "visible", False)], 0),
    "attribute propagation": (lambda loader, session, patterns: _propagate_between_far_boxes(loader),
                              [("b1", "visible", True), ("b2", "visible", True)], 0),
    "chessboard detection": (lambda loader, session, patterns: analyze_base(loader, "b1", (7, 7)),
                             _both(["b1"], False), 0),
    "quality task": (lambda loader, session, patterns: QualityTask(0, 0, "b1", loader).run(),
                     _both(["b1"], True), 0),
    "session quality sweep": (lambda loader, session, patterns: session.run_quality_sweep(),
                              _both(["b1", "b2"], True), 0),
    "signature task": (lambda loader, session, patterns: SignatureTask(0, 0, "b1", loader).run(),
                       _both(["b1"], True), 0),
    "session duplicate sweep": (lambda loader, session, patterns: session.run_duplicate_sweep(),
                                _both(["b1", "b2"], True), 0),
    # The template is read by path (read_image_file): one decode that is not a dataset read.
    "pattern sweep": (lambda loader, session, patterns: PatternSweepRunnable(
        loader, ["b1"], patterns_dir=patterns, threshold=1.1).run(), _both(["b1"], True), 1),
    "session pattern sweep": (lambda loader, session, patterns: session.run_pattern_sweep(
        _loaded_matcher(patterns)), _both(["b1", "b2"], True), 1),
}


@pytest.mark.parametrize("reader", sorted(READERS))
def test_every_reader_decodes_through_read_image(reader_setup, monkeypatch, reader):
    loader, session, patterns_dir = reader_setup
    run, expected_reads, template_decodes = READERS[reader]
    reads, decodes = _record_reads(monkeypatch)
    run(loader, session, patterns_dir)
    assert sorted(reads) == expected_reads
    assert len(decodes) == len(reads) + template_decodes


def test_only_read_image_file_calls_cv2_imread():
    """Static guard for readers added later: cv2.imread lives only in read_image_file and the
    exporter's IMREAD_UNCHANGED read (it keeps the stored bit depth); read_image_file is
    called only by DatasetLoader.read_image and the pattern-template loader."""
    imread_files, read_file_users = set(), set()
    for path in SRC.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(SRC).as_posix()
        if "cv2.imread(" in text:
            imread_files.add(rel)
        if "read_image_file(" in text:
            read_file_users.add(rel)
    assert imread_files == {"backend/dataset_loader.py", "backend/services/export/exporter.py"}
    assert read_file_users == {"backend/dataset_loader.py", "backend/services/patterns/pattern_matcher.py"}
    loader_text = (SRC / "backend" / "dataset_loader.py").read_text(encoding="utf-8")
    assert loader_text.count("cv2.imread(") == 1
