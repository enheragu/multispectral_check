"""Tests for the dataset export pipeline.

The behaviour that matters most here is the data-integrity guarantee discussed in
the GUI: an image marked for deletion (for ANY reason) must NOT be exported, while
unmarked images are. These run a real ``run_export`` over a tiny synthetic dataset
with no calibration (single-resolution, no FOV alignment) so the test stays
deterministic and Qt-free.
"""
from pathlib import Path

import cv2
import numpy as np
import yaml

from config import get_config
from backend.services.export.exporter import (
    DatasetExportPlan,
    ExportRequest,
    _count_total_image_units,
    _load_marked_bases,
    _open_dataset,
    run_export,
)
from backend.services.export.image_pipeline import TransformParams


def _make_dataset(root: Path, bases, marks=None):
    """Create a lwir/visible dataset with one PNG per base per channel."""
    for channel in ("lwir", "visible"):
        (root / channel).mkdir(parents=True, exist_ok=True)
        for base in bases:
            img = np.full((16, 16, 3), 128, dtype=np.uint8)
            cv2.imwrite(str(root / channel / f"{base}.png"), img)
    if marks:
        cache = {"marks": {b: {"reason": r, "auto": True} for b, r in marks.items()}}
        (root / get_config().dataset_cache_filename).write_text(yaml.safe_dump(cache))


def _request(ds: Path, out: Path) -> ExportRequest:
    # No alignment / no undistort -> calibration is never needed, output is pass-through.
    return ExportRequest(
        workspace_path=ds.parent,
        output_dir=out,
        datasets=[DatasetExportPlan(dataset_path=ds, relative_path=Path("ds"))],
        channels=("lwir", "visible"),
        params=TransformParams(undistort=False, align_fov=False),
    )


def test_marked_image_is_not_exported(tmp_path):
    ds = tmp_path / "ds"
    _make_dataset(ds, ["b1", "b2", "b3"], marks={"b2": "blurry"})
    out = tmp_path / "out"

    result = run_export(_request(ds, out))

    root = result.output_root
    for channel in ("lwir", "visible"):
        assert (root / "ds" / channel / "b1.png").exists()
        assert (root / "ds" / channel / "b3.png").exists()
        assert not (root / "ds" / channel / "b2.png").exists(), "marked image was exported"

    report = result.datasets[0]
    assert report.skipped_marked_for_deletion == 1
    assert result.total_images == 4  # 2 unmarked bases x 2 channels


def test_images_without_labels_are_exported_without_a_label_file(tmp_path):
    """No labels: the image is still exported (a background image for training), with no label file."""
    ds = tmp_path / "ds"
    _make_dataset(ds, ["b1"])

    result = run_export(_request(ds, tmp_path / "out"))

    root = result.output_root / "ds"
    for channel in ("lwir", "visible"):
        assert (root / channel / "b1.png").exists()
    assert not (root / get_config().labels_dir).exists()


def test_any_delete_reason_excludes(tmp_path):
    # _load_marked_bases keys off the marks dict regardless of reason.
    ds = tmp_path / "ds"
    _make_dataset(ds, ["a", "b", "c"], marks={"a": "motion", "b": "duplicate"})
    out = tmp_path / "out"

    result = run_export(_request(ds, out))

    root = result.output_root
    assert not (root / "ds" / "lwir" / "a.png").exists()
    assert not (root / "ds" / "lwir" / "b.png").exists()
    assert (root / "ds" / "lwir" / "c.png").exists()
    assert result.datasets[0].skipped_marked_for_deletion == 2


def test_no_marks_exports_everything(tmp_path):
    ds = tmp_path / "ds"
    _make_dataset(ds, ["x", "y"])
    out = tmp_path / "out"

    result = run_export(_request(ds, out))

    assert result.total_images == 4
    assert result.datasets[0].skipped_marked_for_deletion == 0


def test_load_marked_bases_reads_all_reasons(tmp_path):
    ds = tmp_path / "ds"
    _make_dataset(ds, ["k1", "k2"], marks={"k1": "blurry", "k2": "sync"})
    assert _load_marked_bases(ds) == {"k1", "k2"}


def test_load_marked_bases_empty_when_no_cache(tmp_path):
    ds = tmp_path / "ds"
    _make_dataset(ds, ["k1"])
    assert _load_marked_bases(ds) == set()


def test_count_total_image_units_excludes_marked(tmp_path):
    ds = tmp_path / "ds"
    _make_dataset(ds, ["b1", "b2", "b3"], marks={"b2": "blurry"})
    req = _request(ds, tmp_path / "out")
    # 2 unmarked bases x 2 channels
    assert _count_total_image_units([_open_dataset(ds)], req.channels) == 4


def test_export_info_records_the_parallax_applied_per_dataset(tmp_path):
    """The parallax is applied per dataset (its own calibration and square size), so the
    provenance records, for each dataset, the depth of the plane its channels were mapped through."""
    from backend.services.export.exporter import DatasetReport, ExportResult, _write_export_info

    ds = tmp_path / "ws" / "ds"
    ds.mkdir(parents=True)
    request = _request(ds, tmp_path / "out")
    result = ExportResult(output_root=tmp_path / "out")
    result.output_root.mkdir()
    result.datasets.append(DatasetReport(relative_path="ds", parallax_depth_m=10.0))
    result.datasets.append(DatasetReport(relative_path="no_parallax"))

    _write_export_info(result.output_root, request, result, calibrations={})
    info = yaml.safe_load((result.output_root / ".export_info.yaml").read_text())

    assert "parallax_depth_m" not in info["parameters"]
    by_path = {d["path"]: d for d in info["datasets"]}
    assert by_path["ds"]["parallax_depth_m"] == 10.0
    assert by_path["no_parallax"]["parallax_depth_m"] is None
