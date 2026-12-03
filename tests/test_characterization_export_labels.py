"""Characterization: labels written by a real export run (run_export, no calibration).

Pins what the labelling refactor must keep in the exported dataset:

- Only reviewed and manual boxes are exported. A label file holding a box stored as auto
  (suggestions are never label files) is refused: reported as a label error, and its
  image is exported without labels.
- Class, box, source and the schema attributes of each box are copied.
- An image marked for deletion is exported with no labels either.
- A labels/suggestions/ folder in the source dataset never reaches the export.
"""
from pathlib import Path

import pytest
import yaml

from backend.services.export.exporter import DatasetExportPlan, ExportRequest, run_export
from backend.services.export.image_pipeline import TransformParams
from config import get_config
from viewer_harness import make_dataset


def _write_label(ds: Path, channel: str, base: str, annotations):
    path = ds / "labels" / channel / f"{base}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"image_file": f"{base}.png", "channel": channel,
                                    "annotations": annotations}), encoding="utf-8")


def _box(class_id, bbox, source, ann_id, **attrs):
    entry = {"class_id": class_id, "bbox": list(bbox), "source": source, "id": ann_id}
    if attrs:
        entry["attributes"] = attrs
    return entry


@pytest.fixture
def exported(tmp_path):
    ds = make_dataset(tmp_path / "ws" / "ds", ["b1", "b2", "b3"])
    _write_label(ds, "lwir", "b1", [
        _box("1", (0.5, 0.5, 0.2, 0.4), "manual", 1, role="pedestrian", occlusion="partial"),
    ])
    _write_label(ds, "lwir", "b2", [
        _box("1", (0.3, 0.3, 0.1, 0.2), "manual", 1),
        _box("2", (0.2, 0.2, 0.1, 0.1), "auto", 2),
    ])
    _write_label(ds, "visible", "b1", [_box("1", (0.25, 0.75, 0.1, 0.2), "reviewed", 1, role="cyclist")])
    _write_label(ds, "visible", "b3", [_box("2", (0.5, 0.5, 0.1, 0.1), "manual", 1)])  # b3 is marked
    (ds / get_config().dataset_cache_filename).write_text(
        yaml.safe_dump({"marks": {"b3": {"reason": "blurry", "auto": True}}}), encoding="utf-8")
    suggestions = ds / "labels" / "suggestions"
    suggestions.mkdir()
    (suggestions / "b2.yaml").write_text(yaml.safe_dump({"visible": {"run": "r1", "suggestions": [
        {"id": 1, "class_id": "1", "bbox": [0.5, 0.5, 0.1, 0.1], "score": 0.6, "status": "pending"}]}}))

    request = ExportRequest(
        workspace_path=ds.parent,
        output_dir=tmp_path / "out",
        datasets=[DatasetExportPlan(dataset_path=ds, relative_path=Path("ds"))],
        channels=("lwir", "visible"),
        params=TransformParams(undistort=False, align_fov=False),
    )
    result = run_export(request)
    return result, result.output_root / "ds"


def _annotations(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))["annotations"]


def test_export_keeps_only_persistent_boxes_with_their_attributes(exported):
    result, out = exported

    lwir = _annotations(out / "labels" / "lwir" / "b1.yaml")
    assert [(a["class_id"], a["source"]) for a in lwir] == [("1", "manual")]
    assert lwir[0]["bbox"] == pytest.approx([0.5, 0.5, 0.2, 0.4])
    assert lwir[0]["attributes"]["role"] == "pedestrian"
    assert lwir[0]["attributes"]["occlusion"] == "partial"

    visible = _annotations(out / "labels" / "visible" / "b1.yaml")
    assert [(a["class_id"], a["source"]) for a in visible] == [("1", "reviewed")]
    assert visible[0]["bbox"] == pytest.approx([0.25, 0.75, 0.1, 0.2])
    assert visible[0]["attributes"]["role"] == "cyclist"

    assert result.total_labels == 2
    assert result.datasets[0].labels_total == 2


def test_export_skips_marked_images_and_suggestions(exported):
    result, out = exported

    assert not (out / "labels" / "visible" / "b3.yaml").exists()
    assert not (out / "visible" / "b3.png").exists()
    assert not (out / "labels" / "visible" / "b2.yaml").exists()  # only a suggestion
    assert not (out / "labels" / "lwir" / "b2.yaml").exists()  # holds an 'auto' box: refused
    assert (out / "lwir" / "b2.png").exists()  # the image is still exported
    assert result.datasets[0].label_errors == 1
    assert not (out / "labels" / "suggestions").exists()
    exported_files = {p.relative_to(out).as_posix() for p in (out / "labels").rglob("*.yaml")}
    assert exported_files == {"labels/lwir/b1.yaml", "labels/visible/b1.yaml"}
