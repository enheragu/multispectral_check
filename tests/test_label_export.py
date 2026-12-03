"""Tests for the export label pipeline (bbox crop re-normalization + assembly) and the
exported label files: provenance kept, review bookkeeping dropped, each file names the exported
image, and an unreadable label file skips only its own labels."""
from pathlib import Path

import pytest
import yaml

from backend.services.export.exporter import DatasetExportPlan, ExportRequest, run_export
from backend.services.export.image_pipeline import TransformParams
from backend.services.export.label_pipeline import _apply_affine_crop, build_exported_labels
from backend.services.labels.label_storage import LabelStorage
from backend.services.labels.label_types import (
    Annotation, AnnotationSource, ImageLabels, LabelProvenance, SuggestionOrigin,
)
from common.provenance import ORIGIN_CLI, ORIGIN_DETECTOR, ORIGIN_MANUAL, parse_iso, stamp
from config import APP_VERSION
from viewer_harness import make_dataset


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


def test_build_exported_labels_keeps_every_own_label():
    """Label files hold only validated boxes (reviewed or manual): all of them are exported."""
    own = ImageLabels(image_file="lwir_x.png", channel="lwir")
    own.add_annotation(Annotation("person", (0.5, 0.5, 0.2, 0.3), source=AnnotationSource.MANUAL))
    own.add_annotation(Annotation("car", (0.3, 0.3, 0.1, 0.1), source=AnnotationSource.REVIEWED))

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

    # Both boxes pass through unchanged (full-frame crop).
    assert [(a.class_id, a.source) for a in out.annotations] == [
        ("person", AnnotationSource.MANUAL), ("car", AnnotationSource.REVIEWED)]
    assert tuple(out.annotations[0].bbox) == pytest.approx((0.5, 0.5, 0.2, 0.3))
    assert out.channel == "lwir"


def _traced_annotation() -> Annotation:
    """A reviewed label with full provenance and review bookkeeping of its attributes."""
    origin = SuggestionOrigin(model="gdino", model_id="IDEA/gdino", model_revision="abc123",
                              runtime="transformers 5.3.0", score=0.87, phrase="person",
                              run="20261201-1200-gdino-a1b2c3", review="edited")
    return Annotation(
        "1", (0.5, 0.5, 0.2, 0.3), source=AnnotationSource.REVIEWED,
        attributes={"role": "pedestrian", "occlusion": "none"},
        provenance=LabelProvenance(created=stamp(ORIGIN_DETECTOR), modified=stamp(ORIGIN_MANUAL),
                                   suggestion=origin),
        suggested_attrs=["occlusion"],
        attr_conflicts={"role": {"value": "cyclist", "from": "b0", "reviewed": True}},
    )


def test_exported_labels_keep_provenance_and_drop_review_bookkeeping():
    own = ImageLabels(image_file="visible/x.png", channel="visible")
    own.add_annotation(_traced_annotation())

    out = build_exported_labels(
        target_channel="visible", target_image_file="visible/x.png", target_image_size=(640, 480),
        own_native_size=(640, 480), other_native_size=None, own_labels=own, other_labels=None,
        calib=None, params=TransformParams(align_fov=False), both_channels_selected=False,
    )

    exported = out.annotations[0]
    assert exported.provenance.to_dict() == own.annotations[0].provenance.to_dict()
    assert exported.attributes == {"role": "pedestrian", "occlusion": "none"}
    assert exported.suggested_attrs == [] and exported.attr_conflicts == {}
    # The source annotation is untouched
    assert own.annotations[0].suggested_attrs == ["occlusion"]
    assert "role" in own.annotations[0].attr_conflicts


def test_an_exported_label_file_carries_provenance_without_internal_keys(tmp_path):
    ds = make_dataset(tmp_path / "ws" / "ds", ["b1"])
    source = _traced_annotation()
    LabelStorage(ds).add("visible", "b1", source)

    result = run_export(ExportRequest(
        workspace_path=ds.parent, output_dir=tmp_path / "out",
        datasets=[DatasetExportPlan(dataset_path=ds, relative_path=ds.relative_to(ds.parent))],
        channels=("visible",), params=TransformParams(undistort=False, align_fov=False),
        origin=ORIGIN_CLI,
    ))

    data = yaml.safe_load((result.output_root / "ds" / "labels" / "visible" / "b1.yaml").read_text())
    assert set(data) == {"image_file", "channel", "annotations"}  # no next_id, no file header
    (ann,) = data["annotations"]
    assert set(ann) == {"class_id", "bbox", "source", "attributes", "id", "provenance"}
    assert ann["provenance"] == source.provenance.to_dict()
    assert ann["provenance"]["suggestion"]["run"] == "20261201-1200-gdino-a1b2c3"

    info = yaml.safe_load((result.output_root / ".export_info.yaml").read_text())
    assert info["parameters"]["label_sources"] == ["reviewed", "manual"]
    generated = info["generated"]
    assert generated["origin"] == ORIGIN_CLI and generated["app_version"] == APP_VERSION
    assert parse_iso(generated["at"]) is not None and generated["by"]
    assert "last_updated" not in info


def _export(ds: Path, out: Path):
    request = ExportRequest(
        workspace_path=ds.parent,
        output_dir=out,
        datasets=[DatasetExportPlan(dataset_path=ds, relative_path=Path("ds"))],
        channels=("lwir", "visible"),
        params=TransformParams(undistort=False, align_fov=False),
    )
    result = run_export(request)
    return result, result.output_root / "ds"


def _label_path(root: Path, channel: str, base: str) -> Path:
    return root / "labels" / channel / f"{base}.yaml"


def _on_disk(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _box(class_id: str = "1") -> Annotation:
    return Annotation(class_id=class_id, bbox=(0.5, 0.5, 0.2, 0.2), source=AnnotationSource.MANUAL)


@pytest.mark.parametrize("base", ["b1", "seq1/b1"])
def test_exported_labels_name_the_exported_image(tmp_path, base):
    ds = make_dataset(tmp_path / "ws" / "ds", [base])
    for channel in ("lwir", "visible"):
        LabelStorage(ds).add(channel, base, _box())

    _, out = _export(ds, tmp_path / "out")

    for channel in ("lwir", "visible"):
        image_file = _on_disk(_label_path(out, channel, base))["image_file"]
        assert image_file == f"{channel}/{base}.png"
        assert (out / image_file).is_file()


def test_an_unreadable_label_file_skips_only_its_labels(tmp_path):
    ds = make_dataset(tmp_path / "ws" / "ds", ["b1", "b2"])
    LabelStorage(ds).add("visible", "b2", _box())
    _label_path(ds, "lwir", "b1").parent.mkdir(parents=True)
    _label_path(ds, "lwir", "b1").write_text("annotations: [\n", encoding="utf-8")

    result, out = _export(ds, tmp_path / "out")

    report = result.datasets[0]
    assert report.error is None
    assert report.label_errors == 1
    assert report.images_lwir == report.images_visible == 2  # b1 is exported, without labels
    assert not _label_path(out, "lwir", "b1").exists() and not _label_path(out, "visible", "b1").exists()
    assert _label_path(out, "visible", "b2").is_file()
    info = _on_disk(result.output_root / ".export_info.yaml")
    assert info["datasets"][0]["label_errors"] == 1


def test_export_info_records_the_label_schema_the_labels_follow(tmp_path):
    """The same block an autolabel run records: file name, schema_version and sha256."""
    import hashlib
    ds = make_dataset(tmp_path / "ws" / "ds", ["b1"])
    LabelStorage(ds).add("visible", "b1", _box())
    schema = tmp_path / "ws" / "labels_config.yaml"
    schema.write_text(yaml.safe_dump({"schema_version": "2.0.1", "classes": [{"id": 1, "name": "person"}]}),
                      encoding="utf-8")

    result, _ = _export(ds, tmp_path / "out")

    info = _on_disk(result.output_root / ".export_info.yaml")
    assert info["datasets"][0]["label_schema"] == {
        "file": "labels_config.yaml",
        "schema_version": "2.0.1",
        "sha256": hashlib.sha256(schema.read_bytes()).hexdigest(),
    }


@pytest.mark.parametrize("content, problem", [
    ("classes: [\n", "not valid YAML"),
    ("classes: [{name: person}]\n", "class #1: a class needs an integer 'id'"),
    ("universal_attrs: [a]\nclasses: [{id: 1, name: person}]\n", "universal_attrs must be a mapping"),
    ("classes: [person]\n", "class #1: a class must be a mapping, not a string"),
])
def test_a_dataset_whose_label_schema_cannot_be_read_is_not_exported(tmp_path, content, problem):
    """Its labels cannot be exported against an unreadable schema: the dataset reports the
    file and the problem, and the other datasets are exported."""
    bad = make_dataset(tmp_path / "ws" / "bad" / "ds", ["b1"])
    LabelStorage(bad).add("visible", "b1", _box())
    (tmp_path / "ws" / "bad" / "labels_config.yaml").write_text(content, encoding="utf-8")
    good = make_dataset(tmp_path / "ws" / "good", ["b1"])

    result = run_export(ExportRequest(
        workspace_path=tmp_path / "ws", output_dir=tmp_path / "out",
        datasets=[DatasetExportPlan(bad, Path("bad")), DatasetExportPlan(good, Path("good"))],
        channels=("lwir", "visible"), params=TransformParams(undistort=False, align_fov=False)))

    bad_report, good_report = result.datasets
    assert bad_report.error.startswith("Invalid label config ")
    assert "labels_config.yaml" in bad_report.error and problem in bad_report.error
    assert bad_report.images_lwir == bad_report.images_visible == 0
    assert not (result.output_root / "bad").exists()
    assert good_report.error is None and good_report.images_visible == 1
    info = _on_disk(result.output_root / ".export_info.yaml")
    assert info["datasets"][0]["error"] == bad_report.error
    assert info["datasets"][0]["label_schema"] is None
