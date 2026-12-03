"""Characterization: the on-disk label files (labels/<channel>/<base>.yaml).

Pins what the labelling refactor (persistent suggestions + provenance) must keep:

- A label file round-trips class, box, source, schema attributes and ids (the 'auto'
  source and the deletion of a file left without boxes: tests/test_labels.py).
- Files written by earlier versions (no ids, integer class ids, no header) still load.
- Nested bases (sub/base) live in labels/<channel>/sub/base.yaml.
- The label summary counts only labels/visible and labels/lwir, so a labels/suggestions/
  folder or a labels/autolabel_runs.yaml never counts as labels.

New keys (provenance, header fields, detection metadata) may be added: the format checks
below use subsets on purpose.
"""
from pathlib import Path

import pytest
import yaml

from backend.services.labels.label_storage import LabelStorage
from backend.services.labels.label_summary_derivation import derive_labels_summary_from_disk
from backend.services.labels.label_types import Annotation, AnnotationSource
from viewer_harness import make_dataset


def _ann(class_id, bbox, source, **attrs):
    return Annotation(class_id=class_id, bbox=bbox, source=source, attributes=dict(attrs))


def _read(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_label_file_layout_and_keys(tmp_path):
    ds = tmp_path / "ds"
    storage = LabelStorage(ds)
    storage.add("visible", "b1", _ann("1", (0.4, 0.6, 0.2, 0.3), AnnotationSource.MANUAL,
                                      role="pedestrian", occlusion="partial"))
    storage.add("visible", "b1", _ann("2", (0.1, 0.2, 0.05, 0.05), AnnotationSource.REVIEWED))

    path = ds / "labels" / "visible" / "b1.yaml"
    assert path.is_file()
    assert not (ds / "labels" / "lwir").exists()  # nothing written for the other channel

    data = _read(path)
    assert {"channel", "annotations"} <= set(data)
    assert data["channel"] == "visible"
    first, second = data["annotations"]
    assert {"class_id", "bbox", "source", "id"} <= set(first)
    assert first["class_id"] == "1" and isinstance(first["class_id"], str)
    assert first["bbox"] == pytest.approx([0.4, 0.6, 0.2, 0.3])
    assert all(isinstance(v, float) for v in first["bbox"])
    assert first["source"] == "manual"
    assert first["attributes"]["role"] == "pedestrian"
    assert first["attributes"]["occlusion"] == "partial"
    assert second["source"] == "reviewed"
    assert {first["id"], second["id"]} == {1, 2}


def test_round_trip_keeps_ids_and_next_id_continues(tmp_path):
    ds = tmp_path / "ds"
    storage = LabelStorage(ds)
    for i in range(3):
        storage.add("lwir", "b1", _ann("1", (0.1 * (i + 1), 0.5, 0.05, 0.1), AnnotationSource.MANUAL))
    storage.remove("lwir", "b1", 2)

    reloaded = LabelStorage(ds).load("lwir", "b1")
    assert [a.annotation_id for a in reloaded.annotations] == [1, 3]
    assert [a.source for a in reloaded.annotations] == [AnnotationSource.MANUAL] * 2
    assert reloaded.annotations[1].bbox == pytest.approx((0.3, 0.5, 0.05, 0.1))
    # A new box never reuses an id that is on disk.
    assert reloaded.add_annotation(_ann("1", (0.9, 0.9, 0.05, 0.05), AnnotationSource.MANUAL)) == 4


def test_files_written_by_earlier_versions_still_load(tmp_path):
    ds = tmp_path / "ds"
    path = ds / "labels" / "visible" / "b1.yaml"
    path.parent.mkdir(parents=True)
    # No header, no ids, an integer class id, a missing source, legacy detection metadata.
    path.write_text(
        "annotations:\n"
        "- {class_id: 1, bbox: [0.5, 0.5, 0.2, 0.2]}\n"
        "- class_id: '3'\n"
        "  bbox: [0.25, 0.75, 0.1, 0.1]\n"
        "  source: reviewed\n"
        "  confidence: 0.7\n"
        "  attributes: {role: cyclist, model: gdino-base, raw_label: person, confidence: 0.7}\n",
        encoding="utf-8",
    )

    loaded = LabelStorage(ds).load("visible", "b1")

    assert [a.class_id for a in loaded.annotations] == ["1", "3"]
    assert [a.source for a in loaded.annotations] == [AnnotationSource.MANUAL, AnnotationSource.REVIEWED]
    assert loaded.annotations[0].bbox == pytest.approx((0.5, 0.5, 0.2, 0.2))
    assert loaded.annotations[1].attributes["role"] == "cyclist"


def test_nested_bases_use_subfolders_of_the_channel(tmp_path):
    ds = tmp_path / "ds"
    storage = LabelStorage(ds)
    storage.add("lwir", "seq1/000003", _ann("1", (0.5, 0.5, 0.1, 0.1), AnnotationSource.MANUAL))

    assert (ds / "labels" / "lwir" / "seq1" / "000003.yaml").is_file()
    assert LabelStorage(ds).label_path("lwir", "seq1/000003").is_file()


def _write_label(ds: Path, channel: str, base: str, sources):
    path = ds / "labels" / channel / f"{base}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({
        "image_file": f"{base}.png",
        "channel": channel,
        "annotations": [
            {"class_id": "1", "bbox": [0.5, 0.5, 0.1, 0.1], "source": s, "id": i + 1,
             "attributes": {"role": "pedestrian"}}
            for i, s in enumerate(sources)
        ],
    }), encoding="utf-8")


def test_label_summary_ignores_suggestions_and_run_log(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["b1", "b2"])
    _write_label(ds, "visible", "b1", ["manual", "reviewed"])
    _write_label(ds, "lwir", "b2", ["manual"])
    # Layout planned for persisted suggestions: one file per image with both channels
    # inside, and the run log next to it. Neither are labels.
    suggestions = ds / "labels" / "suggestions"
    suggestions.mkdir(parents=True)
    (suggestions / "b1.yaml").write_text(yaml.safe_dump({
        "visible": {"run": "r1", "suggestions": [
            {"id": 1, "class_id": "1", "bbox": [0.1, 0.1, 0.1, 0.1], "score": 0.5, "status": "pending"},
        ]},
        "lwir": {"run": "r1", "suggestions": []},
    }), encoding="utf-8")
    (ds / "labels" / "autolabel_runs.yaml").write_text(yaml.safe_dump({"runs": {"r1": {"model": "x"}}}))

    summary = derive_labels_summary_from_disk(ds)

    assert summary["total_annotations"] == 3
    assert summary["images_labeled"] == {"visible": 1, "lwir": 1}
    assert summary["by_channel"] == {"visible": 2, "lwir": 1}
    assert summary["by_source"] == {"reviewed": 1, "manual": 2}
    assert summary["by_class"]["1"]["attributes"]["role"] == {"pedestrian": 3}
    storage = LabelStorage(ds)
    assert storage.label_path("visible", "b1").is_file()
    assert len(storage.load("visible", "b1").annotations) == 2
    assert len(storage.load("lwir", "b2").annotations) == 1


def test_label_summary_takes_class_names_from_the_workspace_config(tmp_path):
    workspace = tmp_path / "ws"
    child = make_dataset(workspace / "col" / "ds", ["b1"])
    _write_label(child, "visible", "b1", ["manual"])
    (workspace / "labels_config.yaml").write_text(yaml.safe_dump({
        "schema_version": "2.0.0",
        "classes": [{"id": 1, "name": "person"}],
    }), encoding="utf-8")

    summary = derive_labels_summary_from_disk(child)

    assert summary["by_class"]["1"]["name"] == "person"
