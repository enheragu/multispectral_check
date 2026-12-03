"""Tests for label storage and persistence (LabelStorage).

Focus on the data-integrity rules that would silently corrupt a dataset if they
broke: every change is written at once (with its header), a file holding a box with
source ``auto`` is refused (suggestions are never label files), the label file is
removed when no box remains, a file rewritten by another program is read again (and
its changes survive the next edit), and an unreadable file is never overwritten.
"""
import os
from pathlib import Path

import pytest
import yaml

from backend.dataset_loader import DatasetLoader
from backend.services.labels.label_storage import LabelFileError, LabelStorage
from backend.services.labels.label_types import Annotation, AnnotationSource
from common.provenance import parse_iso
from common.yaml_utils import save_yaml
from config import APP_VERSION, get_config
from viewer_harness import make_dataset


def _ann(class_id="person", bbox=(0.5, 0.5, 0.2, 0.3), source=AnnotationSource.MANUAL, **attrs):
    return Annotation(class_id=class_id, bbox=bbox, source=source, attributes=dict(attrs))


def _path(root: Path, channel="visible", base="b1") -> Path:
    return root / "labels" / channel / f"{base}.yaml"


def _on_disk(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_manual_annotation_round_trips(tmp_path):
    storage = LabelStorage(tmp_path)
    storage.add("lwir", "img", _ann("person", (0.4, 0.6, 0.2, 0.3), occluded=True))

    # Fresh instance -> reads from disk, not memory cache.
    loaded = LabelStorage(tmp_path).load("lwir", "img")
    assert len(loaded.annotations) == 1
    a = loaded.annotations[0]
    assert a.class_id == "person"
    assert tuple(a.bbox) == (0.4, 0.6, 0.2, 0.3)
    assert a.attributes.get("occluded") is True


def test_storage_refuses_source_auto(tmp_path):
    """A box stored as 'auto' (suggestions are never label files) makes the file unreadable:
    it is reported and never overwritten."""
    path = _path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump({"annotations": [
        {"class_id": "person", "bbox": [0.5, 0.5, 0.2, 0.3], "source": "manual", "id": 1},
        {"class_id": "car", "bbox": [0.1, 0.1, 0.1, 0.1], "source": "auto", "id": 2},
    ]}), encoding="utf-8")
    content = path.read_bytes()
    storage = LabelStorage(tmp_path)

    with pytest.raises(LabelFileError, match="'auto'") as error:
        storage.load("visible", "b1")
    assert error.value.path == path
    with pytest.raises(LabelFileError):
        storage.add("visible", "b1", _ann("dog"))
    assert path.read_bytes() == content
    assert not hasattr(AnnotationSource, "AUTO")


def test_reviewed_annotation_is_persisted(tmp_path):
    storage = LabelStorage(tmp_path)
    storage.add("visible", "b1", _ann("dog", source=AnnotationSource.REVIEWED))

    loaded = LabelStorage(tmp_path).load("visible", "b1")
    assert len(loaded.annotations) == 1
    assert loaded.annotations[0].source == AnnotationSource.REVIEWED


def test_removing_the_last_box_deletes_the_file(tmp_path):
    storage = LabelStorage(tmp_path)
    manual_id = storage.add("visible", "b1", _ann("person"))
    reviewed_id = storage.add("visible", "b1", _ann("car", source=AnnotationSource.REVIEWED))

    assert storage.remove("visible", "b1", manual_id).class_id == "person"
    assert [a["source"] for a in _on_disk(_path(tmp_path))["annotations"]] == ["reviewed"]
    assert storage.remove("visible", "b1", reviewed_id) is not None

    assert not _path(tmp_path).exists()
    assert storage.load("visible", "b1").is_empty()


def test_clear_is_written_at_once(tmp_path):
    storage = LabelStorage(tmp_path)
    storage.add("visible", "b1", _ann("car", source=AnnotationSource.REVIEWED))
    storage.add("visible", "b1", _ann("person"))

    assert storage.clear("visible", "b1") == 2
    assert not _path(tmp_path).exists()
    assert storage.clear("visible", "b1") == 0


def test_every_write_stamps_the_header(tmp_path):
    storage = LabelStorage(tmp_path, schema_version=lambda: "2.0.0")
    storage.add("visible", "b1", _ann("person"))

    header = _on_disk(_path(tmp_path))
    assert header["app_version"] == APP_VERSION
    assert header["schema_version"] == "2.0.0"
    assert parse_iso(header["last_updated"]) is not None  # tz-aware ISO time
    # Without a schema, no schema_version is claimed
    LabelStorage(tmp_path / "other").add("visible", "b1", _ann("person"))
    assert "schema_version" not in _on_disk(_path(tmp_path / "other"))


def test_a_write_deletes_the_label_summary_cache(tmp_path):
    cache = tmp_path / get_config().labels_summary_cache_filename
    cache.write_text("total_annotations: 7\n", encoding="utf-8")

    LabelStorage(tmp_path).add("visible", "b1", _ann("person"))

    assert not cache.exists()


def test_an_external_edit_is_seen_by_load(tmp_path):
    storage = LabelStorage(tmp_path)
    storage.add("visible", "b1", _ann("person"))
    assert [a.class_id for a in storage.load("visible", "b1").annotations] == ["person"]

    data = _on_disk(_path(tmp_path))
    data["annotations"][0]["class_id"] = "car"
    _path(tmp_path).write_text(yaml.safe_dump(data), encoding="utf-8")
    stamp = os.stat(_path(tmp_path))
    os.utime(_path(tmp_path), ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 10**9))

    assert [a.class_id for a in storage.load("visible", "b1").annotations] == ["car"]


def test_an_external_rewrite_between_two_edits_survives(tmp_path):
    storage = LabelStorage(tmp_path)
    storage.add("visible", "b1", _ann("person"))

    # Another program adds a box with the next free id.
    data = _on_disk(_path(tmp_path))
    data["annotations"].append({"class_id": "dog", "bbox": [0.2, 0.2, 0.1, 0.1],
                                "source": "manual", "id": data["next_id"]})
    data["next_id"] += 1
    save_yaml(_path(tmp_path), data)

    storage.add("visible", "b1", _ann("car"))

    on_disk = [a["class_id"] for a in _on_disk(_path(tmp_path))["annotations"]]
    assert on_disk == ["person", "dog", "car"]
    ids = [a.annotation_id for a in storage.load("visible", "b1").annotations]
    assert len(ids) == len(set(ids)) == 3  # ids stay unique


def test_two_writes_with_the_same_mtime_are_both_seen(tmp_path, monkeypatch):
    real_stat = os.stat

    class _SameMtime:
        """os.stat result whose mtime never changes (coarse filesystem timestamps)."""

        def __init__(self, result):
            self._result = result

        def __getattr__(self, name):
            return getattr(self._result, name)

        st_mtime_ns = 1_000_000_000
        st_mtime = 1.0

    monkeypatch.setattr(os, "stat", lambda *a, **k: _SameMtime(real_stat(*a, **k)))
    path = _path(tmp_path)
    path.parent.mkdir(parents=True)

    def _external_write(class_id):
        # Same size every time: only the inode tells the two versions apart.
        save_yaml(path, {"channel": "visible", "next_id": 2, "annotations": [
            {"class_id": class_id, "bbox": [0.5, 0.5, 0.1, 0.1], "source": "manual", "id": 1}]})

    storage = LabelStorage(tmp_path)
    _external_write("1")
    assert storage.load("visible", "b1").annotations[0].class_id == "1"
    _external_write("2")
    assert storage.load("visible", "b1").annotations[0].class_id == "2"


@pytest.mark.parametrize("content", ["annotations: [\n  - {class_id: 1", "- just\n- a list\n",
                                     "annotations:\n- {bbox: [0.5, 0.5, 0.1, 0.1]}\n"])
def test_an_unreadable_file_raises_and_is_never_overwritten(tmp_path, content):
    path = _path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(content, encoding="utf-8")
    storage = LabelStorage(tmp_path)

    with pytest.raises(LabelFileError) as info:
        storage.load("visible", "b1")
    assert info.value.path == path
    with pytest.raises(LabelFileError):
        storage.add("visible", "b1", _ann("person"))
    with pytest.raises(LabelFileError):
        storage.clear("visible", "b1")

    assert path.read_text(encoding="utf-8") == content


def test_ids_assigned_to_a_file_without_ids_address_the_chosen_box(tmp_path):
    path = _path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(
        "annotations:\n"
        "- {class_id: '1', bbox: [0.1, 0.1, 0.1, 0.1], source: manual}\n"
        "- {class_id: '2', bbox: [0.5, 0.5, 0.1, 0.1], source: manual, id: 4}\n"
        "- {class_id: '3', bbox: [0.9, 0.9, 0.1, 0.1], source: manual}\n",
        encoding="utf-8",
    )
    storage = LabelStorage(tmp_path)
    labels = storage.load("visible", "b1")
    assert [(a.class_id, a.annotation_id) for a in labels.annotations] == [("1", 5), ("2", 4), ("3", 6)]

    third = next(a for a in labels.annotations if a.class_id == "3")
    assert storage.remove("visible", "b1", third.annotation_id).class_id == "3"

    stored = _on_disk(path)["annotations"]
    assert [(a["class_id"], a["id"]) for a in stored] == [("1", 5), ("2", 4)]


def test_image_file_is_written_only_when_the_loader_resolves_it(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["b1"])
    loader = DatasetLoader(str(ds))
    assert loader.load_dataset()

    LabelStorage(ds, loader=loader).add("lwir", "b1", _ann("person"))
    LabelStorage(ds).add("visible", "b1", _ann("person"))

    assert _on_disk(_path(ds, "lwir"))["image_file"] == "lwir/b1.png"
    assert (ds / _on_disk(_path(ds, "lwir"))["image_file"]).is_file()
    assert "image_file" not in _on_disk(_path(ds, "visible"))

