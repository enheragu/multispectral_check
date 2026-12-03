"""Characterization: LabelService flows used by the GUI, driven with a fake detector.

Pins what the labelling refactor must keep while it moves suggestions out of LabelStorage
and switches to id addressing:

- Detector boxes are offered for review (overlay boxes with is_auto=True) and never
  written to labels/<channel>/ until a person accepts them.
- Accepting, drawing, editing and deleting a box are saved at once.
- Running the detector again (one image or a batch) leaves the boxes a person validated
  unchanged on disk.
- Clearing an image removes its label files at once.
- Writing labels makes the cached label summary stale, so it shows the new counts.

The module-level helpers (_detect, _detect_batch, _accept, _delete) are the only places that
know the current call for each action; adapt them, not the tests, if the API changes.
"""
from pathlib import Path

import yaml

from backend.dataset_loader import DatasetLoader
from backend.services.collection import Collection
from backend.services.labels.autolabel_runner import AutolabelRequest, run_autolabel
from backend.services.labels.detection.base import (
    ClassMapper, DetectionModel, DetectionResult, ModelInfo,
)
from backend.services.labels.label_service import LabelService
from backend.services.labels.label_storage import LabelStorage
from backend.services.labels.suggestion_store import SuggestionStore
from common.provenance import ORIGIN_GUI
from viewer_harness import make_dataset


class _FakeDetector(DetectionModel):
    """Returns fixed detections (no model, no GPU)."""

    def __init__(self, detections):
        self.detections = list(detections)

    def detect(self, image, confidence_threshold=None):
        return list(self.detections)

    def get_model_info(self):
        return ModelInfo(name="fake", version="0", source="test", confidence_threshold=0.3, key="fake")

    @property
    def supported_class_ids(self):
        return [1, 2]

    @property
    def class_names(self):
        return {1: "person", 2: "car"}


PERSON = DetectionResult(class_id=1, class_name="person", bbox=(0.5, 0.5, 0.1, 0.2), confidence=0.9)
CAR_AT_EDGE = DetectionResult(class_id=2, class_name="car", bbox=(0.02, 0.5, 0.04, 0.2), confidence=0.8)


def _service(tmp_path: Path, detections=(PERSON, CAR_AT_EDGE)) -> LabelService:
    cfg = tmp_path / "labels.yaml"
    cfg.write_text(yaml.safe_dump({
        "schema_version": "2.0.0",
        "classes": [
            {"id": 1, "name": "person",
             "attributes": {"role": {"type": "enum", "options": ["pedestrian", "cyclist"]}}},
            {"id": 2, "name": "car"},
        ],
    }), encoding="utf-8")
    ds = make_dataset(tmp_path / "ds", ["b1", "b2"])
    svc = LabelService()
    svc.load_config(cfg)
    svc.open(ds, _loader(ds))
    svc.set_detector(_FakeDetector(detections), ClassMapper(model_to_schema={1: 1, 2: 2}))
    return svc


# --- the current API for each action -------------------------------------------------

def _detect(svc, base, channel="visible"):
    """Detect under a run of its own; return the suggestions waiting for review."""
    svc.suggest_once(base, channel, origin=ORIGIN_GUI)
    return svc.pending(base, channel)


def _detect_batch(svc, ds, channel="visible"):
    """"Run labelling on dataset" over every image of *ds* (the runner the GUI and the CLI
    share), with svc's schema and detector; return the AutolabelReport."""
    request = AutolabelRequest(paths=(ds,), channel=channel, model_key="fake",
                               config_path=svc.config.source_path, scope="all", origin=ORIGIN_GUI)
    return run_autolabel(request, detector=svc.detector)


def _accept(svc, base, channel, suggestion):
    return svc.accept(base, channel, suggestion.suggestion_id)


def _delete(svc, base, channel, ann):
    """Delete the box the user right-clicked (hit-test at its centre)."""
    hit = next(ref for ref in svc.items_at(base, channel, ann.x_center, ann.y_center) if ref.item is ann)
    return svc.delete(base, channel, hit.item_id) or None


# --- helpers -------------------------------------------------------------------------

def _loader(ds: Path) -> DatasetLoader:
    loader = DatasetLoader(str(ds))
    assert loader.load_dataset()
    return loader


def _file(svc, base, channel="visible") -> Path:
    return LabelStorage(svc._root).label_path(channel, base)


def _on_disk(path: Path):
    """(class_id, bbox, source, role) per annotation, as stored on disk."""
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [
        (a["class_id"], tuple(round(v, 6) for v in a["bbox"]), a["source"],
         (a.get("attributes") or {}).get("role"))
        for a in data["annotations"]
    ]


def _pending(svc, base, channel="visible"):
    """Overlay boxes the GUI draws as pending review (dashed)."""
    return [box for box in svc.overlay_boxes(base, channel) if box[-1]]


# --- tests ---------------------------------------------------------------------------

def test_label_file_path_layout(tmp_path):
    svc = _service(tmp_path)
    assert _file(svc, "b1", "lwir") == tmp_path / "ds" / "labels" / "lwir" / "b1.yaml"
    assert _file(svc, "seq/b1") == tmp_path / "ds" / "labels" / "visible" / "seq" / "b1.yaml"


def test_detections_are_offered_for_review_but_not_written(tmp_path):
    svc = _service(tmp_path)

    anns = _detect(svc, "b1")

    assert sorted(a.class_id for a in anns) == ["1", "2"]
    assert len(_pending(svc, "b1")) == 2
    assert not _file(svc, "b1").exists()
    assert not _file(svc, "b1", "lwir").exists()
    # A box touching the image border is flagged as truncated.
    car = next(a for a in anns if a.class_id == "2")
    assert car.attributes.get("truncation") is True


def test_accept_writes_a_reviewed_label(tmp_path):
    svc = _service(tmp_path)
    person = next(a for a in _detect(svc, "b1") if a.class_id == "1")

    assert _accept(svc, "b1", "visible", person)

    assert _on_disk(_file(svc, "b1")) == [("1", (0.5, 0.5, 0.1, 0.2), "reviewed", None)]
    assert len(_pending(svc, "b1")) == 1  # the car is still waiting for review
    reloaded = LabelService()
    reloaded.load_config(tmp_path / "labels.yaml")
    reloaded.open(tmp_path / "ds", _loader(tmp_path / "ds"))
    assert [(a.class_id, a.source.value) for a in reloaded.annotations("b1", "visible")] == [("1", "reviewed")]


def test_manual_box_edit_and_delete_are_saved_at_once(tmp_path):
    svc = _service(tmp_path)
    path = _file(svc, "b1")

    svc.add_manual("b1", "visible", "2", (0.3, 0.3, 0.1, 0.1), {"occlusion": "none"})
    assert _on_disk(path) == [("2", (0.3, 0.3, 0.1, 0.1), "manual", None)]

    box = svc.annotations("b1", "visible")[0]
    assert svc.edit("b1", "visible", box.annotation_id, class_id="1",
                    attributes={"role": "cyclist"}, bbox=(0.31, 0.3, 0.1, 0.1))
    assert _on_disk(path) == [("1", (0.31, 0.3, 0.1, 0.1), "manual", "cyclist")]
    # Not pinned: whether attributes left out of the edit are kept (the edit dialog
    # merge-vs-replace rule is being fixed).

    svc.add_manual("b1", "visible", "2", (0.7, 0.7, 0.1, 0.1), {})
    first = svc.annotations("b1", "visible")[0]
    assert _delete(svc, "b1", "visible", first) is not None
    assert _on_disk(path) == [("2", (0.7, 0.7, 0.1, 0.1), "manual", None)]

    # Deleting the last box removes the file.
    _delete(svc, "b1", "visible", svc.annotations("b1", "visible")[0])
    assert not path.exists()


def test_detecting_again_keeps_validated_labels(tmp_path):
    svc = _service(tmp_path)
    person = next(a for a in _detect(svc, "b1") if a.class_id == "1")
    _accept(svc, "b1", "visible", person)
    svc.add_manual("b1", "visible", "1", (0.8, 0.2, 0.1, 0.2), {"role": "pedestrian"})
    validated = _on_disk(_file(svc, "b1"))

    _detect(svc, "b1")

    assert _on_disk(_file(svc, "b1")) == validated
    assert all(source != "auto" for _, _, source, _ in _on_disk(_file(svc, "b1")))


def test_batch_detection_keeps_human_labels_and_writes_no_auto(tmp_path):
    svc = _service(tmp_path)
    svc.add_manual("b2", "visible", "1", (0.6, 0.6, 0.1, 0.2), {"role": "cyclist"})
    human = _on_disk(_file(svc, "b2"))

    report = _detect_batch(svc, tmp_path / "ds")

    assert (report.processed, report.errors) == (2, [])
    assert _on_disk(_file(svc, "b2")) == human
    assert not _file(svc, "b1").exists()
    label_files = [p for channel in ("visible", "lwir") for p in (tmp_path / "ds" / "labels" / channel).rglob("*.yaml")]
    for path in label_files:  # labels/suggestions/ and the run registry are no label files
        assert "auto" not in [a["source"] for a in yaml.safe_load(path.read_text())["annotations"]]
    assert len(_pending(svc, "b1")) == 2


def test_prune_runs_keeps_the_runs_a_label_cites_and_removes_the_rest(tmp_path):
    svc = _service(tmp_path)
    ds = tmp_path / "ds"
    person = next(a for a in _detect(svc, "b1") if a.class_id == "1")
    _accept(svc, "b1", "visible", person)
    _detect(svc, "b2")
    svc.clear_suggestions()  # only b1's accepted label cites a run now
    cited = svc.annotations("b1", "visible")[0].provenance.suggestion.run

    assert svc.prune_runs() == 1
    assert set(SuggestionStore(ds).runs()) == {cited}
    assert svc.prune_runs() == 0


def test_a_run_cited_only_by_a_trashed_image_label_survives_the_batch_prune(tmp_path):
    svc = _service(tmp_path)
    ds = tmp_path / "ds"
    person = next(a for a in _detect(svc, "b1") if a.class_id == "1")
    _accept(svc, "b1", "visible", person)
    svc.clear_suggestions()  # b1's run is now cited only by its accepted label
    cited = svc.annotations("b1", "visible")[0].provenance.suggestion.run
    _detect(svc, "b2")
    svc.clear_suggestions(["b2"])  # nothing cites b2's run any more
    assert len(SuggestionStore(ds).runs()) == 2
    assert _loader(ds).delete_entry("b1", {"reason": "blurry", "auto": False})  # trash b1

    report = _detect_batch(svc, ds)  # the runner prunes after its run (on b2 only: b1 is trashed)

    assert report.processed == 1
    assert set(SuggestionStore(ds).runs()) == {cited, report.runs[ds]}
    assert (ds / "labels" / "visible" / "b1.yaml").exists()


def test_clear_removes_both_channel_files(tmp_path):
    svc = _service(tmp_path)
    svc.add_manual("b1", "visible", "1", (0.5, 0.5, 0.1, 0.1), {})
    svc.add_manual("b1", "lwir", "1", (0.5, 0.5, 0.1, 0.1), {})
    assert _file(svc, "b1").exists() and _file(svc, "b1", "lwir").exists()

    svc.clear("b1")

    assert not _file(svc, "b1").exists()
    assert not _file(svc, "b1", "lwir").exists()
    assert svc.annotations("b1", "visible") == []


def test_label_summary_follows_label_writes(tmp_path):
    svc = _service(tmp_path)
    assert svc.summary()["total_annotations"] == 0

    svc.add_manual("b1", "visible", "1", (0.5, 0.5, 0.1, 0.1), {})
    person = next(a for a in _detect(svc, "b2") if a.class_id == "1")
    _accept(svc, "b2", "visible", person)

    summary = svc.summary()
    assert summary["total_annotations"] == 2
    assert summary["by_source"] == {"reviewed": 1, "manual": 1}


def test_collection_bases_route_to_the_child_dataset(tmp_path):
    svc = _service(tmp_path)
    col = tmp_path / "col"
    make_dataset(col / "a", ["000002"])
    make_dataset(col / "night" / "b", ["000001"])
    collection = Collection(col)
    assert collection.discover_children()
    svc.open(col, collection)

    svc.add_manual("night/b/000001", "lwir", "1", (0.5, 0.5, 0.1, 0.1), {})
    person = next(a for a in _detect(svc, "a/000002") if a.class_id == "1")
    _accept(svc, "a/000002", "visible", person)

    assert (col / "night" / "b" / "labels" / "lwir" / "000001.yaml").is_file()
    assert _on_disk(col / "a" / "labels" / "visible" / "000002.yaml") == [
        ("1", (0.5, 0.5, 0.1, 0.2), "reviewed", None)
    ]
    assert not (col / "labels").exists()
    assert svc.summary()["total_annotations"] == 2
