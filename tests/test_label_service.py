"""LabelService, the session-wide labels facade: id-addressed changes, provenance
stamps, persisted suggestions and their review, schema-driven display, routing and the
detector's life across datasets (fake detector, no model)."""
import os
from pathlib import Path

import pytest
import yaml

from backend.dataset_loader import DatasetLoader
from backend.services.collection import Collection
from backend.services.labels.detection.base import (
    ClassMapper, DetectionModel, DetectionResult, ModelInfo,
)
from backend.services.labels import suggestion_store
from backend.services.labels.bbox_transform import bbox_iou
from backend.services.labels.label_service import (
    LabelService, SuggestionNotFoundError, SuggestionNotPendingError, SuggestResult,
)
from backend.services.labels.label_storage import LabelStorage
from backend.services.labels.label_types import SuggestionStatus
from backend.services.labels.suggestion_store import SuggestionFileError, SuggestionStore
from common.provenance import ORIGIN_CLI, set_labeller
from config import APP_VERSION
from viewer_harness import make_dataset

SCHEMA = {
    "schema_version": "2.0.0",
    "universal_attrs": {
        "occlusion": {"type": "enum", "options": ["none", "partial", "heavy"]},
        "truncation": {"type": "bool"},
    },
    "classes": [
        {"id": 1, "name": "person",
         "attributes": {"role": {"type": "enum", "options": ["pedestrian", "cyclist"]}}},
        {"id": 2, "name": "car"},
    ],
}


class _FakeDetector(DetectionModel):
    """Returns fixed detections; records unload and schema reconfiguration."""

    def __init__(self, detections=(), key="fake"):
        self.detections = list(detections)
        self.unloaded = False
        self.key = key

    def detect(self, image, confidence_threshold=None):
        return list(self.detections)

    def get_model_info(self):
        return ModelInfo(name="fake", version="0", source="test", confidence_threshold=0.3,
                         key=self.key, revision="r1")

    @property
    def supported_class_ids(self):
        return [1, 2]

    @property
    def class_names(self):
        return {1: "person", 2: "car"}

    def unload(self):
        self.unloaded = True


class _FailingDetector(_FakeDetector):
    """Raises on every detection (an unreadable image, a model error)."""

    def detect(self, image, confidence_threshold=None):
        raise RuntimeError("boom")


class _SchemaDetector(_FakeDetector):
    """Schema-dependent detector (like Grounding DINO): prompts the schema classes."""

    def __init__(self, detections=()):
        super().__init__(detections)
        self.configured_with = []
        self.class_ids = []

    def configure_from_schema(self, config):
        self.configured_with.append(sorted(c.name for c in config.classes.values()))
        self.class_ids = sorted(c.id for c in config.classes.values())

    @property
    def supported_class_ids(self):
        return self.class_ids


PERSON = DetectionResult(class_id=1, class_name="person", bbox=(0.5, 0.5, 0.2, 0.4),
                         confidence=0.9, attributes={"role": "pedestrian"}, phrase="person")
CAR = DetectionResult(class_id=2, class_name="car", bbox=(0.2, 0.2, 0.1, 0.1), confidence=0.8)


def _write_schema(path: Path, schema=SCHEMA) -> Path:
    path.write_text(yaml.safe_dump(schema), encoding="utf-8")
    return path


def _loader(ds: Path) -> DatasetLoader:
    loader = DatasetLoader(str(ds))
    assert loader.load_dataset()
    return loader


def _service(tmp_path, detections=(PERSON,)) -> LabelService:
    svc = LabelService()
    svc.load_config(_write_schema(tmp_path / "labels.yaml"))
    ds = make_dataset(tmp_path / "ds", ["b1", "b2"])
    svc.open(ds, _loader(ds))
    svc.set_detector(_FakeDetector(detections), ClassMapper(model_to_schema={1: 1, 2: 2}))
    return svc


def _on_disk(ds: Path, base: str, channel: str = "visible"):
    path = LabelStorage(ds).label_path(channel, base)
    if not path.exists():
        return None
    return yaml.safe_load(path.read_text(encoding="utf-8"))["annotations"]


def _suggest(svc, base, channel="visible", **kwargs) -> SuggestResult:
    """Suggest on *base* under a run of its own, as the CLI would."""
    return svc.suggest_once(base, channel, origin=ORIGIN_CLI, **kwargs)


def _pending_classes(svc, base, channel="visible"):
    """Suggest on *base*; return the classes of its pending suggestions."""
    _suggest(svc, base, channel)
    return sorted(s.class_id for s in svc.pending(base, channel))


def _statuses(svc, base, channel="visible"):
    """(class_id, status, covers) of every suggestion of the image channel, as stored."""
    channel_suggestions = SuggestionStore(svc._root).load(base).channels.get(channel)
    return [(s.class_id, s.status, s.covers) for s in channel_suggestions.suggestions] if channel_suggestions else []


def _runs_of(svc, base, channel="visible"):
    """The ``run`` of every suggestion of the image channel, as stored (None: the current run's)."""
    return [s.run for s in SuggestionStore(svc._root).load(base).channels[channel].suggestions]


def test_accept_edited_replaces_the_attributes_and_records_an_edited_review(tmp_path):
    svc = _service(tmp_path)
    _suggest(svc, "b1")
    (suggestion,) = svc.pending("b1", "visible")
    assert suggestion.attributes == {"role": "pedestrian"}  # inferred by the detector

    label_id = svc.accept_edited("b1", "visible", suggestion.suggestion_id, class_id="1",
                                 bbox=(0.4, 0.4, 0.2, 0.2), attributes={"role": "cyclist", "occlusion": "partial"})

    (stored,) = _on_disk(tmp_path / "ds", "b1")
    assert stored["id"] == label_id and stored["source"] == "reviewed"
    assert stored["bbox"] == [0.4, 0.4, 0.2, 0.2]
    assert stored["attributes"] == {"role": "cyclist", "occlusion": "partial"}  # replaced, not merged
    assert "suggested_attrs" not in stored  # the person changed the suggested key
    assert stored["provenance"]["suggestion"]["review"] == "edited"
    assert stored["provenance"]["suggestion"]["score"] == pytest.approx(0.9)
    assert _statuses(svc, "b1") == [("1", SuggestionStatus.EDITED, None)]
    assert svc.pending("b1", "visible") == []


def test_edit_keeps_the_suggested_mark_of_keys_it_did_not_change(tmp_path):
    svc = _service(tmp_path)
    _suggest(svc, "b1")
    label_id = svc.accept("b1", "visible", svc.pending("b1", "visible")[0].suggestion_id)

    assert svc.edit("b1", "visible", label_id, attributes={"role": "pedestrian"},
                    bbox=(0.4, 0.4, 0.2, 0.2))

    (stored,) = _on_disk(tmp_path / "ds", "b1")
    assert stored["suggested_attrs"] == ["role"]
    assert stored["bbox"] == [0.4, 0.4, 0.2, 0.2]


def test_edit_of_an_unknown_id_returns_false_and_touches_nothing(tmp_path):
    svc = _service(tmp_path)
    ann_id = svc.add_manual("b1", "visible", "1", (0.5, 0.5, 0.2, 0.2), {})
    path = LabelStorage(tmp_path / "ds").label_path("visible", "b1")
    before = path.read_bytes()

    # Regression: an unknown id must NOT fall back to a positional edit.
    assert svc.edit("b1", "visible", ann_id + 999, class_id="2") is False
    assert svc.annotations("b1", "visible")[0].class_id == "1"
    assert path.read_bytes() == before


def test_add_manual_checks_the_attributes_against_the_schema(tmp_path):
    svc = _service(tmp_path)

    with pytest.raises(ValueError):
        svc.add_manual("b1", "visible", "1", (0.5, 0.5, 0.2, 0.2), {"role": "astronaut"})

    assert svc.annotations("b1", "visible") == []
    assert _on_disk(tmp_path / "ds", "b1") is None


def test_invalid_attribute_value_raises_and_changes_nothing(tmp_path):
    svc = _service(tmp_path)
    ann_id = svc.add_manual("b1", "visible", "1", (0.5, 0.5, 0.2, 0.2), {"role": "pedestrian"})
    before = _on_disk(tmp_path / "ds", "b1")

    with pytest.raises(ValueError):
        svc.edit("b1", "visible", ann_id, attributes={"role": "astronaut"})
    with pytest.raises(ValueError):
        svc.edit("b1", "visible", ann_id, attributes={"truncation": "yes"})

    assert _on_disk(tmp_path / "ds", "b1") == before
    assert svc.annotations("b1", "visible")[0].attributes == {"role": "pedestrian"}


def test_labels_and_suggestions_are_addressed_by_their_own_ids(tmp_path):
    svc = _service(tmp_path, detections=(PERSON, CAR))
    first = svc.add_manual("b1", "visible", "2", (0.8, 0.8, 0.1, 0.1), {})
    _suggest(svc, "b1")
    person, car = sorted(svc.pending("b1", "visible"), key=lambda s: s.class_id)

    label_id = svc.accept("b1", "visible", person.suggestion_id)
    assert label_id == first + 1  # a new label id, whatever the suggestion's id
    with pytest.raises(ValueError):
        svc.accept("b1", "visible", person.suggestion_id)  # already accepted
    with pytest.raises(KeyError):
        svc.accept("b1", "visible", 999)
    assert svc.delete("b1", "visible", first)
    assert not svc.delete("b1", "visible", first)  # gone: the id is never reused

    assert [(a["class_id"], a["source"]) for a in _on_disk(tmp_path / "ds", "b1")] == [("1", "reviewed")]
    assert [s.suggestion_id for s in svc.pending("b1", "visible")] == [car.suggestion_id]
    assert svc.accept_all("b1", "visible") == 1
    assert sorted(a["class_id"] for a in _on_disk(tmp_path / "ds", "b1")) == ["1", "2"]
    assert svc.pending("b1", "visible") == []


def test_clear_persists_and_leaves_pending_suggestions(tmp_path):
    svc = _service(tmp_path)
    svc.add_manual("b1", "visible", "2", (0.2, 0.2, 0.1, 0.1), {})
    svc.add_manual("b1", "lwir", "1", (0.5, 0.5, 0.2, 0.2), {})
    _suggest(svc, "b1")

    assert svc.clear("b1") == 2  # labels only: suggestions are not labels

    assert _on_disk(tmp_path / "ds", "b1") is None
    assert _on_disk(tmp_path / "ds", "b1", "lwir") is None
    reopened = LabelService()
    reopened.open(tmp_path / "ds", _loader(tmp_path / "ds"))
    assert reopened.annotations("b1", "visible") == []
    assert reopened.annotations("b1", "lwir") == []
    assert [s.class_id for s in reopened.pending("b1", "visible")] == ["1"]


def test_items_at_tests_the_box_the_user_sees(tmp_path):
    svc = _service(tmp_path)
    left = svc.add_manual("b1", "visible", "1", (0.2, 0.5, 0.2, 0.2), {})
    right = svc.add_manual("b1", "visible", "2", (0.6, 0.5, 0.2, 0.2), {})

    def shift(box):  # the displayed (aligned) frame is shifted 0.4 to the right
        return (box[0] + 0.4, *box[1:])

    assert [r.item_id for r in svc.items_at("b1", "visible", 0.6, 0.5)] == [right]
    assert [r.item_id for r in svc.items_at("b1", "visible", 0.6, 0.5, to_display=shift)] == [left]
    hidden = svc.items_at("b1", "visible", 0.2, 0.5, to_display=lambda box: None)
    assert hidden == []  # boxes not shown in the displayed frame are never hit


def test_items_at_lists_labels_and_suggestions_smallest_first(tmp_path):
    svc = _service(tmp_path)  # PERSON suggestion at (0.5, 0.5, 0.2, 0.4)
    big = svc.add_manual("b1", "visible", "2", (0.5, 0.5, 0.8, 0.8), {})
    small = svc.add_manual("b1", "visible", "2", (0.5, 0.5, 0.1, 0.1), {})
    _suggest(svc, "b1")
    (suggestion,) = svc.pending("b1", "visible")

    hits = svc.items_at("b1", "visible", 0.5, 0.5)
    assert [(r.kind, r.item_id) for r in hits] == [
        ("label", small), ("suggestion", suggestion.suggestion_id), ("label", big)]
    assert hits[1].item == suggestion
    assert [r.item_id for r in svc.items_at("b1", "visible", 0.5, 0.85)] == [big]
    assert svc.items_at("b1", "visible", 0.95, 0.95) == []


def test_load_config_reconfigures_a_schema_dependent_detector(tmp_path):
    svc = _service(tmp_path)
    detector = _SchemaDetector([DetectionResult(class_id=3, class_name="bike",
                                                bbox=(0.5, 0.5, 0.2, 0.2), confidence=0.9)])
    detector.configure_from_schema(svc.config)
    svc.set_detector(detector, ClassMapper(model_to_schema={1: 1, 2: 2}))
    assert _pending_classes(svc, "b1") == []  # class 3 is not in the schema yet

    schema = dict(SCHEMA, classes=SCHEMA["classes"] + [{"id": 3, "name": "bicycle"}])
    svc.load_config(_write_schema(tmp_path / "labels_v2.yaml", schema))

    assert detector.configured_with[-1] == ["bicycle", "car", "person"]
    assert _pending_classes(svc, "b2") == ["3"]


def test_load_config_reconfigures_the_schema_dependent_sub_model_of_an_ensemble(tmp_path):
    from backend.services.labels.detection.ensemble_detector import EnsembleDetector
    svc = _service(tmp_path)
    gdino = _SchemaDetector([
        DetectionResult(class_id=3, class_name="bike", bbox=(0.3, 0.3, 0.2, 0.2), confidence=0.9),
        DetectionResult(class_id=2, class_name="car", bbox=(0.7, 0.7, 0.2, 0.2), confidence=0.9),
    ])
    gdino.configure_from_schema(svc.config)
    ensemble = EnsembleDetector([(gdino, ClassMapper.identity(gdino.supported_class_ids))], key="ensemble")
    svc.set_detector(ensemble, ClassMapper.identity(ensemble.supported_class_ids))
    assert _pending_classes(svc, "b1") == ["2"]

    # The new schema adds bicycle and drops car
    schema = dict(SCHEMA, classes=[SCHEMA["classes"][0], {"id": 3, "name": "bicycle"}])
    svc.load_config(_write_schema(tmp_path / "labels_v2.yaml", schema))

    assert gdino.configured_with[-1] == ["bicycle", "person"]
    assert ensemble.supported_class_ids == [1, 3]
    assert _pending_classes(svc, "b2") == ["3"]


def test_load_config_rejects_a_shared_phrase_and_keeps_the_gdino_prompts(tmp_path):
    """A schema that gives one phrase to two classes is rejected before anything changes."""
    from backend.services.labels.detection.grounding_dino import GroundingDinoDetector
    svc = _service(tmp_path)
    gdino = GroundingDinoDetector()  # prompts only: the model is never loaded
    gdino.configure_from_schema(svc.config)
    svc.set_detector(gdino, ClassMapper.identity(gdino.supported_class_ids))
    previous, prompts, mapper = svc.config, gdino.class_names, svc._class_mapper

    schema = dict(SCHEMA, classes=SCHEMA["classes"] + [{"id": 3, "name": "rider", "prompt": ["car"]}])
    with pytest.raises(ValueError, match="'car' is used by classes 2 \\(car\\) and 3 \\(rider\\)"):
        svc.load_config(_write_schema(tmp_path / "labels_v2.yaml", schema))

    assert svc.config is previous
    assert gdino.class_names == prompts
    assert svc._class_mapper is mapper


def test_load_config_keeps_the_previous_schema_when_the_detector_rejects_the_new_one(tmp_path):
    class _RejectingDetector(_SchemaDetector):
        def configure_from_schema(self, config):
            if "bicycle" in (c.name for c in config.classes.values()):
                raise ValueError("phrase 'bike' is used twice")
            super().configure_from_schema(config)

    svc = _service(tmp_path)
    detector = _RejectingDetector([PERSON])
    detector.configure_from_schema(svc.config)
    svc.set_detector(detector, ClassMapper.identity(detector.supported_class_ids))
    previous, mapper = svc.config, svc._class_mapper

    schema = dict(SCHEMA, classes=SCHEMA["classes"] + [{"id": 3, "name": "bicycle"}])
    with pytest.raises(ValueError, match="bike"):
        svc.load_config(_write_schema(tmp_path / "labels_v2.yaml", schema))

    assert svc.config is previous
    assert svc._class_mapper is mapper
    assert _pending_classes(svc, "b1") == ["1"]  # still works


def test_open_on_another_dataset_keeps_the_detector_and_the_schema(tmp_path):
    svc = _service(tmp_path)
    other = make_dataset(tmp_path / "other", ["x1"])

    svc.open(other, _loader(other))

    assert svc.has_detector and svc.is_ready
    assert _pending_classes(svc, "x1") == ["1"]
    assert svc.annotations("b1", "visible") == []  # b1 belongs to the first dataset
    svc.close()
    assert svc.has_detector and not svc.is_ready
    with pytest.raises(RuntimeError):
        svc.annotations("x1", "visible")


def test_set_detector_unloads_the_previous_one(tmp_path):
    svc = _service(tmp_path)
    first = _FakeDetector()
    svc.set_detector(first)
    svc.set_detector(first)  # the same detector again stays loaded
    assert not first.unloaded

    svc.set_detector(_FakeDetector())

    assert first.unloaded


def test_nested_collection_child_gets_the_labels(tmp_path):
    svc = _service(tmp_path)
    col = tmp_path / "col"
    make_dataset(col / "a" / "b", ["seq1/b1"])
    make_dataset(col / "c", ["c1"])
    collection = Collection(col)
    assert collection.discover_children()
    svc.open(col, collection)

    svc.add_manual("a/b/seq1/b1", "lwir", "1", (0.5, 0.5, 0.2, 0.2), {})
    svc.suggest_once("c/c1", "visible", origin=ORIGIN_CLI)
    (suggestion,) = svc.pending("c/c1", "visible")
    svc.accept("c/c1", "visible", suggestion.suggestion_id)

    (nested,) = _on_disk(col / "a" / "b", "seq1/b1", "lwir")
    assert nested["source"] == "manual"
    stored = yaml.safe_load(LabelStorage(col / "c").label_path("visible", "c1").read_text())
    assert stored["image_file"] == "visible/c1.png"  # named by the child's loader
    assert not (col / "labels").exists()
    # The run is registered only in the child that got suggestions, finished there
    (child_run,) = SuggestionStore(col / "c").runs().values()
    assert child_run.finished is not None and child_run.images == 1
    assert stored["annotations"][0]["provenance"]["suggestion"]["run"] == child_run.run_id
    assert SuggestionStore(col / "a" / "b").runs() == {}
    assert svc.summary()["total_annotations"] == 2
    with pytest.raises(KeyError):
        svc.add_manual("zz/b1", "visible", "1", (0.5, 0.5, 0.2, 0.2), {})


def test_fill_attributes_fills_only_empty_values_in_one_write(tmp_path, monkeypatch):
    svc = _service(tmp_path)
    keep = svc.add_manual("b1", "visible", "1", (0.2, 0.2, 0.1, 0.1), {"role": "cyclist"})
    empty = svc.add_manual("b1", "visible", "1", (0.6, 0.6, 0.1, 0.1), {})
    writes = []
    original = LabelStorage.write
    monkeypatch.setattr(LabelStorage, "write",
                        lambda self, *args: writes.append(args[:2]) or original(self, *args))

    filled = svc.fill_attributes("b1", "visible", {keep: {"role": "pedestrian"}, empty: {"role": "pedestrian"}},
                                 {keep: {"role": {"value": "pedestrian", "from": "b0"}}})

    assert filled == 2
    assert writes == [("visible", "b1")]
    by_id = {a.annotation_id: a for a in svc.annotations("b1", "visible")}
    assert by_id[keep].attributes == {"role": "cyclist"} and by_id[keep].suggested_attrs == []
    assert by_id[keep].attr_conflicts == {"role": {"value": "pedestrian", "from": "b0"}}
    assert by_id[empty].attributes == {"role": "pedestrian"} and by_id[empty].suggested_attrs == ["role"]
    assert {a.provenance.modified["origin"] for a in by_id.values()} == {"propagation"}


def test_describe_shows_the_schema_attributes_and_the_score_of_a_suggestion(tmp_path):
    svc = _service(tmp_path)
    _suggest(svc, "b1")
    (suggestion,) = svc.pending("b1", "visible")
    suggestion.attributes.update({"occlusion": "partial", "extra": "x"})

    assert svc.describe(suggestion) == "1: person (pedestrian) 90%"
    assert svc.describe(suggestion, short=True) == "1: person"
    (box,) = svc.overlay_boxes("b1", "visible")
    assert box.display == "1: person (pedestrian) 90%" and box.is_auto
    label_id = svc.accept("b1", "visible", suggestion.suggestion_id)
    (label,) = svc.annotations("b1", "visible")
    assert label.annotation_id == label_id
    assert svc.describe(label) == "1: person (pedestrian)"  # a label shows no score


# --- Persisted suggestions, review and provenance -------------------------------------

def _label_file(tmp_path, base="b1", channel="visible") -> Path:
    return LabelStorage(tmp_path / "ds").label_path(channel, base)


def test_suggest_writes_only_the_suggestion_file_never_a_label_file(tmp_path):
    svc = _service(tmp_path)
    svc.add_manual("b1", "visible", "2", (0.8, 0.8, 0.1, 0.1), {})
    before = os.stat(_label_file(tmp_path))

    assert _suggest(svc, "b1") == SuggestResult(pending=1, covered=0, rejected=0)
    assert _suggest(svc, "b2") == SuggestResult(pending=1, covered=0, rejected=0)

    after = os.stat(_label_file(tmp_path))
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert not _label_file(tmp_path, "b2").exists()
    assert [p.name for p in (tmp_path / "ds" / "labels" / "visible").iterdir()] == ["b1.yaml"]
    assert (tmp_path / "ds" / "labels" / "suggestions" / "b2.yaml").is_file()
    assert [(a["class_id"], a["source"]) for a in _on_disk(tmp_path / "ds", "b1")] == [("2", "manual")]


def test_suggesting_again_over_an_accepted_box_covers_it_without_a_duplicate(tmp_path):
    svc = _service(tmp_path)
    _suggest(svc, "b1")
    label_id = svc.accept("b1", "visible", svc.pending("b1", "visible")[0].suggestion_id)

    assert _suggest(svc, "b1") == SuggestResult(pending=0, covered=1, rejected=0)

    assert svc.pending("b1", "visible") == []
    assert _statuses(svc, "b1") == [("1", SuggestionStatus.COVERED, {"label_id": label_id, "iou": 1.0})]
    assert len(svc.annotations("b1", "visible")) == 1


def test_a_label_of_another_class_does_not_cover_a_suggestion(tmp_path):
    """A bicycle suggestion is not hidden by its rider's person label (same box)."""
    svc = _service(tmp_path)
    svc.add_manual("b1", "visible", "2", PERSON.bbox, {})

    assert _suggest(svc, "b1") == SuggestResult(pending=1, covered=0, rejected=0)

    # A person label covers it, and deleting that label makes it pending again
    person = svc.add_manual("b1", "visible", "1", (0.5, 0.5, 0.2, 0.3), {})
    assert _statuses(svc, "b1") == [("1", SuggestionStatus.COVERED, {"label_id": person, "iou": 0.75})]
    svc.delete("b1", "visible", person)
    assert _statuses(svc, "b1") == [("1", SuggestionStatus.PENDING, None)]


def test_a_rejected_box_stays_rejected_on_the_next_run_unless_forgotten(tmp_path):
    svc = _service(tmp_path, detections=(PERSON, CAR))
    _suggest(svc, "b1")
    car = next(s for s in svc.pending("b1", "visible") if s.class_id == "2")
    assert svc.reject("b1", "visible", car.suggestion_id)
    assert not svc.reject("b1", "visible", car.suggestion_id)  # no longer unreviewed

    assert _suggest(svc, "b1") == SuggestResult(pending=1, covered=0, rejected=1)
    assert [s.class_id for s in svc.pending("b1", "visible")] == ["1"]
    assert sorted((c, s) for c, s, _ in _statuses(svc, "b1")) == [
        ("1", SuggestionStatus.PENDING), ("2", SuggestionStatus.REJECTED)]  # no rejection piles up

    assert _suggest(svc, "b1", forget_rejected=True) == SuggestResult(pending=2, covered=0, rejected=0)
    assert sorted(s.class_id for s in svc.pending("b1", "visible")) == ["1", "2"]


def test_a_box_saved_with_another_class_is_not_proposed_again_with_the_suggested_one(tmp_path):
    """What a person reviewed does not come back: a car saved as a person stays covered by
    that label in every later run and after other label changes, until the label is deleted."""
    svc = _service(tmp_path, detections=(CAR,))
    _suggest(svc, "b1")
    [car] = svc.pending("b1", "visible")
    label_id = svc.accept_edited("b1", "visible", car.suggestion_id, class_id="1", bbox=car.bbox, attributes={})
    covered = ("2", SuggestionStatus.COVERED, {"label_id": label_id, "iou": 1.0})

    for _ in range(2):  # the second run must still know the first review
        assert _suggest(svc, "b1") == SuggestResult(pending=0, covered=1, rejected=0)
        assert svc.pending("b1", "visible") == []
        assert _statuses(svc, "b1") == [("2", SuggestionStatus.EDITED, None), covered]

    svc.add_manual("b1", "visible", "2", (0.8, 0.8, 0.1, 0.1), {})  # resyncs the coverage
    assert _statuses(svc, "b1")[1] == covered

    # Deleting the label rejects the reviewed car, and the next run keeps it rejected
    assert svc.delete("b1", "visible", label_id)
    assert _suggest(svc, "b1") == SuggestResult(pending=0, covered=0, rejected=1)


def test_a_box_saved_with_another_class_is_not_proposed_again_after_clearing(tmp_path):
    """"Clear suggestions…" keeps the reclassified suggestions as suggest does, so the next
    run still finds the box covered."""
    svc = _service(tmp_path, detections=(CAR,))
    _suggest(svc, "b1")
    [car] = svc.pending("b1", "visible")
    label_id = svc.accept_edited("b1", "visible", car.suggestion_id, class_id="1", bbox=car.bbox, attributes={})

    assert svc.clear_suggestions(["b1"]) == 0
    assert _statuses(svc, "b1") == [("2", SuggestionStatus.EDITED, None)]
    assert not svc.has_suggestions("b1", "visible")

    assert _suggest(svc, "b1") == SuggestResult(pending=0, covered=1, rejected=0)
    assert _statuses(svc, "b1")[-1] == ("2", SuggestionStatus.COVERED, {"label_id": label_id, "iou": 1.0})
    # Deleting the label still rejects the reviewed car
    assert svc.delete("b1", "visible", label_id)
    assert svc.pending("b1", "visible") == []


def test_clearing_and_forgetting_forgets_the_reclassified_suggestions_too(tmp_path):
    """The forget option forgets everything reviewed: the rejections and the boxes saved with
    another class, so the next run proposes that car again (the label stays)."""
    svc = _service(tmp_path, detections=(CAR,))
    _suggest(svc, "b1")
    [car] = svc.pending("b1", "visible")
    label_id = svc.accept_edited("b1", "visible", car.suggestion_id, class_id="1", bbox=car.bbox, attributes={})

    assert svc.clear_suggestions(["b1"], forget_rejected=True) == 1
    assert _statuses(svc, "b1") == []
    assert [a.annotation_id for a in svc.annotations("b1", "visible")] == [label_id]

    assert _suggest(svc, "b1") == SuggestResult(pending=1, covered=0, rejected=0)


def test_a_run_that_forgets_forgets_the_reclassified_suggestions_too(tmp_path):
    """suggest(forget_rejected=True) carries nothing over: neither the rejections nor the
    boxes saved with another class filter what it finds."""
    svc = _service(tmp_path, detections=(PERSON, CAR))
    _suggest(svc, "b1")
    person = next(s for s in svc.pending("b1", "visible") if s.class_id == "1")
    car = next(s for s in svc.pending("b1", "visible") if s.class_id == "2")
    svc.reject("b1", "visible", person.suggestion_id)
    svc.accept_edited("b1", "visible", car.suggestion_id, class_id="1", bbox=car.bbox, attributes={})

    assert _suggest(svc, "b1") == SuggestResult(pending=0, covered=1, rejected=1)
    assert _suggest(svc, "b1", forget_rejected=True) == SuggestResult(pending=2, covered=0, rejected=0)
    assert all(run is None for run in _runs_of(svc, "b1"))  # nothing carried over


def test_clearing_drops_the_suggestions_accepted_with_their_class(tmp_path):
    svc = _service(tmp_path, detections=(CAR,))
    _suggest(svc, "b1")
    svc.accept("b1", "visible", svc.pending("b1", "visible")[0].suggestion_id)

    assert svc.clear_suggestions(["b1"]) == 1
    assert _statuses(svc, "b1") == []


def test_deleting_a_reclassified_label_rejects_its_covered_duplicate_at_once(tmp_path):
    """The box just rejected is not proposed again until the next run: its covered
    detection of the same class is rejected with it (as suggest would)."""
    svc = _service(tmp_path, detections=(CAR,))
    _suggest(svc, "b1")
    [car] = svc.pending("b1", "visible")
    label_id = svc.accept_edited("b1", "visible", car.suggestion_id, class_id="1", bbox=car.bbox, attributes={})
    _suggest(svc, "b1")  # a covered duplicate of the reviewed car

    assert svc.delete("b1", "visible", label_id)

    assert svc.pending("b1", "visible") == []
    assert [(c, s) for c, s, _ in _statuses(svc, "b1")] == [
        ("2", SuggestionStatus.REJECTED), ("2", SuggestionStatus.REJECTED)]
    assert _suggest(svc, "b1") == SuggestResult(pending=0, covered=0, rejected=1)


def test_a_label_reclassified_after_accepting_covers_the_suggested_class(tmp_path):
    svc = _service(tmp_path, detections=(CAR,))
    _suggest(svc, "b1")
    label_id = svc.accept("b1", "visible", svc.pending("b1", "visible")[0].suggestion_id)
    assert svc.edit("b1", "visible", label_id, class_id="1")

    assert _suggest(svc, "b1") == SuggestResult(pending=0, covered=1, rejected=0)
    assert _statuses(svc, "b1")[-1] == ("2", SuggestionStatus.COVERED, {"label_id": label_id, "iou": 1.0})


def test_covers_records_the_iou_with_the_reclassified_label_it_cites(tmp_path):
    """A detection matching a reclassified suggestion cites that suggestion's label, with the
    IoU of the detection and the label's box, even when the person moved the box."""
    svc = _service(tmp_path, detections=(CAR,))
    _suggest(svc, "b1")
    [car] = svc.pending("b1", "visible")
    moved = (0.22, 0.2, 0.1, 0.1)  # the label no longer has the suggested box
    label_id = svc.accept_edited("b1", "visible", car.suggestion_id, class_id="1", bbox=moved, attributes={})

    assert _suggest(svc, "b1") == SuggestResult(pending=0, covered=1, rejected=0)
    covers = _statuses(svc, "b1")[-1][2]
    assert covers["label_id"] == label_id
    assert covers["iou"] == pytest.approx(bbox_iou(moved, CAR.bbox), abs=1e-4)
    assert covers["iou"] < 1.0


def test_a_box_moved_away_from_a_reclassified_one_is_proposed(tmp_path):
    """The reclassified box covers only the detections that match it (IoU >= 0.7)."""
    svc = _service(tmp_path, detections=(CAR,))
    _suggest(svc, "b1")
    [car] = svc.pending("b1", "visible")
    svc.accept_edited("b1", "visible", car.suggestion_id, class_id="1", bbox=car.bbox, attributes={})
    svc._detector.detections = [
        DetectionResult(class_id=2, class_name="car", bbox=(0.24, 0.2, 0.1, 0.1), confidence=0.8)]

    assert _suggest(svc, "b1") == SuggestResult(pending=1, covered=0, rejected=0)


def test_accept_records_the_suggestion_and_the_run_in_the_label(tmp_path):
    svc = _service(tmp_path)
    set_labeller("ana")
    try:
        _suggest(svc, "b1")
        suggestion = svc.pending("b1", "visible")[0]
        label_id = svc.accept("b1", "visible", suggestion.suggestion_id)
    finally:
        set_labeller(None)

    (run,) = SuggestionStore(tmp_path / "ds").runs().values()
    (stored,) = _on_disk(tmp_path / "ds", "b1")
    assert stored["id"] == label_id and stored["source"] == "reviewed"
    assert stored["attributes"] == {"role": "pedestrian"} and stored["suggested_attrs"] == ["role"]
    created = stored["provenance"]["created"]
    assert (created["origin"], created["by"], created["app_version"]) == ("detector", "ana", APP_VERSION)
    origin = stored["provenance"]["suggestion"]
    assert origin["run"] == run.run_id and origin["review"] == "accepted"
    assert origin["score"] == pytest.approx(0.9) and origin["phrase"] == "person"
    assert (origin["model"], origin["model_revision"]) == ("fake", "r1")
    assert origin["generated"] == {"at": run.started, "app_version": run.app_version}
    assert origin["config"] == {"file": "labels.yaml", "schema_version": "2.0.0", "sha256": svc.config.sha256}
    assert run.by == "ana" and run.origin == "cli" and run.finished is not None
    assert _statuses(svc, "b1") == [("1", SuggestionStatus.ACCEPTED, None)]


def test_a_suggestion_whose_run_is_not_in_the_registry_is_reported_and_not_accepted(tmp_path):
    svc = _service(tmp_path)
    _suggest(svc, "b1")
    suggestion_id = svc.pending("b1", "visible")[0].suggestion_id
    registry = SuggestionStore(tmp_path / "ds")._runs_path
    registry.unlink()  # e.g. a suggestion file copied from another dataset

    for review in (lambda: svc.accept("b1", "visible", suggestion_id),
                   lambda: svc.accept_all("b1", "visible"),
                   lambda: svc.review_annotation("b1", "visible", suggestion_id)):
        with pytest.raises(SuggestionFileError, match="run registry") as raised:
            review()
        assert raised.value.path == SuggestionStore(tmp_path / "ds").path_for("b1")

    assert _on_disk(tmp_path / "ds", "b1") is None
    assert [s.status for s in svc.pending("b1", "visible")] == [SuggestionStatus.PENDING]


def test_a_label_deleted_while_the_suggestion_file_cannot_be_written_stays_deleted(tmp_path, monkeypatch):
    svc = _service(tmp_path)
    _suggest(svc, "b1")
    label_id = svc.accept("b1", "visible", svc.pending("b1", "visible")[0].suggestion_id)

    def _unwritable(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(SuggestionStore, "update", _unwritable)
    assert svc.delete("b1", "visible", label_id)  # not reported as a label write failure

    assert _on_disk(tmp_path / "ds", "b1") is None
    assert [s for _, s, _ in _statuses(svc, "b1")] == [SuggestionStatus.ACCEPTED]  # left as it was


def test_has_suggestions_counts_reviewed_ones_too(tmp_path):
    svc = _service(tmp_path)
    assert not svc.has_suggestions("b1", "visible")
    _suggest(svc, "b1")
    svc.reject("b1", "visible", svc.pending("b1", "visible")[0].suggestion_id)

    assert svc.pending("b1", "visible") == []
    assert svc.has_suggestions("b1", "visible")


def test_a_cleared_image_has_no_suggestions_and_its_rejections_still_filter_the_next_run(tmp_path):
    svc = _service(tmp_path, detections=(PERSON, CAR))
    _suggest(svc, "b1")
    car = next(s for s in svc.pending("b1", "visible") if s.class_id == "2")
    svc.reject("b1", "visible", car.suggestion_id)

    svc.clear_suggestions(["b1"])  # the rejection is kept

    assert [s for _, s, _ in _statuses(svc, "b1")] == [SuggestionStatus.REJECTED]
    assert not svc.has_suggestions("b1", "visible")  # detected again by scope missing / auto mode
    assert not svc.is_outdated("b1", "visible")
    assert svc.prune_runs() == 0  # the kept rejection still cites its run
    assert _suggest(svc, "b1") == SuggestResult(pending=1, covered=0, rejected=1)
    assert svc.has_suggestions("b1", "visible")


def _rewritten_before_the_write(monkeypatch, ds: Path, change):
    """The next suggestion file write of the service first lets another writer (a background
    run) apply *change* to that image file: after the service read it, before it writes."""
    real_update = SuggestionStore.update
    raced = []

    def racing_update(self, base, fn):
        if not raced:
            raced.append(base)
            real_update(SuggestionStore(ds), base, change)
        return real_update(self, base, fn)

    monkeypatch.setattr(SuggestionStore, "update", racing_update)


def _drop_visible(image):
    image.channels.pop("visible")  # the run found nothing on the image this time


def _replace_run(image):
    image.channels["visible"].run = "a-later-run"  # same ids, another run's suggestions


def _reject_all(image):
    for suggestion in image.channels["visible"].suggestions:
        suggestion.status = SuggestionStatus.REJECTED


@pytest.mark.parametrize("change, error", [
    (_drop_visible, SuggestionNotFoundError),
    (_replace_run, SuggestionNotFoundError),
    (_reject_all, SuggestionNotPendingError),
])
def test_accepting_a_suggestion_a_run_rewrote_after_it_was_read_writes_no_label(
        tmp_path, monkeypatch, change, error):
    svc = _service(tmp_path)
    _suggest(svc, "b1")
    [suggestion] = svc.pending("b1", "visible")
    _rewritten_before_the_write(monkeypatch, tmp_path / "ds", change)

    with pytest.raises(error):
        svc.accept("b1", "visible", suggestion.suggestion_id)

    assert svc.annotations("b1", "visible") == [] and _on_disk(tmp_path / "ds", "b1") is None


@pytest.mark.parametrize("change", [_drop_visible, _reject_all])
def test_rejecting_a_suggestion_a_run_rewrote_after_it_was_read_returns_false(tmp_path, monkeypatch, change):
    svc = _service(tmp_path)
    _suggest(svc, "b1")
    [suggestion] = svc.pending("b1", "visible")
    _rewritten_before_the_write(monkeypatch, tmp_path / "ds", change)

    assert svc.reject("b1", "visible", suggestion.suggestion_id) is False


def test_a_label_whose_suggestion_cannot_be_marked_is_removed_again(tmp_path, monkeypatch):
    svc = _service(tmp_path)
    _suggest(svc, "b1")
    [suggestion] = svc.pending("b1", "visible")

    def _unwritable(path, data):
        raise OSError(f"Cannot write {path}")

    monkeypatch.setattr(suggestion_store, "_write_mapping", _unwritable)
    with pytest.raises(OSError):
        svc.accept("b1", "visible", suggestion.suggestion_id)

    assert svc.annotations("b1", "visible") == []  # no label beside a still pending suggestion
    assert [s for _, s, _ in _statuses(svc, "b1")] == [SuggestionStatus.PENDING]


def test_a_failed_undo_of_the_label_keeps_the_suggestion_write_error(tmp_path, monkeypatch):
    svc = _service(tmp_path)
    _suggest(svc, "b1")
    [suggestion] = svc.pending("b1", "visible")

    def _unwritable(path, data):
        raise OSError(f"Cannot write {path}")

    def _unremovable(*_args, **_kwargs):
        raise OSError("disk gone")

    monkeypatch.setattr(suggestion_store, "_write_mapping", _unwritable)
    monkeypatch.setattr(LabelStorage, "remove", _unremovable)
    with pytest.raises(OSError, match="Cannot write"):
        svc.accept("b1", "visible", suggestion.suggestion_id)


def test_deleting_a_label_accepted_from_a_suggestion_rejects_it(tmp_path):
    near = DetectionResult(class_id=1, class_name="person", bbox=(0.52, 0.5, 0.2, 0.4), confidence=0.8)
    svc = _service(tmp_path, detections=(PERSON, near))
    _suggest(svc, "b1")
    first, second = svc.pending("b1", "visible")
    label_id = svc.accept("b1", "visible", first.suggestion_id)
    # The other box of the same person is now covered by the accepted label
    assert [s.status for s in svc.pending("b1", "visible", include_covered=True)] == [SuggestionStatus.COVERED]

    assert svc.delete("b1", "visible", label_id)

    assert [(c, s) for c, s, _ in _statuses(svc, "b1")] == [
        ("1", SuggestionStatus.REJECTED), ("1", SuggestionStatus.PENDING)]
    assert [s.suggestion_id for s in svc.pending("b1", "visible")] == [second.suggestion_id]


def test_every_label_change_is_stamped(tmp_path):
    svc = _service(tmp_path)
    ann_id = svc.add_manual("b1", "visible", "1", (0.5, 0.5, 0.2, 0.2), {})
    (created,) = svc.annotations("b1", "visible")
    assert created.provenance.created["origin"] == "manual" and created.provenance.modified is None

    svc.edit("b1", "visible", ann_id, attributes={"role": "cyclist"})

    (edited,) = svc.annotations("b1", "visible")
    assert edited.provenance.created == created.provenance.created
    assert edited.provenance.modified["origin"] == "manual"
    assert edited.provenance.modified["app_version"] == APP_VERSION
    header = yaml.safe_load(_label_file(tmp_path).read_text(encoding="utf-8"))
    assert (header["app_version"], header["schema_version"]) == (APP_VERSION, "2.0.0")
    assert header["last_updated"]


def test_is_outdated_after_the_schema_or_the_model_changes(tmp_path):
    svc = _service(tmp_path)
    _suggest(svc, "b1")
    assert not svc.is_outdated("b1", "visible")
    assert not svc.is_outdated("b2", "visible")  # nothing suggested: missing, not outdated

    schema = dict(SCHEMA, classes=SCHEMA["classes"] + [{"id": 3, "name": "bicycle"}])
    svc.load_config(_write_schema(tmp_path / "labels_v2.yaml", schema))
    assert svc.is_outdated("b1", "visible")

    _suggest(svc, "b1")
    assert not svc.is_outdated("b1", "visible")
    svc.set_detector(_FakeDetector([PERSON], key="other"), ClassMapper(model_to_schema={1: 1, 2: 2}))
    assert svc.is_outdated("b1", "visible")


def test_suggest_once_records_a_run_of_its_own(tmp_path):
    svc = _service(tmp_path)

    assert svc.suggest_once("b1", "visible", origin=ORIGIN_CLI) == SuggestResult(pending=1, covered=0, rejected=0)
    (run,) = SuggestionStore(tmp_path / "ds").runs().values()
    assert (run.origin, run.channel, run.scope) == (ORIGIN_CLI, "visible", "all")
    assert run.finished is not None and (run.images, run.errors, run.cancelled) == (1, 0, False)
    assert svc.pending("b1", "visible")[0].run is None  # the suggestion belongs to that run


def test_suggest_once_ends_its_run_with_an_error_when_detection_fails(tmp_path):
    svc = _service(tmp_path)
    svc.suggest_once("b1", "visible", origin=ORIGIN_CLI)
    svc.set_detector(_FailingDetector(), ClassMapper(model_to_schema={1: 1, 2: 2}))

    with pytest.raises(RuntimeError, match="boom"):
        svc.suggest_once("b2", "visible", origin=ORIGIN_CLI)

    failed = [run for run in SuggestionStore(tmp_path / "ds").runs().values() if run.errors]
    assert [(run.images, run.errors, run.finished is not None) for run in failed] == [(0, 1, True)]
    svc.open(tmp_path / "ds", _loader(tmp_path / "ds"))  # no run left open


def test_a_run_refuses_another_detector_and_blocks_switching_datasets(tmp_path):
    svc = _service(tmp_path)
    run_id = svc.begin_run(origin=ORIGIN_CLI, channel="visible", scope="all")
    with pytest.raises(RuntimeError):
        svc.open(tmp_path / "ds", _loader(tmp_path / "ds"))  # end the run first
    with pytest.raises(ValueError):
        svc.suggest("b1", "lwir", run_id=run_id)  # the run labels visible

    svc.set_detector(_FakeDetector([PERSON], key="other"), ClassMapper(model_to_schema={1: 1, 2: 2}))
    with pytest.raises(RuntimeError):
        svc.suggest("b1", "visible", run_id=run_id)
    svc.end_run(run_id, images=0, errors=0, cancelled=True)

    assert SuggestionStore(tmp_path / "ds").runs()[run_id].cancelled
    assert not (tmp_path / "ds" / "labels" / "suggestions").exists()
    with pytest.raises(ValueError):
        svc.begin_run(origin=ORIGIN_CLI, channel="visible", scope="everything")


def test_overlay_shows_pending_as_auto_and_hides_covered_by_default(tmp_path):
    svc = _service(tmp_path, detections=(PERSON, CAR))
    car_label = svc.add_manual("b1", "visible", "2", CAR.bbox, {})
    _suggest(svc, "b1")  # the car suggestion is covered by the car label

    boxes = svc.overlay_boxes("b1", "visible")
    assert [(b.display, b.is_auto) for b in boxes] == [("2: car", False), ("1: person (pedestrian) 90%", True)]
    hidden_signature = svc.overlay_signature("b1", "visible")

    svc.show_covered = True
    assert [(b.display, b.is_auto) for b in svc.overlay_boxes("b1", "visible")] == [
        ("2: car", False), ("1: person (pedestrian) 90%", True), ("2: car 80%", True)]
    assert svc.overlay_signature("b1", "visible") != hidden_signature
    assert [r.kind for r in svc.items_at("b1", "visible", *CAR.bbox[:2], include_covered=True)] == [
        "label", "suggestion"]
    assert svc.delete("b1", "visible", car_label)


def test_overlay_signature_follows_suggestions_on_an_unlabelled_image(tmp_path):
    svc = _service(tmp_path)
    before = svc.overlay_signature("b2", "visible")

    _suggest(svc, "b2")

    assert svc.annotations("b2", "visible") == []
    assert svc.overlay_signature("b2", "visible") != before


def test_clear_suggestions_keeps_rejections_unless_forgotten(tmp_path):
    svc = _service(tmp_path, detections=(PERSON, CAR))
    _suggest(svc, "b1")
    _suggest(svc, "b2")
    car = next(s for s in svc.pending("b1", "visible") if s.class_id == "2")
    svc.reject("b1", "visible", car.suggestion_id)

    assert svc.clear_suggestions(["b2"]) == 2
    assert svc.pending("b2", "visible") == [] and len(svc.pending("b1", "visible")) == 1
    assert svc.clear_suggestions() == 1  # b1's pending person; its rejection is kept
    assert [s for _, s, _ in _statuses(svc, "b1")] == [SuggestionStatus.REJECTED]
    assert svc.clear_suggestions(forget_rejected=True) == 1
    assert not (tmp_path / "ds" / "labels" / "suggestions" / "b1.yaml").exists()
    assert (tmp_path / "ds" / "labels" / "autolabel_runs.yaml").is_file()  # the registry stays
