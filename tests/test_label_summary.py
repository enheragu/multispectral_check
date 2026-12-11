"""label_summary_derivation: the single cache-then-derive path of label summaries.

Only active images count (trashed ones are left out), and ``review.by_class`` gives the
suggestions per class and status. Every suggestion write of LabelService drops the
dataset's cache, and a cache derived from other active images (trashed, restored) is a miss.
"""
from pathlib import Path
from typing import List

import pytest
import yaml

from backend.dataset_loader import DatasetLoader
from backend.services.collection import Collection
from backend.services.dataset_session import DatasetSession
from backend.services.labels.detection.base import (
    ClassMapper, DetectionModel, DetectionResult, ModelInfo,
)
from backend.services.labels.label_service import LabelService
from backend.services.labels.label_storage import LabelFileError, LabelStorage
from backend.services.labels.label_summary_derivation import (get_labels_summary,
                                                              load_labels_summary_cache,
                                                              merge_labels_summaries,
                                                              summarize_datasets)
from backend.services.labels.label_types import (
    ChannelSuggestions, ImageSuggestions, Suggestion, SuggestionStatus,
)
from backend.services.labels.suggestion_store import SuggestionStore
from backend.services.workspace_inspector import load_labels_total
from common.provenance import ORIGIN_CLI, sweep_origin
from common.reasons import REASON_BLURRY
from config import get_config
from lock_helpers import hold_in_subprocess
from viewer_harness import make_dataset, prepare_dataset

CACHE_NAME = get_config().labels_summary_cache_filename


def _write_label(ds: Path, channel: str, base: str, annotations: List[dict]) -> None:
    path = ds / "labels" / channel / f"{base}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({
        "image_file": f"{channel}/{base}.png", "channel": channel, "annotations": annotations,
    }), encoding="utf-8")


def _box(i: int, class_id: str = "1", **attributes) -> dict:
    return {"class_id": class_id, "bbox": [0.5, 0.5, 0.1, 0.1], "source": "manual", "id": i,
            "attributes": attributes}


def _without_stamp(summary: dict) -> dict:
    return {k: v for k, v in summary.items() if k != "last_updated"}


def test_a_cached_summary_is_returned_without_reading_the_labels(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["b1", "b2"])
    _write_label(ds, "visible", "b1", [_box(1), _box(2)])

    first = get_labels_summary(ds)
    assert first["total_annotations"] == 2
    assert load_labels_summary_cache(ds)["total_annotations"] == 2

    # A label file changed behind the cache's back: the cache is still what is read.
    _write_label(ds, "visible", "b2", [_box(1)])
    assert get_labels_summary(ds)["total_annotations"] == 2
    assert load_labels_total(ds) == 2


def test_force_derives_again_and_rewrites_the_cache(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["b1"])
    _write_label(ds, "visible", "b1", [_box(1)])
    get_labels_summary(ds)
    stale = yaml.safe_load((ds / CACHE_NAME).read_text(encoding="utf-8"))
    (ds / CACHE_NAME).write_text(yaml.safe_dump({**stale, "total_annotations": 9}), encoding="utf-8")

    assert get_labels_summary(ds)["total_annotations"] == 9
    assert get_labels_summary(ds, force=True)["total_annotations"] == 1
    assert load_labels_summary_cache(ds)["total_annotations"] == 1


def test_force_on_a_dataset_left_without_labels_removes_its_stale_cache(tmp_path):
    ds = tmp_path / "ds"
    (ds / "labels" / "visible").mkdir(parents=True)
    (ds / CACHE_NAME).write_text(yaml.safe_dump({"total_annotations": 4}), encoding="utf-8")

    assert get_labels_summary(ds, force=True)["total_annotations"] == 0
    assert not (ds / CACHE_NAME).exists()


def test_no_cache_is_written_for_a_dataset_without_labels(tmp_path):
    bare = tmp_path / "bare"
    bare.mkdir()
    empty = tmp_path / "empty"
    _write_label(empty, "visible", "b1", [])

    assert summarize_datasets([bare, empty])["total_annotations"] == 0
    assert load_labels_total(bare) == load_labels_total(empty) == 0
    assert not (bare / CACHE_NAME).exists()
    assert not (empty / CACHE_NAME).exists()


def test_persist_false_writes_nothing(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["b1"])
    _write_label(ds, "visible", "b1", [_box(1)])

    assert load_labels_total(ds, persist=False) == 1
    assert get_labels_summary(ds, force=True, persist=False)["total_annotations"] == 1
    assert not (ds / CACHE_NAME).exists()


def test_a_summary_derived_before_a_label_write_is_not_cached(tmp_path, monkeypatch):
    """A label written (and the cache dropped, as LabelStorage.write does) while a summary is
    being derived: that summary may miss it, so it is returned but not cached as current."""
    from backend.services.labels import label_summary_derivation as derivation

    ds = make_dataset(tmp_path / "ds", ["b1", "b2"])
    _write_label(ds, "visible", "b1", [_box(1)])
    derive = derivation.derive_labels_summary_from_disk

    def derive_while_a_label_is_written(*args, **kwargs):
        summary = derive(*args, **kwargs)  # read before the write below
        _write_label(ds, "visible", "b2", [_box(1)])
        derivation.invalidate_labels_summary_cache(ds)
        return summary

    monkeypatch.setattr(derivation, "derive_labels_summary_from_disk", derive_while_a_label_is_written)
    assert get_labels_summary(ds)["total_annotations"] == 1
    monkeypatch.setattr(derivation, "derive_labels_summary_from_disk", derive)

    assert load_labels_summary_cache(ds) is None
    assert get_labels_summary(ds)["total_annotations"] == 2
    assert load_labels_summary_cache(ds)["total_annotations"] == 2


def test_no_cache_is_written_into_a_dataset_another_process_holds(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["b1"])
    _write_label(ds, "visible", "b1", [_box(1)])

    with hold_in_subprocess([ds]):
        assert load_labels_total(ds) == 1
        assert not (ds / CACHE_NAME).exists()
    assert load_labels_total(ds) == 1
    assert (ds / CACHE_NAME).exists()


def test_an_old_format_file_counts_only_schema_attributes(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["b1"])
    # Written by 0.11.2: detection metadata stored as attributes, the propagated keys
    # listed in _propagated_attrs, a top-level confidence.
    old = _box(1, role="pedestrian", model="gdino", model_version="4.40", raw_label="a person",
               confidence=0.8, source_models=["a", "b"], multi_model=True,
               _propagated_attrs=["role"])
    old["confidence"] = 0.8
    _write_label(ds, "visible", "b1", [old, _box(2, role="cyclist", occlusion="unknown")])

    summary = get_labels_summary(ds)

    assert summary["total_annotations"] == 2
    assert summary["by_class"]["1"]["attributes"] == {"role": {"pedestrian": 1, "cyclist": 1}}
    assert summary["by_source"] == {"reviewed": 0, "manual": 2}


@pytest.mark.parametrize("content", ["annotations: [\n  - {class_id: 1", "- just\n- a list\n",
                                     "annotations:\n- {bbox: [0.5, 0.5, 0.1, 0.1]}\n"])
def test_the_summary_skips_exactly_the_files_label_storage_refuses(tmp_path, content):
    """One rule decides what is unreadable: the file LabelStorage refuses is the one skipped."""
    ds = make_dataset(tmp_path / "ds", ["b1", "b2", "b3"])
    _write_label(ds, "visible", "b1", [_box(1)])
    damaged = ds / "labels" / "visible" / "b2.yaml"
    damaged.write_text(content, encoding="utf-8")
    (ds / "labels" / "visible" / "b3.yaml").write_text("", encoding="utf-8")  # empty: no labels

    storage = LabelStorage(ds)
    with pytest.raises(LabelFileError):
        storage.load("visible", "b2")
    assert storage.load("visible", "b3").is_empty()

    summary = get_labels_summary(ds, persist=False)
    assert summary["total_annotations"] == 1
    assert summary["images_labeled"]["visible"] == 1


def test_a_collection_summary_is_the_merge_of_its_children(tmp_path):
    col = tmp_path / "col"
    a = make_dataset(col / "a", ["a1", "a2"])
    c = make_dataset(col / "night" / "c", ["c1"])
    _write_label(a, "visible", "a1", [_box(1, role="pedestrian"), _box(2, class_id="2")])
    _write_label(a, "lwir", "a2", [_box(1)])
    _write_label(c, "visible", "c1", [_box(1, role="cyclist")])
    collection = Collection(col)
    assert collection.discover_children()
    service = LabelService()
    service.open(col, collection)

    summary = service.summary()

    children = merge_labels_summaries([get_labels_summary(a), get_labels_summary(c)])
    assert _without_stamp(summary) == _without_stamp(children)
    assert summary["total_annotations"] == 4
    assert summary["images_labeled"] == {"visible": 2, "lwir": 1}
    assert not (col / CACHE_NAME).exists()  # a collection keeps no cache of its own
    assert (a / CACHE_NAME).exists() and (c / CACHE_NAME).exists()


# --- review counts and active images ---------------------------------------------

def _write_suggestions(ds: Path, base: str, statuses_by_channel: dict) -> None:
    """Store suggestions of class "1" for *base*: {channel: [status, ...]}."""
    def fill(stored: ImageSuggestions) -> None:
        for channel, statuses in statuses_by_channel.items():
            stored.channels[channel] = ChannelSuggestions(run="r1", suggestions=[
                Suggestion(i + 1, "1", (0.5, 0.5, 0.1, 0.1), 0.9, "person", {}, SuggestionStatus(st))
                for i, st in enumerate(statuses)
            ], next_id=len(statuses) + 1)

    SuggestionStore(ds).update(base, fill)


def test_the_summary_counts_suggestions_by_class_and_status_and_has_no_auto_source(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["b1", "b2"])
    _write_label(ds, "visible", "b1", [_box(1), {**_box(2), "source": "reviewed"}])
    _write_suggestions(ds, "b1", {"visible": ["accepted", "covered", "rejected"], "lwir": ["pending"]})
    _write_suggestions(ds, "b2", {"visible": ["edited", "pending"]})

    summary = get_labels_summary(ds)

    assert summary["review"] == {"by_class": {
        "1": {"accepted": 1, "edited": 1, "covered": 1, "rejected": 1, "pending": 2}}}
    assert summary["by_source"] == {"reviewed": 1, "manual": 1}
    assert "auto" not in summary["by_class"]["1"]["by_source"]
    # The review counts are cached with the labels
    assert load_labels_summary_cache(ds)["review"] == summary["review"]


def _count_suggestion_reads(monkeypatch) -> List[Path]:
    """Record every suggestion file SuggestionStore reads from disk."""
    from backend.services.labels import suggestion_store
    reads: List[Path] = []
    real_read = suggestion_store._read_mapping

    def read(path):
        reads.append(path)
        return real_read(path)

    monkeypatch.setattr(suggestion_store, "_read_mapping", read)
    return reads


def test_a_dataset_with_only_suggestions_is_cached_too(tmp_path, monkeypatch):
    ds = make_dataset(tmp_path / "ds", ["b1", "b2"])
    _write_suggestions(ds, "b1", {"visible": ["pending"]})  # e.g. after an overnight autolabel_cli run
    reads = _count_suggestion_reads(monkeypatch)

    first = get_labels_summary(ds)
    assert (first["total_annotations"], reads) == (0, [ds / "labels" / "suggestions" / "b1.yaml"])
    assert load_labels_summary_cache(ds)["review"] == {"by_class": {"1": {"pending": 1}}}

    reads.clear()
    assert _without_stamp(get_labels_summary(ds)) == _without_stamp(first)
    assert load_labels_total(ds) == 0
    assert reads == []  # the second read comes from the cache


def test_the_workspace_total_reads_no_suggestion_file_when_it_does_not_persist(tmp_path, monkeypatch):
    ds = make_dataset(tmp_path / "ds", ["b1"])
    _write_label(ds, "visible", "b1", [_box(1)])
    _write_suggestions(ds, "b1", {"visible": ["pending"]})
    reads = _count_suggestion_reads(monkeypatch)

    assert load_labels_total(ds, persist=False) == 1  # what scan_workspace reads
    assert reads == [] and not (ds / CACHE_NAME).exists()
    assert load_labels_total(ds) == 1  # the panel's background job caches the full summary
    assert load_labels_summary_cache(ds)["review"] == {"by_class": {"1": {"pending": 1}}}


def test_trashed_images_are_left_out_of_labels_and_review_counts(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["b1", "b2"])
    _write_label(ds, "visible", "b1", [_box(1)])
    _write_label(ds, "visible", "b2", [_box(1), _box(2, class_id="2")])
    _write_suggestions(ds, "b1", {"visible": ["pending"]})
    _write_suggestions(ds, "b2", {"visible": ["pending", "rejected"]})
    prepare_dataset(ds, {"b2": REASON_BLURRY}, trash=["b2"])

    summary = get_labels_summary(ds, force=True)

    assert (ds / "labels" / "visible" / "b2.yaml").is_file()  # kept, but not counted
    assert summary["total_annotations"] == 1
    assert summary["images_labeled"] == {"visible": 1, "lwir": 0}
    assert set(summary["by_class"]) == {"1"}
    assert summary["review"]["by_class"] == {"1": {"pending": 1}}


def test_trashing_or_restoring_images_makes_the_cached_summary_a_miss(tmp_path):
    """The cache records the active images: trashing or restoring through the session
    needs no invalidation of its own, and the non-forced summary follows."""
    ds = make_dataset(tmp_path / "ds", ["b1", "b2"])
    _write_label(ds, "visible", "b1", [_box(1)])
    _write_label(ds, "visible", "b2", [_box(1), _box(2)])
    _write_suggestions(ds, "b2", {"visible": ["pending"]})
    assert get_labels_summary(ds)["total_annotations"] == 3
    assert (ds / CACHE_NAME).exists()

    session = DatasetSession()
    assert session.load(ds)
    session.state.set_mark_reason("b2", REASON_BLURRY, REASON_BLURRY, origin=sweep_origin("quality"))
    assert session.delete_entries(["b2"]).moved == 1

    assert load_labels_summary_cache(ds) is None
    trashed = get_labels_summary(ds)
    assert trashed["total_annotations"] == 1
    assert trashed["review"]["by_class"] == {}
    assert load_labels_total(ds) == 1

    assert session.restore_from_trash() >= 1
    restored = get_labels_summary(ds)
    assert restored["total_annotations"] == 3
    assert restored["review"]["by_class"] == {"1": {"pending": 1}}


def test_a_summary_without_suggestions_has_empty_review_counts(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["b1"])
    _write_label(ds, "lwir", "b1", [_box(1)])

    assert get_labels_summary(ds)["review"] == {"by_class": {}}


def test_a_cache_without_review_counts_is_derived_again(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["b1"])
    _write_label(ds, "visible", "b1", [_box(1)])
    (ds / CACHE_NAME).write_text(yaml.safe_dump({"total_annotations": 9}), encoding="utf-8")

    assert load_labels_summary_cache(ds) is None
    summary = get_labels_summary(ds)
    assert summary["total_annotations"] == 1
    assert load_labels_summary_cache(ds)["review"] == {"by_class": {}}


def test_merging_sums_the_review_counts(tmp_path):
    a = make_dataset(tmp_path / "a", ["a1"])
    c = make_dataset(tmp_path / "c", ["c1"])
    _write_suggestions(a, "a1", {"visible": ["pending", "rejected"]})
    _write_suggestions(c, "c1", {"lwir": ["pending", "accepted"]})

    merged = summarize_datasets([a, c])

    assert merged["review"]["by_class"] == {"1": {"pending": 2, "rejected": 1, "accepted": 1}}
    assert merged["by_source"] == {"reviewed": 0, "manual": 0}
    # An older summary without review counts merges as none
    assert merge_labels_summaries([{"total_annotations": 0}])["review"] == {"by_class": {}}


class _FakeDetector(DetectionModel):
    """Always detects one person (no model)."""

    def detect(self, image, confidence_threshold=None):
        return [DetectionResult(class_id=1, class_name="person", bbox=(0.3, 0.3, 0.2, 0.2),
                                confidence=0.9, phrase="person")]

    def get_model_info(self):
        return ModelInfo(name="fake", version="0", source="test", confidence_threshold=0.3,
                         key="fake", revision="r1")

    @property
    def supported_class_ids(self):
        return [1]

    @property
    def class_names(self):
        return {1: "person"}

    def unload(self):
        pass


def test_every_suggestion_write_drops_the_summary_cache(tmp_path):
    schema = tmp_path / "labels.yaml"
    schema.write_text(yaml.safe_dump({"schema_version": "2.0.0",
                                      "classes": [{"id": 1, "name": "person"}]}), encoding="utf-8")
    ds = make_dataset(tmp_path / "ds", ["b1", "b2"])
    loader = DatasetLoader(str(ds))
    assert loader.load_dataset()
    svc = LabelService()
    svc.load_config(schema)
    svc.open(ds, loader)
    svc.set_detector(_FakeDetector(), ClassMapper(model_to_schema={1: 1}))
    svc.add_manual("b1", "visible", "1", (0.8, 0.8, 0.1, 0.1), {})  # a label, so the cache is written
    cache = ds / CACHE_NAME

    # The GUI's auto mode keeps one run open for the whole session: each stored
    # suggestion must show in the next summary, not only after the run ends.
    run_id = svc.begin_run(origin=ORIGIN_CLI, channel="visible", scope="all")
    svc.suggest("b1", "visible", run_id=run_id)
    assert not cache.exists()
    assert svc.summary()["review"]["by_class"] == {"1": {"pending": 1}}
    assert cache.exists()
    svc.suggest("b2", "visible", run_id=run_id)
    assert not cache.exists()
    assert svc.summary()["review"]["by_class"] == {"1": {"pending": 2}}
    svc.end_run(run_id, images=2, errors=0, cancelled=False)
    assert svc.summary()["review"]["by_class"] == {"1": {"pending": 2}}

    svc.reject("b1", "visible", svc.pending("b1", "visible")[0].suggestion_id)
    assert not cache.exists()
    assert svc.summary()["review"]["by_class"] == {"1": {"pending": 1, "rejected": 1}}

    svc.accept("b2", "visible", svc.pending("b2", "visible")[0].suggestion_id)
    assert not cache.exists()
    assert svc.summary()["review"]["by_class"] == {"1": {"accepted": 1, "rejected": 1}}

    # A suggested class is named from the schema even without labels of it
    assert svc.summary()["class_names"] == {"1": "person"}

    svc.clear_suggestions(forget_rejected=True)
    assert not cache.exists()
    assert svc.summary()["review"]["by_class"] == {}


def test_a_suggestion_saved_with_another_class_counts_as_reclassified(tmp_path):
    """The review counts read the labels: an accepted person whose label became a car is
    wrong for the person class, and counts as such once the class changes back."""
    schema = tmp_path / "labels.yaml"
    schema.write_text(yaml.safe_dump({"schema_version": "2.0.0", "classes": [
        {"id": 1, "name": "person"}, {"id": 2, "name": "car"}]}), encoding="utf-8")
    ds = make_dataset(tmp_path / "ds", ["b1"])
    loader = DatasetLoader(str(ds))
    assert loader.load_dataset()
    svc = LabelService()
    svc.load_config(schema)
    svc.open(ds, loader)
    svc.set_detector(_FakeDetector(), ClassMapper(model_to_schema={1: 1}))
    svc.suggest_once("b1", "visible", origin=ORIGIN_CLI)
    label_id = svc.accept("b1", "visible", svc.pending("b1", "visible")[0].suggestion_id)
    assert svc.summary()["review"]["by_class"] == {"1": {"accepted": 1}}

    assert svc.edit("b1", "visible", label_id, class_id="2")
    assert svc.summary()["review"]["by_class"] == {"1": {"reclassified": 1}}
    assert get_labels_summary(ds, force=True)["review"]["by_class"] == {"1": {"reclassified": 1}}

    assert svc.edit("b1", "visible", label_id, class_id="1")
    assert svc.summary()["review"]["by_class"] == {"1": {"accepted": 1}}


def test_a_malformed_labels_yaml_leaves_the_summary_without_class_names(tmp_path, monkeypatch):
    """The labels are still counted, and the warning carries LabelConfig.from_yaml's message."""
    from backend.services.labels import label_summary_derivation
    warnings = []
    monkeypatch.setattr(label_summary_derivation, "log_warning",
                        lambda msg, prefix="": warnings.append(msg))
    ds = make_dataset(tmp_path / "ws" / "ds", ["b1"])
    _write_label(ds, "visible", "b1", [_box(1)])
    schema = tmp_path / "ws" / "labels_config.yaml"
    schema.write_text("classes: [{name: person}]\n", encoding="utf-8")

    summary = get_labels_summary(ds, force=True)

    assert summary["total_annotations"] == 1
    assert summary["class_names"] == {} and summary["by_class"]["1"]["name"] is None
    assert warnings == [f"Label summary without class names: Invalid label config {schema}: "
                        "class #1: a class needs an integer 'id'"]
