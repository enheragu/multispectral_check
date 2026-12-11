"""Tests for label_types (Annotation / ImageLabels, label schema resolution).

The last tests drive the real ImageViewer offscreen for 'Configure labels YAML…'.
"""
from pathlib import Path

import pytest
import yaml

from backend.services.labels.label_types import (
    Annotation,
    AnnotationSource,
    ChannelSuggestions,
    ImageLabels,
    ImageSuggestions,
    LabelConfig,
    Suggestion,
    SuggestionRun,
    SuggestionStatus,
    install_workspace_labels_config,
    resolve_labels_config,
)
from config import get_config


def _ann(class_id="person", bbox=(0.5, 0.5, 0.2, 0.2), source=AnnotationSource.MANUAL):
    return Annotation(class_id=class_id, bbox=bbox, source=source)


def _labels():
    return ImageLabels(image_file="lwir_x.png", channel="lwir")


def _class_names(config):
    return sorted(c.name for c in config.classes.values())


def test_is_empty():
    labels = _labels()
    assert labels.is_empty()
    labels.add_annotation(_ann())
    assert not labels.is_empty()


# --- On-disk format: provenance, migration of legacy fields, ids ---------------------

_LEGACY_ANNOTATION = {
    "class_id": 1,
    "bbox": [0.25, 0.75, 0.1, 0.1],
    "source": "reviewed",
    "id": 3,
    "confidence": 0.7,
    "attributes": {
        "role": "cyclist", "occlusion": "partial",
        "model": "grounding-dino-base", "model_version": "4.57.1", "raw_label": "person",
        "confidence": 0.7, "source_models": ["gdino"], "multi_model": False,
        "_propagated_attrs": ["role"],
    },
}


def test_legacy_detection_metadata_moves_to_provenance():
    ann = Annotation.from_dict(_LEGACY_ANNOTATION)

    assert ann.attributes == {"role": "cyclist", "occlusion": "partial"}
    assert ann.suggested_attrs == ["role"]
    suggestion = ann.provenance.suggestion
    assert suggestion.model == "grounding-dino-base"
    assert suggestion.runtime == "4.57.1"
    assert suggestion.phrase == "person"
    assert suggestion.score == pytest.approx(0.7)
    assert (suggestion.model_id, suggestion.model_revision, suggestion.run) == (None, None, None)
    # Old data invents no dates.
    assert ann.provenance.created is None and ann.provenance.modified is None
    assert not hasattr(ann, "confidence")
    # The input dict is left untouched.
    assert "raw_label" in _LEGACY_ANNOTATION["attributes"]


def test_migration_is_idempotent_through_to_dict():
    once = Annotation.from_dict(_LEGACY_ANNOTATION).to_dict()
    assert "confidence" not in once
    assert set(once["attributes"]) == {"role", "occlusion"}
    assert once["provenance"]["suggestion"]["score"] == pytest.approx(0.7)
    assert once["suggested_attrs"] == ["role"]

    twice = Annotation.from_dict(once).to_dict()
    assert twice == once
    # The written shape survives a YAML round trip unchanged.
    assert Annotation.from_dict(yaml.safe_load(yaml.safe_dump(once))).to_dict() == once


def test_propagated_detection_metadata_is_not_the_boxs_own_suggestion():
    # The old propagator copied a neighbour's raw_label/confidence/source_models/multi_model
    # onto other boxes and listed them in _propagated_attrs: a hand-drawn box gets no origin.
    manual = {
        "class_id": 1, "bbox": [0.5, 0.5, 0.2, 0.2], "source": "manual", "id": 1,
        "attributes": {
            "role": "pedestrian", "raw_label": "person", "confidence": 0.42,
            "source_models": ["gdino"], "multi_model": False,
            "_propagated_attrs": ["confidence", "multi_model", "raw_label", "role", "source_models"],
        },
    }
    ann = Annotation.from_dict(manual)
    assert ann.source == AnnotationSource.MANUAL
    assert ann.attributes == {"role": "pedestrian"}
    assert ann.provenance.suggestion is None
    assert ann.suggested_attrs == ["role"]
    assert "provenance" not in ann.to_dict()
    assert Annotation.from_dict(ann.to_dict()).to_dict() == ann.to_dict()

    # A reviewed box keeps its own detection but not a neighbour's propagated phrase.
    reviewed = {
        "class_id": 1, "bbox": [0.5, 0.5, 0.2, 0.2], "source": "reviewed", "id": 2,
        "confidence": 0.8,
        "attributes": {"model": "gdino", "confidence": 0.8, "raw_label": "person",
                       "_propagated_attrs": ["raw_label"]},
    }
    ann = Annotation.from_dict(reviewed)
    assert ann.attributes == {}
    assert ann.suggested_attrs == []
    suggestion = ann.provenance.suggestion
    assert (suggestion.model, suggestion.phrase) == ("gdino", None)
    assert suggestion.score == pytest.approx(0.8)


def test_manual_annotation_without_metadata_writes_no_provenance():
    data = _ann(source=AnnotationSource.MANUAL).to_dict()
    assert {"provenance", "suggested_attrs", "attr_conflicts", "confidence"}.isdisjoint(data)
    assert Annotation.from_dict(data).provenance.suggestion is None


def test_missing_source_reads_as_manual_and_unknown_source_raises():
    no_source = Annotation.from_dict({"class_id": "1", "bbox": [0.5, 0.5, 0.1, 0.1]})
    assert no_source.source == AnnotationSource.MANUAL
    with pytest.raises(ValueError, match="bogus"):
        Annotation.from_dict({"class_id": "1", "bbox": [0.5, 0.5, 0.1, 0.1], "source": "bogus"})


def test_auto_annotation_on_disk_is_refused_on_read():
    """'auto' is no annotation source: detector output is stored as suggestions."""
    with pytest.raises(ValueError, match="'auto'"):
        ImageLabels.from_dict({
            "image_file": "x.png", "channel": "lwir",
            "annotations": [
                {"class_id": "1", "bbox": [0.5, 0.5, 0.1, 0.1], "source": "manual", "id": 1},
                {"class_id": "2", "bbox": [0.2, 0.2, 0.1, 0.1], "source": "auto", "id": 2},
            ],
        })


def test_next_id_is_persisted_and_never_reused_after_deleting_the_max_id():
    labels = _labels()
    first = labels.add_annotation(_ann())
    last = labels.add_annotation(_ann())
    labels.remove_annotation(last)

    data = labels.to_dict()
    assert data["next_id"] == last + 1
    reloaded = ImageLabels.from_dict(yaml.safe_load(yaml.safe_dump(data)))
    assert [a.annotation_id for a in reloaded.annotations] == [first]
    assert reloaded.add_annotation(_ann()) == last + 1

    # Files without next_id (older versions) continue after the highest id on disk.
    del data["next_id"]
    assert ImageLabels.from_dict(data).next_id == first + 1
    # A stale next_id never goes below the ids present.
    data["next_id"] = 1
    assert ImageLabels.from_dict(data).next_id == first + 1


def _yaml_round_trip(data):
    return yaml.safe_load(yaml.safe_dump(data))


def test_image_labels_header_round_trips_and_is_omitted_when_unset():
    labels = _labels()
    labels.add_annotation(_ann())
    assert {"app_version", "schema_version", "last_updated"}.isdisjoint(labels.to_dict())

    labels.app_version = "0.12.0"
    labels.schema_version = "2.0.0"
    labels.last_updated = "2026-12-02T10:00:00+01:00"
    data = _yaml_round_trip(labels.to_dict())
    assert (data["app_version"], data["schema_version"], data["last_updated"]) == (
        "0.12.0", "2.0.0", "2026-12-02T10:00:00+01:00")
    reloaded = ImageLabels.from_dict(data)
    assert (reloaded.app_version, reloaded.schema_version, reloaded.last_updated) == (
        "0.12.0", "2.0.0", "2026-12-02T10:00:00+01:00")
    assert reloaded.to_dict() == labels.to_dict()


# --- Suggestions and autolabel runs ----------------------------------------------------

def _suggestion(suggestion_id=1, status=SuggestionStatus.PENDING, **kwargs):
    fields = dict(class_id=1, bbox=(0.62, 0.55, 0.13, 0.62), score=0.71, phrase="person",
                  attributes={"truncation": False})
    fields.update(kwargs)
    return Suggestion(suggestion_id=suggestion_id, status=status, **fields)


def test_suggestion_round_trips_every_status():
    for status in SuggestionStatus:
        suggestion = _suggestion(status=status)
        assert Suggestion.from_dict(_yaml_round_trip(suggestion.to_dict())) == suggestion

    covered = _suggestion(2, SuggestionStatus.COVERED, covers={"label_id": 3, "iou": 0.83})
    data = covered.to_dict()
    assert data["status"] == "covered" and data["covers"] == {"label_id": 3, "iou": 0.83}
    assert data["class_id"] == "1"  # stored as str like Annotation.class_id
    assert Suggestion.from_dict(_yaml_round_trip(data)) == covered

    accepted = _suggestion(3, SuggestionStatus.ACCEPTED, label_id=7)
    carried = _suggestion(4, SuggestionStatus.REJECTED, run="20261201-0900-gdino-base-abc123")
    for suggestion in (accepted, carried):
        assert Suggestion.from_dict(_yaml_round_trip(suggestion.to_dict())) == suggestion


def test_suggestion_omits_unset_fields_and_rejects_an_unknown_status():
    data = _suggestion(phrase=None, attributes={}).to_dict()
    assert data == {"id": 1, "class_id": "1", "bbox": [0.62, 0.55, 0.13, 0.62],
                    "score": 0.71, "status": "pending"}
    assert Suggestion.from_dict(data).attributes == {}
    with pytest.raises(ValueError, match="bogus"):
        Suggestion.from_dict({**data, "status": "bogus"})
    with pytest.raises(ValueError):
        Suggestion.from_dict({**data, "status": "auto"})


def test_image_suggestions_round_trip_with_both_channels_in_one_dict():
    image = ImageSuggestions("b1", {
        "visible": ChannelSuggestions("run-b", [
            _suggestion(1),
            _suggestion(2, SuggestionStatus.COVERED, covers={"label_id": 3, "iou": 0.8}),
            _suggestion(3, SuggestionStatus.REJECTED, run="run-a"),
        ], next_id=4),
        "lwir": ChannelSuggestions("run-c", [_suggestion(1, SuggestionStatus.EDITED, label_id=2)],
                                   next_id=2),
    })
    data = _yaml_round_trip(image.to_dict())

    assert set(data) == {"visible", "lwir"}
    assert data["visible"]["run"] == "run-b" and data["visible"]["next_id"] == 4
    reloaded = ImageSuggestions.from_dict("b1", data)
    assert reloaded == image
    assert not reloaded.is_empty()


def test_image_suggestions_is_empty_only_without_any_suggestion():
    assert ImageSuggestions("b1").is_empty()
    assert ImageSuggestions("b1", {"visible": ChannelSuggestions("run-a")}).is_empty()
    assert not ImageSuggestions("b1", {"lwir": ChannelSuggestions("run-a", [_suggestion()])}).is_empty()


def test_channel_suggestions_next_id_never_goes_below_the_ids_present():
    data = ChannelSuggestions("run-a", [_suggestion(5)], next_id=6).to_dict()
    data["next_id"] = 2  # stale (edited by hand)
    assert ChannelSuggestions.from_dict(data).next_id == 6


def _run(**kwargs):
    fields = dict(
        run_id="20261202-0110-gdino-base-3f9a2c", started="2026-12-02T01:10:00+01:00",
        finished=None, app_version="0.12.0", by="arvc@labelling-pc", origin="cli",
        channel="visible",
        model={"key": "gdino-base", "id": "IDEA-Research/grounding-dino-base",
               "revision": "12bdfa3", "runtime": "transformers 5.3.0"},
        config={"file": "labels_multispectral_dataset.yaml", "schema_version": "2.0.0",
                "sha256": "3f9a2c" * 10},
        thresholds={"default": 0.35, "classes": {"1": 0.3}}, scope="missing",
    )
    fields.update(kwargs)
    return SuggestionRun(**fields)


def test_suggestion_run_round_trips_while_running_and_finished():
    running = _run()
    data = _yaml_round_trip(running.to_dict())
    assert data["finished"] is None
    assert (data["images"], data["errors"], data["cancelled"]) == (0, 0, False)
    assert SuggestionRun.from_dict(data) == running

    finished = _run(finished="2026-12-02T03:00:00+01:00", images=120, errors=2, cancelled=True)
    assert SuggestionRun.from_dict(_yaml_round_trip(finished.to_dict())) == finished


def test_suggestion_run_model_and_config_have_fixed_fields():
    # Unknown runtime/revision (model not loaded) still lists every field.
    run = _run(model={"key": "yolo-custom", "id": "/w/best.pt"})
    assert run.to_dict()["model"] == {"key": "yolo-custom", "id": "/w/best.pt",
                                      "revision": None, "runtime": None}
    with pytest.raises(ValueError, match="model_version"):
        _run(model={"key": "gdino-base", "model_version": "4.57.1"})
    with pytest.raises(ValueError, match="path"):
        SuggestionRun.from_dict({**_run().to_dict(), "config": {"path": "/x.yaml"}})
    with pytest.raises(ValueError, match="per_class"):
        _run(thresholds={"box": 0.35, "per_class": {"1": 0.3}})  # not what begin_run writes


def _write_schema(path, names):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"names": dict(enumerate(names))}))
    return path


def test_resolve_labels_config_order(tmp_path):
    dataset = tmp_path / "ws" / "collection" / "dataset"
    dataset.mkdir(parents=True)
    preferred = _write_schema(tmp_path / "chosen.yaml", ["person"])

    # Nothing in the workspace: the chosen schema, and without it the repo default.
    assert resolve_labels_config(dataset, preferred) == preferred
    default = get_config().default_labels_schema_path
    assert resolve_labels_config(dataset) == default
    assert resolve_labels_config(dataset, tmp_path / "missing.yaml") == default

    # A workspace copy found walking up wins over the chosen schema...
    ws_config = install_workspace_labels_config(preferred, tmp_path / "ws")
    assert ws_config == tmp_path / "ws" / get_config().labels_config_filename
    assert resolve_labels_config(dataset, preferred) == ws_config
    # ...and the nearest one wins over one further up.
    inner = _write_schema(dataset.parent / get_config().labels_config_filename, ["car"])
    assert resolve_labels_config(dataset, preferred) == inner


def test_label_config_records_source_and_sha256(tmp_path):
    path = _write_schema(tmp_path / "schema.yaml", ["person"])
    first = LabelConfig.from_yaml(path)
    assert first.source_path == path
    assert first.sha256 == LabelConfig.from_yaml(path).sha256

    _write_schema(path, ["person", "car"])
    assert LabelConfig.from_yaml(path).sha256 != first.sha256


def _write_shared_phrase_schema(path):
    """A schema whose classes 1 (person) and 2 (cyclist) both prompt the phrase 'person'."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"classes": [
        {"id": 1, "name": "person", "prompt": ["person"]},
        {"id": 2, "name": "cyclist", "prompt": ["bicycle", "Person"]},
    ]}))
    return path


def test_label_config_rejects_a_prompt_phrase_shared_by_two_classes(tmp_path):
    path = _write_shared_phrase_schema(tmp_path / "schema.yaml")
    with pytest.raises(ValueError, match=r"'person' is used by classes 1 \(person\) and 2 \(cyclist\)"):
        LabelConfig.from_yaml(path)


def test_label_config_rejects_an_alias_that_is_another_class_name(tmp_path):
    """Derived phrases are checked too: an alias equal to another class's name."""
    path = tmp_path / "schema.yaml"
    path.write_text(yaml.safe_dump({"classes": [
        {"id": 2, "name": "car"},
        {"id": 3, "name": "heavy_vehicle", "aliases": ["truck", "car"]},
    ]}))
    with pytest.raises(ValueError, match=r"'car' is used by classes 2 \(car\) and 3 \(heavy_vehicle\)"):
        LabelConfig.from_yaml(path)


def test_shipped_schemas_have_one_class_per_prompt_phrase():
    for path in sorted((Path(__file__).resolve().parents[1] / "config").glob("labels_*.yaml")):
        assert LabelConfig.from_yaml(path).classes, path


def test_default_schema_has_no_annotation_fields_as_universal_attrs():
    schema = LabelConfig.from_yaml(get_config().default_labels_schema_path)
    assert "source" not in schema.universal_attrs
    assert "confidence" not in schema.universal_attrs


def test_resolve_labels_config_follows_a_symlinked_dataset_lexically(tmp_path):
    """A dataset linked into a workspace collection uses that workspace's copy."""
    target = tmp_path / "elsewhere" / "ds"
    target.mkdir(parents=True)
    collection = tmp_path / "ws" / "col"
    collection.mkdir(parents=True)
    (collection / "ds").symlink_to(target, target_is_directory=True)
    ws_config = _write_schema(tmp_path / "ws" / get_config().labels_config_filename, ["person"])

    assert resolve_labels_config(collection / "ds") == ws_config


def test_install_workspace_labels_config_accepts_the_workspace_copy_itself(tmp_path):
    ws_config = _write_schema(tmp_path / get_config().labels_config_filename, ["person"])
    assert install_workspace_labels_config(ws_config, tmp_path) == ws_config
    assert _class_names(LabelConfig.from_yaml(ws_config)) == ["person"]


def test_install_workspace_labels_config_that_cannot_be_written_keeps_the_old_copy(tmp_path, monkeypatch):
    """The copy replaces the workspace schema atomically: a write that fails half way (a full
    disk) leaves the old copy whole, no temporary file behind, and says it was not copied."""
    import common.yaml_utils as yaml_utils

    ws_config = _write_schema(tmp_path / "ws" / get_config().labels_config_filename, ["person"])
    before = ws_config.read_bytes()
    chosen = _write_schema(tmp_path / "other.yaml", ["car"])

    def full_disk(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(yaml_utils.os, "fsync", full_disk)
    assert install_workspace_labels_config(chosen, tmp_path / "ws") is None

    assert ws_config.read_bytes() == before
    assert sorted(p.name for p in ws_config.parent.iterdir()) == [ws_config.name]


# --- 'Configure labels YAML…' in the real viewer ---------------------------------------

@pytest.fixture
def label_viewer(tmp_path, monkeypatch):
    """Viewer on a workspace whose labels_config.yaml has the class 'person'."""
    pytest.importorskip("PyQt6")
    import viewer_harness as vh

    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    _write_schema(ws / get_config().labels_config_filename, ["person"])
    ds = vh.make_dataset(ws / "ds", ["b1"])
    vh.prepare_dataset(ds, {})
    view = vh.open_viewer(monkeypatch, ws)
    view._load_dataset(ds)
    assert _class_names(view.label_service.config) == ["person"]
    yield view
    vh.close_viewer(view)


def _configure(viewer, monkeypatch, chosen, answer):
    """Run 'Configure labels YAML…' choosing ``chosen``; return the questions asked."""
    from PyQt6.QtWidgets import QFileDialog, QMessageBox

    questions = []

    def _question(_parent, title, text, *args, **kwargs):
        questions.append(text)
        return answer

    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        staticmethod(lambda *args, **kwargs: (str(chosen), "")))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(_question))
    viewer.labelling_workflow.handle_configure_label_yaml()
    return questions


def test_configure_label_yaml_no_keeps_the_workspace_copy(label_viewer, monkeypatch, tmp_path):
    from PyQt6.QtWidgets import QMessageBox

    ws_config = Path(label_viewer.workspace_dir) / get_config().labels_config_filename
    before = ws_config.read_bytes()
    preference = label_viewer.labelling_workflow.label_yaml_path
    chosen = _write_schema(tmp_path / "other.yaml", ["car"])

    asked = _configure(label_viewer, monkeypatch, chosen, QMessageBox.StandardButton.No)

    assert len(asked) == 1
    assert ws_config.read_bytes() == before
    assert label_viewer.labelling_workflow.label_yaml_path == preference
    assert label_viewer.session.cache_service.get_preferences().get("label_yaml") != str(chosen)
    assert _class_names(label_viewer.label_service.config) == ["person"]


def test_configure_label_yaml_yes_replaces_the_workspace_copy(label_viewer, monkeypatch, tmp_path):
    from PyQt6.QtWidgets import QMessageBox

    ws_config = Path(label_viewer.workspace_dir) / get_config().labels_config_filename
    chosen = _write_schema(tmp_path / "other.yaml", ["car"])

    asked = _configure(label_viewer, monkeypatch, chosen, QMessageBox.StandardButton.Yes)

    assert len(asked) == 1
    assert ws_config.read_bytes() == chosen.read_bytes()
    assert label_viewer.labelling_workflow.label_yaml_path == str(chosen)
    assert label_viewer.session.cache_service.get_preferences().get("label_yaml") == str(chosen)
    assert _class_names(label_viewer.label_service.config) == ["car"]


def test_configure_label_yaml_with_the_workspace_copy_asks_nothing(label_viewer, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    ws_config = Path(label_viewer.workspace_dir) / get_config().labels_config_filename
    asked = _configure(label_viewer, monkeypatch, ws_config, QMessageBox.StandardButton.No)

    assert asked == []
    assert _class_names(label_viewer.label_service.config) == ["person"]


def test_configure_label_yaml_rejects_a_schema_with_a_shared_phrase(label_viewer, monkeypatch, tmp_path):
    """The rejected YAML is shown as a 'Label schema' message and changes nothing: not the
    loaded schema, not the workspace copy, not the remembered choice."""
    from PyQt6.QtWidgets import QMessageBox

    ws_config = Path(label_viewer.workspace_dir) / get_config().labels_config_filename
    before = ws_config.read_bytes()
    preference = label_viewer.labelling_workflow.label_yaml_path
    previous = label_viewer.label_service.config
    chosen = _write_shared_phrase_schema(tmp_path / "bad.yaml")
    label_viewer.test_messages.clear()

    _configure(label_viewer, monkeypatch, chosen, QMessageBox.StandardButton.Yes)

    assert [title for title, _text in label_viewer.test_messages] == ["Label schema"]
    assert "'person'" in label_viewer.test_messages[0][1]
    assert label_viewer.label_service.config is previous
    assert ws_config.read_bytes() == before
    assert label_viewer.labelling_workflow.label_yaml_path == preference
    assert label_viewer.session.cache_service.get_preferences().get("label_yaml") != str(chosen)


def test_reload_label_config_rejects_a_schema_with_a_shared_phrase(label_viewer, monkeypatch, tmp_path):
    from PyQt6.QtWidgets import QMessageBox

    ws_config = Path(label_viewer.workspace_dir) / get_config().labels_config_filename
    before = ws_config.read_bytes()
    previous = label_viewer.label_service.config
    source = _write_shared_phrase_schema(tmp_path / "source.yaml")
    label_viewer.labelling_workflow.label_yaml_path = str(source)  # the source was edited since
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Yes))
    label_viewer.test_messages.clear()

    label_viewer.labelling_workflow.handle_reload_label_config()

    assert [title for title, _text in label_viewer.test_messages] == ["Label schema"]
    assert label_viewer.label_service.config is previous
    assert ws_config.read_bytes() == before


def test_without_a_schema_a_collection_keeps_the_chosen_path_and_a_dataset_drops_it(tmp_path, monkeypatch):
    """LabellingWorkflow.open tells a collection from a dataset by the source it is given."""
    pytest.importorskip("PyQt6")
    import viewer_harness as vh

    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    col = ws / "col"
    for child in ("a", "b"):
        vh.prepare_dataset(vh.make_dataset(col / child, [f"{child}1"]), {})
    ds = vh.make_dataset(ws / "ds", ["b1"])
    vh.prepare_dataset(ds, {})
    view = vh.open_viewer(monkeypatch, ws)
    try:
        workflow = view.labelling_workflow
        missing = str(tmp_path / "moved_away.yaml")
        workflow.label_yaml_path = missing
        # No schema resolves (not even the repo default)
        monkeypatch.setattr("frontend.services.labelling_workflow.resolve_labels_config",
                            lambda *_args, **_kwargs: None)

        view._load_collection(col)
        assert workflow.label_yaml_path == missing

        view._load_dataset(ds)
        assert workflow.label_yaml_path is None
    finally:
        vh.close_viewer(view)


@pytest.mark.parametrize("content, problem", [
    ("", "the file is empty"),
    ("classes: [\n", "not valid YAML"),
    ("- a\n- b\n", "the file must be a mapping, not a list"),
    ("classes: [{name: person}]\n", "class #1: a class needs an integer 'id'"),
    ("classes: [{id: '1', name: person}]\n", "class #1: class id must be an integer, not '1'"),
    ("classes: [{id: 1}]\n", "class #1: class 1 needs a 'name' (a string)"),
    ("classes: [person]\n", "class #1: a class must be a mapping, not a string"),
    ("classes: {person: 1}\n", "classes must be a list, not a mapping"),
    ("universal_attrs: [a]\n", "universal_attrs must be a mapping, not a list"),
    ("universal_attrs: {occlusion: [none]}\n", "attribute 'occlusion' must be a mapping, not a list"),
    ("universal_attrs: {occlusion: {type: text}}\n", "attribute 'occlusion': unknown type 'text'"),
    ("classes: [{id: 1, name: person, attributes: [role]}]\n",
     "class #1: class 1 (person): attributes must be a mapping, not a list"),
    ("classes: [{id: 1, name: person, aliases: human}]\n", "class #1: class 1 (person): aliases must be a list"),
    ("classes: [{id: 1, name: person, min_confidence: high}]\n",
     "class #1: class 1 (person): min_confidence must be a number"),
    ("classes: [{id: 1, name: person, min_confidence: {thermal: 0.4}}]\n",
     "class #1: class 1 (person): min_confidence must be a number or a mapping of channel"),
    ("classes: [{id: 1, name: person, min_confidence: {lwir: high}}]\n",
     "class #1: class 1 (person): min_confidence must be a number or a mapping of channel"),
    ("classes: [{id: 1, name: person, min_confidence: {}}]\n",
     "class #1: class 1 (person): min_confidence must be a number or a mapping of channel"),
    ("classes: [{id: 1, name: person, attributes: {age: {type: float, range: [0]}}}]\n",
     "attribute 'age': range must be two numbers"),
    ("classes: [{id: 1, name: person}, {id: 1, name: car}]\n", "class id 1 is used by two classes"),
    ("names: {zero: person}\n", "names: class id 'zero' is not a non-negative integer"),
    ("classes: [{id: 1, name: person, prompt: [null]}]\n", "prompt phrases must be strings"),
    ("classes: [{id: 1, name: person, prompt: [[a]]}]\n", "prompt phrases must be strings"),
])
def test_a_malformed_label_config_raises_a_value_error_naming_the_file_and_the_problem(tmp_path, content, problem):
    """Every caller (GUI, CLI, export, label summary) reports this one message."""
    path = tmp_path / "labels_config.yaml"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError) as raised:
        LabelConfig.from_yaml(path)

    assert str(raised.value).startswith(f"Invalid label config {path}: ")
    assert problem in str(raised.value)


def test_a_missing_label_config_raises_a_value_error_naming_the_file(tmp_path):
    path = tmp_path / "absent.yaml"
    with pytest.raises(ValueError, match=r"^Invalid label config .*absent\.yaml: "):
        LabelConfig.from_yaml(path)


def test_min_confidence_is_one_number_for_every_channel_or_one_per_channel(tmp_path):
    path = tmp_path / "labels_config.yaml"
    path.write_text("classes:\n"
                    "  - {id: 1, name: person, min_confidence: 0.3}\n"
                    "  - {id: 6, name: animal, min_confidence: {visible: 0.35, lwir: 0.45}}\n"
                    "  - {id: 12, name: bench, min_confidence: {visible: 0.25}}\n"
                    "  - {id: 2, name: car}\n", encoding="utf-8")
    classes = LabelConfig.from_yaml(path).classes

    assert [classes["1"].min_confidence_for(ch) for ch in ("visible", "lwir")] == [0.3, 0.3]
    assert [classes["6"].min_confidence_for(ch) for ch in ("visible", "lwir")] == [0.35, 0.45]
    assert [classes["12"].min_confidence_for(ch) for ch in ("visible", "lwir")] == [0.25, None]
    assert [classes["2"].min_confidence_for(ch) for ch in ("visible", "lwir")] == [None, None]


def test_configure_label_yaml_whose_workspace_copy_cannot_be_written_says_so(label_viewer, monkeypatch, tmp_path):
    """No exception leaves the menu entry: the schema is loaded, and the message says the
    workspace copy (which every dataset of the workspace reads) was not replaced."""
    from PyQt6.QtWidgets import QMessageBox
    from backend.services.labels import label_types

    ws_config = Path(label_viewer.workspace_dir) / get_config().labels_config_filename
    before = ws_config.read_bytes()
    chosen = _write_schema(tmp_path / "other.yaml", ["car"])
    monkeypatch.setattr(label_types, "copy_yaml", lambda *args, **kwargs: False)
    label_viewer.test_messages.clear()

    _configure(label_viewer, monkeypatch, chosen, QMessageBox.StandardButton.Yes)

    assert ws_config.read_bytes() == before
    titles = [title for title, _text in label_viewer.test_messages]
    assert titles == ["Configure labels YAML"]
    assert str(ws_config) in label_viewer.test_messages[0][1]
