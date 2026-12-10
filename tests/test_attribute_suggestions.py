"""Attribute suggestions: the schema's ``suggest`` blocks, the attribute stage of
LabelService.suggest, the attributes-only fill of labels (suggest_label_attributes), the
runner and CLI around them, and the compute device check.

Real datasets on disk, real LabelService, runner and locks; the detector and the attribute
model are fakes (no model is loaded).
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from backend.services.collection import open_datasets
from backend.services.labels.autolabel_runner import (
    AttributeRequest, AutolabelRequest, plan_label_attributes, run_autolabel, run_label_attributes,
)
from backend.services.labels.detection.attribute_model import (
    AttributeGuess, AttributeModelSpec, _crop, attribute_model_spec, create_attribute_model,
)
from backend.services.labels.detection.base import ClassMapper, DetectionModel, DetectionResult, ModelInfo
from backend.services.labels.label_service import LabelService
from backend.services.labels.label_storage import LabelStorage
from backend.services.labels.label_types import Annotation, AnnotationSource, LabelConfig
from backend.services.labels.suggestion_store import SuggestionStore
from backend.utils import cli
from common import compute_device
from common.compute_device import DeviceCheck, nvidia_gpu_present
from common.provenance import ORIGIN_ATTRIBUTE_MODEL, ORIGIN_CLI
from viewer_harness import make_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import autolabel_cli  # noqa: E402

CHANNEL = "visible"
# Images of make_dataset are 16 px high: a box of height 0.5 is 8 px.
SCHEMA = {
    "schema_version": "2.1.0",
    "classes": [
        {"id": 1, "name": "person", "attributes": {
            "role": {"type": "enum", "options": ["pedestrian", "rider", "worker"],
                     "suggest": {"phrases": {"pedestrian": "a pedestrian", "worker": "a worker"},
                                 "channels": ["visible"], "min_probability": 0.9, "min_height": 4}},
            "age_group": {"type": "enum", "options": ["adult", "child"],
                          "suggest": {"phrases": {"adult": "an adult", "child": "a child"},
                                      "channels": ["visible"], "min_probability": 0.9, "min_height": 12}},
            "perceived_gender": {"type": "enum", "options": ["male", "female", "unknown"],
                                 "suggest": {"phrases": {"male": "a man", "female": "a woman"},
                                             "channels": ["visible"], "min_probability": 0.9}},
        }},
        {"id": 2, "name": "car"},
    ],
}
PERSON = DetectionResult(class_id=1, class_name="person", bbox=(0.5, 0.5, 0.2, 0.5), confidence=0.9,
                         phrase="person")
CAR = DetectionResult(class_id=2, class_name="car", bbox=(0.2, 0.2, 0.1, 0.1), confidence=0.8, phrase="car")


class _FakeDetector(DetectionModel):
    """Finds a person (with *attrs* inferred, as a phrase would) and a car in every image."""

    def __init__(self, attrs=None):
        self.attrs = dict(attrs or {})

    def detect(self, image, confidence_threshold=None):
        person = DetectionResult(**{**PERSON.__dict__, "attributes": dict(self.attrs)})
        return [person, CAR]

    def get_model_info(self):
        return ModelInfo(name="fake", version="0", source="test", confidence_threshold=0.3, key="fake",
                         revision="r1")

    @property
    def supported_class_ids(self):
        return [1, 2]

    @property
    def class_names(self):
        return {1: "person", 2: "car"}


class _FakeAttributeModel:
    """Answers each queried attribute with a fixed guess; records the calls and loads."""

    def __init__(self, guesses=None, key="siglip2-so400m"):
        self.spec = AttributeModelSpec(key=key, display_name="Fake SigLIP", model_id="fake/siglip", download="0")
        self.guesses = guesses or {"role": AttributeGuess("worker", 0.97), "age_group": AttributeGuess("child", 0.99),
                                   "perceived_gender": AttributeGuess("female", 0.5)}
        self.calls = []
        self.loaded = False

    @property
    def key(self):
        return self.spec.key

    @property
    def is_loaded(self):
        return self.loaded

    def record(self):
        return {"key": self.key, "id": self.spec.model_id, "revision": "s1" if self.loaded else None,
                "runtime": "fake 1" if self.loaded else None}

    def load(self):
        self.loaded = True

    def unload(self):
        self.loaded = False

    def classify(self, image, channel, queries):
        self.load()  # as the real model, which loads on first use
        self.calls.append((channel, [sorted(attrs) for _, attrs in queries]))
        return [{name: self.guesses[name] for name in attrs} for _, attrs in queries]


def _schema(tmp_path, schema=SCHEMA) -> Path:
    path = tmp_path / "labels.yaml"
    path.write_text(yaml.safe_dump(schema), encoding="utf-8")
    return path


def _service(tmp_path, ds, *, detector=None, attribute_model=None) -> LabelService:
    service = LabelService()
    service.load_config(_schema(tmp_path))
    [ref] = open_datasets(ds)
    service.open(ref.path, ref.loader)
    if detector is not None:
        service.set_detector(detector, ClassMapper(model_to_schema={1: 1, 2: 2}))
    service.set_attribute_model(attribute_model)
    return service


def _person(service, base="a1"):
    [person] = [s for s in service.pending(base, CHANNEL) if s.class_id == "1"]
    return person


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

def test_the_schema_lists_what_is_suggested_per_channel(tmp_path):
    config = LabelConfig.from_yaml(_schema(tmp_path))

    visible = config.suggested_attributes("visible")
    assert sorted(visible) == ["1"]
    assert sorted(visible["1"]) == ["age_group", "perceived_gender", "role"]
    assert visible["1"]["role"].phrases == {"pedestrian": "a pedestrian", "worker": "a worker"}
    assert visible["1"]["age_group"].min_height == 12
    assert visible["1"]["perceived_gender"].min_height == 0
    assert config.suggested_attributes("lwir") == {}


@pytest.mark.parametrize("attribute, message", [
    ({"type": "bool", "suggest": {}}, "suggest needs an enum attribute with options"),
    ({"options": ["a", "b"], "suggest": {"phrases": {"a": "x"}, "channels": ["visible"], "min_probability": 0.9}},
     "phrases must map two or more options"),
    ({"options": ["a", "b"], "suggest": {"phrases": {"a": "x", "c": "y"}, "channels": ["visible"],
                                         "min_probability": 0.9}}, "phrases must map two or more options"),
    ({"options": ["a", "b"], "suggest": {"phrases": {"a": "x", "b": "y"}, "channels": ["thermal"],
                                         "min_probability": 0.9}}, "channels must be a list of channels"),
    ({"options": ["a", "b"], "suggest": {"phrases": {"a": "x", "b": "y"}, "channels": ["visible"],
                                         "min_probability": 1.5}}, "min_probability must be a number in (0, 1]"),
    ({"options": ["a", "b"], "suggest": {"phrases": {"a": "x", "b": "y"}, "channels": ["visible"],
                                         "min_probability": 0.9, "min_height": -1}}, "min_height must be"),
    ({"options": ["a", "b"], "suggest": {"phrases": {"a": "x", "b": "y"}, "channels": ["visible"],
                                         "min_probability": 0.9, "threshold": 1}}, "unknown key(s) threshold"),
])
def test_a_malformed_suggest_block_is_refused_naming_the_attribute(tmp_path, attribute, message):
    schema = {"schema_version": "2.1.0", "classes": [{"id": 1, "name": "person", "attributes": {"x": attribute}}]}
    with pytest.raises(ValueError, match=r"class 1 \(person\): attribute 'x'") as error:
        LabelConfig.from_yaml(_schema(tmp_path, schema))
    assert message in str(error.value)


# ---------------------------------------------------------------------------
# Suggestions with attributes
# ---------------------------------------------------------------------------

def test_a_run_suggests_the_sure_attributes_and_records_the_model(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["a1"])
    model = _FakeAttributeModel()
    service = _service(tmp_path, ds, detector=_FakeDetector(), attribute_model=model)

    service.suggest_once("a1", CHANNEL, origin=ORIGIN_CLI)

    person = _person(service)
    # role (0.97 >= 0.9) is suggested; age_group needs 12 px (the box is 8), gender is unsure (0.5)
    assert person.attributes == {"role": "worker"}
    assert person.attribute_scores == {"role": 0.97}
    assert model.calls == [(CHANNEL, [["perceived_gender", "role"]])]  # the car has no rule
    (run,) = SuggestionStore(ds).runs().values()
    assert run.attributes == {"key": "siglip2-so400m", "id": "fake/siglip", "revision": "s1", "runtime": "fake 1"}


def test_a_value_the_detector_inferred_is_kept(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["a1"])
    model = _FakeAttributeModel()
    service = _service(tmp_path, ds, detector=_FakeDetector({"role": "rider"}), attribute_model=model)

    service.suggest_once("a1", CHANNEL, origin=ORIGIN_CLI)

    assert _person(service).attributes == {"role": "rider"}
    assert _person(service).attribute_scores == {}
    assert model.calls == [(CHANNEL, [["perceived_gender"]])]


def test_a_channel_without_rules_neither_loads_the_model_nor_records_it(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["a1"])
    model = _FakeAttributeModel()
    service = _service(tmp_path, ds, detector=_FakeDetector(), attribute_model=model)

    service.suggest_once("a1", "lwir", origin=ORIGIN_CLI)

    assert not model.loaded and model.calls == []
    (run,) = SuggestionStore(ds).runs().values()
    assert run.attributes is None
    assert "attributes" not in (ds / "labels" / "autolabel_runs.yaml").read_text()  # older files stay as they were


def test_turning_attributes_on_or_off_makes_the_suggestions_outdated(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["a1", "a2"])
    service = _service(tmp_path, ds, detector=_FakeDetector())
    service.suggest_once("a1", CHANNEL, origin=ORIGIN_CLI)  # boxes only
    service.set_attribute_model(_FakeAttributeModel())
    service.suggest_once("a2", CHANNEL, origin=ORIGIN_CLI)  # with attributes

    assert service.is_outdated("a1", CHANNEL)
    assert not service.is_outdated("a2", CHANNEL)
    service.set_attribute_model(None)
    assert not service.is_outdated("a1", CHANNEL)
    assert service.is_outdated("a2", CHANNEL)
    service.set_attribute_model(_FakeAttributeModel(key="other-model"))
    assert service.is_outdated("a2", CHANNEL)


def test_an_accepted_suggestion_keeps_the_model_and_the_probabilities(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["a1"])
    service = _service(tmp_path, ds, detector=_FakeDetector(), attribute_model=_FakeAttributeModel())
    service.suggest_once("a1", CHANNEL, origin=ORIGIN_CLI)

    label_id = service.accept("a1", CHANNEL, _person(service).suggestion_id)

    [label] = [a for a in service.annotations("a1", CHANNEL) if a.annotation_id == label_id]
    assert label.attributes["role"] == "worker"
    assert "role" in label.suggested_attrs
    assert label.provenance.attributes.model["key"] == "siglip2-so400m"
    assert label.provenance.attributes.values == {"role": "worker"}
    assert label.provenance.attributes.scores == {"role": 0.97}
    stored = yaml.safe_load((ds / "labels" / CHANNEL / "a1.yaml").read_text())
    assert stored["annotations"][0]["provenance"]["attributes"]["scores"] == {"role": 0.97}


# ---------------------------------------------------------------------------
# Attributes for the labels already there
# ---------------------------------------------------------------------------

def _add_label(ds, base, attributes, bbox=(0.5, 0.5, 0.2, 0.5), class_id="1"):
    storage = LabelStorage(ds)
    return storage.add(CHANNEL, base, Annotation(class_id=class_id, bbox=bbox, source=AnnotationSource.MANUAL,
                                                 attributes=dict(attributes)))


def test_only_the_empty_attributes_of_a_label_are_filled_as_suggestions(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["a1"])
    _add_label(ds, "a1", {"perceived_gender": "unknown"})  # a person said unknown: kept
    model = _FakeAttributeModel({"role": AttributeGuess("pedestrian", 0.95),
                                 "perceived_gender": AttributeGuess("male", 0.99)})
    service = _service(tmp_path, ds, attribute_model=model)

    assert service.suggest_label_attributes("a1", CHANNEL) == 1

    [label] = service.annotations("a1", CHANNEL)
    assert label.attributes == {"perceived_gender": "unknown", "role": "pedestrian"}
    assert label.suggested_attrs == ["role"]
    assert label.provenance.attributes.scores == {"role": 0.95}
    assert label.provenance.modified["origin"] == ORIGIN_ATTRIBUTE_MODEL
    assert model.calls == [(CHANNEL, [["role"]])]


def test_a_second_fill_adds_to_what_the_same_model_suggested(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["a1"])
    _add_label(ds, "a1", {}, bbox=(0.5, 0.5, 0.2, 1.0))  # 16 px: age_group applies too
    service = _service(tmp_path, ds, attribute_model=_FakeAttributeModel(
        {"role": AttributeGuess("worker", 0.97), "age_group": AttributeGuess("adult", 0.5),
         "perceived_gender": AttributeGuess("male", 0.5)}))
    service.suggest_label_attributes("a1", CHANNEL)
    service.set_attribute_model(_FakeAttributeModel(
        {"age_group": AttributeGuess("adult", 0.92), "perceived_gender": AttributeGuess("male", 0.5)}))

    assert service.suggest_label_attributes("a1", CHANNEL) == 1

    [label] = service.annotations("a1", CHANNEL)
    assert label.attributes == {"role": "worker", "age_group": "adult"}
    assert label.suggested_attrs == ["age_group", "role"]
    assert label.provenance.attributes.values == {"role": "worker", "age_group": "adult"}
    assert label.provenance.attributes.scores == {"role": 0.97, "age_group": 0.92}


class _PersonAtWork(_FakeAttributeModel):
    """While the model runs, a person edits the same image from another LabelService (the GUI)."""

    def __init__(self, edit):
        super().__init__({"role": AttributeGuess("worker", 0.97), "perceived_gender": AttributeGuess("male", 0.5)})
        self.edit = edit

    def classify(self, image, channel, queries):
        self.edit()
        return super().classify(image, channel, queries)


def test_a_change_made_while_the_model_runs_is_kept(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["a1"])
    first = _add_label(ds, "a1", {})
    moved = _add_label(ds, "a1", {}, bbox=(0.3, 0.5, 0.2, 0.5))
    gui = _service(tmp_path, ds)

    def edit():
        gui.add_manual("a1", CHANNEL, "2", (0.8, 0.2, 0.1, 0.1), {})
        gui.edit("a1", CHANNEL, moved, bbox=(0.31, 0.5, 0.2, 0.5))

    worker = _service(tmp_path, ds, attribute_model=_PersonAtWork(edit))

    assert worker.suggest_label_attributes("a1", CHANNEL) == 1

    labels = {a.annotation_id: a for a in LabelStorage(ds).load(CHANNEL, "a1").annotations}
    assert sorted(a.class_id for a in labels.values()) == ["1", "1", "2"]  # the car added meanwhile is kept
    assert labels[first].attributes == {"role": "worker"}
    assert labels[moved].bbox == (0.31, 0.5, 0.2, 0.5) and labels[moved].attributes == {}  # moved: not filled


class _BrokenModel(_FakeAttributeModel):
    def load(self):
        raise OSError("weights not downloaded")


def test_a_model_that_cannot_load_stops_the_attributes_run_at_once(tmp_path):
    _schema(tmp_path)
    ds = make_dataset(tmp_path / "ds", ["a1", "a2"])
    _add_label(ds, "a1", {})
    _add_label(ds, "a2", {})
    request = AttributeRequest(paths=(ds,), channel=CHANNEL, config_path=tmp_path / "labels.yaml",
                               model_key="siglip2-so400m")
    with pytest.raises(OSError, match="weights not downloaded"):
        run_label_attributes(request, attribute_model=_BrokenModel())


class _CountingModel(_FakeAttributeModel):
    def classify(self, image, channel, queries):
        raise AssertionError("nothing to fill: the model must not run")


def test_nothing_to_fill_reads_no_image_and_writes_nothing(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["a1", "a2"])
    _add_label(ds, "a1", {"role": "rider", "age_group": "adult", "perceived_gender": "male"})
    _add_label(ds, "a1", {}, class_id="2")  # a car: nothing is suggested for it
    before = (ds / "labels" / CHANNEL / "a1.yaml").read_bytes()
    service = _service(tmp_path, ds, attribute_model=_CountingModel())

    assert service.suggest_label_attributes("a1", CHANNEL) == 0
    assert service.suggest_label_attributes("a2", CHANNEL) == 0  # no labels
    assert (ds / "labels" / CHANNEL / "a1.yaml").read_bytes() == before


def test_the_attributes_only_run_fills_every_dataset_and_its_plan_counts_them(tmp_path):
    _schema(tmp_path)
    ws = tmp_path / "ws"
    ds_a = make_dataset(ws / "dsA", ["a1", "a2"])
    ds_b = make_dataset(ws / "dsB", ["b1"])
    _add_label(ds_a, "a1", {})
    _add_label(ds_b, "b1", {"role": "worker"})
    request = AttributeRequest(paths=(ws,), channel=CHANNEL, config_path=tmp_path / "labels.yaml",
                               model_key="siglip2-so400m")
    targets = open_datasets(ws)

    plans = plan_label_attributes(request, targets)
    report = run_label_attributes(request, targets=targets, attribute_model=_FakeAttributeModel())

    assert [(plan.ref.path.name, plan.total, plan.to_fill) for plan in plans] == [("dsA", 2, 1), ("dsB", 1, 1)]
    # b1 lacks gender and age group, but the model is unsure of one and the box is too small for the other
    assert (report.processed, report.filled, report.errors, report.cancelled) == (3, 1, [], False)
    assert LabelStorage(ds_a).load(CHANNEL, "a1").annotations[0].attributes == {"role": "worker"}
    assert LabelStorage(ds_b).load(CHANNEL, "b1").annotations[0].attributes == {"role": "worker"}
    assert not (ds_a / "labels" / "suggestions").exists()


def test_the_attributes_only_run_refuses_a_schema_without_rules_on_the_channel(tmp_path):
    _schema(tmp_path)
    ds = make_dataset(tmp_path / "ds", ["a1"])
    request = AttributeRequest(paths=(ds,), channel="lwir", config_path=tmp_path / "labels.yaml",
                               model_key="siglip2-so400m")
    with pytest.raises(ValueError, match="suggests no attribute on the lwir channel"):
        run_label_attributes(request, attribute_model=_FakeAttributeModel())


def test_a_runner_given_models_must_get_the_attribute_model_of_its_request(tmp_path):
    _schema(tmp_path)
    ds = make_dataset(tmp_path / "ds", ["a1"])
    pair = (_FakeDetector(), ClassMapper(model_to_schema={1: 1, 2: 2}))
    request = AutolabelRequest(paths=(ds,), channel=CHANNEL, model_key="fake",
                               config_path=tmp_path / "labels.yaml", attribute_model_key="siglip2-so400m")

    with pytest.raises(ValueError, match="is not the request's"):
        run_autolabel(request, detector=pair)
    report = run_autolabel(request, detector=pair, attribute_model=_FakeAttributeModel())

    assert report.processed == 1
    assert SuggestionStore(ds).load("a1").channels[CHANNEL].suggestions[0].attribute_scores == {"role": 0.97}


# ---------------------------------------------------------------------------
# Attribute model helpers
# ---------------------------------------------------------------------------

def test_the_registry_knows_the_default_model_and_refuses_others():
    assert attribute_model_spec("siglip2-so400m").model_id == "google/siglip2-so400m-patch14-384"
    assert create_attribute_model("siglip2-so400m").record()["revision"] is None  # not loaded
    with pytest.raises(ValueError, match="Unknown attribute model"):
        attribute_model_spec("clip")


def test_crops_get_a_margin_and_tiny_boxes_are_skipped():
    image = np.zeros((100, 200, 3), np.uint8)
    crop = _crop(image, (0.5, 0.5, 0.1, 0.2))  # 20 x 20 px box
    assert crop.shape[:2] == (24, 24)
    assert _crop(image, (0.5, 0.5, 0.01, 0.02)) is None  # 2 x 2 px


# ---------------------------------------------------------------------------
# Compute device
# ---------------------------------------------------------------------------

def _pci(root, *devices):
    for index, (vendor, device_class) in enumerate(devices):
        device = root / f"0000:0{index}:00.0"
        device.mkdir(parents=True)
        (device / "vendor").write_text(f"{vendor}\n")
        (device / "class").write_text(f"{device_class}\n")
    return root


def test_an_nvidia_gpu_is_a_display_device_of_nvidia(tmp_path):
    assert nvidia_gpu_present(_pci(tmp_path / "gpu", ("0x8086", "0x060000"), ("0x10de", "0x030000")))
    assert not nvidia_gpu_present(_pci(tmp_path / "audio", ("0x10de", "0x040300")))  # the card's HDMI audio
    assert not nvidia_gpu_present(tmp_path / "missing")


def test_the_warning_tells_the_three_cases_apart():
    assert DeviceCheck(cuda=True, nvidia_gpu=True).warning() is None
    assert "No NVIDIA GPU was found" in DeviceCheck(cuda=False, nvidia_gpu=False).warning()
    unusable = DeviceCheck(cuda=False, nvidia_gpu=True, reason="nvidia-smi: Driver/library version mismatch")
    assert "CUDA cannot use it" in unusable.warning() and "version mismatch" in unusable.warning()
    assert unusable.summary == ("NVIDIA GPU present; CUDA not available: "
                                "nvidia-smi: Driver/library version mismatch")
    assert DeviceCheck(cuda=None, nvidia_gpu=False).summary == "no NVIDIA GPU found; CUDA not checked (torch not loaded)"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cli(*argv) -> int:
    return cli.run(lambda: autolabel_cli.main([str(a) for a in argv]))


def test_the_cli_refuses_the_cpu_unless_allowed_and_detection_options_with_attributes_only(tmp_path, monkeypatch,
                                                                                            capsys):
    _schema(tmp_path)
    ds = make_dataset(tmp_path / "ds", ["a1"])
    _add_label(ds, "a1", {})
    config = tmp_path / "labels.yaml"
    monkeypatch.setattr(compute_device, "check_compute_device",
                        lambda: DeviceCheck(cuda=False, nvidia_gpu=True, reason="torch: no driver"))
    ran = []
    monkeypatch.setattr(autolabel_cli, "run_label_attributes",
                        lambda request, **kwargs: ran.append(request) or autolabel_cli.AttributeReport())

    assert _cli(ds, "--channel", CHANNEL, "--config", config, "--attributes-only") == cli.EXIT_USAGE
    assert "CUDA cannot use it" in capsys.readouterr().err and ran == []
    assert _cli(ds, "--channel", CHANNEL, "--config", config, "--attributes-only", "--allow-cpu") == cli.EXIT_OK
    assert [request.model_key for request in ran] == ["siglip2-so400m"]
    for extra in (["--model", "gdino-base"], ["--threshold", "0"]):
        with pytest.raises(SystemExit) as error:
            _cli(ds, "--channel", CHANNEL, "--config", config, "--attributes-only", *extra)
        assert error.value.code == cli.EXIT_USAGE
    assert "detects nothing: --threshold do not apply" in capsys.readouterr().err
    plain = tmp_path / "plain.yaml"  # a schema without suggest rules: a usage error, before any GPU check
    plain.write_text(yaml.safe_dump({"schema_version": "2.0.1", "classes": [{"id": 1, "name": "person"}]}))
    with pytest.raises(SystemExit) as error:
        _cli(ds, "--channel", CHANNEL, "--config", plain, "--attributes-only", "--dry-run")
    assert error.value.code == cli.EXIT_USAGE
    assert "suggests no attribute on the visible channel" in capsys.readouterr().err


def test_the_cli_suggests_attributes_only_where_the_schema_has_rules(tmp_path):
    _schema(tmp_path)
    parser = autolabel_cli._build_parser()

    def request(*argv):
        args = parser.parse_args([str(tmp_path), "--model", "gdino-base", "--config", str(tmp_path / "labels.yaml"),
                                  *argv])
        return autolabel_cli._request(parser, args)

    assert request("--channel", "visible").attribute_model_key == "siglip2-so400m"
    assert request("--channel", "visible", "--no-attributes").attribute_model_key is None
    assert request("--channel", "lwir").attribute_model_key is None
