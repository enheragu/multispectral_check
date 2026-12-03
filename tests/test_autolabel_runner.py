"""autolabel_runner: the batch loop shared by the GUI and the CLI (fake detector, no model).

Real datasets and collections on disk, real LabelService and dataset locks; only the
detector is faked, through the runner's detector parameter or detector_factory.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from backend.dataset_loader import DatasetLoader
from backend.services.collection import open_datasets
from backend.services.dataset_lock import LockRefusal
from backend.services.labels import autolabel_runner
from backend.services.labels.autolabel_runner import (
    AutolabelRequest, ImageError, plan_autolabel, run_autolabel,
)
from backend.services.labels.detection.base import (
    ClassMapper, DetectionModel, DetectionResult, ModelInfo,
)
from backend.services.labels.label_service import LabelService
from backend.services.labels.label_storage import LabelStorage
from backend.services.labels.label_types import Annotation, AnnotationSource
from backend.services.labels.suggestion_store import SuggestionStore
from backend.services.progress_reporter import ProgressReporter
from common.provenance import ORIGIN_GUI
from lock_helpers import hold_in_subprocess
from viewer_harness import make_dataset

SCHEMA = {
    "schema_version": "2.0.0",
    "classes": [{"id": 1, "name": "person"}, {"id": 2, "name": "car"}],
}
PERSON = DetectionResult(class_id=1, class_name="person", bbox=(0.5, 0.5, 0.2, 0.4),
                         confidence=0.9, phrase="person")
CAR = DetectionResult(class_id=2, class_name="car", bbox=(0.2, 0.2, 0.1, 0.1),
                      confidence=0.8, phrase="car")


class _FakeDetector(DetectionModel):
    """Returns one person per image; records the images it saw, loads and unloads.

    fail_on: call numbers (1-based) that raise instead of detecting.
    """

    def __init__(self, fail_on=()):
        self.calls = 0
        self.fail_on = set(fail_on)
        self.loaded = 0
        self.unloaded = 0
        self.on_detect = lambda: None

    def detect(self, image, confidence_threshold=None):
        self.calls += 1
        self.on_detect()
        if self.calls in self.fail_on:
            raise RuntimeError(f"detector failed on call {self.calls}")
        return [PERSON]

    def get_model_info(self):
        return ModelInfo(name="fake", version="0", source="test", confidence_threshold=0.3,
                         key="fake", revision="r1")

    @property
    def supported_class_ids(self):
        return [1, 2]

    @property
    def class_names(self):
        return {1: "person", 2: "car"}

    def load(self):
        self.loaded += 1

    def unload(self):
        self.unloaded += 1


def _schema(tmp_path, schema=SCHEMA) -> Path:
    path = tmp_path / "labels.yaml"
    path.write_text(yaml.safe_dump(schema), encoding="utf-8")
    return path


def _request(tmp_path, *paths, **kwargs) -> AutolabelRequest:
    return AutolabelRequest(paths=tuple(paths), channel="visible", model_key="fake",
                            config_path=tmp_path / "labels.yaml", **kwargs)


def _pair(detector=None):
    return (detector or _FakeDetector(), ClassMapper(model_to_schema={1: 1, 2: 2}))


def _suggested_bases(ds: Path):
    return SuggestionStore(ds).bases()


def _runs(ds: Path):
    return list(SuggestionStore(ds).runs().values())


def _files(root: Path):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def test_a_collection_gets_suggestions_in_every_child(tmp_path):
    _schema(tmp_path)
    col = tmp_path / "col"
    a = make_dataset(col / "a", ["a1", "a2"])
    b = make_dataset(col / "b", ["b1"])

    report = run_autolabel(_request(tmp_path, col), detector=_pair())

    assert (report.processed, report.suggested, report.skipped, report.errors) == (3, 3, 0, [])
    assert _suggested_bases(a) == ["a1", "a2"] and _suggested_bases(b) == ["b1"]
    assert sorted(report.runs) == [a, b]
    for ds in (a, b):
        [run] = _runs(ds)
        assert run.run_id == report.runs[ds]
        assert (run.origin, run.channel, run.scope, run.images, run.errors, run.cancelled) == (
            "cli", "visible", "missing", len(_suggested_bases(ds)), 0, False)
        assert run.finished is not None
        stored = SuggestionStore(ds).load(_suggested_bases(ds)[0]).channels
        assert list(stored) == ["visible"]  # only the requested channel


def test_scope_missing_skips_the_images_with_suggestions(tmp_path):
    _schema(tmp_path)
    ds = make_dataset(tmp_path / "ds", ["b1", "b2"])
    run_autolabel(_request(tmp_path, ds), detector=_pair())
    make_dataset(ds, ["b1", "b2", "b3"])

    detector = _FakeDetector()
    report = run_autolabel(_request(tmp_path, ds), detector=_pair(detector))

    assert detector.calls == 1
    assert (report.processed, report.skipped) == (1, 2)
    assert _suggested_bases(ds) == ["b1", "b2", "b3"]
    [plan] = plan_autolabel(_request(tmp_path, ds), open_datasets(ds), detector=_pair())
    assert (plan.total, plan.with_suggestions, plan.outdated, plan.to_process) == (3, 3, 0, [])


class _PersonAndCar(_FakeDetector):
    def detect(self, image, confidence_threshold=None):
        super().detect(image, confidence_threshold)
        return [PERSON, CAR]


def _service_on(tmp_path, ds: Path) -> LabelService:
    service = LabelService()
    service.load_config(tmp_path / "labels.yaml")
    [ref] = open_datasets(ds)
    service.open(ref.path, ref.loader)
    return service


def test_scope_missing_detects_again_a_cleared_image_and_its_rejections_still_filter(tmp_path):
    _schema(tmp_path)
    ds = make_dataset(tmp_path / "ds", ["b1", "b2"])
    run_autolabel(_request(tmp_path, ds), detector=_pair(_PersonAndCar()))
    service = _service_on(tmp_path, ds)
    car = next(s for s in service.pending("b1", "visible") if s.class_id == "2")
    assert service.reject("b1", "visible", car.suggestion_id)
    service.clear_suggestions(["b1"])  # "Clear suggestions…" keeping the rejections

    [plan] = plan_autolabel(_request(tmp_path, ds), open_datasets(ds), detector=_pair())
    assert (plan.with_suggestions, plan.to_process) == (1, ["b1"])  # the dialog's counts too
    detector = _PersonAndCar()
    report = run_autolabel(_request(tmp_path, ds), detector=_pair(detector))

    assert (detector.calls, report.processed, report.suggested) == (1, 1, 1)
    assert sorted((s.class_id, s.status.value)
                  for s in SuggestionStore(ds).load("b1").channels["visible"].suggestions) \
        == [("1", "pending"), ("2", "rejected")]  # the car is not proposed again


def test_scope_missing_skips_an_image_whose_suggestions_were_all_rejected(tmp_path):
    _schema(tmp_path)
    ds = make_dataset(tmp_path / "ds", ["b1", "b2"])
    run_autolabel(_request(tmp_path, ds), detector=_pair())
    service = _service_on(tmp_path, ds)
    [person] = service.pending("b1", "visible")
    assert service.reject("b1", "visible", person.suggestion_id)  # one by one, no clear

    [plan] = plan_autolabel(_request(tmp_path, ds), open_datasets(ds), detector=_pair())
    detector = _FakeDetector()
    report = run_autolabel(_request(tmp_path, ds), detector=_pair(detector))

    assert (plan.with_suggestions, plan.to_process) == (2, [])
    assert (detector.calls, report.processed, report.skipped) == (0, 0, 2)


def test_a_later_run_does_not_propose_a_box_saved_with_another_class(tmp_path):
    _schema(tmp_path)
    ds = make_dataset(tmp_path / "ds", ["b1"])
    run_autolabel(_request(tmp_path, ds), detector=_pair())
    service = _service_on(tmp_path, ds)
    [person] = service.pending("b1", "visible")
    label_id = service.accept_edited("b1", "visible", person.suggestion_id, class_id="2",
                                     bbox=person.bbox, attributes={})
    service.close()

    for _ in range(2):
        report = run_autolabel(_request(tmp_path, ds, scope="all"), detector=_pair())
        assert (report.processed, report.suggested) == (1, 0)
        stored = SuggestionStore(ds).load("b1").channels["visible"].suggestions
        assert [(s.class_id, s.status.value, s.covers) for s in stored] == [
            ("1", "edited", None), ("1", "covered", {"label_id": label_id, "iou": 1.0})]


def test_scope_outdated_relabels_after_a_schema_change(tmp_path):
    _schema(tmp_path)
    ds = make_dataset(tmp_path / "ds", ["b1", "b2"])
    run_autolabel(_request(tmp_path, ds), detector=_pair())
    make_dataset(ds, ["b1", "b2", "b3"])  # b3 has no suggestions: not outdated

    unchanged = run_autolabel(_request(tmp_path, ds, scope="outdated"), detector=_pair())
    assert (unchanged.processed, unchanged.runs) == (0, {})

    _schema(tmp_path, {**SCHEMA, "classes": [*SCHEMA["classes"], {"id": 3, "name": "bike"}]})
    [plan] = plan_autolabel(_request(tmp_path, ds, scope="outdated"), open_datasets(ds), detector=_pair())
    assert (plan.with_suggestions, plan.outdated, plan.to_process) == (2, 2, ["b1", "b2"])

    detector = _FakeDetector()
    report = run_autolabel(_request(tmp_path, ds, scope="outdated"), detector=_pair(detector))

    assert (detector.calls, report.processed, report.skipped) == (2, 2, 1)
    assert _suggested_bases(ds) == ["b1", "b2"]
    [plan] = plan_autolabel(_request(tmp_path, ds, scope="outdated"), open_datasets(ds), detector=_pair())
    assert plan.outdated == 0


class _NewWeights(_FakeDetector):
    """Same model key, new weights: the revision is known only once loaded."""

    def get_model_info(self):
        return ModelInfo(name="fake", version="0", source="test", confidence_threshold=0.3,
                         key="fake", revision="r2" if self.loaded else None)


def test_scope_outdated_loads_the_model_first_to_see_new_weights(tmp_path):
    _schema(tmp_path)
    ds = make_dataset(tmp_path / "ds", ["b1"])
    run_autolabel(_request(tmp_path, ds), detector=_pair())  # revision r1

    [plan] = plan_autolabel(_request(tmp_path, ds, scope="outdated"), open_datasets(ds),
                            detector=_pair(_NewWeights()))
    assert plan.outdated == 0  # the dry run never loads the model
    report = run_autolabel(_request(tmp_path, ds, scope="outdated"), detector=_pair(_NewWeights()))

    assert report.processed == 1
    assert _runs(ds)[-1].model["revision"] == "r2"


def test_a_failing_image_is_recorded_and_the_run_goes_on(tmp_path):
    _schema(tmp_path)
    ds = make_dataset(tmp_path / "ds", ["b1", "b2", "b3"])

    report = run_autolabel(_request(tmp_path, ds), detector=_pair(_FakeDetector(fail_on={2})))

    assert report.errors == [ImageError(ds, "b2", "detector failed on call 2")]
    assert (report.processed, report.cancelled) == (2, False)
    assert _suggested_bases(ds) == ["b1", "b3"]
    [run] = _runs(ds)
    assert (run.images, run.errors, run.cancelled) == (2, 1, False)


def test_cancel_through_the_reporter_stops_and_is_recorded_in_the_run(tmp_path):
    _schema(tmp_path)
    col = tmp_path / "col"
    a = make_dataset(col / "a", ["a1", "a2", "a3"])
    b = make_dataset(col / "b", ["b1"])
    cancel = []
    detector = _FakeDetector()
    detector.on_detect = lambda: cancel.append(True)  # cancel once the first image is detected
    reporter = ProgressReporter(use_tqdm=False, cancel_check=lambda: bool(cancel))

    report = run_autolabel(_request(tmp_path, col), detector=_pair(detector), reporter=reporter)

    assert (detector.calls, report.processed, report.cancelled) == (1, 1, True)
    assert _suggested_bases(a) == ["a1"]
    [run] = _runs(a)
    assert (run.images, run.cancelled) == (1, True) and run.finished is not None
    assert list(report.runs) == [a]
    assert not (b / "labels").exists()  # the next dataset is never started


def test_writes_only_suggestions_and_runs_never_labels_nor_the_app_home(tmp_path):
    _schema(tmp_path)
    ds = make_dataset(tmp_path / "ds", ["b1", "b2"])
    storage = LabelStorage(ds)
    storage.add("visible", "b1", Annotation(class_id="1", bbox=(0.5, 0.5, 0.2, 0.4),
                                            source=AnnotationSource.MANUAL))
    label_file = storage.label_path("visible", "b1")
    before = (label_file.read_bytes(), label_file.stat().st_mtime_ns)
    home = tmp_path / "home"  # where the autouse isolated_app_home fixture points HOME
    home_before = _files(home) if home.exists() else []

    report = run_autolabel(_request(tmp_path, ds), detector=_pair())

    assert report.processed == 2
    assert (label_file.read_bytes(), label_file.stat().st_mtime_ns) == before
    assert not (ds / "labels" / "lwir").exists()
    assert _files(ds / "labels") == ["autolabel_runs.yaml", "suggestions/b1.yaml",
                                     "suggestions/b2.yaml", "visible/b1.yaml"]
    assert (_files(home) if home.exists() else []) == home_before
    # The person's label covers the same-class suggestion of b1.
    [plan] = plan_autolabel(_request(tmp_path, ds), open_datasets(ds), detector=_pair())
    assert plan.labelled == 1


def test_trashed_images_are_skipped(tmp_path):
    _schema(tmp_path)
    ds = make_dataset(tmp_path / "ds", ["b1", "b2", "b3"])
    assert DatasetLoader(str(ds)).delete_entry("b2", {"reason": "blurry", "auto": False})

    detector = _FakeDetector()
    report = run_autolabel(_request(tmp_path, ds, scope="all"), detector=_pair(detector))

    assert (detector.calls, report.processed) == (2, 2)
    assert _suggested_bases(ds) == ["b1", "b3"]


def test_a_child_held_by_another_process_is_skipped_untouched(tmp_path):
    _schema(tmp_path)
    col = tmp_path / "col"
    a = make_dataset(col / "a", ["a1"])
    b = make_dataset(col / "b", ["b1"])

    with hold_in_subprocess([b]) as proc:
        [plan_a, plan_b] = plan_autolabel(_request(tmp_path, col), open_datasets(col), detector=_pair())
        assert plan_a.locked_out is None and plan_b.locked_out.holder.pid == proc.pid
        assert plan_b.locked_out.refusal is LockRefusal.IN_USE
        assert not (a / "labels").exists()  # the dry run writes nothing

        report = run_autolabel(_request(tmp_path, col), detector=_pair())

    assert _suggested_bases(a) == ["a1"]
    assert not (b / "labels" / "suggestions").exists()
    assert not (b / "labels" / "autolabel_runs.yaml").exists()
    assert list(report.locked_out) == [b] and report.locked_out[b].holder.pid == proc.pid
    assert list(report.runs) == [a]


def test_a_child_that_cannot_be_locked_is_skipped_and_the_run_goes_on(tmp_path):
    _schema(tmp_path)
    col = tmp_path / "col"
    a = make_dataset(col / "a", ["a1"])
    b = make_dataset(col / "b", ["b1"])
    c = make_dataset(col / "c", ["c1"])
    b.chmod(0o555)  # read-only: its lock file cannot be created
    try:
        report = run_autolabel(_request(tmp_path, col), detector=_pair())
    finally:
        b.chmod(0o755)

    assert list(report.locked_out) == [b]
    assert report.locked_out[b].refusal is LockRefusal.UNAVAILABLE
    assert sorted(report.runs) == [a, c] and report.processed == 2
    assert not (b / "labels").exists()


def test_without_a_detector_the_request_model_is_created_and_unloaded(tmp_path, monkeypatch):
    _schema(tmp_path)
    ds = make_dataset(tmp_path / "ds", ["b1"])
    created = []

    def fake_create(key, *, label_config, file_path, confidence_threshold):
        created.append((key, sorted(c.name for c in label_config.classes.values()),
                        file_path, confidence_threshold))
        detector = _FakeDetector()
        created.append(detector)
        return _pair(detector)

    monkeypatch.setattr(autolabel_runner, "create_detector", fake_create)
    request = AutolabelRequest(paths=(ds,), channel="visible", model_key="yolo-custom",
                               config_path=_schema(tmp_path), weights=tmp_path / "w.pt",
                               confidence_threshold=0.4, origin=ORIGIN_GUI)

    report = run_autolabel(request)

    assert created[0] == ("yolo-custom", ["car", "person"], str(tmp_path / "w.pt"), 0.4)
    assert (report.processed, created[1].loaded, created[1].unloaded) == (1, 1, 1)
    assert _runs(ds)[0].origin == "gui"


def test_a_threshold_with_a_shared_detector_is_refused(tmp_path):
    _schema(tmp_path)
    ds = make_dataset(tmp_path / "ds", ["b1"])
    request = _request(tmp_path, ds, confidence_threshold=0.4)  # the shared detector keeps its own

    with pytest.raises(ValueError, match="confidence threshold"):
        run_autolabel(request, detector=_pair())
    with pytest.raises(ValueError, match="confidence threshold"):
        plan_autolabel(request, open_datasets(ds), detector=_pair())
    assert not (ds / "labels").exists()


def test_a_shared_detector_is_not_unloaded(tmp_path):
    _schema(tmp_path)
    ds = make_dataset(tmp_path / "ds", ["b1"])
    detector = _FakeDetector()

    run_autolabel(_request(tmp_path, ds), detector=_pair(detector))

    assert detector.unloaded == 0


def test_the_vram_share_is_applied_once_and_torch_only_imported_for_it(tmp_path, monkeypatch):
    _schema(tmp_path)
    col = tmp_path / "col"
    make_dataset(col / "a", ["a1"])
    make_dataset(col / "b", ["b1"])
    fractions = []
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(
        is_available=lambda: True, set_per_process_memory_fraction=fractions.append))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    run_autolabel(_request(tmp_path, col), detector=_pair())
    assert fractions == []

    run_autolabel(_request(tmp_path, col, scope="all", vram_fraction=0.5), detector=_pair())
    assert fractions == [0.5]


def _record_vram(monkeypatch, events):
    """A fake torch whose memory limit appends ("vram", fraction) to *events*."""
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(
        is_available=lambda: True,
        set_per_process_memory_fraction=lambda fraction: events.append(("vram", fraction))))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)


class _LoadRecorder(_FakeDetector):
    def __init__(self, events):
        super().__init__()
        self.events = events

    def load(self):
        super().load()
        self.events.append(("load", None))


@pytest.mark.parametrize("scope", ["missing", "outdated", "all"])
def test_the_vram_share_is_applied_right_before_the_model_loads(tmp_path, monkeypatch, scope):
    _schema(tmp_path)
    ds = make_dataset(tmp_path / "ds", ["b1"])
    run_autolabel(_request(tmp_path, ds), detector=_pair())  # suggestions, for scope outdated
    make_dataset(ds, ["b1", "b2"])  # b2 without suggestions, for scope missing
    (tmp_path / "labels.yaml").write_text(yaml.safe_dump({**SCHEMA, "schema_version": "2.0.1"}),
                                          encoding="utf-8")
    events = []
    _record_vram(monkeypatch, events)

    run_autolabel(_request(tmp_path, ds, scope=scope, vram_fraction=0.5),
                  detector=_pair(_LoadRecorder(events)))

    assert events[:2] == [("vram", 0.5), ("load", None)]
    assert events.count(("vram", 0.5)) == 1


def test_the_vram_share_and_the_model_wait_for_a_dataset_that_can_be_locked(tmp_path, monkeypatch):
    _schema(tmp_path)
    ds = make_dataset(tmp_path / "ds", ["b1"])
    events = []
    _record_vram(monkeypatch, events)
    detector = _LoadRecorder(events)

    with hold_in_subprocess([ds]):
        for scope in ("missing", "outdated", "all"):
            report = run_autolabel(_request(tmp_path, ds, scope=scope, vram_fraction=0.5),
                                   detector=_pair(detector))
            assert list(report.locked_out) == [ds]

    assert events == []  # CUDA is not initialised when every dataset is locked out


@pytest.mark.parametrize("kwargs", [
    {"channel": "rgb"}, {"scope": "some"}, {"origin": "cron"}, {"pause_s": -1}, {"vram_fraction": 0},
    {"vram_fraction": 1.5},
])
def test_an_invalid_request_is_refused(tmp_path, kwargs):
    fields = {"paths": (tmp_path,), "channel": "visible", "model_key": "fake",
              "config_path": tmp_path / "labels.yaml", **kwargs}
    with pytest.raises(ValueError):
        AutolabelRequest(**fields)


def test_a_path_that_is_not_a_folder_is_refused(tmp_path):
    _schema(tmp_path)
    with pytest.raises(ValueError):
        run_autolabel(_request(tmp_path, tmp_path / "missing"), detector=_pair())
