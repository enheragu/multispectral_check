"""scripts/autolabel_cli.py: the autolabel command on real datasets, through cli.run as the
script runs it; only the detector is faked (autolabel_runner's detector_factory call)."""
import importlib.util
from pathlib import Path

import pytest
import yaml

from backend.services.labels import autolabel_runner
from backend.services.labels.detection.base import (
    ClassMapper, DetectionModel, DetectionResult, ModelInfo,
)
from backend.services.labels.suggestion_store import SuggestionStore
from backend.utils import cli
from common import log_utils, provenance
from config import get_config
from lock_helpers import hold_in_subprocess
from viewer_harness import make_dataset

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "autolabel_cli.py"
_spec = importlib.util.spec_from_file_location("autolabel_cli", _SCRIPT)
autolabel_cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(autolabel_cli)

SCHEMA = {
    "schema_version": "2.0.0",
    "classes": [{"id": 1, "name": "person"}, {"id": 2, "name": "car"}],
}


class _FakeDetector(DetectionModel):
    """One person per image; detect() calls whose number (1-based) is in fail_on raise."""

    def __init__(self, fail_on=()):
        self.fail_on = set(fail_on)
        self.calls = 0
        self.unloaded = 0

    def detect(self, image, confidence_threshold=None):
        self.calls += 1
        if self.calls in self.fail_on:
            raise RuntimeError("bad image")
        return [DetectionResult(class_id=1, class_name="person", bbox=(0.5, 0.5, 0.2, 0.4),
                                confidence=0.9, phrase="person")]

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
        pass

    def unload(self):
        self.unloaded += 1


@pytest.fixture(autouse=True)
def cli_state(monkeypatch, tmp_path):
    """Restore the log level, log file and labeller; the default CLI log goes under
    tmp_path/project instead of the repository's logs/."""
    monkeypatch.setattr(log_utils, "_LOG_LEVEL", log_utils._LOG_LEVEL)
    monkeypatch.setattr(log_utils, "_LOG_FILE", None)
    monkeypatch.setattr(provenance, "_labeller", None)
    monkeypatch.setattr(cli, "_PROJECT_ROOT", tmp_path / "project")
    yield
    if log_utils._LOG_FILE is not None:
        log_utils._LOG_FILE.close()


@pytest.fixture
def workspace(tmp_path):
    """ws/labels_config.yaml (the schema), ws/solo and the collection ws/col/{x,y}."""
    ws = tmp_path / "ws"
    make_dataset(ws / "solo", ["s1", "s2"])
    make_dataset(ws / "col" / "x", ["x1"])
    make_dataset(ws / "col" / "y", ["y1", "y2"])
    (ws / "labels_config.yaml").write_text(yaml.safe_dump(SCHEMA), encoding="utf-8")
    return ws


class _Created(list):
    """The (key, file_path, threshold) and detector of each create_detector call; fail_on
    holds the call numbers of the detectors' detect() that raise."""

    def __init__(self):
        super().__init__()
        self.fail_on = set()


@pytest.fixture
def created(monkeypatch):
    """Fake create_detector, patched where the runner calls it."""
    calls = _Created()

    def fake_create(key, *, label_config, file_path, confidence_threshold):
        detector = _FakeDetector(fail_on=calls.fail_on)
        calls.append(((key, file_path, confidence_threshold), detector))
        return detector, ClassMapper(model_to_schema={1: 1, 2: 2})

    monkeypatch.setattr(autolabel_runner, "create_detector", fake_create)
    return calls


def _run(*argv) -> int:
    return cli.run(lambda: autolabel_cli.main([str(a) for a in argv]))


def _files(root: Path):
    return {p.relative_to(root).as_posix(): p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}


def _suggested(ds: Path):
    return SuggestionStore(ds).bases()


def test_dry_run_prints_the_plan_and_writes_nothing(workspace, capsys):
    before = _files(workspace)

    code = _run(workspace, "--channel", "visible", "--model", "gdino-base", "--dry-run")

    assert code == cli.EXIT_OK
    assert _files(workspace) == before
    out = capsys.readouterr().out
    assert f"{workspace / 'solo'}: 2 of 2 visible image(s) to label (missing)" in out
    assert f"{workspace / 'col' / 'y'}: 2 of 2" in out
    assert "Dry run: 5 image(s) would be labelled with gdino-base; nothing written" in out


@pytest.mark.parametrize("argv", [
    ["--model", "gdino-base"],                                         # no --channel
    ["--channel", "infrared", "--model", "gdino-base"],                # unknown channel
    ["--channel", "visible", "--model", "nope"],                       # unknown model
    ["--channel", "visible", "--model", "yolo-custom"],                # model needs --weights
    ["--channel", "visible", "--model", "gdino-base", "--scope", "x"],
    ["--channel", "visible", "--model", "gdino-base", "--gpu-share", "0"],
    ["--channel", "visible", "--model", "gdino-base", "--threshold", "1.5"],
    ["--channel", "visible", "--model", "gdino-base", "--limit", "3"],
    ["--channel", "visible", "--model", "gdino-base", "--workers", "4"],
    ["--channel", "visible", "--model", "gdino-base", "--config", "missing.yaml"],
    ["--channel", "visible", "--model", "gdino-base", "--only", "nothing*"],
])
def test_usage_errors_exit_2_and_write_nothing(workspace, created, argv):
    before = _files(workspace)
    with pytest.raises(SystemExit) as exc:
        _run(workspace, *argv)
    assert exc.value.code == cli.EXIT_USAGE
    assert _files(workspace) == before
    assert created == []


def test_help_offers_only_the_shared_options_autolabel_supports(capsys):
    with pytest.raises(SystemExit) as exc:
        autolabel_cli.main(["--help"])
    assert exc.value.code == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "--only" in out and "--dry-run" in out
    assert "--limit" not in out and "--workers" not in out


def test_a_run_labels_every_target_with_the_cli_options(workspace, created, capsys):
    weights = workspace / "best.pt"
    weights.write_bytes(b"weights")

    code = _run(workspace, "--channel", "visible", "--model", "yolo-custom", "--weights", weights,
                "--threshold", "0.4", "--labeller", "alice", "-q")

    assert code == cli.EXIT_OK
    [((key, file_path, threshold), detector)] = created
    assert (key, file_path, threshold) == ("yolo-custom", str(weights), 0.4)
    assert detector.unloaded == 1
    assert _suggested(workspace / "solo") == ["s1", "s2"]
    assert _suggested(workspace / "col" / "x") == ["x1"]
    assert _suggested(workspace / "col" / "y") == ["y1", "y2"]
    for ds in (workspace / "solo", workspace / "col" / "x"):
        [run] = SuggestionStore(ds).runs().values()
        assert (run.origin, run.channel, run.scope, run.by) == ("cli", "visible", "missing", "alice")
    assert not (workspace / "solo" / "labels" / "visible").exists(), "suggestions only, never labels"
    out = capsys.readouterr().out
    assert "5 image(s) in 3 dataset(s), 5 new suggestion(s), 0 out of scope, 0 error(s)" in out

    # A second run in scope missing finds nothing to do.
    assert _run(workspace, "--channel", "visible", "--model", "gdino-base", "-q") == cli.EXIT_OK
    assert created[1][1].calls == 0
    assert "0 image(s) in 0 dataset(s), 0 new suggestion(s), 5 out of scope" in capsys.readouterr().out


def test_failed_images_are_listed_and_exit_1(workspace, created, capsys):
    created.fail_on.add(2)

    code = _run(workspace / "solo", "--channel", "visible", "--model", "gdino-base", "-q")

    assert code == cli.EXIT_FAILURES
    assert _suggested(workspace / "solo") == ["s1"]
    out = capsys.readouterr().out
    assert "1 error(s)" in out and f"  {workspace / 'solo'}: s2: bad image" in out


def test_gpu_share_sets_the_vram_fraction_and_the_pause(workspace, created, monkeypatch):
    requests = []
    real_run = autolabel_runner.run_autolabel

    def spy(request, **kwargs):
        requests.append(request)
        return real_run(request, **kwargs)

    monkeypatch.setattr(autolabel_cli, "run_autolabel", spy)
    monkeypatch.setattr(autolabel_runner, "_limit_vram", lambda fraction: None)
    monkeypatch.setattr(autolabel_runner.time, "sleep", lambda seconds: None)

    assert _run(workspace / "solo", "--channel", "lwir", "--model", "gdino-base", "--gpu-share", "0.5",
                "--scope", "all", "--forget-rejected", "-q") == cli.EXIT_OK
    [request] = requests
    assert (request.vram_fraction, request.pause_s) == (0.5, autolabel_cli.GPU_SHARE_PAUSE_S)
    assert (request.channel, request.scope, request.forget_rejected) == ("lwir", "all", True)
    assert request.config_path == workspace / "labels_config.yaml"


def test_a_held_dataset_is_skipped_the_others_written_and_exit_3(workspace, created, capsys):
    held = workspace / "col" / "y"
    with hold_in_subprocess([held]) as proc:
        code = _run(workspace, "--channel", "visible", "--model", "gdino-base", "-q")

    assert code == cli.EXIT_LOCKED_OUT
    assert _suggested(workspace / "solo") == ["s1", "s2"] and _suggested(workspace / "col" / "x") == ["x1"]
    assert not (held / "labels").exists()
    err = capsys.readouterr().err
    assert f"pid {proc.pid}" in err and "--only y" in err


def test_dry_run_with_a_held_dataset_lists_it_writes_nothing_and_exits_0(workspace, capsys):
    held = workspace / "col" / "y"
    lock_file = f"col/y/{get_config().dataset_lock_filename}"  # written by the holder only
    before = _files(workspace)
    with hold_in_subprocess([held]) as proc:
        code = _run(workspace, "--channel", "visible", "--model", "gdino-base", "--dry-run")
        after = _files(workspace)

    assert code == cli.EXIT_OK
    after.pop(lock_file)
    assert after == before
    captured = capsys.readouterr()
    assert (f"{held}: 2 of 2 visible image(s) to label (missing); 0 with suggestions (0 outdated), "
            f"0 labelled  [in use: skipped]") in captured.out
    assert "Dry run: 3 image(s) would be labelled" in captured.out
    assert f"pid {proc.pid}" in captured.err
