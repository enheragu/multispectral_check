"""backend.utils.cli: the bootstrap every command-line tool shares.

Parsing defaults, logging setup, target listing with --only, the Ctrl+C cancel event and
the exit codes are tested on real datasets and a real SIGINT, through the same calls a
script makes.
"""
import os
import signal
import sys
import time
from pathlib import Path

import pytest
import yaml

from backend.services import dataset_lock
from backend.services.dataset_lock import LockRefusal, LockSkip
from backend.services.worker_limits import WorkerLimits
from backend.utils import cli
from common import crash_reporter, log_utils
from config import get_config
from lock_helpers import hold_in_subprocess
from viewer_harness import make_dataset


@pytest.fixture
def workspace(tmp_path):
    """ws/solo (standalone dataset) and ws/col/{x,y} (collection)."""
    ws = tmp_path / "ws"
    make_dataset(ws / "solo", ["s1", "s2"])
    make_dataset(ws / "col" / "x", ["x1"])
    make_dataset(ws / "col" / "y", ["y1", "y2"])
    return ws


@pytest.fixture(autouse=True)
def log_state(monkeypatch, tmp_path):
    """Restore the global log level and log file after the test; configure() writes its
    default CLI log under tmp_path/project instead of the repository's logs/."""
    monkeypatch.setattr(log_utils, "_LOG_LEVEL", log_utils._LOG_LEVEL)
    monkeypatch.setattr(log_utils, "_LOG_FILE", None)
    monkeypatch.setattr(cli, "_PROJECT_ROOT", tmp_path / "project")
    yield
    if log_utils._LOG_FILE is not None:
        log_utils._LOG_FILE.close()


def _parser():
    return cli.build_parser("test tool", workers=WorkerLimits.calculate().calibration_detect, limit=True)


def test_defaults_take_workers_from_worker_limits(tmp_path):
    args = _parser().parse_args([str(tmp_path)])
    assert args.workers == WorkerLimits.calculate().calibration_detect
    assert args.paths == [tmp_path]
    assert args.only == []
    assert args.limit == 0
    assert not args.dry_run and not args.verbose and not args.quiet
    assert args.log_file is None


def test_only_is_repeatable_and_not_shared_between_parses(tmp_path):
    parser = _parser()
    args = parser.parse_args([str(tmp_path), "--only", "x", "--only", "y*"])
    assert args.only == ["x", "y*"]
    assert parser.parse_args([str(tmp_path)]).only == []


@pytest.mark.parametrize("argv", [
    ["--workers", "0"],
    ["--limit", "-1"],
    ["-v", "-q"],
    [],
])
def test_bad_arguments_exit_with_usage(tmp_path, argv):
    paths = [str(tmp_path)] if argv else []
    with pytest.raises(SystemExit) as exc:
        _parser().parse_args(paths + argv)
    assert exc.value.code == cli.EXIT_USAGE


def test_resolve_targets_lists_every_dataset_once(workspace):
    # The workspace and one of its collections overlap: each dataset is listed once.
    args = _parser().parse_args([str(workspace), str(workspace / "col")])
    refs = cli.resolve_targets(args)
    assert sorted(ref.path.name for ref in refs) == ["solo", "x", "y"]


def test_only_filters_targets(workspace):
    args = _parser().parse_args([str(workspace), "--only", "col/y", "--only", "solo"])
    refs = cli.resolve_targets(args)
    assert sorted(ref.path.name for ref in refs) == ["solo", "y"]


def test_no_matching_target_exits_with_usage(workspace):
    args = _parser().parse_args([str(workspace), "--only", "nothing*"])
    with pytest.raises(SystemExit) as exc:
        cli.resolve_targets(args)
    assert exc.value.code == cli.EXIT_USAGE


def test_missing_folder_exits_with_usage(tmp_path):
    args = _parser().parse_args([str(tmp_path / "missing")])
    with pytest.raises(SystemExit) as exc:
        cli.resolve_targets(args)
    assert exc.value.code == cli.EXIT_USAGE


def test_configure_verbose_enables_debug(tmp_path, capsys):
    log_utils.set_log_level("INFO")
    log_utils.log_debug("before-verbose")
    cli.configure(_parser().parse_args([str(tmp_path), "-v"]))
    log_utils.log_debug("after-verbose")
    err = capsys.readouterr().err
    assert "before-verbose" not in err
    assert "after-verbose" in err


def test_configure_log_file_mirrors_the_log(tmp_path):
    log_file = tmp_path / "run.log"
    cli.configure(_parser().parse_args([str(tmp_path), "--log-file", str(log_file)]))
    log_utils.log_info("to-the-file")
    assert "to-the-file" in log_file.read_text(encoding="utf-8")
    assert not (tmp_path / "project" / "logs").exists(), "--log-file replaces the default CLI log"


def test_configure_without_log_file_writes_a_cli_log_and_leaves_the_session_log(tmp_path, monkeypatch):
    logs = tmp_path / "project" / "logs"
    logs.mkdir(parents=True)
    (logs / "session_gui.log").write_text("gui session\n", encoding="utf-8")
    (logs / "latest.log").symlink_to("session_gui.log")
    monkeypatch.setattr(crash_reporter, "_previous_unclean_log", None)

    cli.configure(_parser().parse_args([str(tmp_path)]))
    log_utils.log_info("to-the-cli-log")

    cli_logs = list(logs.glob(f"cli_{Path(sys.argv[0]).stem}_*.log"))
    assert len(cli_logs) == 1
    assert "to-the-cli-log" in cli_logs[0].read_text(encoding="utf-8")
    assert (logs / "latest.log").resolve() == (logs / "session_gui.log").resolve()
    assert (logs / "session_gui.log").read_text(encoding="utf-8") == "gui session\n"
    assert crash_reporter.previous_session_unclean() is None


def test_run_returns_main_code():
    assert cli.run(lambda: cli.EXIT_OK) == cli.EXIT_OK
    assert cli.run(lambda: cli.EXIT_FAILURES) == cli.EXIT_FAILURES


def test_run_maps_unexpected_exception_to_failures(capsys):
    def main():
        raise RuntimeError("boom")

    assert cli.run(main) == cli.EXIT_FAILURES
    assert "RuntimeError: boom" in capsys.readouterr().err


def test_run_lets_usage_errors_through(workspace):
    def main():
        cli.resolve_targets(_parser().parse_args([str(workspace), "--only", "nothing*"]))
        return cli.EXIT_OK

    with pytest.raises(SystemExit) as exc:
        cli.run(main)
    assert exc.value.code == cli.EXIT_USAGE


def test_set_cancel_event_makes_run_return_interrupted():
    previous = signal.getsignal(signal.SIGINT)

    def main():
        cli.cancel_event().set()
        return cli.EXIT_OK

    assert cli.run(main) == cli.EXIT_INTERRUPTED
    assert signal.getsignal(signal.SIGINT) is previous


def test_first_ctrl_c_sets_the_event_and_second_aborts():
    previous = signal.getsignal(signal.SIGINT)
    seen = {}

    def main():
        cancel = cli.cancel_event()
        assert cli.cancel_event() is cancel
        os.kill(os.getpid(), signal.SIGINT)
        seen["first"] = cancel.wait(5)
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(5)  # the handler raises KeyboardInterrupt here
        seen["second"] = "not raised"
        return cli.EXIT_OK

    assert cli.run(main) == cli.EXIT_INTERRUPTED
    assert seen == {"first": True}
    assert signal.getsignal(signal.SIGINT) is previous


def test_configure_names_the_process_as_a_cli_in_dataset_locks(workspace, tmp_path):
    cli.configure(_parser().parse_args([str(tmp_path)]))
    solo = workspace / "solo"
    with dataset_lock.acquire([solo]):
        holder = yaml.safe_load((solo / get_config().dataset_lock_filename).read_text(encoding="utf-8"))
    assert holder["kind"] == "cli"
    assert holder["tool"] == Path(sys.argv[0]).stem


@pytest.mark.parametrize("cancelled, failures, in_use, expected", [
    (False, 0, 0, cli.EXIT_OK),
    (False, 0, 2, cli.EXIT_LOCKED_OUT),
    (False, 1, 2, cli.EXIT_FAILURES),
    (True, 1, 2, cli.EXIT_INTERRUPTED),
    (True, 0, 0, cli.EXIT_INTERRUPTED),
])
def test_exit_code_precedence(cancelled, failures, in_use, expected):
    assert cli.exit_code(cancelled, failures, in_use) == expected


def test_print_locked_out_names_the_holder_and_the_fix(workspace, capsys):
    target = workspace / "col" / "y"
    with hold_in_subprocess([target], tool="autolabel_cli") as proc:
        skip = dataset_lock.acquire_or_skip(target)
    assert skip.refusal is LockRefusal.IN_USE
    cli.print_locked_out({target: skip})
    err = capsys.readouterr().err
    assert "autolabel_cli" in err and f"pid {proc.pid}" in err
    assert "Close them in the viewer" in err and "--only y" in err


def test_print_locked_out_explains_a_lock_from_another_host(workspace, capsys):
    holder = dataset_lock.LockHolder(kind="gui", tool="viewer", pid=7, host="other-host",
                                     user="someone", app_version="0.1.0")
    cli.print_locked_out({workspace / "solo": LockSkip(LockRefusal.FOREIGN, holder=holder)})
    err = capsys.readouterr().err
    assert "another host" in err and get_config().dataset_lock_filename in err


def test_print_locked_out_explains_a_dataset_that_cannot_be_locked(workspace, capsys):
    solo = workspace / "solo"
    solo.chmod(0o555)
    try:
        skip = dataset_lock.acquire_or_skip(solo)
    finally:
        solo.chmod(0o755)
    assert skip.refusal is LockRefusal.UNAVAILABLE
    cli.print_locked_out({solo: skip})
    err = capsys.readouterr().err
    assert "cannot be locked" in err and "writable" in err and "--only solo" in err


def test_a_read_only_dataset_probes_unavailable_before_its_run(workspace):
    solo = workspace / "solo"
    solo.chmod(0o555)
    try:
        skip = dataset_lock.probe_skip(solo)  # no lock file yet: the run could not create it
    finally:
        solo.chmod(0o755)
    assert skip.refusal is LockRefusal.UNAVAILABLE
    assert cli.locked_out_tag(skip) == "cannot be locked"
    assert dataset_lock.probe_skip(solo) is None


@pytest.mark.parametrize("refusal, tag", [(LockRefusal.IN_USE, "in use"),
                                          (LockRefusal.FOREIGN, "locked on another host"),
                                          (LockRefusal.UNAVAILABLE, "cannot be locked")])
def test_locked_out_tag_is_readable(refusal, tag):
    assert cli.locked_out_tag(LockSkip(refusal)) == tag
    # The one-line listing and the detailed report word a refusal alike
    assert LockSkip(refusal, detail="Read-only file system").describe().startswith(f"{tag} ")


def test_resolve_targets_warns_about_a_held_target(workspace, capsys):
    target = workspace / "col" / "y"
    with hold_in_subprocess([target]) as proc:
        refs = cli.resolve_targets(_parser().parse_args([str(workspace)]))
    assert sorted(ref.path.name for ref in refs) == ["solo", "x", "y"]
    warnings = [line for line in capsys.readouterr().err.splitlines() if "WARNING" in line]
    assert len(warnings) == 1
    assert str(target) in warnings[0] and f"pid {proc.pid}" in warnings[0]
