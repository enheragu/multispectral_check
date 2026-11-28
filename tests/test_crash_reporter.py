"""Tests for the crash-bundle reporter and the log-file sink."""
import sys
import zipfile

from common import crash_reporter, log_utils
from common.crash_reporter import build_crash_bundle, build_report_bundle


def _exc_info():
    try:
        raise ValueError("boom-xyz")
    except ValueError:
        return sys.exc_info()


def test_bundle_contains_traceback_logs_and_info(tmp_path):
    log = tmp_path / "mylog.log"
    log.write_text("hello log\n")
    bundle = build_crash_bundle(
        _exc_info(),
        dest_dir=tmp_path / "cr",
        version="9.9.9",
        commit="abc123",
        log_files=[log],
        timestamp="20260101_000000",
    )
    assert bundle.name == "crash_9.9.9_20260101_000000.zip"
    with zipfile.ZipFile(bundle) as z:
        names = z.namelist()
        assert {"traceback.txt", "system_info.txt", "mylog.log"} <= set(names)
        assert "boom-xyz" in z.read("traceback.txt").decode()
        info = z.read("system_info.txt").decode()
        assert "9.9.9" in info and "abc123" in info


def test_bundle_disambiguates_colliding_filenames(tmp_path):
    a = tmp_path / "a" / ".coverage"
    a.parent.mkdir()
    a.write_text("x")
    b = tmp_path / "b" / ".coverage"
    b.parent.mkdir()
    b.write_text("y")
    bundle = build_crash_bundle(
        _exc_info(), dest_dir=tmp_path, version="1", log_files=[a, b], timestamp="t"
    )
    with zipfile.ZipFile(bundle) as z:
        coverage_members = [n for n in z.namelist() if "coverage" in n]
        assert len(coverage_members) == 2  # both attached, names disambiguated


def test_missing_files_are_skipped(tmp_path):
    bundle = build_crash_bundle(
        _exc_info(),
        dest_dir=tmp_path,
        version="1",
        log_files=[tmp_path / "does_not_exist.log"],
        timestamp="t",
    )
    with zipfile.ZipFile(bundle) as z:
        assert "does_not_exist.log" not in z.namelist()
        assert "traceback.txt" in z.namelist()


def test_log_file_sink_mirrors_output(tmp_path):
    path = tmp_path / "session.log"
    try:
        log_utils.set_log_file(path)
        assert log_utils.get_log_file_path() == str(path)
        log_utils.log_info("sink-test-line", "T")
        assert "sink-test-line" in path.read_text()
    finally:
        f = log_utils._LOG_FILE
        log_utils._LOG_FILE = None
        if f is not None:
            f.close()


def test_install_handler_produces_bundle_on_excepthook(tmp_path, monkeypatch):
    # The hook shows a modal dialog; under offscreen with a QApplication already
    # live (from another test) QMessageBox.exec() would block forever, so stub it.
    monkeypatch.setattr(crash_reporter, "_show_dialog", lambda *a, **k: None)
    saved = sys.excepthook
    try:
        sys.excepthook = lambda *a, **k: None  # silence the chained-to hook
        crash_reporter.install_crash_handler(tmp_path, version="2.0.0", commit="")
        sys.excepthook(*_exc_info())
        bundles = list((tmp_path / "reports").glob("crash_2.0.0_*.zip"))
        assert len(bundles) == 1
    finally:
        sys.excepthook = saved


def test_build_report_bundle_on_demand_no_crash(tmp_path):
    # Simulate a project with an existing log on disk.
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "session_x.log").write_text("a previous session line\n")

    bundle = build_report_bundle(tmp_path, "3.1.0", "c0ffee", reason="user clicked report")

    assert bundle.parent == tmp_path / "reports"
    assert bundle.name.startswith("report_3.1.0_")
    with zipfile.ZipFile(bundle) as z:
        names = z.namelist()
        assert "report.txt" in names
        assert "system_info.txt" in names
        assert "session_x.log" in names
        report = z.read("report.txt").decode()
        assert "no crash" in report
        assert "user clicked report" in report


def test_report_survives_a_dangling_latest_log_link(tmp_path):
    """latest.log is a symlink to the newest session log; if that log was deleted, building a
    report must skip the broken link instead of failing."""
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "session_old.log").write_text("still here\n")
    (logs / "latest.log").symlink_to(logs / "session_deleted.log")  # target does not exist

    bundle = build_report_bundle(tmp_path, "3.1.0", "c0ffee", reason="dangling link")

    with zipfile.ZipFile(bundle) as z:
        assert "session_old.log" in z.namelist()


def test_system_info_lists_dependency_versions():
    """The report must say which OpenCV/numpy are installed: an untested OpenCV major version
    silently broke chessboard detection once, and the report did not show it."""
    import importlib.metadata as md

    info = crash_reporter._system_info("1.0.0", "abc")
    assert "packages:" in info
    assert f"numpy: {md.version('numpy')}" in info
    cv_lines = [line for line in info.splitlines() if line.strip().startswith("opencv")]
    assert cv_lines, "the installed OpenCV wheel must be listed"
