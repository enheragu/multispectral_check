"""Tests for the crash-bundle reporter and the log-file sink."""
import os
import sys
import threading
import time
import zipfile
from pathlib import Path

from common import crash_reporter, log_utils
from common.crash_reporter import build_crash_bundle, build_report_bundle
from common.provenance import host_name
from common.version_info import app_commit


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
    # The hook announces the bundle with the GUI's modal dialog; under offscreen with a
    # QApplication already live (from another test) QMessageBox.exec() would block forever, so
    # record it instead.
    shown = []
    monkeypatch.setattr(crash_reporter, "_reported_failures", set())
    saved = sys.excepthook
    try:
        sys.excepthook = lambda *a, **k: None  # silence the chained-to hook
        crash_reporter.install_crash_handler(tmp_path, version="2.0.0", commit="", announce=shown.append)
        sys.excepthook(*_exc_info())
        bundles = list((tmp_path / "reports").glob("crash_2.0.0_*.zip"))
        assert len(bundles) == 1
        assert shown == bundles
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


def _install_quiet_handler(tmp_path, monkeypatch, shown):
    """Install the crash handler with the dialog recorded instead of shown."""
    monkeypatch.setattr(crash_reporter, "_reported_failures", set())
    monkeypatch.setattr(sys, "excepthook", lambda *a, **k: None)  # silence the chained-to hook
    crash_reporter.install_crash_handler(tmp_path, version="2.0.0", commit="", announce=lambda bundle: shown.append(
        (bundle, threading.current_thread() is threading.main_thread())))
    return sys.excepthook


def test_same_failure_writes_one_bundle_and_one_dialog(tmp_path, monkeypatch):
    """An error raised again from the same place (e.g. on every repaint) must not flood the
    reports folder or stack dialogs."""
    shown = []
    hook = _install_quiet_handler(tmp_path, monkeypatch, shown)
    exc = _exc_info()
    hook(*exc)
    hook(*exc)
    assert len(list((tmp_path / "reports").glob("crash_*.zip"))) == 1
    assert len(shown) == 1


def test_keyboard_interrupt_is_not_a_crash(tmp_path, monkeypatch):
    shown = []
    hook = _install_quiet_handler(tmp_path, monkeypatch, shown)
    try:
        raise KeyboardInterrupt
    except KeyboardInterrupt:
        hook(*sys.exc_info())
    assert not (tmp_path / "reports").exists()
    assert shown == []


def test_worker_thread_crash_dialog_runs_on_gui_thread(tmp_path, monkeypatch):
    """PyQt calls the excepthook from the worker thread that raised; building the dialog there
    crashed the process (segfault), so the hook must hand it to the GUI thread."""
    from PyQt6.QtCore import QCoreApplication
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    shown = []
    hook = _install_quiet_handler(tmp_path, monkeypatch, shown)
    worker = threading.Thread(target=hook, args=_exc_info())
    worker.start()
    worker.join()
    assert shown == []  # queued, not run in the worker
    for _ in range(20):
        QCoreApplication.processEvents()
        if shown:
            break
    assert len(shown) == 1 and shown[0][1], "the dialog must be shown from the GUI thread"
    assert app is not None


def _write_session(logs, name, lines):
    path = logs / name
    path.write_text("".join(line + "\n" for line in lines))
    return path


def test_previous_session_unclean_detection(tmp_path, monkeypatch):
    logs = tmp_path / "logs"
    logs.mkdir()
    dead_pid = 2 ** 22 + 12345  # above the default Linux pid_max, so no process has it
    killed = _write_session(logs, "session_a.log", [f"x Session log opened by pid {dead_pid}", "work"])
    clean = _write_session(logs, "session_b.log", [
        f"x Session log opened by pid {dead_pid}", crash_reporter.SESSION_END_MARKER])
    running = _write_session(logs, "session_c.log", [f"x Session log opened by pid {os.getpid()}"])
    older_version = _write_session(logs, "session_d.log", ["x Logging initialized", "work"])

    assert crash_reporter._ended_uncleanly(killed)
    assert not crash_reporter._ended_uncleanly(clean)
    assert not crash_reporter._ended_uncleanly(running), "another live instance is not a crash"
    assert not crash_reporter._ended_uncleanly(older_version), "a log from before the marker is not a crash"

    # init_session_log checks the log latest.log pointed to, then moves the link.
    monkeypatch.setattr(crash_reporter, "_previous_unclean_log", None)
    (logs / "latest.log").symlink_to(killed.name)
    try:
        new_log = crash_reporter.init_session_log(tmp_path)
        assert crash_reporter.previous_session_unclean() == killed.resolve()
        assert (logs / "latest.log").resolve() == new_log.resolve()
    finally:
        f = log_utils._LOG_FILE
        log_utils._LOG_FILE = None
        if f is not None:
            f.close()


def test_report_includes_previous_session_log(tmp_path):
    """latest.log (a link to the current log) and faulthandler.log must not push the previous
    session out of the "two most recent session logs"."""
    logs = tmp_path / "logs"
    logs.mkdir()
    previous = _write_session(logs, "session_1.log", ["previous session"])
    now = time.time()  # zip entries need post-1980 timestamps
    os.utime(previous, (now - 3600, now - 3600))
    (logs / "faulthandler.log").write_text("Fatal Python error: Segmentation fault\n")
    os.utime(logs / "faulthandler.log", (now - 1800, now - 1800))
    _write_session(logs, "session_2.log", ["current session"])
    (logs / "latest.log").symlink_to("session_2.log")

    bundle = build_report_bundle(tmp_path, "3.1.0", "c0ffee", reason="after a crash")

    with zipfile.ZipFile(bundle) as z:
        assert {"session_1.log", "session_2.log", "faulthandler.log"} <= set(z.namelist())


def test_lock_differences(tmp_path, monkeypatch):
    import importlib.metadata as md

    numpy_version = md.version("numpy")
    lock = tmp_path / "requirements.lock"
    lock.write_text(
        f"numpy=={numpy_version}\n    # via -r requirements.txt\n"
        "pyyaml==0.0.1\n"
        "pywin-only-package-xyz==1.0 ; sys_platform == 'win32'\n"
        "not-an-installed-package-xyz==1.0\n"
    )
    lines = crash_reporter._lock_differences(lock)
    assert lines[0] == "differences from requirements.lock: 1"
    assert lines[1].startswith("  pyyaml: installed ") and lines[1].endswith(", lock 0.0.1")


def _close_log_file():
    f = log_utils._LOG_FILE
    log_utils._LOG_FILE = None
    if f is not None:
        f.close()


def test_report_attaches_only_the_newest_cli_log(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    now = time.time()
    older = _write_session(logs, "cli_autolabel_cli_20260101_000000.log", ["older run"])
    os.utime(older, (now - 3600, now - 3600))
    _write_session(logs, "cli_detect_chessboards_cli_20260101_010000.log", ["newer run"])
    (logs / "cache.yaml").write_text("not a log\n")

    bundle = build_report_bundle(tmp_path, "3.1.0", "c0ffee", reason="cli run")

    with zipfile.ZipFile(bundle) as z:
        names = set(z.namelist())
    assert "cli_detect_chessboards_cli_20260101_010000.log" in names
    assert older.name not in names
    assert "cache.yaml" not in names


def test_cli_log_is_never_a_session_log(tmp_path, monkeypatch):
    """A CLI run writes no shutdown marker and must neither move latest.log nor make the next
    GUI start report an unclean session."""
    logs = tmp_path / "logs"
    logs.mkdir()
    clean = _write_session(logs, "session_a.log", [
        f"x Session log opened by pid {os.getpid()}", crash_reporter.SESSION_END_MARKER])
    (logs / "latest.log").symlink_to(clean.name)
    monkeypatch.setattr(crash_reporter, "_previous_unclean_log", None)
    monkeypatch.setattr(log_utils, "_LOG_FILE", None)
    try:
        cli_log = crash_reporter.open_cli_log(tmp_path, "autolabel_cli")
        log_utils.log_info("cli work, no end marker", "CLI")
        _close_log_file()
        assert cli_log.parent == logs and cli_log.name.startswith("cli_autolabel_cli_")
        assert (logs / "latest.log").resolve() == clean.resolve()

        crash_reporter.init_session_log(tmp_path)
        assert crash_reporter.previous_session_unclean() is None
    finally:
        _close_log_file()


def test_system_info_names_the_host():
    info = crash_reporter._system_info("1.0.0", "abc")
    assert f"host: {host_name()}" in info.splitlines()


def test_app_commit_outside_a_checkout_is_empty(tmp_path):
    assert app_commit(tmp_path) == ""


def test_the_crash_dialog_names_the_report_and_where_to_send_it(tmp_path, monkeypatch):
    """The dialog is the frontend's (common has no widgets): it shows the report's path and the
    support address, and one error raised again while it is open does not open another."""
    from PyQt6.QtWidgets import QApplication, QMessageBox

    from config import SUPPORT_EMAIL
    from frontend.widgets import crash_dialog

    app = QApplication.instance() or QApplication([])
    bundle = tmp_path / "reports" / "crash_2.0.0_x.zip"
    shown = []

    def _exec(box):
        shown.append(box.informativeText())
        crash_dialog.show_crash_dialog(bundle)  # the same error again while it is open
        return QMessageBox.StandardButton.Close

    monkeypatch.setattr(QMessageBox, "exec", _exec)
    crash_dialog.show_crash_dialog(bundle)
    assert len(shown) == 1 and str(bundle) in shown[0] and SUPPORT_EMAIL in shown[0]
    assert app is not None


def test_open_folder_opens_the_reports_folder_after_a_crash_and_on_demand(tmp_path, monkeypatch):
    """Both report dialogs (the crash one and Help > Report a problem) name the report and the
    support address, and their Open folder button opens the folder that holds the report."""
    from PyQt6.QtGui import QDesktopServices
    from PyQt6.QtWidgets import QApplication, QMessageBox, QWidget

    from config import SUPPORT_EMAIL
    from frontend.image_viewer import ImageViewer
    from frontend.widgets import crash_dialog

    app = QApplication.instance() or QApplication([])
    bundle = tmp_path / "reports" / "report_2.0.0_x.zip"
    shown, opened = [], []

    def _exec(box):
        shown.append((box.windowTitle(), box.informativeText()))
        box._clicked = next(b for b in box.buttons() if b.text() == "Open folder")
        return 0

    monkeypatch.setattr(QMessageBox, "exec", _exec)
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda box: box._clicked)
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toLocalFile()))
    monkeypatch.setattr(crash_reporter, "build_report_bundle", lambda *a, **k: bundle)

    crash_dialog.show_crash_dialog(bundle)
    parent = QWidget()
    ImageViewer._create_and_show_report(parent, "Help -> Report a problem")

    assert [title for title, _ in shown] == ["Unexpected error", "Report a problem"]
    assert all(str(bundle) in text and SUPPORT_EMAIL in text for _, text in shown)
    assert opened == [str(bundle.parent.resolve())] * 2
    assert app is not None


def test_table_logs_go_to_the_logs_folder_of_the_session_log(monkeypatch):
    """Without a folder, a table log (calibration outliers, workspace sweep) goes to the
    repository's logs/ folder, where the session log is (it went to src/logs/). Nothing is
    written: the file is caught as it is opened."""
    import io

    from backend.utils import table_writer

    opened = []
    monkeypatch.setitem(table_writer.write_table_to_log.__kwdefaults__, "logs_dir", None)  # conftest isolates it
    monkeypatch.setattr(Path, "mkdir", lambda self, *args, **kwargs: None)
    monkeypatch.setattr(table_writer, "open", lambda path, *args, **kwargs: opened.append(Path(path)) or io.StringIO(),
                        raising=False)

    path = table_writer.write_table_to_log([[1]], ["a"], "table")

    repository = Path(__file__).resolve().parents[1]
    assert opened == [path] == [repository / "logs" / "table.txt"]
    from config import PROJECT_ROOT
    assert path.parent == crash_reporter.logs_dir(PROJECT_ROOT)
