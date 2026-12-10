"""Crash reporting: a session log the app always writes, plus sendable diagnostic bundles.

At startup the app opens ``logs/session_<timestamp>.log`` as the log-file sink and points
``logs/latest.log`` at it. ``faulthandler`` writes to ``logs/faulthandler.log``, so a native
(segfault) crash still leaves a C-level traceback.

On an uncaught Python exception (PyQt routes unhandled slot and ``QRunnable.run`` exceptions
through ``sys.excepthook``, from whichever thread raised them), the app writes
``reports/crash_<version>_<timestamp>.zip`` under the project root, so a user can email a single
file. The same failure point writes one bundle per session, and the dialog that announces it is
always shown from the GUI thread. Help > Report a problem… (and ``scripts/make_report.sh``, which
needs no GUI) writes the same kind of bundle on demand, with no crash, as
``reports/report_<version>_<timestamp>.zip``.

The command-line tools (``backend.utils.cli``) log to ``logs/cli_<tool>_<timestamp>.log`` instead
(``open_cli_log``). A CLI log is not a session log: it never moves ``logs/latest.log`` and is never
checked for a clean shutdown.

A session that ends normally logs ``SESSION_END_MARKER``. A native crash, a kill (for example by
the out-of-memory killer) or a freeze closed from outside leaves no marker, so the next start can
detect it (``previous_session_unclean``) and offer a report with that session's log.

Each bundle holds a header (the traceback, or the report reason), system info, and the files
found on disk: the current session log, the file that ``logs/latest.log`` points to, the previous
session log if it ended uncleanly, the two most recently modified ``logs/session_*.log`` files,
the most recently modified ``logs/cli_*.log``, ``logs/faulthandler.log``, and the coverage data
(``.coverage_data/.coverage``) if present. Duplicate files are attached once. No cache or dataset
file is ever attached.

The bundle builders need no running Qt application (Qt is only queried, best effort, for its
version strings), so they can be unit-tested.
"""
from __future__ import annotations

import faulthandler
import importlib.metadata as importlib_metadata
import os
import platform
import re
import sys
import threading
import traceback
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional, Tuple

from common import compute_device
from common.log_utils import get_log_file_path, log_error, log_info, set_log_file
from common.provenance import host_name

SESSION_END_MARKER = "===== SESSION END ====="
_SESSION_PID_PREFIX = "Session log opened by pid "
# The marker is the last thing a session logs, so only the end of a (possibly large) log is read.
_LOG_TAIL_BYTES = 64 * 1024
_LOCK_FILE = Path(__file__).resolve().parents[2] / "requirements.lock"
_CLI_LOG_PREFIX = "cli_"

_fault_log = None  # keep the faulthandler file handle alive for the process lifetime
_previous_unclean_log: Optional[Path] = None  # set by init_session_log
_gui_notifier = None  # QObject in the GUI thread that shows the crash dialog (install_crash_handler)
_reported_failures: set = set()  # failure points that already produced a crash bundle
_dialog_open = False


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def init_session_log(project_root: Path) -> Optional[Path]:
    """Open ``logs/session_<ts>.log`` as the always-on log sink. Returns its path.

    Before ``logs/latest.log`` moves to the new log, the log it pointed to is checked for a clean
    shutdown (see ``previous_session_unclean``).
    """
    global _previous_unclean_log
    log_dir = project_root / "logs"
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        latest = log_dir / "latest.log"
        previous = latest.resolve() if latest.exists() else None
        path = log_dir / f"session_{_timestamp()}.log"
        set_log_file(path)
        log_info(f"{_SESSION_PID_PREFIX}{os.getpid()}", "APP")
        try:
            if latest.exists() or latest.is_symlink():
                latest.unlink()
            latest.symlink_to(path.name)
        except Exception:
            pass
        if previous is not None and previous != path.resolve() and _ended_uncleanly(previous):
            _previous_unclean_log = previous
        return path
    except Exception:
        return None


def open_cli_log(project_root: Path, tool: str) -> Optional[Path]:
    """Open ``logs/cli_<tool>_<ts>.log`` as the log sink of a command-line tool. Returns its path.

    Unlike ``init_session_log`` it leaves ``logs/latest.log`` and the unclean-session detection
    alone, so a CLI run never hides or fakes a GUI session. None if the log cannot be opened.
    """
    path = project_root / "logs" / f"{_CLI_LOG_PREFIX}{tool}_{_timestamp()}.log"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    set_log_file(path)
    return path if get_log_file_path() is not None else None


def _pid_alive(pid: int) -> bool:
    if os.name != "posix":  # os.kill(pid, 0) would terminate the process on Windows
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _ended_uncleanly(log_path: Path) -> bool:
    """True if a session log lacks the shutdown marker and its process is no longer running."""
    try:
        with open(log_path, "rb") as f:
            head = f.read(4096).decode("utf-8", errors="replace")
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - _LOG_TAIL_BYTES))
            tail = f.read().decode("utf-8", errors="replace")
    except OSError:
        return False
    if SESSION_END_MARKER in tail:
        return False
    match = re.search(re.escape(_SESSION_PID_PREFIX) + r"(\d+)", head)
    if match is None:
        return False  # written by a version without the shutdown marker: cannot tell
    if _pid_alive(int(match.group(1))):
        return False  # another instance is still running and writing that log
    return True


def previous_session_unclean() -> Optional[Path]:
    """The previous session log if that session ended without a clean shutdown, else None."""
    return _previous_unclean_log


def _enable_faulthandler(project_root: Path) -> None:
    global _fault_log
    try:
        log_dir = project_root / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        _fault_log = open(log_dir / "faulthandler.log", "a", encoding="utf-8")
        faulthandler.enable(file=_fault_log, all_threads=True)
    except Exception:
        try:
            faulthandler.enable()  # fall back to stderr
        except Exception:
            pass


def _system_info(version: str, commit: str) -> str:
    lines = [
        f"app_version: {version}",
        f"commit: {commit or 'unknown'}",
        f"timestamp: {datetime.now().isoformat()}",
        f"host: {host_name()}",  # the host in provenance stamps and dataset locks
        f"platform: {platform.platform()}",
        f"python: {sys.version.split()[0]}",
        f"executable: {sys.executable}",
    ]
    try:  # Qt info is best-effort (absent/headless must not break the bundle)
        from PyQt6.QtCore import PYQT_VERSION_STR, QT_VERSION_STR
        from PyQt6.QtGui import QGuiApplication
        lines += [f"qt: {QT_VERSION_STR}", f"pyqt: {PYQT_VERSION_STR}"]
        if QGuiApplication.instance() is not None:
            lines.append(f"qt_platform: {QGuiApplication.platformName()}")
    except Exception:
        pass
    session = [f"{k}={os.environ[k]}" for k in _REPORTED_ENV if os.environ.get(k)]
    if session:
        lines.append(f"display: {', '.join(session)}")
    lines.append(f"cpus: {os.cpu_count()}")
    try:  # whether the labelling models can use CUDA, and why not (torch is not imported here)
        lines.append(f"gpu: {compute_device.describe_compute_device()}")
    except Exception:  # noqa: BLE001 - never let the GPU check break the bundle
        pass
    memory = _memory_info()
    if memory:
        lines.append(f"memory: {memory}")
    # Installed versions of the main dependencies, read from package metadata (nothing is imported).
    # A library outside the tested range (requirements.lock) is the first thing to rule out.
    lines.append("packages:")
    opencv_wheels = 0
    for name in _REPORTED_PACKAGES:
        try:
            lines.append(f"  {name}: {importlib_metadata.version(name)}")
            opencv_wheels += name.startswith("opencv")
        except importlib_metadata.PackageNotFoundError:
            continue
        except Exception:  # noqa: BLE001 - never let metadata issues break the bundle
            continue
    if opencv_wheels > 1:
        lines.append("  WARNING: several OpenCV wheels are installed; they clash on the cv2 module")
    # Versions of modules this process actually imported (only if already loaded, nothing is
    # imported here): with clashing wheels, the loaded cv2 can differ from the metadata above.
    loaded = []
    for module_name in ("cv2", "numpy"):
        module = sys.modules.get(module_name)
        if module is not None:
            loaded.append(f"  {module_name}: {getattr(module, '__version__', '?')} "
                          f"({getattr(module, '__file__', '?')})")
    if loaded:
        lines.append("loaded modules:")
        lines += loaded
    lines += _lock_differences()
    return "\n".join(lines) + "\n"


# The core dependencies plus the alternative OpenCV wheels, which clash with opencv-python if both
# are installed in the same environment.
_REPORTED_PACKAGES = (
    "opencv-python", "opencv-contrib-python", "opencv-python-headless", "numpy", "PyQt6",
    "PyYAML", "Pillow", "tqdm", "tabulate", "torch", "torchvision", "transformers", "ultralytics",
)
# Display session variables: rendering and dialog problems often depend on X11 vs Wayland.
_REPORTED_ENV = ("XDG_SESSION_TYPE", "XDG_CURRENT_DESKTOP", "QT_QPA_PLATFORM", "QT_SCALE_FACTOR")


def _memory_info() -> str:
    """Total and available RAM from /proc/meminfo (Linux only, empty elsewhere)."""
    try:
        values = {}
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                key, _, rest = line.partition(":")
                if key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                    values[key] = int(rest.split()[0]) / (1024 * 1024)  # kB -> GiB
        return (f"{values['MemTotal']:.1f} GiB total, {values['MemAvailable']:.1f} GiB available, "
                f"swap {values['SwapTotal'] - values['SwapFree']:.1f}/{values['SwapTotal']:.1f} GiB used")
    except Exception:  # noqa: BLE001
        return ""


def _lock_differences(lock_file: Path = _LOCK_FILE) -> list:
    """Installed packages whose version differs from requirements.lock (the tested set).

    Packages in the lock that are not installed are left out: the detection models are optional
    and some entries only apply to other platforms. Local version labels (``+cpu``) are ignored.
    """
    try:
        text = lock_file.read_text(encoding="utf-8")
    except OSError:
        return []
    diffs = []
    for match in re.finditer(r"^([A-Za-z0-9_.\-]+)==([^\s;]+)", text, re.MULTILINE):
        name, locked = match.group(1), match.group(2)
        try:
            installed = importlib_metadata.version(name)
        except Exception:  # noqa: BLE001 - not installed, or unreadable metadata
            continue
        if installed.split("+")[0] != locked.split("+")[0]:
            diffs.append(f"  {name}: installed {installed}, lock {locked}")
    header = f"differences from requirements.lock: {len(diffs)}"
    return [header] + diffs


def _zip_bundle(
    bundle: Path,
    *,
    header_name: str,
    header_text: str,
    version: str,
    commit: str,
    log_files: Iterable[Path],
    extra_files: Iterable[Path],
) -> Path:
    """Write a bundle zip (header + system info + attached files). Pure/Qt-free."""
    bundle.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(header_name, header_text)
        zf.writestr("system_info.txt", _system_info(version, commit))
        used_names = set()
        for f in list(log_files) + list(extra_files):
            try:
                p = Path(f)
                if not p.is_file():
                    continue
                arc = p.name
                i = 1
                while arc in used_names:  # avoid collisions (e.g. two .coverage)
                    arc = f"{p.stem}_{i}{p.suffix}"
                    i += 1
                used_names.add(arc)
                zf.write(p, arcname=arc)
            except Exception:
                pass
    return bundle


def build_crash_bundle(
    exc_info: Tuple,
    *,
    dest_dir: Path,
    version: str,
    commit: str = "",
    log_files: Iterable[Path] = (),
    extra_files: Iterable[Path] = (),
    timestamp: Optional[str] = None,
) -> Path:
    """Write a ``crash_<version>_<ts>.zip`` from an exception tuple. Returns its path."""
    bundle = Path(dest_dir) / f"crash_{version}_{timestamp or _timestamp()}.zip"
    tb_text = "".join(traceback.format_exception(*exc_info))
    return _zip_bundle(
        bundle, header_name="traceback.txt", header_text=tb_text,
        version=version, commit=commit, log_files=log_files, extra_files=extra_files,
    )


def _collect_artifacts(project_root: Path):
    """Best-effort gather of log files + coverage data to attach to a bundle (see module doc)."""
    logs = []
    lp = get_log_file_path()  # in-process session log (when the app is running)
    if lp:
        logs.append(Path(lp))
    log_dir = project_root / "logs"
    if log_dir.is_dir():
        latest = log_dir / "latest.log"
        if latest.exists():  # exists() is False for a dangling link
            logs.append(latest.resolve())
        if _previous_unclean_log is not None:
            logs.append(_previous_unclean_log)
        # Only session logs: latest.log (a link to the current one) and faulthandler.log would
        # otherwise take the two places and leave the previous session out.
        sessions = [q for q in log_dir.glob("session_*.log") if q.is_file()]
        for p in sorted(sessions, key=lambda q: q.stat().st_mtime, reverse=True)[:2]:
            logs.append(p)
        cli_logs = [q for q in log_dir.glob(f"{_CLI_LOG_PREFIX}*.log") if q.is_file()]
        if cli_logs:
            logs.append(max(cli_logs, key=lambda q: q.stat().st_mtime))
        fault = log_dir / "faulthandler.log"
        if fault.exists():
            logs.append(fault)
    extra = []
    cov = project_root / ".coverage_data" / ".coverage"
    if cov.exists():
        extra.append(cov)
    seen, unique_logs = set(), []  # dedup by resolved path
    for p in logs:
        try:
            rp = p.resolve()
        except Exception:
            continue
        if rp not in seen and rp.is_file():
            seen.add(rp)
            unique_logs.append(p)
    return unique_logs, extra


def build_report_bundle(
    project_root: Path,
    version: str,
    commit: str = "",
    *,
    reason: str = "user-requested",
    timestamp: Optional[str] = None,
) -> Path:
    """On-demand diagnostic bundle (NO crash) -> ``reports/report_<version>_<ts>.zip``.

    Collects the logs + coverage on disk itself, so it works as a standalone step
    after the app has closed (e.g. from scripts/make_report.sh).
    """
    project_root = Path(project_root)
    bundle = project_root / "reports" / f"report_{version}_{timestamp or _timestamp()}.zip"
    logs, extra = _collect_artifacts(project_root)
    header = (
        "User-requested diagnostic report (no crash in this session).\n"
        f"reason: {reason}\n"
        f"timestamp: {datetime.now().isoformat()}\n"
    )
    return _zip_bundle(
        bundle, header_name="report.txt", header_text=header,
        version=version, commit=commit, log_files=logs, extra_files=extra,
    )


def _show_dialog(bundle: Path) -> None:
    """Best-effort modal telling the user which file was generated and to send it.

    GUI thread only (a widget built in a worker thread crashes the process). One at a time: an
    error raised again while the dialog is open (e.g. from a repaint) does not stack dialogs.
    """
    global _dialog_open
    if _dialog_open:
        return
    _dialog_open = True
    try:
        from PyQt6.QtCore import QUrl
        from PyQt6.QtGui import QDesktopServices
        from PyQt6.QtWidgets import QApplication, QMessageBox
        if QApplication.instance() is None:
            return
        try:
            from config import SUPPORT_EMAIL
            send_to = f"Please send it to {SUPPORT_EMAIL}"
        except Exception:
            send_to = "Please send this file to the developer"

        box = QMessageBox()
        box.setIcon(QMessageBox.Icon.Critical)
        box.setWindowTitle("Unexpected error")
        box.setText("The application hit an unexpected error.")
        box.setInformativeText(
            f"A diagnostic report was saved to:\n\n{bundle}\n\n{send_to} so the issue can be fixed."
            "\n\nYou can keep working, but restart the application if something does not look right."
        )
        open_btn = box.addButton("Open folder", QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Close)
        box.exec()
        if box.clickedButton() is open_btn:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(bundle.parent.resolve())))
    except Exception:
        pass
    finally:
        _dialog_open = False


def _create_gui_notifier():
    """A QObject owned by the calling (GUI) thread that shows the crash dialog.

    Emitting its signal from a worker thread queues the call to the GUI thread's event loop. It
    can be created before the QApplication: the queued call runs once the event loop is running.
    """
    from PyQt6.QtCore import QObject, pyqtSignal

    class _CrashNotifier(QObject):
        bundle_saved = pyqtSignal(str)

        def _on_bundle_saved(self, path: str) -> None:
            _show_dialog(Path(path))

    notifier = _CrashNotifier()
    notifier.bundle_saved.connect(notifier._on_bundle_saved)
    return notifier


def _announce(bundle: Path) -> None:
    """Show the crash dialog on the GUI thread, whichever thread the exception came from."""
    if threading.current_thread() is threading.main_thread():
        _show_dialog(bundle)
    elif _gui_notifier is not None:
        try:
            _gui_notifier.bundle_saved.emit(str(bundle))
        except Exception:
            pass


def _failure_point(exc_type, exc_tb) -> tuple:
    """Exception type plus the innermost frame, to recognise the same failure raised again."""
    frames = traceback.extract_tb(exc_tb) if exc_tb is not None else []
    last = frames[-1] if frames else None
    return (getattr(exc_type, "__name__", str(exc_type)),
            last.filename if last else "", last.lineno if last else 0)


def install_crash_handler(project_root: Path, version: str, commit: str = "") -> None:
    """Route unhandled exceptions through a bundle-building ``sys.excepthook``.

    Call it from the GUI thread: the dialog notifier is created in the calling thread.
    """
    global _gui_notifier
    crash_dir = project_root / "reports"
    previous = sys.excepthook
    try:
        _gui_notifier = _create_gui_notifier()
    except Exception:
        _gui_notifier = None

    def _hook(exc_type, exc_value, exc_tb):
        # Ctrl+C in the terminal surfaces as KeyboardInterrupt in whatever slot runs next: not a bug.
        if exc_type is not None and issubclass(exc_type, KeyboardInterrupt):
            if previous is not None:
                previous(exc_type, exc_value, exc_tb)
            return
        point = _failure_point(exc_type, exc_tb)
        if point in _reported_failures:
            # Same failure again (e.g. on every repaint): log it, but no new bundle or dialog.
            try:
                log_error(f"Unhandled exception again ({exc_type.__name__}: {exc_value}), "
                          "already in this session's crash report", "CRASH")
            except Exception:
                pass
            return
        _reported_failures.add(point)
        try:
            log_error(
                "Unhandled exception, building crash bundle:\n"
                + "".join(traceback.format_exception(exc_type, exc_value, exc_tb)),
                "CRASH",
            )
        except Exception:
            pass

        bundle = None
        try:
            logs, extra = _collect_artifacts(project_root)
            bundle = build_crash_bundle(
                (exc_type, exc_value, exc_tb),
                dest_dir=crash_dir,
                version=version,
                commit=commit,
                log_files=logs,
                extra_files=extra,
            )
        except Exception:
            pass

        if bundle is not None:
            print(f"\nCrash report saved: {bundle}", file=sys.stderr)
            try:
                log_error(f"Crash report saved: {bundle}", "CRASH")
            except Exception:
                pass
            _announce(bundle)

        if previous is not None:
            previous(exc_type, exc_value, exc_tb)

    sys.excepthook = _hook


def init_crash_reporting(project_root: Path, version: str, commit: str = "") -> Optional[Path]:
    """One-call setup: session log + faulthandler + crash-bundle excepthook."""
    log_path = init_session_log(project_root)
    _enable_faulthandler(project_root)
    install_crash_handler(project_root, version, commit)
    return log_path
