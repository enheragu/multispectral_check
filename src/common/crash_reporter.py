"""Crash reporting: a session log the app always writes, plus sendable diagnostic bundles.

At startup the app opens ``logs/session_<timestamp>.log`` as the log-file sink and points
``logs/latest.log`` at it. ``faulthandler`` writes to ``logs/faulthandler.log``, so a native
(segfault) crash still leaves a C-level traceback.

On an uncaught Python exception (PyQt routes unhandled slot exceptions through
``sys.excepthook``), the app writes ``reports/crash_<version>_<timestamp>.zip`` under the
project root, so a user can email a single file. Help > Report a problem… (and
``scripts/make_report.sh``) writes the same kind of bundle on demand, with no crash, as
``reports/report_<version>_<timestamp>.zip``.

Each bundle holds a header (the traceback, or the report reason), system info, and the files
found on disk: the current session log, the file that ``logs/latest.log`` points to, the two
most recently modified ``logs/*.log`` files, ``logs/faulthandler.log``, and the coverage data
(``.coverage_data/.coverage``) if present. Duplicate files are attached once.

The bundle builders need no running Qt application (Qt is only queried, best effort, for its
version strings), so they can be unit-tested.
"""
from __future__ import annotations

import faulthandler
import importlib.metadata as importlib_metadata
import platform
import sys
import traceback
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional, Tuple

from common.log_utils import get_log_file_path, log_error, set_log_file

_fault_log = None  # keep the faulthandler file handle alive for the process lifetime


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def init_session_log(project_root: Path) -> Optional[Path]:
    """Open ``logs/session_<ts>.log`` as the always-on log sink. Returns its path."""
    log_dir = project_root / "logs"
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / f"session_{_timestamp()}.log"
        set_log_file(path)
        latest = log_dir / "latest.log"
        try:
            if latest.exists() or latest.is_symlink():
                latest.unlink()
            latest.symlink_to(path.name)
        except Exception:
            pass
        return path
    except Exception:
        return None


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
        f"platform: {platform.platform()}",
        f"python: {sys.version.split()[0]}",
        f"executable: {sys.executable}",
    ]
    try:  # Qt info is best-effort (absent/headless must not break the bundle)
        from PyQt6.QtCore import PYQT_VERSION_STR, QT_VERSION_STR
        lines += [f"qt: {QT_VERSION_STR}", f"pyqt: {PYQT_VERSION_STR}"]
    except Exception:
        pass
    # Installed versions of the main dependencies, read from package metadata (nothing is imported).
    # A library outside the tested range (requirements.lock) is the first thing to rule out.
    lines.append("packages:")
    for name in _REPORTED_PACKAGES:
        try:
            lines.append(f"  {name}: {importlib_metadata.version(name)}")
        except importlib_metadata.PackageNotFoundError:
            continue
        except Exception:  # noqa: BLE001 - never let metadata issues break the bundle
            continue
    return "\n".join(lines) + "\n"


# The core dependencies plus the alternative OpenCV wheels, which clash with opencv-python if both
# are installed in the same environment.
_REPORTED_PACKAGES = (
    "opencv-python", "opencv-contrib-python", "opencv-python-headless", "numpy", "PyQt6",
    "PyYAML", "Pillow", "tqdm", "torch", "torchvision", "transformers", "ultralytics",
)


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
    """Best-effort gather of log files + coverage data to attach to a bundle."""
    logs = []
    lp = get_log_file_path()  # in-process session log (when the app is running)
    if lp:
        logs.append(Path(lp))
    log_dir = project_root / "logs"
    if log_dir.is_dir():
        latest = log_dir / "latest.log"
        if latest.exists():
            logs.append(latest.resolve())
        # exists() skips a dangling latest.log link, whose stat() would raise and abort the report.
        existing = [q for q in log_dir.glob("*.log") if q.exists()]
        for p in sorted(existing, key=lambda q: q.stat().st_mtime, reverse=True)[:2]:
            logs.append(p)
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
        "User-requested diagnostic report (no crash).\n"
        f"reason: {reason}\n"
        f"timestamp: {datetime.now().isoformat()}\n"
    )
    return _zip_bundle(
        bundle, header_name="report.txt", header_text=header,
        version=version, commit=commit, log_files=logs, extra_files=extra,
    )


def _show_dialog(bundle: Path) -> None:
    """Best-effort modal telling the user which file was generated and to send it."""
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
        box.setText("The application hit an unexpected error and must close.")
        box.setInformativeText(
            f"A diagnostic report was saved to:\n\n{bundle}\n\n{send_to} so the issue can be fixed."
        )
        open_btn = box.addButton("Open folder", QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Close)
        box.exec()
        if box.clickedButton() is open_btn:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(bundle.parent.resolve())))
    except Exception:
        pass


def install_crash_handler(project_root: Path, version: str, commit: str = "") -> None:
    """Route unhandled exceptions through a bundle-building ``sys.excepthook``."""
    crash_dir = project_root / "reports"
    previous = sys.excepthook

    def _hook(exc_type, exc_value, exc_tb):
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
            _show_dialog(bundle)

        if previous is not None:
            previous(exc_type, exc_value, exc_tb)

    sys.excepthook = _hook


def init_crash_reporting(project_root: Path, version: str, commit: str = "") -> Optional[Path]:
    """One-call setup: session log + faulthandler + crash-bundle excepthook."""
    log_path = init_session_log(project_root)
    _enable_faulthandler(project_root)
    install_crash_handler(project_root, version, commit)
    return log_path
