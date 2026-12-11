"""Application entrypoint for the multispectral viewer.

Bootstraps Qt styling, instantiates the main window, and starts the event loop.
"""

import os
import sys
import time
import atexit
from pathlib import Path

from common.opencv_runtime import disable_opencl

disable_opencl()  # before anything imports cv2

from PyQt6.QtWidgets import QApplication, QStyleFactory  # noqa: E402
from PyQt6.QtGui import QIcon  # noqa: E402
from PyQt6.QtCore import QTimer  # noqa: E402
from config import APP_NAME, APP_VERSION, PROJECT_ROOT, SUPPORT_EMAIL  # noqa: E402
from common.crash_reporter import SESSION_END_MARKER, init_crash_reporting  # noqa: E402
from frontend.widgets.crash_dialog import show_crash_dialog  # noqa: E402
from common.log_utils import log_info, log_perf  # noqa: E402
from common.version_info import app_commit  # noqa: E402


_START_TIME = None


def _apply_style(app: QApplication) -> None:
    available = [str(s) for s in QStyleFactory.keys()]
    prefer = os.environ.get("QT_STYLE_OVERRIDE") or os.environ.get("QT_STYLE") or "Fusion"
    if prefer not in available and available:
        prefer = available[0] if "Fusion" not in available else "Fusion"
    style = QStyleFactory.create(prefer)
    if style is not None:
        app.setStyle(style)
    from frontend.widgets import style as ui_style

    # Force a light palette BEFORE the stylesheet so widgets the stylesheet does not target
    # (QSpinBox, QComboBox, …) never inherit a dark OS theme (black-on-black inputs).
    app.setPalette(ui_style.light_palette())
    ui_style.apply_app_style(app)
    # print(f"Qt styles available: {available}; using: {prefer}")


def main() -> int:
    global _START_TIME
    _START_TIME = time.perf_counter()

    _commit = app_commit(PROJECT_ROOT)

    # Crash reporting first: opens the always-on session log (so the bundle ships
    # a complete log) and installs the excepthook that writes a sendable bundle.
    try:
        init_crash_reporting(PROJECT_ROOT, APP_VERSION, _commit, announce=show_crash_dialog)
    except Exception:
        pass

    # Register shutdown handler
    def _on_shutdown():
        if _START_TIME is not None:
            elapsed = time.perf_counter() - _START_TIME
            log_info(f"Shutting down after {elapsed:.1f}s uptime", "APP")
            log_info(
                "To report a problem, run ./scripts/make_report.sh: it bundles the "
                f"logs + system info into reports/ to email to {SUPPORT_EMAIL}.",
                "APP",
            )
            log_info(SESSION_END_MARKER, "APP")
    atexit.register(_on_shutdown)

    log_info("===== STARTUP BEGIN =====", "APP")
    _version_line = f"{APP_NAME} v{APP_VERSION}" + (f" ({_commit})" if _commit else "")
    log_info(_version_line, "APP")
    log_info("Initializing Qt application...", "APP")

    start = time.perf_counter()
    app = QApplication(sys.argv)
    after_app = time.perf_counter()
    log_perf(f"QApplication init {after_app - start:.3f}s")

    log_info("Applying Qt style...", "APP")
    _apply_style(app)
    # Set application name and icon (taskbar / window manager)
    # Use a readable application name so hover shows it instead of the script name
    try:
        app.setApplicationName(APP_NAME)
        app.setApplicationVersion(APP_VERSION)
    except Exception:
        pass
    try:
        app.setWindowIcon(QIcon(str(Path(__file__).resolve().parent / "frontend" / "resources" / "media" / "logo.ico")))
        # Required on GNOME/Wayland for the taskbar icon to match the .desktop file
        app.setDesktopFileName("multispectral-viewer")
    except Exception:
        pass
    after_style = time.perf_counter()
    log_perf(f"Style applied {after_style - after_app:.3f}s")

    log_info("Creating ImageViewer...", "APP")
    from frontend.image_viewer import ImageViewer

    viewer_start = time.perf_counter()
    viewer = ImageViewer()
    log_perf(f"ImageViewer init {time.perf_counter() - viewer_start:.3f}s")

    log_info("Showing window...", "APP")
    viewer.showMaximized()
    # Once the window is up: offer a report if the previous session crashed or was killed.
    QTimer.singleShot(0, viewer.offer_report_after_unclean_exit)

    total_startup = time.perf_counter() - start
    log_info(f"Startup complete in {total_startup:.3f}s", "APP")
    log_info("===== ENTERING EVENT LOOP =====", "APP")
    log_perf(f"Startup total {total_startup:.3f}s")

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())