#!/usr/bin/env python3
"""Regenerate the screenshots of docs/GETTING_STARTED.md.

Opens the real app offscreen on a copy of a workspace, walks through the tasks of the guide and
saves one PNG per step (and a GIF of drawing a box). Menus are drawn open over the window with the
item to click outlined in red, and cropped to the menu; dialogs are saved on their own. Numbered
areas get a red disc, also written as markers/<n>.svg for the legends of the guide.

The published screenshots use small subsets of two datasets, listed frame by frame in
scripts/docs/demo_workspace.yaml: a Bremen calibration session as `calibration_demo` and a
labelled UMH session as `labels_demo`, with its labels, the suggestions of one Grounding DINO run
(scripts/docs/labels_demo_suggestions/, so no detector runs here) and its faces and license plates
pixelated. To regenerate them after a GUI change, point the script at both dataset roots:

    python scripts/docs/capture_screenshots.py --bremen-root /path/to/DatasetBremen \\
        --umh-root /path/to/DatasetUMH [--skip-calibration]

--skip-calibration leaves out sections 4 and 5 (the chessboard search and the solves, most of the
run), for quick checks of the other screenshots. Any other workspace with a chessboard dataset
also works (without the labelling GIF and suggestion screenshot, which need labels_demo):

    python scripts/docs/capture_screenshots.py --workspace /path/to/workspace \\
        --calib-dataset NAME [--labels-dataset NAME] [--out DIR]

The two README animations (docs/media/gui_general_view*.gif) step through images of the December
2025 Bremen calibration collection, aligned (FOV Focus) with the detailed grid: a calibration
sequence and a passer-by labelled as a person, whose face is pixelated in the copy:

    python scripts/docs/capture_screenshots.py --readme-root /path/to/BremenCalibration

The data is always copied to a temporary folder first, because the app writes caches, marks and
calibration files into the workspace; the copy leaves out the pending autolabel suggestions, dataset
locks and cache conflict copies (scripts/docs/workspace_copy.py). The app runs with a temporary HOME so your preferences
and recent datasets are not touched. For the README collection only the images are linked instead
of copied, as the app only reads them. A guide run takes about 15 minutes (it runs the real
chessboard search and both calibration solves), and any run exits with an error if the app raises
an exception or a capture shows a labels_demo frame whose faces and plates were not reviewed.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set

REPO = Path(__file__).resolve().parents[2]
# Calibration solves on a busy machine are slow (one cv2.calibrateCamera round on ~150 LWIR
# views took about 4 minutes under load, up to 5 rounds per channel)
SOLVE_TIMEOUT_S = 7200
PROGRESS_EVERY_S = 60  # a long wait prints the solver's last progress this often
MANIFEST = Path(__file__).resolve().parent / "demo_workspace.yaml"
RED = (220, 30, 30)
# Numbered markers: the disc drawn on the screenshots and the SVG files of the guide's legends
MARKER_RADIUS = 13
MARKER_BORDER = 2  # white ring
MARKER_FONT_PX = 15
WINDOW_MARGIN = 8  # transparent px around a window capture, so outlines at its edge are whole


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--bremen-root", type=Path,
                        help="root of the Bremen dataset; builds the workspace listed in demo_workspace.yaml "
                        "(with --umh-root)")
    source.add_argument("--workspace", type=Path, help="any workspace to copy and open")
    source.add_argument("--readme-root", type=Path,
                        help="BremenCalibration collection folder; saves the two README animations instead")
    parser.add_argument("--umh-root", type=Path, help="root of the UMH dataset, for the labels_demo of --bremen-root")
    parser.add_argument("--calib-dataset", default="calibration_demo", help="dataset folder with chessboard images")
    parser.add_argument("--labels-dataset", default="labels_demo",
                        help="dataset folder used for the labelling screenshots (empty to skip)")
    parser.add_argument("--skip-calibration", action="store_true",
                        help="leave out sections 4 and 5 (chessboard search, solves and aligned view)")
    parser.add_argument("--out", type=Path, help="output folder (default: docs/media/getting_started, "
                        "or docs/media with --readme-root)")
    parser.add_argument("--size", help="window size, WIDTHxHEIGHT (default: 1440x900, or 2000x1140 with --readme-root)")
    parser.add_argument("--scale", type=float, help="UI scale factor (default: 1, or 1.5 with --readme-root)")
    parser.add_argument("--keep-temp", action="store_true", help="keep the temporary workspace copy")
    args = parser.parse_args()
    if args.bremen_root and not args.umh_root:
        parser.error("--bremen-root needs --umh-root")
    readme = args.readme_root is not None
    if args.out is None:
        args.out = REPO / "docs" / "media" / ("" if readme else "getting_started")
    args.size = args.size or ("2000x1140" if readme else "1440x900")
    args.scale = args.scale or (1.5 if readme else 1.0)
    return args


ARGS = _parse_args()
FAILURES: List[str] = []


def _excepthook(exc_type, exc, tb) -> None:
    # Without a hook, PyQt aborts the process on an exception raised inside a slot. Record it and
    # go on, so one broken step does not hide the others; the script exits with an error at the end.
    traceback.print_exception(exc_type, exc, tb)
    FAILURES.append(f"{exc_type.__name__}: {exc}")


sys.excepthook = _excepthook
TMP = Path(tempfile.mkdtemp(prefix="mv_screens_"))
WORKSPACE = TMP / "workspace"
# Isolate the app before importing it: preferences live under ~/.config and the cache module
# resolves that path at import time.
os.environ["HOME"] = str(TMP / "home")
if os.environ.setdefault("QT_QPA_PLATFORM", "offscreen") == "offscreen":
    # The offscreen screen is 800x800, smaller than the window, and Qt moves a menu that would not
    # fit on it: a right-click menu on the visible image opened over the LWIR one.
    (TMP / "screen.json").write_text(json.dumps({"screens": [{"name": "docs", "x": 0, "y": 0,
                                                               "width": 4000, "height": 3000}]}))
    os.environ["QT_QPA_PLATFORM"] = f"offscreen:configfile={TMP / 'screen.json'}"
os.environ.setdefault("LOG_LEVEL", "WARNING")
if ARGS.scale != 1.0:
    os.environ["QT_SCALE_FACTOR"] = str(ARGS.scale)
(TMP / "home").mkdir()
sys.path.insert(0, str(REPO / "src"))

from common.opencv_runtime import disable_opencl  # noqa: E402

disable_opencl()  # before anything imports cv2, as the app does

from backend.dataset_layout import CHANNEL_DIR_NAMES  # noqa: E402
from workspace_copy import copy_workspace, link_images_copy_rest  # noqa: E402


# Dataset of demo_workspace.yaml -> frames whose faces and license plates were reviewed (and
# pixelated where needed); a capture of any other frame of that dataset is an error.
REVIEWED_FRAMES: Dict[str, Set[str]] = {}


def _build_demo_workspace(roots: Dict[str, Path], target: Path) -> None:
    """Copy the frames listed in demo_workspace.yaml into `target`: both channels (PNG + YAML) and
    their label files, the suggestion fixture of the dataset, and pixelate the listed regions."""
    import yaml  # PyYAML is a core dependency of the app
    from config import get_config

    labels_dir = get_config().labels_dir
    manifest = yaml.safe_load(MANIFEST.read_text())
    for name, entry in manifest["datasets"].items():
        source = roots[entry["root"]] / entry["source"]
        if not source.is_dir():
            sys.exit(f"Missing source dataset {source} (check --{entry['root']}-root)")
        copied = labelled = 0
        for channel in CHANNEL_DIR_NAMES:
            (target / name / channel).mkdir(parents=True, exist_ok=True)
            for stem in entry["frames"]:
                for ext in (".png", ".yaml"):
                    src = source / channel / f"{stem}{ext}"
                    if src.exists():
                        shutil.copy2(src, target / name / channel / src.name)
                        copied += ext == ".png"
                label_file = source / labels_dir / channel / f"{stem}.yaml"
                if label_file.exists():
                    (target / name / labels_dir / channel).mkdir(parents=True, exist_ok=True)
                    shutil.copy2(label_file, target / name / labels_dir / channel / label_file.name)
                    labelled += 1
        if "suggestions" in entry:
            shutil.copytree(MANIFEST.parent / entry["suggestions"], target / name / labels_dir, dirs_exist_ok=True)
        if "pixelate" in entry:
            REVIEWED_FRAMES[name] = set(entry["pixelate"])
            for stem, channels in entry["pixelate"].items():
                for channel, boxes in channels.items():
                    _pixelate(target / name / channel / f"{stem}.png", boxes)
        print(f"  {name}: {len(entry['frames'])} frames, {copied} images, {labelled} label files "
              f"from {entry['source']}", flush=True)


# README animations: (GIF name, frames of README_DATASET, milliseconds per frame, play back and forth).
README_DATASET = "25-12-22_11-18"
README_ANIMATIONS = (
    # The board is tilted in place and detected in both channels in every frame; played forward and
    # back, it loops without a jump.
    ("gui_general_view", [f"{i:06d}" for i in range(327, 340)], 300, True),
    # The passer-by crosses in 001059-001062 (the empty frames around are marked as duplicates).
    # 001060 goes first: it is the frame shown where the animation does not play.
    ("gui_general_view_labelling", ["001060", "001061", "001062", "001059"], 500, False),
)
GIF_WIDTH = 1000  # width of every GIF (README animations and the labelling GIF)
# Head of the passer-by (hood included) in each channel, (x0, y0, x1, y1) in image pixels.
README_FACES = {
    "visible": {
        "001059": (0, 210, 92, 325),
        "001060": (443, 198, 547, 298),
        "001061": (908, 178, 1020, 287),
        "001062": (1393, 170, 1512, 287),
    },
    "lwir": {
        "001059": (0, 27, 74, 98),
        "001060": (198, 27, 275, 100),
        "001061": (405, 28, 473, 102),
        "001062": (610, 27, 640, 99),
    },
}


# Labelling media of labels_demo (frames reviewed in demo_workspace.yaml): a person is boxed by hand
# in the LWIR image of DRAW_FRAME, from corner to corner of DRAW_BOX (normalized), and a pending car
# suggestion of SUGGESTION_FRAME is right-clicked at SUGGESTION_POINT (normalized, visible image).
DRAW_FRAME = "0000938"
DRAW_BOX = ((0.06, 0.36), (0.17, 0.70))
SUGGESTION_FRAME = "0000929"
SUGGESTION_POINT = (0.10, 0.55)


def _pixelate(path: Path, boxes: Sequence[Sequence[int]], block: int = 12) -> None:
    """Replace the image (or image link) at `path` with a copy where each box (x0, y0, x1, y1) is
    pixelated in `block`-pixel cells."""
    from PIL import Image  # Pillow is a core dependency of the app

    with Image.open(path) as image:
        image.load()
    for box in boxes:
        box = tuple(box)
        region = image.crop(box)
        small = region.resize((max(1, region.width // block), max(1, region.height // block)),
                              Image.Resampling.BILINEAR)
        image.paste(small.resize(region.size, Image.Resampling.NEAREST), box[:2])
    path.unlink()  # a link, never the source image
    image.save(path)


if ARGS.bremen_root:
    print(f"Building the demo workspace from {ARGS.bremen_root} and {ARGS.umh_root} into {WORKSPACE} ...",
          flush=True)
    _build_demo_workspace({"bremen": ARGS.bremen_root, "umh": ARGS.umh_root}, WORKSPACE)
elif ARGS.readme_root:
    print(f"Linking {ARGS.readme_root} into {WORKSPACE} ...", flush=True)
    link_images_copy_rest(ARGS.readme_root, WORKSPACE / ARGS.readme_root.name)
    for channel, boxes in README_FACES.items():
        for stem, box in boxes.items():
            _pixelate(WORKSPACE / ARGS.readme_root.name / README_DATASET / channel / f"{stem}.png", [box])
    # The label classes come from the schema the app would use for the original collection
    # (usually the labels_config.yaml at the workspace root, one level above it).
    from backend.services.labels.label_types import (  # noqa: E402
        install_workspace_labels_config, resolve_labels_config)
    labels_config = resolve_labels_config(ARGS.readme_root)
    if labels_config is not None and install_workspace_labels_config(labels_config, WORKSPACE) is None:
        raise SystemExit(f"Could not copy {labels_config} into {WORKSPACE} (see the log)")
else:
    print(f"Copying {ARGS.workspace} to {WORKSPACE} ...", flush=True)
    copy_workspace(ARGS.workspace, WORKSPACE)

from PyQt6.QtCore import QEvent, QEventLoop, QPoint, QPointF, QRect, Qt, QTimer  # noqa: E402
from PyQt6.QtGui import QColor, QKeyEvent, QMouseEvent, QPainter, QPen, QPixmap, QPolygon  # noqa: E402
from PyQt6.QtWidgets import (QApplication, QDialog, QFileDialog, QLabel, QMenu,  # noqa: E402
                             QMessageBox, QScrollArea, QWidget)

import main as app_main  # noqa: E402

app = QApplication(sys.argv)
app_main._apply_style(app)
from frontend.image_viewer import ImageViewer  # noqa: E402

# Open workspace… uses a native folder picker: answer it with the copied workspace.
QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: str(WORKSPACE))  # type: ignore[assignment]

viewer = ImageViewer()
width, height = (int(v) for v in ARGS.size.lower().split("x"))
viewer.resize(width, height)
viewer.show()
# The app relies on app.exec() to run deleteLater() calls made while building the window (for
# example, the stats placeholder it swaps for the real panel). processEvents() alone does not run
# them, so start one short real event loop, as the app's own exec() would.
_loop = QEventLoop()
QTimer.singleShot(100, _loop.quit)
_loop.exec()
ARGS.out.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- helpers
def pump(ms: int = 200) -> None:
    end = time.monotonic() + ms / 1000.0
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)


def wait_until(predicate: Callable[[], bool], what: str, timeout: float = 300.0,
               status: Optional[Callable[[], str]] = None) -> None:
    """Pump events until *predicate* holds; with *status*, print it every PROGRESS_EVERY_S
    so a long wait is visibly alive."""
    start = time.monotonic()
    next_report = start + PROGRESS_EVERY_S
    while not predicate():
        now = time.monotonic()
        if now > start + timeout:
            raise TimeoutError(f"Timed out waiting for: {what}")
        if status is not None and now >= next_report:
            print(f"  still waiting for the {what} ({now - start:.0f} s): {status()}", flush=True)
            next_report = now + PROGRESS_EVERY_S
        pump(100)


def _clean(text: str) -> str:
    return text.replace("&", "").replace("...", "…").strip()


def find_action(menu: QMenu, text: str):
    for action in menu.actions():
        if not action.isSeparator() and _clean(action.text()).startswith(_clean(text)):
            return action
    raise KeyError(f"No action starting with {text!r} in menu {menu.title()!r}: "
                   f"{[_clean(a.text()) for a in menu.actions() if not a.isSeparator()]}")


def menu_action(path: Sequence[str]):
    """Return the QAction at a menu path such as ("Calibration", "Auto search calibration")."""
    top = find_action(viewer.menuBar(), path[0])
    action = top
    menu = top.menu()
    for step in path[1:]:
        action = find_action(menu, step)
        menu = action.menu()
    return action


def _outline(painter: QPainter, rect: QRect) -> None:
    pen = QPen(QColor(*RED))
    pen.setWidth(3)
    painter.setPen(pen)
    painter.setBrush(QColor(0, 0, 0, 0))
    painter.drawRect(rect.adjusted(-2, -2, 2, 2))


def save(pixmap: QPixmap, name: str) -> None:
    path = ARGS.out / f"{name}.png"
    pixmap.save(str(path))
    print(f"  saved {path.relative_to(REPO) if path.is_relative_to(REPO) else path}", flush=True)


def rect_of(*widgets: QWidget) -> QRect:
    """Bounding rectangle of one or more widgets, in window coordinates."""
    rect = QRect()
    for widget in widgets:
        rect = rect.united(QRect(widget.mapTo(viewer, QPoint(0, 0)), widget.size()))
    return rect


def _grab_viewer() -> QPixmap:
    """The window as shown. A frame of a demo dataset that was not reviewed for faces and license
    plates (REVIEWED_FRAMES) stops the run before anything is captured."""
    dataset = viewer.session.dataset_path
    reviewed = REVIEWED_FRAMES.get(dataset.name) if dataset is not None else None
    if reviewed is not None:
        bases = image_bases()
        base = bases[viewer.current_index] if bases else ""
        if base not in reviewed:
            shutil.rmtree(TMP, ignore_errors=True)
            sys.exit(f"Privacy: a capture would show {dataset.name}/{base}, which is not reviewed for faces and "
                     "license plates. Nothing was saved for it; list its regions under 'pixelate' in "
                     "demo_workspace.yaml first.")
    return viewer.grab()


def grab_window() -> QPixmap:
    """Window capture inside a transparent WINDOW_MARGIN border (the page shows through, light or
    dark); draw on it with `_painter`."""
    window = _grab_viewer()
    pixmap = QPixmap(window.width() + 2 * WINDOW_MARGIN, window.height() + 2 * WINDOW_MARGIN)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.drawPixmap(WINDOW_MARGIN, WINDOW_MARGIN, window)
    painter.end()
    return pixmap


def _painter(pixmap: QPixmap) -> QPainter:
    """Painter on a `grab_window` capture that takes window coordinates."""
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.translate(WINDOW_MARGIN, WINDOW_MARGIN)
    return painter


def _badge(painter: QPainter, rect: QRect, number: int, anchor: str) -> None:
    """Numbered red disc next to `rect`, placed where it hides the least.

    anchor: "tr" (inside, top-right corner; for large areas), "left" / "right" (outside, beside a
    small widget) or "above" (outside, over it). The disc is kept inside the capture.
    """
    radius = MARKER_RADIUS
    gap = 5
    cx, cy = {
        "tr": (rect.right() - radius - gap, rect.top() + radius + gap),
        "left": (rect.left() - radius - gap, rect.center().y()),
        "right": (rect.right() + radius + gap, rect.center().y()),
        "above": (rect.center().x(), rect.top() - radius - gap),
    }[anchor]
    edge = radius + MARKER_BORDER - WINDOW_MARGIN
    cx = min(max(cx, edge), viewer.width() - edge)
    cy = min(max(cy, edge), viewer.height() - edge)
    painter.setPen(QPen(QColor(255, 255, 255), MARKER_BORDER))
    painter.setBrush(QColor(*RED))
    painter.drawEllipse(QPoint(cx, cy), radius, radius)
    font = painter.font()
    font.setBold(True)
    font.setPixelSize(MARKER_FONT_PX)
    painter.setFont(font)
    painter.drawText(QRect(cx - radius, cy - radius, 2 * radius, 2 * radius), 0x0084, str(number))  # AlignCenter


def _write_marker(number: int) -> None:
    """markers/<number>.svg: the disc of `_badge`, for the legend under a numbered screenshot."""
    size = 2 * (MARKER_RADIUS + MARKER_BORDER)
    centre = size // 2
    path = ARGS.out / "markers" / f"{number}.svg"
    path.parent.mkdir(exist_ok=True)
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">'
        f'<circle cx="{centre}" cy="{centre}" r="{MARKER_RADIUS}" fill="rgb{RED}" stroke="white" '
        f'stroke-width="{MARKER_BORDER}"/>'
        f'<text x="{centre}" y="{centre + 0.35 * MARKER_FONT_PX:g}" text-anchor="middle" font-family="sans-serif" '
        f'font-weight="bold" font-size="{MARKER_FONT_PX}px" fill="white">{number}</text></svg>\n')


def shot_annotated(name: str, regions: Sequence[tuple]) -> None:
    """Window capture with each region outlined and numbered 1..n, for a legend in the guide.

    Each region is (rect, anchor), with the anchors of `_badge`.
    """
    pump(300)
    pixmap = grab_window()
    painter = _painter(pixmap)
    for number, (rect, anchor) in enumerate(regions, start=1):
        _outline(painter, rect)
        _badge(painter, rect, number, anchor)
        _write_marker(number)
    painter.end()
    save(pixmap, name)


def shot_window(name: str, highlight: Optional[QWidget] = None) -> None:
    pump(300)
    pixmap = grab_window()
    if highlight is not None:
        painter = _painter(pixmap)
        _outline(painter, rect_of(highlight))
        painter.end()
    save(pixmap, name)


def shot_menu(path: Sequence[str], name: str) -> None:
    """Draw the menus along `path` open over the window and outline each step."""
    pump(200)
    base = grab_window()
    painter = _painter(base)
    menubar = viewer.menuBar()
    top_action = find_action(menubar, path[0])
    geo = menubar.actionGeometry(top_action)
    area = QRect(menubar.mapTo(viewer, geo.topLeft()), geo.size())
    _outline(painter, area)
    menu = top_action.menu()
    origin = menubar.mapTo(viewer, geo.bottomLeft())
    opened: List[QMenu] = []
    for step in path[1:]:
        menu.popup(viewer.mapToGlobal(origin))
        pump(150)
        opened.append(menu)
        painter.drawPixmap(origin, menu.grab())
        action = find_action(menu, step)
        rect = menu.actionGeometry(action).translated(origin)
        _outline(painter, rect.adjusted(2, 1, -2, -1))
        if action.menu() is not None:
            menu = action.menu()
            origin = QPoint(rect.right() + 1, rect.top())
    painter.end()
    for m in reversed(opened):
        m.hide()
    save(base, name)


def _visible_dialogs() -> List[QWidget]:
    return [w for w in app.topLevelWidgets() if isinstance(w, QDialog) and w.isVisible()]


def capture_dialog(trigger: Callable[[], None], name: Optional[str], finish: str = "reject",
                   settle_ms: int = 700, prepare: Optional[Callable[[QDialog], None]] = None) -> None:
    """Trigger an action that opens a dialog (modal or not), save it, then accept or close it.

    With name=None the dialog is only answered, not saved.
    """
    state = {"done": False}

    def grab() -> None:
        dialogs = _visible_dialogs()
        if not dialogs:
            QTimer.singleShot(200, grab)
            return
        dialog = dialogs[-1]
        if prepare is not None:
            prepare(dialog)
        app.processEvents()
        if name is not None:
            save(dialog.grab(), name)
        if finish == "accept":
            dialog.accept()
        else:
            dialog.reject()
        state["done"] = True

    QTimer.singleShot(settle_ms, grab)
    trigger()
    wait_until(lambda: state["done"], f"dialog for {name}", timeout=60)
    pump(300)


def capture_popup(trigger: Callable[[], None], name: str, outline_span: Optional[Sequence[str]] = None,
                  choose: Optional[str] = None) -> None:
    """Trigger a context menu (QMenu.exec) and save it drawn over the window.

    `outline_span` = (first, last) action texts: the entries from first to last are outlined.
    `choose`: the entry clicked after the capture; by default the menu is closed.
    """
    state = {"done": False}
    base = grab_window()

    def grab() -> None:
        popup = app.activePopupWidget()
        if popup is None:
            QTimer.singleShot(200, grab)
            return
        origin = viewer.mapFromGlobal(popup.mapToGlobal(QPoint(0, 0)))
        painter = _painter(base)
        painter.drawPixmap(origin, popup.grab())
        if outline_span is not None and isinstance(popup, QMenu):
            first, last = find_action(popup, outline_span[0]), find_action(popup, outline_span[1])
            span = popup.actionGeometry(first).united(popup.actionGeometry(last))
            _outline(painter, span.translated(origin).adjusted(2, 1, -2, -1))
        painter.end()
        save(base, name)
        if choose is None:
            popup.close()
        else:  # Return on the active entry, as a click would, so QMenu.exec returns it
            popup.setActiveAction(find_action(popup, choose))
            app.sendEvent(popup, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier))
        state["done"] = True

    QTimer.singleShot(500, grab)
    trigger()
    wait_until(lambda: state["done"], f"popup for {name}", timeout=30)


def view_point(view, x: float, y: float) -> QPoint:
    """Viewport position of the normalized image position (x, y) of an image view."""
    label = view.widget()
    pixmap = label.pixmap()
    return label.mapTo(view.viewport(), QPoint(round(x * pixmap.width()), round(y * pixmap.height())))


def send_mouse(view, kind: QEvent.Type, point: QPoint, button: Qt.MouseButton = Qt.MouseButton.NoButton,
               buttons: Qt.MouseButton = Qt.MouseButton.NoButton) -> None:
    """Deliver a mouse event at viewport position `point` of an image view."""
    app.sendEvent(view.viewport(), QMouseEvent(kind, QPointF(point), QPointF(view.viewport().mapToGlobal(point)),
                                               button, buttons, Qt.KeyboardModifier.NoModifier))


def _draw_pointer(painter: QPainter, tip: QPoint) -> None:
    """Arrow mouse pointer with its tip at `tip` (offscreen captures have no cursor)."""
    shape = [(0, 0), (0, 17), (4, 13), (7, 20), (10, 19), (7, 12), (12, 12)]
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(QColor(255, 255, 255), 1.5))
    painter.setBrush(QColor(0, 0, 0))
    painter.drawPolygon(QPolygon([tip + QPoint(x, y) for x, y in shape]))


def _close_unexpected_message_boxes() -> None:
    """Safety net: report and dismiss any message box the walkthrough did not expect."""
    for widget in app.topLevelWidgets():
        if isinstance(widget, QMessageBox) and widget.isVisible() and not getattr(widget, "_mv_expected", False):
            print(f"  [unexpected message box] {widget.windowTitle()}: {widget.text()[:200]}", flush=True)
            widget.done(QMessageBox.StandardButton.Yes.value)


watchdog = QTimer()
watchdog.timeout.connect(_close_unexpected_message_boxes)
watchdog.start(4000)


def image_bases() -> List[str]:
    session = viewer.session
    if session.collection:
        return list(session.collection.image_bases)
    if session.loader:
        return list(session.loader.image_bases)
    return []


def _row_of(name: str) -> int:
    panel = viewer.workspace_panel
    for row in range(panel.table.rowCount()):
        item = panel.table.item(row, 0)
        if item is not None and item.text().strip() == name:
            return row
    return -1


def wait_background_idle(timeout: float = 900.0) -> None:
    """Wait for the background sweeps a dataset load starts (duplicate scan, detection queue)
    and for a "Run labelling on dataset…" run, until they are still idle after a pause: on a
    busy machine a sweep can start a moment after the load looks finished."""
    def idle() -> bool:
        return (viewer.signature_manager.controller.is_idle() and viewer.calibration_controller.is_idle()
                and not viewer.labelling_workflow.busy)

    deadline = time.monotonic() + timeout
    while True:
        wait_until(idle, "background sweeps to finish", timeout=max(1.0, deadline - time.monotonic()))
        pump(1500)
        if idle():
            return


def open_dataset(name: str) -> None:
    panel = viewer.workspace_panel
    viewer.ui.tab_widget.setCurrentWidget(viewer.ui.tab_workspace)
    # The table is rebuilt after some actions; wait until the dataset row is back.
    wait_until(lambda: _row_of(name) >= 0, f"dataset {name!r} in the workspace table", timeout=60)
    panel.table.selectRow(_row_of(name))
    pump(300)
    previous = image_bases()
    panel.open_button.click()
    wait_until(lambda: image_bases() and image_bases() != previous, f"dataset {name} to load")
    # The app switches to "Dataset / Collection view" itself; this only makes the step explicit.
    viewer.ui.tab_widget.setCurrentWidget(viewer.ui.tab_dataset)
    wait_background_idle()


def finish() -> None:
    viewer.close()
    pump(500)
    if ARGS.keep_temp:
        print(f"Temporary workspace kept at {TMP}")
    else:
        shutil.rmtree(TMP, ignore_errors=True)
    if FAILURES:
        print(f"Done with {len(FAILURES)} error(s) raised by the app:")
        for failure in FAILURES:
            print(f"  - {failure}")
        sys.exit(1)
    print("Done.")
    sys.exit(0)


# ---------------------------------------------------------------- GIFs
def _gif_image(pixmap: QPixmap, width: Optional[int] = None, palette=None):
    """`pixmap` as a GIF frame resized to `width` pixels if given, with its own 256-color palette
    or the one of the GIF frame `palette`."""
    from PIL import Image

    path = TMP / "frame.png"
    pixmap.save(str(path))
    with Image.open(path) as image:
        image = image.convert("RGB")
    if width is not None:
        image = image.resize((width, round(image.height * width / image.width)), Image.Resampling.LANCZOS)
    if palette is not None:
        return image.quantize(palette=palette, dither=Image.Dither.NONE)
    # One palette per frame and no dithering: a palette shared by frames that differ much is spent
    # on the grey window and turned the passer-by's blue jacket cyan.
    return image.quantize(256, Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)


def gif_frame(width: int):
    """Window capture resized to `width` pixels, with its own 256-color palette."""
    pump(300)
    return _gif_image(_grab_viewer(), width)


def save_gif(frames: list, name: str, frame_ms, back_and_forth: bool = False) -> None:
    """Save `frames` as a looping GIF; `frame_ms` is one duration for all frames or one per frame."""
    path = ARGS.out / f"{name}.gif"
    if back_and_forth:
        frames = frames + frames[-2:0:-1]
    # disposal=1 keeps each frame under the next, so the writer stores only what changed.
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=frame_ms, loop=0,
                   optimize=True, disposal=1)
    shown = path.relative_to(REPO) if path.is_relative_to(REPO) else path
    print(f"  saved {shown} ({len(frames)} frames, {path.stat().st_size / 1e6:.1f} MB)", flush=True)


def record_box_drawing(view, start: tuple, end: tuple, name: str, steps: int = 8) -> None:
    """GIF of drawing a box in manual labelling mode: the pointer drags from `start` to `end`
    (normalized image positions in `view`) and the New Label dialog opens, then is cancelled.

    The frames show the whole window.
    """
    viewport = view.viewport().mapTo(viewer, QPoint(0, 0))
    frames: List[QPixmap] = []

    def frame(point: QPoint, dialog: Optional[QDialog] = None) -> None:
        pump(200)
        pixmap = _grab_viewer()
        painter = QPainter(pixmap)
        _draw_pointer(painter, viewport + point)
        if dialog is not None:
            painter.drawPixmap(viewer.mapFromGlobal(dialog.mapToGlobal(QPoint(0, 0))), dialog.grab())
        painter.end()
        frames.append(pixmap)

    first, last = view_point(view, *start), view_point(view, *end)
    send_mouse(view, QEvent.Type.MouseMove, first)
    frame(first)
    send_mouse(view, QEvent.Type.MouseButtonPress, first, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton)
    for step in range(1, steps + 1):
        point = first + (last - first) * (step / steps)
        send_mouse(view, QEvent.Type.MouseMove, point, buttons=Qt.MouseButton.LeftButton)
        frame(point)
    capture_dialog(lambda: send_mouse(view, QEvent.Type.MouseButtonRelease, last, Qt.MouseButton.LeftButton),
                   None, prepare=lambda dialog: frame(last, dialog))
    # The frames differ only in the box and the dialog: with the palette of the last one (the
    # richest) for all, the writer stores only what changes and the GIF stays small.
    last = _gif_image(frames[-1], GIF_WIDTH)
    images = [_gif_image(pixmap, GIF_WIDTH, palette=last) for pixmap in frames[:-1]] + [last]
    # The pointer rests before the drag, moves, and the dialog stays up before the loop starts again
    save_gif(images, name, [1000] + [150] * steps + [3500])


if ARGS.readme_root:
    print("README animations", flush=True)
    pump(1500)
    viewer.workspace_panel.start_open_button.click()
    wait_until(lambda: not viewer._background_jobs, "background workspace scan")
    open_dataset(ARGS.readme_root.name)
    menu_action(["View", "Stereo Alignment", "FOV Focus"]).trigger()
    menu_action(["View", "Show Grid", "Detailed"]).trigger()
    for entry in ("Show labels", "Show projected labels"):  # off on a first launch
        menu_action(["View", "Labels display", entry]).setChecked(True)
    bases = image_bases()
    for gif_name, stems, frame_ms, back_and_forth in README_ANIMATIONS:
        frames = []
        for stem in stems:
            base = f"{README_DATASET}/{stem}"
            if base not in bases:
                FAILURES.append(f"image {base} is not in {ARGS.readme_root.name}")
                continue
            viewer.navigation.jump_to(bases.index(base))
            pump(2500)
            frames.append(gif_frame(GIF_WIDTH))
        if frames:
            save_gif(frames, gif_name, frame_ms, back_and_forth)
    finish()


# ---------------------------------------------------------------- walkthrough
print("1. Workspace", flush=True)
panel = viewer.workspace_panel
pump(1500)  # first launch (empty HOME): the start screen and its welcome message
if not panel.is_start_screen_shown():
    FAILURES.append("the start screen is not shown on first launch")
shot_window("01_start_screen", highlight=panel.start_open_button)
panel.start_open_button.click()


def _pairs_counted() -> bool:
    row = _row_of(ARGS.calib_dataset)
    pairs = panel.table.item(row, 1) if row >= 0 else None
    return pairs is not None and pairs.text().strip() not in ("", "0")


wait_until(lambda: not viewer._background_jobs, "background workspace scan")
wait_until(_pairs_counted, "workspace table to count the pairs", timeout=120)
pump(1500)
panel.table.selectRow(_row_of(ARGS.calib_dataset))
pump(300)
# Numbered areas, explained by the legend under the image in the guide.
shot_annotated("02_workspace_tab", [
    (rect_of(viewer.ui.tab_widget.tabBar()), "right"),  # 1 tabs
    (rect_of(panel.path_label), "right"),               # 2 workspace path
    (rect_of(panel.open_button), "left"),               # 3 Open selected
    (rect_of(panel.table), "tr"),                       # 4 dataset table
    (rect_of(panel.note_edit), "tr"),                   # 5 dataset notes
])

print("2. Viewer", flush=True)
open_dataset(ARGS.calib_dataset)
bases = image_bases()
viewer.navigation.jump_to(min(3, len(bases) - 1))
pump(1500)
ui = viewer.ui
shot_annotated("03_viewer", [
    (rect_of(ui.btn_prev_fast, ui.btn_prev, ui.btn_goto, ui.btn_next, ui.btn_next_fast), "left"),  # 1 navigation
    (rect_of(ui.btn_delete_marked), "above"),           # 2 Delete selected
    (rect_of(viewer.lwir_view), "tr"),                  # 3 LWIR image
    (rect_of(viewer.vis_view), "tr"),                   # 4 visible image
    (rect_of(ui.metadata_container), "tr"),             # 5 metadata
    (rect_of(viewer.stats_panel), "tr"),                # 6 dataset stats
    (rect_of(viewer.statusBar()), "tr"),                # 7 status bar
])

print("3. Cleaning", flush=True)
shot_menu(["Dataset", "Detect delete candidates", "Run duplicate sweep"], "04_delete_candidates_menu")
centre = viewer.mapToGlobal(QPoint(viewer.width() // 3, viewer.height() // 2))
capture_popup(lambda: viewer.marking_controller.show_context_menu(centre), "05_image_context_menu",
              outline_span=("Manual delete", "Pattern match"))

def _report_views(views: Sequence[tuple]) -> Callable[[QDialog], None]:
    """Prepare hook of a report dialog: save it once per (name, heading) of `views`, scrolled to
    the section `heading` (None: the top), so the guide can show the sections side by side."""
    return lambda dialog: _save_report_views(dialog, views)


def _save_report_views(dialog: QDialog, views: Sequence[tuple]) -> None:
    dialog.resize(max(dialog.width(), 1400), max(dialog.height(), 950))
    pump(500)
    scroll = dialog.findChild(QScrollArea)
    headings = {label.text().strip(): label for label in dialog.findChildren(QLabel)}
    for name, heading in views:
        if heading is None:
            scroll.verticalScrollBar().setValue(0)
        elif heading in headings:
            y = headings[heading].mapTo(scroll.widget(), QPoint(0, 0)).y()
            scroll.verticalScrollBar().setValue(max(0, y - 8))
        else:
            FAILURES.append(f"{dialog.windowTitle()} has no section {heading!r}")
            continue
        pump(400)
        save(dialog.grab(), name)


if ARGS.skip_calibration:
    print("4. Calibration and 5. Aligned view: skipped (--skip-calibration)", flush=True)
else:
    print("4. Calibration", flush=True)
    shot_menu(["Calibration", "Auto search calibration candidates"], "06_calibration_menu")
    capture_dialog(lambda: menu_action(["Calibration", "Auto search calibration candidates"]).trigger(),
                   "07_auto_search_dialog", finish="accept")
    wait_until(lambda: not getattr(viewer, "_calib_search_task_id", None), "chessboard auto-search", timeout=1800)
    pump(1000)
    both = [i for i, b in enumerate(bases)
            if all(viewer.state.get_calibration_results(b).get(ch) is True for ch in CHANNEL_DIR_NAMES)]
    print(f"  boards found in both channels: {len(both)} of {len(bases)} pairs", flush=True)
    if both:
        viewer.navigation.jump_to(both[len(both) // 2])
        pump(2000)
        shot_window("08_detected_corners")

    solved = {"intrinsic": False, "extrinsic": False}
    progress = {"intrinsic": "starting", "extrinsic": "starting"}  # the solver's last progress message
    viewer.calibration_solver.calibrationSolved.connect(lambda *a: solved.__setitem__("intrinsic", True))
    viewer.calibration_solver.calibrationFailed.connect(lambda *a: solved.__setitem__("intrinsic", True))
    viewer.calibration_solver.calibrationProgress.connect(
        lambda channel, message: progress.__setitem__("intrinsic", f"{channel} {message}"))
    viewer.calibration_extrinsic_solver.extrinsicSolved.connect(lambda *a: solved.__setitem__("extrinsic", True))
    viewer.calibration_extrinsic_solver.extrinsicFailed.connect(lambda *a: solved.__setitem__("extrinsic", True))
    viewer.calibration_extrinsic_solver.extrinsicProgress.connect(
        lambda channel, message: progress.__setitem__("extrinsic", f"{channel} {message}"))
    capture_dialog(lambda: menu_action(["Calibration", "Compute calibration matrices"]).trigger(),
                   "09_compute_calibration_dialog", finish="accept")
    wait_until(lambda: solved["intrinsic"], "intrinsic solve", timeout=SOLVE_TIMEOUT_S,
               status=lambda: progress["intrinsic"])
    pump(1000)
    capture_dialog(lambda: menu_action(["Calibration", "Compute extrinsic transform"]).trigger(),
                   None, finish="accept")
    wait_until(lambda: solved["extrinsic"], "extrinsic solve", timeout=SOLVE_TIMEOUT_S,
               status=lambda: progress["extrinsic"])
    pump(1000)
    capture_dialog(lambda: menu_action(["Calibration", "Check calibration report"]).trigger(),
                   None, settle_ms=2500, prepare=_report_views([
                       ("11_calibration_report", None),
                       ("11_calibration_report_coverage", "Chessboard coverage:"),
                       ("11_calibration_report_poses", "Calibration pattern pose diversity:"),
                   ]))

    print("5. Aligned view", flush=True)
    shot_menu(["View", "Stereo Alignment", "FOV Focus"], "12_stereo_alignment_menu")
    # A fine grid shows the alignment better
    menu_action(["View", "Show Grid", "Detailed"]).trigger()
    menu_action(["View", "Stereo Alignment", "FOV Focus"]).trigger()
    pump(2500)
    shot_window("13_aligned_view")
    menu_action(["View", "Show Grid", "Thirds"]).trigger()
    menu_action(["View", "Stereo Alignment", "Disabled"]).trigger()
    pump(500)


def jump_to_frame(stem: str) -> None:
    viewer.navigation.jump_to(image_bases().index(stem))
    pump(2000)


if ARGS.labels_dataset:
    print("6. Labelling", flush=True)
    open_dataset(ARGS.labels_dataset)
    demo = ARGS.workspace is None  # the frames of the GIF and the suggestions are those of labels_demo
    if demo:
        jump_to_frame(DRAW_FRAME)
    shot_menu(["Labelling", "Manual labelling mode"], "14_labelling_menu")
    if demo:
        menu_action(["Labelling", "Manual labelling mode"]).trigger()
        pump(500)
        record_box_drawing(viewer.lwir_view, *DRAW_BOX, "14_draw_box")
        jump_to_frame(SUGGESTION_FRAME)
        capture_popup(lambda: send_mouse(viewer.vis_view, QEvent.Type.MouseButtonPress,
                                         view_point(viewer.vis_view, *SUGGESTION_POINT),
                                         Qt.MouseButton.RightButton, Qt.MouseButton.RightButton),
                      "14_suggestion_menu", outline_span=("✓ Accept label", "✗ Reject label"),
                      choose="✓ Accept label")
        menu_action(["Labelling", "Manual labelling mode"]).trigger()
        pump(500)
    else:
        print("  drawing GIF and suggestion menu skipped: they need labels_demo (--bremen-root)", flush=True)
    capture_dialog(lambda: menu_action(["Labelling", "Label report"]).trigger(), None,
                   settle_ms=1500, prepare=_report_views([
                       ("14_label_report", None),
                       ("14_label_report_distribution", "Distribution"),
                       ("14_label_report_classes", "Classes"),
                   ]))

print("7. Export and help", flush=True)
capture_dialog(lambda: menu_action(["File", "Export"]).trigger(), "15_export_dialog", settle_ms=1500,
               prepare=lambda dialog: dialog.resize(max(dialog.width(), 1000), max(dialog.height(), 640)))
shot_menu(["Help", "Report a problem"], "16_help_menu")
finish()
