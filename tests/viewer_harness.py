"""Helpers for tests that drive the real ImageViewer offscreen.

The viewer reads and writes the global app cache (~/.config/multispectral_viewer).
point_app_home() points that cache, and HOME, to the test's temporary folder (conftest does
it for every test). open_viewer() answers the confirmation dialogs with Yes. Dialog texts are recorded in ``viewer.test_messages``.
"""
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional

import cv2
import numpy as np
from PyQt6.QtCore import QThreadPool
from PyQt6.QtWidgets import QApplication, QFileDialog, QInputDialog, QMessageBox

from backend.services.cache_writer import write_cache_payload
from backend.services.dataset_session import DatasetSession
from common.provenance import sweep_origin

_QAPP = None  # keep a reference: an unreferenced QApplication is collected at once


def make_dataset(root: Path, bases: Iterable[str]) -> Path:
    """Write one distinct LWIR/visible pair per base (distinct, so no duplicate is found)."""
    rng = np.random.default_rng(len(str(root)))
    for channel in ("lwir", "visible"):
        for base in bases:
            path = root / channel / f"{base}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), rng.integers(0, 255, (16, 16, 3), dtype=np.uint8))
    return root


def prepare_dataset(ds: Path, marks: Optional[Dict[str, str]] = None, *, trash: Iterable[str] = ()) -> Path:
    """Save ``marks`` as automatic tags, then move the ``trash`` bases to to_delete; returns ``ds``.

    The duplicate sweep is flagged as done, so opening the dataset in the viewer does not
    start one in the background. The session is reset afterwards, so it lets the lock go.
    """
    session = DatasetSession()
    try:
        assert session.load(ds)
        session.mark_sweep_done("duplicates")
        for base, reason in (marks or {}).items():
            session.state.set_mark_reason(base, reason, reason, origin=sweep_origin("quality"))
        trash = list(trash)
        if trash:
            assert session.delete_entries(trash).moved == len(trash)
        write_cache_payload(session.snapshot_cache_payload())
    finally:
        session.reset_state()
    return ds


def saved_marks(ds: Path) -> Dict[str, str]:
    """Marks of a dataset as stored on disk (base -> reason); the session lets the lock go."""
    session = DatasetSession()
    try:
        assert session.load(ds)
        return {b: e["reason"] for b, e in session.state.cache_data["marks"].items()}
    finally:
        session.reset_state()


def saved_sweep_flag(ds: Path, sweep: str = "duplicates") -> bool:
    """A sweep flag of a dataset as stored on disk; the session lets the lock go."""
    session = DatasetSession()
    try:
        assert session.load(ds)
        return session.state.cache_data["sweep_flags"][sweep]
    finally:
        session.reset_state()


def wait_until(condition: Callable[[], bool], timeout: float = 30) -> None:
    """Run workers and deliver their signals until *condition* holds; fail after *timeout* s."""
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        wait_for_workers()
    assert condition(), "timed out"


def wait_for_workers() -> None:
    """Let background workers finish and deliver their queued signals."""
    app = QApplication.instance()
    for _ in range(5):
        QThreadPool.globalInstance().waitForDone(30000)
        app.processEvents()


def point_app_home(tmp_path: Path, monkeypatch) -> None:
    """Point HOME and the global app cache (and its legacy folder) to ``tmp_path``/home.

    conftest applies it to every test; applying it again with the same folder changes nothing.
    """
    import backend.utils.cache as cache_mod
    config_dir = tmp_path / "home" / ".config"
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(cache_mod, "CACHE_DIR", config_dir / "multispectral_viewer")
    monkeypatch.setattr(cache_mod, "CACHE_FILE", config_dir / "multispectral_viewer" / "cache.yaml")
    monkeypatch.setattr(cache_mod, "_LEGACY_CACHE_DIR", config_dir / "multiespectral_viewer")


def isolate_app_home(tmp_path: Path, monkeypatch) -> None:
    """Create the QApplication and point HOME and the global app cache to ``tmp_path``."""
    global _QAPP
    if QApplication.instance() is None:
        _QAPP = QApplication([])
    point_app_home(tmp_path, monkeypatch)


def answer_dialogs(monkeypatch) -> list:
    """Answer the message boxes with Yes or Ok, and record their (title, text)."""
    messages = []

    def _record(_parent, title, text, *args, **kwargs):
        messages.append((title, text))
        return QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QMessageBox, "information", staticmethod(_record))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(_record))
    monkeypatch.setattr(
        QMessageBox, "question",
        staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Yes),
    )
    monkeypatch.setattr(QMessageBox, "exec", lambda self: QMessageBox.StandardButton.Yes)
    return messages


def open_viewer(monkeypatch, workspace: Path):
    """Open the real ImageViewer on ``workspace`` (call isolate_app_home first)."""
    messages = answer_dialogs(monkeypatch)
    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory", staticmethod(lambda *args, **kwargs: str(workspace))
    )

    from frontend.image_viewer import ImageViewer
    viewer = ImageViewer()
    viewer.test_messages = messages
    viewer._handle_set_workspace()
    wait_for_workers()
    return viewer


def answer_text(monkeypatch, text: str) -> None:
    """Answer the next QInputDialog.getText with ``text``."""
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *args, **kwargs: (text, True)))


def close_viewer(viewer) -> None:
    wait_for_workers()
    viewer.close()
    wait_for_workers()
    viewer.deleteLater()
    QApplication.instance().processEvents()
