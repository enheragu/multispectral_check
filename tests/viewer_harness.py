"""Helpers for tests that drive the real ImageViewer offscreen.

The viewer reads and writes the global app cache (~/.config/multispectral_viewer).
open_viewer() points that cache, and HOME, to the test's temporary folder, and answers
the confirmation dialogs with Yes. Dialog texts are recorded in ``viewer.test_messages``.
"""
from pathlib import Path
from typing import Dict, Iterable

import cv2
import numpy as np
from PyQt6.QtCore import QThreadPool
from PyQt6.QtWidgets import QApplication, QFileDialog, QInputDialog, QMessageBox

from backend.services.cache_writer import write_cache_payload
from backend.services.dataset_session import DatasetSession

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


def prepare_dataset(ds: Path, marks: Dict[str, str], *, trash: Iterable[str] = ()) -> None:
    """Save ``marks`` as automatic tags, then move the ``trash`` bases to to_delete.

    The duplicate sweep is flagged as done, so opening the dataset in the viewer does not
    start one in the background.
    """
    session = DatasetSession()
    assert session.load(ds)
    session.mark_sweep_done("duplicates")
    for base, reason in marks.items():
        session.state.set_mark_reason(base, reason, reason, auto=True)
    trash = list(trash)
    if trash:
        kept = {b: e for b, e in session.state.cache_data["marks"].items() if b not in trash}
        session.state.cache_data["marks"] = {
            b: e for b, e in session.state.cache_data["marks"].items() if b in trash
        }
        assert session.delete_marked_entries().moved == len(trash)
        session.state.cache_data["marks"].update(kept)
        session.state.rebuild_reason_counts()
        session.mark_cache_dirty()
    write_cache_payload(session.snapshot_cache_payload())


def saved_marks(ds: Path) -> Dict[str, str]:
    """Marks of a dataset as stored on disk (base -> reason)."""
    session = DatasetSession()
    assert session.load(ds)
    return {b: e["reason"] for b, e in session.state.cache_data["marks"].items()}


def wait_for_workers() -> None:
    """Let background workers finish and deliver their queued signals."""
    app = QApplication.instance()
    for _ in range(5):
        QThreadPool.globalInstance().waitForDone(30000)
        app.processEvents()


def isolate_app_home(tmp_path: Path, monkeypatch) -> None:
    """Point HOME and the global app cache to the test's temporary folder."""
    global _QAPP
    if QApplication.instance() is None:
        _QAPP = QApplication([])
    import backend.utils.cache as cache_mod
    home = tmp_path / "home"
    cache_dir = home / ".config" / "multispectral_viewer"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(cache_mod, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(cache_mod, "CACHE_FILE", cache_dir / "cache.yaml")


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
