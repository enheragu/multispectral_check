"""Adversarial tests of the GUI paths that move or delete dataset files (real ImageViewer, offscreen).

Delete marked, delete by reason, restore, the dataset and workspace resets, "Clear empty
dataset folders", the workspace sweeps and their cancellation, and the right-click menu and
marking keys, driven from the viewer as the menus do, on a dataset and on a collection. After
each one, every image, metadata YAML, companion, label, suggestion and corner file is in its
place or in the trash (and restorable), and .image_labels.yaml agrees with the disk on reopen.

Most tests reproduce a fault of 0.12.2 and earlier that lost files or tags, or left the
state inconsistent. The races are made deterministic with threading events around the real
code.
"""
from pathlib import Path

import pytest

pytest.importorskip("PyQt6")

import viewer_harness as vh
from backend.services.calibration_corners_io import get_corners_file, load_corners, save_corners
from backend.services.dataset_session import DatasetSession
from common.reasons import REASON_BLURRY, REASON_DUPLICATE, REASON_MISSING_PAIR


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


@pytest.fixture
def viewer(monkeypatch, workspace):
    opened = vh.open_viewer(monkeypatch, workspace)
    yield opened
    vh.close_viewer(opened)


def _images(ds: Path):
    """The image files of the dataset, wherever they are (in place or in the trash)."""
    return sorted(str(p.relative_to(ds)) for p in ds.rglob("*.png"))


def _lost_images(ds: Path, bases):
    """The images of ``bases`` that are neither in their channel folder nor in the trash."""
    return [f"{channel}/{base}.png" for base in bases for channel in ("lwir", "visible")
            if not (ds / channel / f"{base}.png").exists()
            and not (ds / "to_delete" / channel / f"{base}.png").exists()]


def _process_events_until(condition, timeout: float = 20) -> None:
    """Deliver queued signals until *condition* holds, without waiting for every worker
    (vh.wait_until waits for the whole pool, held workers included)."""
    import time
    from PyQt6.QtWidgets import QApplication

    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        QApplication.instance().processEvents()
        time.sleep(0.01)
    assert condition(), "timed out"


def _unpaired(ds: Path, base: str) -> None:
    """Leave only the LWIR image of ``base``: a missing pair."""
    (ds / "visible" / f"{base}.png").unlink()


# ----------------------------------------------------------------------------------------
# Reset dataset
# ----------------------------------------------------------------------------------------
def test_reset_dataset_restores_a_trashed_missing_pair(workspace, viewer, monkeypatch):
    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3"])
    _unpaired(ds, "b3")
    vh.prepare_dataset(ds, trash=["b3"])  # tagged missing pair when it loads, then trashed
    assert (ds / "to_delete" / "lwir" / "b3.png").exists()
    viewer._load_dataset(ds)
    vh.answer_text(monkeypatch, "dsA")

    viewer.dataset_actions.reset_dataset()

    assert (ds / "lwir" / "b3.png").exists(), _images(ds)


def test_reset_dataset_keeps_an_archive_companion_folder(workspace, viewer, monkeypatch):
    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2"])
    (ds / "archive").mkdir()
    (ds / "archive" / "b1.txt").write_text("raw sensor data of b1")
    vh.prepare_dataset(ds)
    viewer._load_dataset(ds)
    vh.answer_text(monkeypatch, "dsA")

    viewer.dataset_actions.reset_dataset()

    assert (ds / "archive" / "b1.txt").read_text() == "raw sensor data of b1"


def test_reset_dataset_keeps_the_corners_of_a_trashed_candidate(workspace, viewer, monkeypatch):
    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2"])
    corners = {"lwir": [[1.0, 2.0], [3.0, 4.0]], "visible": [[5.0, 6.0]],
               "image_size": {"lwir": (16, 16), "visible": (16, 16)}}
    save_corners(ds, "b2", corners, image_sizes=corners["image_size"])
    original = load_corners(ds, "b2")
    vh.prepare_dataset(ds, {"b2": REASON_BLURRY}, trash=["b2"])
    assert not get_corners_file(ds, "b2").exists()  # it travels in the archive while trashed
    viewer._load_dataset(ds)
    vh.answer_text(monkeypatch, "dsA")

    viewer.dataset_actions.reset_dataset()

    assert (ds / "lwir" / "b2.png").exists()
    assert load_corners(ds, "b2") == original


def test_reset_dataset_says_how_many_pairs_stay_in_the_trash(workspace, viewer, monkeypatch):
    from backend.dataset_loader import DatasetLoader

    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3"])
    vh.prepare_dataset(ds, {"b2": REASON_BLURRY, "b3": REASON_BLURRY}, trash=["b2", "b3"])
    viewer._load_dataset(ds)
    vh.answer_text(monkeypatch, "dsA")
    real_restore = DatasetLoader._restore_image
    monkeypatch.setattr(DatasetLoader, "_restore_image", lambda self, image_path, *args: (
        False if Path(image_path).stem == "b2" else real_restore(self, image_path, *args)))
    viewer.test_messages.clear()

    viewer.dataset_actions.reset_dataset()

    assert (ds / "lwir" / "b3.png").exists() and (ds / "to_delete" / "lwir" / "b2.png").exists()
    assert any("1 pair could not be restored" in text for _, text in viewer.test_messages)


@pytest.mark.parametrize("scope", ["selected_dataset", "workspace"])
def test_a_reset_from_the_workspace_panel_says_how_many_pairs_stay_in_the_trash(workspace, monkeypatch, scope):
    """Only Dataset › Reset said so; the panel's resets said "reset" and left it to the log."""
    from backend.dataset_loader import DatasetLoader

    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3"])
    vh.prepare_dataset(ds, {"b2": REASON_BLURRY, "b3": REASON_BLURRY}, trash=["b2", "b3"])
    real_restore = DatasetLoader._restore_image
    monkeypatch.setattr(DatasetLoader, "_restore_image", lambda self, image_path, *args: (
        False if Path(image_path).stem == "b2" else real_restore(self, image_path, *args)))
    viewer = vh.open_viewer(monkeypatch, workspace)
    try:
        viewer.test_messages.clear()
        if scope == "selected_dataset":
            panel = viewer.workspace_panel
            panel._selected_index = [info.path for info in panel._infos].index(ds)
            vh.answer_text(monkeypatch, "dsA")
            panel._reset_selected_dataset()
        else:
            vh.answer_text(monkeypatch, "RESET")
            viewer._handle_workspace_reset_all()
            vh.wait_for_workers()
            _process_events_until(lambda: any(title == "Reset workspace" for title, _ in viewer.test_messages))

        assert (ds / "lwir" / "b3.png").exists() and (ds / "to_delete" / "lwir" / "b2.png").exists()
        said = [text for _, text in viewer.test_messages if "1 pair could not be restored" in text]
        assert said and (scope == "selected_dataset" or "dsA (1)" in said[0])
    finally:
        vh.close_viewer(viewer)


# ----------------------------------------------------------------------------------------
# Restore all
# ----------------------------------------------------------------------------------------
def test_restore_all_of_a_trashed_missing_pair(workspace, viewer):
    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3"])
    _unpaired(ds, "b3")
    vh.prepare_dataset(ds, trash=["b3"])
    viewer._load_dataset(ds)

    viewer.restore_images()  # Dataset › Restore from trash › Restore all
    viewer._flush_cache(wait=True)

    assert (ds / "lwir" / "b3.png").exists()  # the file is back...
    session = DatasetSession()
    try:
        assert session.load(ds)
        assert "b3" not in session._archived_entries  # ...so it is no longer recorded as trashed
    finally:
        session.reset_state()
    assert ("Restore", "No image pairs available in to_delete.") not in viewer.test_messages


# ----------------------------------------------------------------------------------------
# Two operations on the same dataset at once (delete by reason, resets, closing)
# ----------------------------------------------------------------------------------------
def _gate_delete_entry(monkeypatch, blocked_base):
    """Hold the worker of "Delete by reason" just before it moves ``blocked_base``."""
    import threading
    from backend.dataset_loader import DatasetLoader

    reached, release, moved = threading.Event(), threading.Event(), threading.Event()
    original = DatasetLoader.delete_entry

    def delete_entry(self, base, mark):
        if base == blocked_base:
            reached.set()
            assert release.wait(20)
            try:
                return original(self, base, mark)
            finally:
                moved.set()
        return original(self, base, mark)

    monkeypatch.setattr(DatasetLoader, "delete_entry", delete_entry)
    return reached, release, moved


def test_opening_another_dataset_while_delete_by_reason_runs_keeps_the_tags(workspace, viewer, monkeypatch):
    ds_a = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3"])
    ds_b = vh.make_dataset(workspace / "dsB", ["c1", "c2"])
    vh.prepare_dataset(ds_a, {"b1": REASON_BLURRY, "b2": REASON_BLURRY})
    vh.prepare_dataset(ds_b)
    reached, release, _moved = _gate_delete_entry(monkeypatch, "b2")
    viewer._load_dataset(ds_a)

    viewer.dataset_actions.delete_by_reason(REASON_BLURRY)
    assert reached.wait(20)
    viewer._load_dataset(ds_b)  # the user opens another dataset meanwhile
    release.set()
    vh.wait_for_workers()
    assert sorted(p.name for p in (ds_a / "to_delete" / "lwir").glob("*.png")) == ["b1.png", "b2.png"]

    viewer._load_dataset(ds_a)
    viewer._restore_by_reason(REASON_BLURRY, "blurry")

    assert viewer.session.get_all_bases() == ["b1", "b2", "b3"]
    assert viewer.state.get_mark_reason("b1") == REASON_BLURRY  # the tags come back
    assert viewer.state.get_mark_reason("b2") == REASON_BLURRY


def test_reset_while_delete_by_reason_runs_loses_no_image(workspace, viewer, monkeypatch):
    import threading
    from backend.dataset_loader import DatasetLoader

    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3"])
    vh.prepare_dataset(ds, {"b1": REASON_BLURRY, "b2": REASON_BLURRY})
    reached, release, moved = _gate_delete_entry(monkeypatch, "b2")
    original_restore = DatasetLoader.restore_from_trash

    def restore_from_trash(self):
        restored = original_restore(self)
        # The worker goes on meanwhile: here it moves b2 between the reset's restore and
        # its removal of to_delete/.
        release.set()
        assert moved.wait(20)
        return restored

    monkeypatch.setattr(DatasetLoader, "restore_from_trash", restore_from_trash)
    viewer._load_dataset(ds)
    vh.answer_text(monkeypatch, "dsA")

    viewer.dataset_actions.delete_by_reason(REASON_BLURRY)
    assert reached.wait(20)
    viewer.dataset_actions.reset_dataset()  # Dataset › Reset dataset, while the files move
    release.set()  # (a reset that refused to run lets the worker go on here)
    vh.wait_for_workers()

    assert _lost_images(ds, ["b1", "b2", "b3"]) == []


def test_workspace_delete_while_a_workspace_reset_runs_loses_no_image(workspace, viewer, monkeypatch):
    """Workspace operations run in parallel (the background reset, a menu entry run meanwhile):
    each loads the dataset in its own session, and the lock is reentrant within the process."""
    import threading
    from backend.dataset_loader import DatasetLoader

    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3"])
    vh.prepare_dataset(ds, {"b1": REASON_BLURRY, "b3": REASON_DUPLICATE}, trash=["b3"])
    reached, release = threading.Event(), threading.Event()
    original_restore = DatasetLoader.restore_from_trash

    def restore_from_trash(self):
        restored = original_restore(self)
        reached.set()  # the reset worker, between its restore and its removal of to_delete/
        assert release.wait(20)
        return restored

    monkeypatch.setattr(DatasetLoader, "restore_from_trash", restore_from_trash)
    vh.answer_text(monkeypatch, "RESET")
    viewer.workspace_panel._refresh()  # the table lists dsA (Reset workspace checks it first)
    vh.wait_for_workers()
    viewer._handle_workspace_reset_all()  # Workspace › Reset workspace (background)
    assert reached.wait(20)
    viewer._run_workspace_delete_by_reason(REASON_BLURRY, "blurry")  # Workspace › Delete marked › blurry
    release.set()
    vh.wait_for_workers()

    assert _lost_images(ds, ["b1", "b2", "b3"]) == []


def test_closing_the_viewer_while_delete_by_reason_runs_keeps_the_tags(workspace, monkeypatch):
    from frontend.services.dataset_actions import _DeleteByReasonWorker

    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3"])
    vh.prepare_dataset(ds, {"b1": REASON_BLURRY, "b2": REASON_BLURRY})
    reached, release, _moved = _gate_delete_entry(monkeypatch, "b2")
    original_cancel = _DeleteByReasonWorker.cancel

    def cancel(self):
        started = original_cancel(self)
        release.set()  # the worker ends the move in course, then stops
        return started

    monkeypatch.setattr(_DeleteByReasonWorker, "cancel", cancel)
    viewer = vh.open_viewer(monkeypatch, workspace)
    viewer._load_dataset(ds)
    viewer.dataset_actions.delete_by_reason(REASON_BLURRY)
    assert reached.wait(20)
    viewer.close()  # File › Exit while the files move: closeEvent cancels the worker
    viewer.deleteLater()
    vh.wait_for_workers()
    moved = sorted(p.stem for p in (ds / "to_delete" / "lwir").glob("*.png"))
    assert moved  # what the worker moved before it stopped

    session = DatasetSession()
    try:
        assert session.load(ds)
        assert session.restore_from_trash_by_reason(REASON_BLURRY) == len(moved)
        for base in moved:
            assert session.state.get_mark_reason(base) == REASON_BLURRY, base  # the tags come back
    finally:
        session.reset_state()


# ----------------------------------------------------------------------------------------
# Collections
# ----------------------------------------------------------------------------------------
def test_delete_selected_with_a_collection_open_does_something(workspace, viewer):
    ds_a = vh.make_dataset(workspace / "col" / "dsA", ["b1", "b2"])
    ds_b = vh.make_dataset(workspace / "col" / "dsB", ["c1", "c2"])
    vh.prepare_dataset(ds_a, {"b1": REASON_BLURRY})
    vh.prepare_dataset(ds_b, {"c2": REASON_DUPLICATE})
    viewer._load_collection(workspace / "col")
    assert viewer.ui.btn_delete_marked.isEnabled()  # "Delete selected (2)"
    viewer.test_messages.clear()

    viewer.delete_marked_images()

    moved = (ds_a / "to_delete" / "lwir" / "b1.png").exists() and (ds_b / "to_delete" / "lwir" / "c2.png").exists()
    assert moved or viewer.test_messages  # it moves the pairs, or it says why it does not


# ----------------------------------------------------------------------------------------
# Clear empty dataset folders
# ----------------------------------------------------------------------------------------
def test_clear_empty_keeps_the_child_datasets_of_a_folder_with_empty_channel_folders(workspace, viewer):
    col = workspace / "col"
    (col / "lwir").mkdir(parents=True)  # left empty: the images went to the child datasets
    (col / "visible").mkdir()
    child = vh.make_dataset(col / "seq1", ["b1", "b2"])
    vh.prepare_dataset(child)
    before = _images(child)

    viewer.dataset_actions.clear_empty_datasets()  # root: the workspace (open_viewer's folder picker)

    assert _images(child) == before


# ----------------------------------------------------------------------------------------
# Marking shortcuts
# ----------------------------------------------------------------------------------------
def test_delete_key_on_an_image_with_another_tag_gives_it_the_manual_tag(workspace, viewer):
    from common.reasons import REASON_USER

    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2"])
    vh.prepare_dataset(ds, {"b1": REASON_BLURRY})
    viewer._load_dataset(ds)
    assert viewer._current_base() == "b1"

    viewer.marking_controller.toggle_mark_current()  # Del

    assert viewer.state.get_mark_reason("b1") == REASON_USER


# ----------------------------------------------------------------------------------------
# Delete selected (Dataset › Delete marked › Delete selected pairs, and the button)
# ----------------------------------------------------------------------------------------
_CORNERS = {"lwir": [[1.0, 2.0], [3.0, 4.0]], "visible": [[5.0, 6.0]],
            "image_size": {"lwir": (16, 16), "visible": (16, 16)}}


def _content(ds: Path):
    """The files that must never be lost (image, metadata, companion, label, suggestion and
    corner files), relative, with their bytes; the caches and the trash records aside."""
    keep = {}
    for path in ds.rglob("*"):
        rel = path.relative_to(ds)
        if path.is_file() and not rel.name.startswith(".") and rel.parts[0] != "to_delete":
            keep[str(rel)] = path.read_bytes()
    return keep


def _rich_dataset(ds: Path) -> Path:
    """b1..b5 with metadata YAMLs, a companion folder, labels, suggestions and corners."""
    vh.make_dataset(ds, ["b1", "b2", "b3", "b4", "b5"])
    for base in ("b2", "b4"):
        for channel in ("lwir", "visible"):
            (ds / channel / f"{base}.yaml").write_text(f"imgName: '{base}'\n")
        (ds / "lidar").mkdir(exist_ok=True)
        (ds / "lidar" / f"{base}.bin").write_bytes(base.encode())
        (ds / "labels" / "lwir").mkdir(parents=True, exist_ok=True)
        (ds / "labels" / "lwir" / f"{base}.yaml").write_text("# a label file\n")
        (ds / "labels" / "suggestions").mkdir(parents=True, exist_ok=True)
        (ds / "labels" / "suggestions" / f"{base}.yaml").write_text("# a suggestion file\n")
    (ds / "lidar" / "b3.bin").write_bytes(b"b3")
    save_corners(ds, "b2", _CORNERS, image_sizes=_CORNERS["image_size"])
    return ds


def test_delete_selected_moves_the_marked_pairs_and_restore_brings_everything_back(workspace, viewer, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    ds = _rich_dataset(workspace / "dsA")
    vh.prepare_dataset(ds, {"b2": REASON_BLURRY, "b4": REASON_DUPLICATE})
    corners = load_corners(ds, "b2")
    before = _content(ds)
    viewer._load_dataset(ds)
    assert viewer.ui.btn_delete_marked.text().endswith("(2)")

    # "No" at the confirmation moves nothing.
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.StandardButton.No))
    viewer.delete_marked_images()
    assert _content(ds) == before
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))

    viewer.delete_marked_images()

    trash = ds / "to_delete"
    for base in ("b2", "b4"):
        for channel in ("lwir", "visible"):
            assert (trash / channel / f"{base}.png").exists() and (trash / channel / f"{base}.yaml").exists()
        assert (trash / "lidar" / f"{base}.bin").exists()
        assert (trash / "reasons" / f"{base}.yaml").exists()
        assert (ds / "labels" / "lwir" / f"{base}.yaml").exists()  # labels and suggestions stay
        assert (ds / "labels" / "suggestions" / f"{base}.yaml").exists()
    assert (ds / "lidar" / "b3.bin").exists()
    assert viewer.session.get_all_bases() == ["b1", "b3", "b5"]
    assert viewer._current_base() in {"b1", "b3", "b5"}
    assert not viewer.ui.btn_delete_marked.isEnabled()
    assert viewer.test_messages[-1][0] == "Moved successfully"
    viewer._flush_cache(wait=True)
    assert vh.saved_marks(ds) == {}
    # Carried by the archive while trashed: the file goes with the save of that archive.
    assert not get_corners_file(ds, "b2").exists()

    viewer.restore_images()
    viewer._flush_cache(wait=True)

    assert viewer.session.get_all_bases() == ["b1", "b2", "b3", "b4", "b5"]
    assert _content(ds) == before
    assert load_corners(ds, "b2") == corners
    assert vh.saved_marks(ds) == {"b2": REASON_BLURRY, "b4": REASON_DUPLICATE}


# ----------------------------------------------------------------------------------------
# Right-click menu
# ----------------------------------------------------------------------------------------
def _choose_in_context_menu(monkeypatch, text):
    """Answer the next context menu with its entry ``text``, clicked (a checkable one toggles)."""
    from PyQt6.QtWidgets import QMenu

    def exec_(menu, *_args):
        for action in menu.actions():
            if action.text() == text:
                action.trigger()
                return action
        raise AssertionError(f"no entry {text!r} in {[a.text() for a in menu.actions()]}")

    monkeypatch.setattr(QMenu, "exec", exec_)


def test_context_menu_tags_untags_and_marks_candidates_in_a_collection(workspace, viewer, monkeypatch):
    from common.reasons import REASON_USER

    ds_a = vh.make_dataset(workspace / "col" / "dsA", ["b1", "b2"])
    ds_b = vh.make_dataset(workspace / "col" / "dsB", ["c1"])
    vh.prepare_dataset(ds_a, {"b1": REASON_BLURRY})
    vh.prepare_dataset(ds_b)
    viewer._load_collection(workspace / "col")
    menu = viewer.marking_controller
    assert viewer._current_base() == "dsA/b1"

    _choose_in_context_menu(monkeypatch, "Manual delete")  # replaces the automatic tag
    menu.show_context_menu(None)
    assert viewer.state.get_mark_reason("dsA/b1") == REASON_USER
    assert not viewer.state.is_mark_auto("dsA/b1")
    _choose_in_context_menu(monkeypatch, "Blurry")
    menu.show_context_menu(None)
    _choose_in_context_menu(monkeypatch, "Blurry")  # checked: clicking it untags
    menu.show_context_menu(None)
    assert viewer.state.get_mark_reason("dsA/b1") is None

    viewer.next_image()
    assert viewer._current_base() == "dsA/b2"
    _choose_in_context_menu(monkeypatch, "Duplicate")
    menu.show_context_menu(None)
    menu.handle_reason_shortcut(REASON_BLURRY)  # B replaces the tag
    _choose_in_context_menu(monkeypatch, "Mark as calibration candidate")
    menu.show_context_menu(None)
    assert viewer.ui.btn_delete_marked.text().endswith("(1)")
    viewer._flush_cache(wait=True)  # a collection saves into its children

    assert vh.saved_marks(ds_a) == {"b2": REASON_BLURRY}
    session = DatasetSession()
    try:
        assert session.load(ds_a)
        assert session.state.is_calibration_marked("b2")
        assert "b1" in session.state.cache_data["overrides"]  # untagged by hand: no sweep tags it again
    finally:
        session.reset_state()
    menu.handle_reason_shortcut(REASON_BLURRY)  # the same key again untags
    assert viewer.state.get_mark_reason("dsA/b2") is None


# ----------------------------------------------------------------------------------------
# Clear empty dataset folders (the GUI flow)
# ----------------------------------------------------------------------------------------
def test_clear_empty_removes_only_free_empty_datasets(workspace, viewer):
    from backend.services import dataset_lock

    empty = workspace / "empty"
    (empty / "lwir").mkdir(parents=True)
    (empty / "visible").mkdir()
    held = workspace / "held"
    (held / "lwir").mkdir(parents=True)
    (held / "visible").mkdir()
    trashed = vh.make_dataset(workspace / "trashed", ["t1"])
    vh.prepare_dataset(trashed, {"t1": REASON_BLURRY}, trash=["t1"])
    full = vh.make_dataset(workspace / "full", ["f1"])
    vh.prepare_dataset(full)
    viewer._load_dataset(full)

    with dataset_lock.acquire([held]):  # this process holds it, as a workspace operation would
        viewer.dataset_actions.clear_empty_datasets()

    assert not empty.exists()
    assert held.exists() and trashed.exists() and full.exists()
    assert (trashed / "to_delete" / "lwir" / "t1.png").exists()
    assert viewer.test_messages[-1][0] == "Cleanup"
    assert "held" in viewer.test_messages[-1][1]  # reported as skipped


# ----------------------------------------------------------------------------------------
# A write error in the middle of a deletion
# ----------------------------------------------------------------------------------------
def test_workspace_delete_all_marked_that_fails_midway_keeps_the_corners(workspace, viewer, monkeypatch):
    import backend.dataset_loader as dataset_loader

    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3"])
    save_corners(ds, "b1", _CORNERS, image_sizes=_CORNERS["image_size"])
    corners = load_corners(ds, "b1")
    vh.prepare_dataset(ds, {"b1": REASON_BLURRY, "b2": REASON_BLURRY})
    original_save_yaml = dataset_loader.save_yaml

    def save_yaml(path, payload, *args, **kwargs):
        if Path(path).name == "b2.yaml" and "reasons" in Path(path).parts:
            raise OSError(28, "No space left on device")  # the delete record of the second pair
        return original_save_yaml(path, payload, *args, **kwargs)

    monkeypatch.setattr(dataset_loader, "save_yaml", save_yaml)
    viewer.workspace_panel._start_sweep(  # Workspace › Delete marked › Delete all marked…
        run_missing=False, run_duplicates=False, run_quality=False,
        run_patterns=False, delete_marked=True, restore_all=False,
    )
    vh.wait_for_workers()
    assert (ds / "to_delete" / "lwir" / "b1.png").exists()  # b1 went before the error

    session = DatasetSession()
    try:
        assert session.load(ds)
        archived = session._archived_entries.get("b1", {}).get("calibration", {}).get("corners")
        assert load_corners(ds, "b1") == corners or archived is not None  # the corners are somewhere
    finally:
        session.reset_state()


# ----------------------------------------------------------------------------------------
# Workspace sweeps: cancel, and start another one meanwhile
# ----------------------------------------------------------------------------------------
def test_a_sweep_started_while_a_cancelled_one_ends_stays_cancellable(workspace, monkeypatch):
    import threading
    from PyQt6.QtWidgets import QWidget
    from frontend.widgets.workspace_dialog import WorkspacePanel, _WorkspaceSweepWorker

    messages = vh.answer_dialogs(monkeypatch)
    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2"])
    vh.prepare_dataset(ds, {"b1": REASON_BLURRY}, trash=["b1"])
    gates = {}  # worker -> the event that lets it run, in creation order
    original_sweep = _WorkspaceSweepWorker._sweep

    def sweep(self):
        assert gates[self].wait(20)
        return original_sweep(self)

    monkeypatch.setattr(_WorkspaceSweepWorker, "_sweep", sweep)
    original_init = _WorkspaceSweepWorker.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        gates[self] = threading.Event()

    monkeypatch.setattr(_WorkspaceSweepWorker, "__init__", init)
    parent = QWidget()  # keep a reference: the panel is deleted with its parent
    panel = WorkspacePanel(parent, workspace, autoload=False)
    ended = []
    panel.writeFinished.connect(lambda: ended.append(True))
    restore = dict(run_missing=False, run_duplicates=False, run_quality=False,
                   run_patterns=False, delete_marked=False, restore_all=True)

    panel._start_sweep(**restore)
    panel._cancel_sweep()  # the user cancels: the worker runs until its current step ends
    panel._start_sweep(**restore)  # and starts another sweep meanwhile
    first, *second = gates
    gates[first].set()
    try:
        _process_events_until(lambda: len(ended) >= 1)  # the cancelled sweep ends; the second waits
        if second:  # started (not refused): it can still be cancelled
            assert panel._sweep_workers == second
        assert not any(title == "Workspace sweep" for title, _text in messages)  # no summary of a cancelled sweep
    finally:
        for gate in gates.values():
            gate.set()
        vh.wait_for_workers()


# ----------------------------------------------------------------------------------------
# Workspace reset: one child of the open collection, and a cancelled reset
# ----------------------------------------------------------------------------------------
def test_reset_of_a_child_of_the_open_collection_from_the_table(workspace, monkeypatch):
    ds_a = vh.make_dataset(workspace / "col" / "dsA", ["b1", "b2"])
    ds_b = vh.make_dataset(workspace / "col" / "dsB", ["c1", "c2"])
    vh.prepare_dataset(ds_a, {"b1": REASON_BLURRY, "b2": REASON_DUPLICATE}, trash=["b2"])
    vh.prepare_dataset(ds_b, {"c1": REASON_DUPLICATE})
    viewer = vh.open_viewer(monkeypatch, workspace)
    try:
        viewer._load_collection(workspace / "col")
        viewer.marking_controller.apply_mark_reason("dsB/c2", REASON_BLURRY)  # pending, not saved
        panel = viewer.workspace_panel
        panel._selected_index = [info.path for info in panel._infos].index(ds_a)
        vh.answer_text(monkeypatch, "dsA")

        panel._reset_selected_dataset()  # Workspace › Reset selected dataset
        viewer._flush_cache(wait=True)

        assert vh.saved_marks(ds_a) == {}
        assert (ds_a / "lwir" / "b2.png").exists() and not (ds_a / "to_delete").exists()
        assert vh.saved_marks(ds_b) == {"c1": REASON_DUPLICATE, "c2": REASON_BLURRY}
        assert viewer.session.loaded_kind == "collection"
        assert "dsA/b2" in viewer.session.get_all_bases()
    finally:
        vh.close_viewer(viewer)


def test_cancelled_workspace_reset_reopens_the_dataset_and_reports_nothing(workspace, monkeypatch):
    import threading
    from frontend.widgets.workspace_dialog import _WorkspaceResetWorker

    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2"])
    vh.prepare_dataset(ds, {"b1": REASON_BLURRY}, trash=["b1"])
    release = threading.Event()
    original_reset = _WorkspaceResetWorker._reset

    def reset(self):
        assert release.wait(20)
        return original_reset(self)

    monkeypatch.setattr(_WorkspaceResetWorker, "_reset", reset)
    viewer = vh.open_viewer(monkeypatch, workspace)
    try:
        viewer._load_dataset(ds)
        vh.answer_text(monkeypatch, "RESET")
        viewer._handle_workspace_reset_all()
        assert viewer.session.dataset_path is None  # closed while the reset runs
        viewer.test_messages.clear()

        viewer.workspace_panel._cancel_reset()
        assert viewer.session.dataset_path is None  # still closed: the worker has not ended
        release.set()
        vh.wait_for_workers()

        assert viewer.session.dataset_path == ds
        assert not any(title == "Reset workspace" for title, _text in viewer.test_messages)
        assert (ds / "to_delete" / "lwir" / "b1.png").exists()  # cancelled before it started
        assert vh.saved_marks(ds) == {}
    finally:
        vh.close_viewer(viewer)


# ----------------------------------------------------------------------------------------
# Delete by reason and the delete filters
# ----------------------------------------------------------------------------------------
def test_delete_by_reason_leaves_a_filter_that_matches_nothing(workspace, viewer):
    from backend.services.filter_modes import FILTER_ALL, FILTER_DELETE_BLURRY

    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3"])
    vh.prepare_dataset(ds, {"b2": REASON_BLURRY})
    viewer._load_dataset(ds)
    viewer.filter_controller._handle_filter_change(FILTER_DELETE_BLURRY)  # View › Filter › Delete (blurry)

    viewer.dataset_actions.delete_by_reason(REASON_BLURRY)  # Dataset › Delete marked › blurry
    vh.wait_for_workers()

    assert viewer.filter_controller.filter_mode == FILTER_ALL  # as after "Delete selected pairs"


# ----------------------------------------------------------------------------------------
# One data operation at a time (OperationGuard)
# ----------------------------------------------------------------------------------------
def test_every_data_operation_is_refused_while_delete_by_reason_runs(workspace, viewer, monkeypatch):
    from common.ui_messages import OP_DATASET_DELETE, TITLE_OPERATION_RUNNING, operation_running_message

    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3"])
    vh.prepare_dataset(ds, {"b1": REASON_BLURRY, "b2": REASON_BLURRY, "b3": REASON_DUPLICATE})
    reached, release, _moved = _gate_delete_entry(monkeypatch, "b2")
    viewer._load_dataset(ds)
    vh.answer_text(monkeypatch, "dsA")
    viewer.dataset_actions.delete_by_reason(REASON_BLURRY)
    assert reached.wait(20)
    viewer.test_messages.clear()
    panel = viewer.workspace_panel
    sweep = dict(run_missing=True, run_duplicates=False, run_quality=False,
                 run_patterns=False, delete_marked=False, restore_all=False)
    attempts = [
        viewer.delete_marked_images,  # Delete selected (N)
        lambda: viewer.dataset_actions.delete_by_reason(REASON_DUPLICATE),
        viewer.restore_images,
        lambda: viewer._restore_by_reason(REASON_BLURRY, "blurry"),
        lambda: viewer._untag_by_reason(None, "all"),
        viewer.dataset_actions.reset_dataset,
        viewer.clear_empty_datasets,
        lambda: viewer._run_workspace_delete_by_reason(REASON_DUPLICATE, "duplicate"),
        lambda: viewer._run_workspace_untag_by_reason(None, "all"),
        lambda: viewer._run_workspace_restore_by_reason(REASON_BLURRY, "blurry"),
        viewer._handle_workspace_delete_all,  # a workspace sweep
        viewer._handle_workspace_restore_all,
        lambda: panel._start_sweep(**sweep),
        viewer._handle_workspace_reset_selected,
        viewer._handle_workspace_reset_all,
    ]
    for attempt in attempts:
        attempt()

    refusal = (TITLE_OPERATION_RUNNING, operation_running_message(OP_DATASET_DELETE))
    assert viewer.test_messages == [refusal] * len(attempts)
    release.set()
    vh.wait_for_workers()
    assert viewer.operation_guard.running is None  # the job ended: the next one runs
    assert viewer.state.get_mark_reason("b3") == REASON_DUPLICATE  # untouched meanwhile
    assert sorted(p.name for p in (ds / "to_delete" / "lwir").glob("*.png")) == ["b1.png", "b2.png"]
    viewer.restore_images()
    assert viewer.session.get_all_bases() == ["b1", "b2", "b3"]


def test_a_data_operation_is_refused_while_a_workspace_sweep_runs(workspace, viewer, monkeypatch):
    import threading
    from common.ui_messages import OP_WORKSPACE_SWEEP, TITLE_OPERATION_RUNNING, operation_running_message
    from frontend.widgets.workspace_dialog import _WorkspaceSweepWorker

    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2"])
    vh.prepare_dataset(ds, {"b1": REASON_BLURRY}, trash=["b1"])
    release = threading.Event()
    original_sweep = _WorkspaceSweepWorker._sweep

    def sweep(self):
        assert release.wait(20)
        return original_sweep(self)

    monkeypatch.setattr(_WorkspaceSweepWorker, "_sweep", sweep)
    viewer._handle_workspace_restore_all()  # Workspace › Restore from trash › Restore all…
    viewer.test_messages.clear()
    viewer._run_workspace_delete_by_reason(REASON_BLURRY, "blurry")
    viewer._handle_workspace_restore_all()
    release.set()
    vh.wait_for_workers()

    refusal = (TITLE_OPERATION_RUNNING, operation_running_message(OP_WORKSPACE_SWEEP))
    assert viewer.test_messages[:2] == [refusal, refusal]
    assert viewer.operation_guard.running is None
    assert (ds / "lwir" / "b1.png").exists()  # restored by the sweep, not moved again


def test_a_dataset_asked_for_while_delete_by_reason_runs_opens_when_it_ends(workspace, viewer, monkeypatch):
    from common.ui_messages import MSG_OPEN_AFTER_DELETE_JOB

    ds_a = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3"])
    ds_b = vh.make_dataset(workspace / "dsB", ["c1", "c2"])
    vh.prepare_dataset(ds_a, {"b1": REASON_BLURRY, "b2": REASON_BLURRY})
    vh.prepare_dataset(ds_b)
    reached, release, _moved = _gate_delete_entry(monkeypatch, "b2")
    viewer._load_dataset(ds_a)
    viewer.dataset_actions.delete_by_reason(REASON_BLURRY)
    assert reached.wait(20)

    viewer._load_dataset(ds_b)
    assert viewer.session.dataset_path == ds_a  # the job records its result in A first
    assert ("Open dataset", MSG_OPEN_AFTER_DELETE_JOB) in viewer.test_messages
    release.set()
    vh.wait_for_workers()

    assert viewer.session.dataset_path == ds_b
    assert vh.saved_marks(ds_a) == {}  # A was saved with its moved pairs archived
    session = DatasetSession()
    try:
        assert session.load(ds_a)
        assert sorted(session._archived_entries) == ["b1", "b2"]
    finally:
        session.reset_state()


# ----------------------------------------------------------------------------------------
# After a delete or a restore: the same image, or the nearest one left
# ----------------------------------------------------------------------------------------
def test_delete_and_restore_stay_on_the_image_shown(workspace, viewer):
    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3", "b4", "b5"])
    vh.prepare_dataset(ds, {"b2": REASON_BLURRY, "b4": REASON_DUPLICATE})
    viewer._load_dataset(ds)
    viewer.current_index = 2
    assert viewer._current_base() == "b3"

    viewer.delete_marked_images()
    assert viewer._current_base() == "b3"  # index 1 now (index 2 is b5)
    viewer.restore_images()
    assert viewer._current_base() == "b3"  # index 2 again (index 1 is b2)
    viewer.dataset_actions.delete_by_reason(REASON_BLURRY)  # b2, restored with its tag
    vh.wait_for_workers()
    assert viewer.session.get_all_bases() == ["b1", "b3", "b4", "b5"]
    assert viewer._current_base() == "b3"


def test_delete_of_the_image_shown_moves_to_the_nearest_one_left(workspace, viewer):
    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3", "b4", "b5", "b6"])
    vh.prepare_dataset(ds, {"b2": REASON_BLURRY, "b3": REASON_BLURRY, "b5": REASON_DUPLICATE})
    viewer._load_dataset(ds)
    viewer.current_index = 2  # b3

    viewer.delete_marked_images()  # b2, b3 and b5: b4 is the nearest one left
    assert viewer._current_base() == "b4"

    viewer._flush_cache(wait=True)  # (no tag left) the workspace menu, with the dataset open:
    viewer.marking_controller.apply_mark_reason("b4", REASON_BLURRY)
    viewer._run_workspace_delete_by_reason(REASON_BLURRY, "blurry")
    assert viewer.session.get_all_bases() == ["b1", "b6"]
    assert viewer._current_base() == "b6"  # as near as b1: the one after wins


# ----------------------------------------------------------------------------------------
# Untagging by hand an automatic tag is remembered, and the filter follows the tags
# ----------------------------------------------------------------------------------------
def test_del_twice_on_an_automatic_tag_is_remembered_by_the_next_sweep(workspace, viewer):
    from common.reasons import REASON_USER

    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2"])
    vh.prepare_dataset(ds, {"b1": REASON_BLURRY})
    viewer._load_dataset(ds)
    assert viewer._current_base() == "b1"

    viewer.marking_controller.toggle_mark_current()  # Del: "Manual delete" replaces "Blurry"
    assert viewer.state.get_mark_reason("b1") == REASON_USER
    viewer.marking_controller.toggle_mark_current()  # Del again: untagged
    assert viewer.state.get_mark_reason("b1") is None
    viewer._flush_cache(wait=True)

    session = DatasetSession()
    try:
        assert session.load(ds)
        assert "b1" in session.state.cache_data["overrides"]
        assert session.state.apply_auto_marks({"b1": REASON_BLURRY}, _quality_stamp()) == 0
    finally:
        session.reset_state()


def _quality_stamp():
    from common.provenance import stamp, sweep_origin
    return stamp(sweep_origin("quality"))


def test_a_tag_key_that_empties_the_delete_filter_shows_all_images(workspace, viewer):
    from backend.services.filter_modes import FILTER_ALL, FILTER_DELETE_BLURRY

    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3"])
    vh.prepare_dataset(ds, {"b2": REASON_BLURRY})
    viewer._load_dataset(ds)
    viewer.current_index = 1
    viewer.filter_controller._handle_filter_change(FILTER_DELETE_BLURRY)

    viewer.marking_controller.handle_reason_shortcut(REASON_BLURRY)  # B again: untagged

    assert viewer.filter_controller.filter_mode == FILTER_ALL


# ----------------------------------------------------------------------------------------
# Delete marked with a collection open
# ----------------------------------------------------------------------------------------
def test_delete_marked_in_a_collection_moves_and_archives_in_each_child(workspace, viewer):
    ds_a = vh.make_dataset(workspace / "col" / "dsA", ["b1", "b2"])
    ds_b = vh.make_dataset(workspace / "col" / "dsB", ["c1", "c2"])
    vh.prepare_dataset(ds_a, {"b1": REASON_BLURRY})
    vh.prepare_dataset(ds_b, {"c2": REASON_DUPLICATE})
    viewer._load_collection(workspace / "col")

    viewer.dataset_actions.delete_by_reason(REASON_DUPLICATE)  # Dataset › Delete marked › duplicates
    assert (ds_b / "to_delete" / "lwir" / "c2.png").exists() and (ds_a / "lwir" / "b1.png").exists()
    viewer.delete_marked_images()  # Delete selected (1)
    assert (ds_a / "to_delete" / "lwir" / "b1.png").exists()
    assert viewer.session.loaded_kind == "collection"
    assert viewer.session.get_all_bases() == ["dsA/b2", "dsB/c1"]
    assert viewer.test_messages[-1][0] == "Moved successfully"

    viewer.restore_images()  # the tags come back with the pairs
    assert vh.saved_marks(ds_a) == {"b1": REASON_BLURRY}
    assert vh.saved_marks(ds_b) == {"c2": REASON_DUPLICATE}


# ----------------------------------------------------------------------------------------
# Reset workspace right after a refresh; a delete record that cannot be written
# ----------------------------------------------------------------------------------------
def test_reset_workspace_does_not_wait_for_the_table_scan(workspace, viewer, monkeypatch):
    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2"])
    vh.prepare_dataset(ds, {"b1": REASON_BLURRY})
    viewer.workspace_panel._infos = []  # the table not scanned yet (its scan is asynchronous)
    vh.answer_text(monkeypatch, "RESET")

    viewer._handle_workspace_reset_all()
    vh.wait_for_workers()

    assert ("Reset workspace", "No datasets loaded from this workspace.") not in viewer.test_messages
    assert vh.saved_marks(ds) == {}


def test_delete_selected_with_a_record_that_cannot_be_written(workspace, viewer, monkeypatch):
    import backend.dataset_loader as dataset_loader
    from common.ui_messages import format_move_failure

    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3"])
    save_corners(ds, "b1", _CORNERS, image_sizes=_CORNERS["image_size"])
    corners = load_corners(ds, "b1")
    vh.prepare_dataset(ds, {"b1": REASON_BLURRY, "b2": REASON_BLURRY})
    original_save_yaml = dataset_loader.save_yaml

    def save_yaml(path, payload, *args, **kwargs):
        if Path(path).name == "b2.yaml" and "reasons" in Path(path).parts:
            return False  # a full disk: save_yaml logs it and returns False
        return original_save_yaml(path, payload, *args, **kwargs)

    monkeypatch.setattr(dataset_loader, "save_yaml", save_yaml)
    viewer._load_dataset(ds)
    viewer.delete_marked_images()

    assert viewer.test_messages[-1] == ("Move failed", format_move_failure(["b2"]))
    assert (ds / "lwir" / "b2.png").exists() and (ds / "to_delete" / "lwir" / "b1.png").exists()
    viewer._flush_cache(wait=True)
    session = DatasetSession()
    try:
        assert session.load(ds)
        assert session.state.get_mark_reason("b2") == REASON_BLURRY
        archived = session._archived_entries["b1"]["calibration"]["corners"]
        assert (archived["lwir"], archived["visible"]) == (corners["lwir"], corners["visible"])
    finally:
        session.reset_state()


# ----------------------------------------------------------------------------------------
# Clear empty dataset folders: the confirmation lists what goes, and it is checked again
# ----------------------------------------------------------------------------------------
def test_clear_empty_lists_what_it_deletes_and_checks_each_folder_again(workspace, viewer, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    a = workspace / "a"
    (a / "lwir").mkdir(parents=True)
    (a / "visible").mkdir()
    (a / ".summary_cache.yaml").write_text("")
    b = workspace / "b"
    (b / "lwir").mkdir(parents=True)
    shown = []

    def exec_(box):
        shown.append(box.text())
        (b / "lwir" / "0001.png").write_bytes(b"png")  # a capture writes into b while asking
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "exec", exec_)
    viewer.dataset_actions.clear_empty_datasets()

    assert "- a: .summary_cache.yaml, lwir/, visible/" in shown[0] and "- b: lwir/" in shown[0]
    assert not a.exists()
    assert (b / "lwir" / "0001.png").exists()
    assert "b: it holds data now, kept" in viewer.test_messages[-1][1]
