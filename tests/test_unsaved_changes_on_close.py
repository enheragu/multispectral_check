"""A dataset whose changes cannot be saved, closed from the viewer (real ImageViewer, offscreen).

Opening another dataset or another workspace, an operation of the workspace that closes the
open dataset, and closing the app save it first. A save that fails is tried again once; if it
fails again, the user chooses: Retry, Save a copy in another folder..., Discard changes and
continue (confirmed), or Cancel (the dataset stays open). Nothing is lost without that choice,
and the user is never stuck.
"""
from pathlib import Path
from typing import List

import pytest
import yaml

pytest.importorskip("PyQt6")

import viewer_harness as vh
import backend.services.cache_service as cache_service
from common.reasons import REASON_BLURRY, REASON_USER
from config import get_config
from frontend.widgets import unsaved_changes_dialog as dialog


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


@pytest.fixture
def viewers():
    opened: List = []
    yield opened
    for viewer in opened:
        vh.close_viewer(viewer)


def _open(monkeypatch, workspace, viewers, ds):
    viewer = vh.open_viewer(monkeypatch, workspace)
    viewers.append(viewer)
    viewer._load_dataset(ds)
    assert viewer.session.dataset_path == ds
    return viewer


def _tag(viewer, base, reason=REASON_USER):
    viewer.current_index = viewer.session.get_all_bases().index(base)
    viewer.load_current()
    assert viewer.marking_controller.apply_mark_reason(base, reason)


def _disk_fails_for(monkeypatch, *folders: Path) -> List[Path]:
    """Every save into ``folders`` fails as on a full disk (save_yaml logs it, returns False);
    other folders (a copy chosen elsewhere) are written. Returns the paths it refused; clear
    the list's ``failing`` flag (refused.failing = False) to give the disk room again."""
    real = cache_service.save_yaml
    refused = _Refused()
    resolved = [Path(folder).resolve() for folder in folders]

    def save_yaml(path, *args, **kwargs):
        if refused.failing and any(Path(path).resolve().is_relative_to(folder) for folder in resolved):
            refused.append(Path(path))
            return False
        return real(path, *args, **kwargs)

    monkeypatch.setattr(cache_service, "save_yaml", save_yaml)
    return refused


class _Refused(list):
    failing = True


def _answers(monkeypatch, *choices) -> List[List[str]]:
    """Answer the dialog with ``choices`` in turn; returns the dataset names of each question."""
    asked: List[List[str]] = []
    pending = list(choices)

    def ask(_parent, names, *, allow_cancel):
        asked.append(list(names))
        assert pending, f"unexpected question about {names}"
        choice = pending.pop(0)
        assert allow_cancel or choice != dialog.CHOICE_CANCEL
        return choice

    monkeypatch.setattr(dialog, "ask_unsaved_changes", ask)
    return asked


def _confirm_discard(monkeypatch, answer):
    from PyQt6.QtWidgets import QMessageBox
    asked = []

    def question(_parent, title, text, *args, **kwargs):
        asked.append(text)
        return answer

    monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
    return asked


def _choose_folder(monkeypatch, folder: Path):
    from PyQt6.QtWidgets import QFileDialog
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *args, **kwargs: str(folder)))


@pytest.fixture
def two_datasets(workspace):
    ds_a = vh.prepare_dataset(vh.make_dataset(workspace / "dsA", ["a1", "a2"]), {})
    ds_b = vh.prepare_dataset(vh.make_dataset(workspace / "dsB", ["b1"]), {})
    return ds_a, ds_b


# ----------------------------------------------------------------------
# Opening another dataset
# ----------------------------------------------------------------------
def test_cancel_keeps_the_dataset_open_with_its_changes(two_datasets, workspace, viewers, monkeypatch):
    ds_a, ds_b = two_datasets
    viewer = _open(monkeypatch, workspace, viewers, ds_a)
    _tag(viewer, "a1")
    real = cache_service.save_yaml
    refused = _disk_fails_for(monkeypatch, ds_a)
    asked = _answers(monkeypatch, dialog.CHOICE_CANCEL)

    viewer._load_dataset(ds_b)

    assert asked == [["dsA"]]
    assert len(refused) >= 2  # the save, and its automatic retry, before asking
    assert viewer.session.dataset_path == ds_a  # stays open...
    assert viewer.state.get_mark_reason("a1") == REASON_USER  # ...with its change, still to save
    monkeypatch.setattr(cache_service, "save_yaml", real)  # the disk works again
    viewer._load_dataset(ds_b)
    assert viewer.session.dataset_path == ds_b
    assert vh.saved_marks(ds_a) == {"a1": REASON_USER}


def test_retry_saves_once_the_disk_works_again(two_datasets, workspace, viewers, monkeypatch):
    ds_a, ds_b = two_datasets
    viewer = _open(monkeypatch, workspace, viewers, ds_a)
    _tag(viewer, "a1")
    real = cache_service.save_yaml
    _disk_fails_for(monkeypatch, ds_a)

    def retry_after_freeing_space(_parent, names, *, allow_cancel):
        monkeypatch.setattr(cache_service, "save_yaml", real)
        return dialog.CHOICE_RETRY

    monkeypatch.setattr(dialog, "ask_unsaved_changes", retry_after_freeing_space)

    viewer._load_dataset(ds_b)

    assert viewer.session.dataset_path == ds_b
    assert vh.saved_marks(ds_a) == {"a1": REASON_USER}


def test_save_a_copy_keeps_the_changes_in_the_chosen_folder(two_datasets, workspace, viewers, monkeypatch, tmp_path):
    ds_a, ds_b = two_datasets
    viewer = _open(monkeypatch, workspace, viewers, ds_a)
    _tag(viewer, "a1")
    before = (ds_a / get_config().dataset_cache_filename).read_text(encoding="utf-8")
    _disk_fails_for(monkeypatch, ds_a)
    rescue = tmp_path / "rescue"
    rescue.mkdir()
    _choose_folder(monkeypatch, rescue)
    _answers(monkeypatch, dialog.CHOICE_SAVE_COPY)

    viewer._load_dataset(ds_b)

    assert viewer.session.dataset_path == ds_b
    assert (ds_a / get_config().dataset_cache_filename).read_text(encoding="utf-8") == before
    copies = list(rescue.iterdir())
    assert len(copies) == 1 and copies[0].name.startswith(f"dsA{get_config().dataset_cache_filename}")
    saved = yaml.safe_load(copies[0].read_text(encoding="utf-8"))
    assert saved["marks"]["a1"]["reason"] == REASON_USER  # the format of the dataset file
    assert any(str(copies[0]) in text for _, text in viewer.test_messages)


def test_discard_asks_for_confirmation_and_then_drops_the_changes(two_datasets, workspace, viewers, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    ds_a, ds_b = two_datasets
    viewer = _open(monkeypatch, workspace, viewers, ds_a)
    _tag(viewer, "a1")
    _disk_fails_for(monkeypatch, ds_a)
    asked = _answers(monkeypatch, dialog.CHOICE_DISCARD, dialog.CHOICE_DISCARD)
    confirmations = []

    def question(_parent, title, text, *args, **kwargs):
        confirmations.append(text)
        return QMessageBox.StandardButton.No if len(confirmations) == 1 else QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", staticmethod(question))

    viewer._load_dataset(ds_b)

    assert len(asked) == 2 and len(confirmations) == 2  # "No" to the confirmation asks again
    assert "'dsA'" in confirmations[0]
    assert viewer.session.dataset_path == ds_b
    assert vh.saved_marks(ds_a) == {}


# ----------------------------------------------------------------------
# Other paths that close the open dataset
# ----------------------------------------------------------------------
def test_another_workspace_asks_too(two_datasets, workspace, viewers, monkeypatch, tmp_path):
    from PyQt6.QtWidgets import QFileDialog

    ds_a, _ds_b = two_datasets
    viewer = _open(monkeypatch, workspace, viewers, ds_a)
    _tag(viewer, "a1")
    refused = _disk_fails_for(monkeypatch, ds_a)
    asked = _answers(monkeypatch, dialog.CHOICE_CANCEL)
    other = tmp_path / "other_ws"
    other.mkdir()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *args, **kwargs: str(other)))

    viewer._handle_set_workspace()

    assert asked == [["dsA"]]
    assert viewer.session.dataset_path == ds_a
    assert Path(viewer.workspace_dir) == workspace  # the workspace did not change either
    refused.failing = False  # the disk has room again: closing the viewer saves it


def test_a_workspace_operation_that_closes_it_asks_and_cancel_runs_nothing(workspace, viewers, monkeypatch):
    ds_a = vh.prepare_dataset(vh.make_dataset(workspace / "dsA", ["a1", "a2"]), {"a2": REASON_BLURRY})
    viewer = _open(monkeypatch, workspace, viewers, ds_a)
    _tag(viewer, "a1")
    refused = _disk_fails_for(monkeypatch, ds_a)
    asked = _answers(monkeypatch, dialog.CHOICE_CANCEL)

    viewer._run_workspace_untag_by_reason(REASON_BLURRY, "blurry")  # Workspace › Untag › blurry

    assert asked == [["dsA"]]
    assert viewer.state.get_mark_reason("a2") == REASON_BLURRY
    assert vh.saved_marks(ds_a) == {"a2": REASON_BLURRY}  # not untagged on disk either
    assert viewer.operation_guard.running is None
    refused.failing = False


def test_a_background_workspace_sweep_cancelled_in_the_question_does_not_start(workspace, viewers, monkeypatch):
    ds_a = vh.prepare_dataset(vh.make_dataset(workspace / "dsA", ["a1", "a2"]), {})
    viewer = _open(monkeypatch, workspace, viewers, ds_a)
    _tag(viewer, "a1")
    refused = _disk_fails_for(monkeypatch, ds_a)
    _answers(monkeypatch, dialog.CHOICE_CANCEL)
    started = []
    monkeypatch.setattr(viewer.workspace_panel.thread_pool, "start", started.append)

    viewer.workspace_panel._start_sweep(run_missing=True, run_duplicates=False, run_quality=False,
                                        run_patterns=False, delete_marked=False, restore_all=False)

    assert started == []
    assert viewer.operation_guard.running is None  # free for the next one
    assert viewer._workspace_write_count == 0
    assert viewer.session.dataset_path == ds_a and viewer.state.get_mark_reason("a1") == REASON_USER
    refused.failing = False


# ----------------------------------------------------------------------
# Closing the app
# ----------------------------------------------------------------------
def test_closing_the_app_can_be_cancelled_and_then_saves(two_datasets, workspace, monkeypatch):
    ds_a, _ds_b = two_datasets
    viewer = vh.open_viewer(monkeypatch, workspace)
    viewer._load_dataset(ds_a)
    _tag(viewer, "a1")
    refused = _disk_fails_for(monkeypatch, ds_a)
    _answers(monkeypatch, dialog.CHOICE_CANCEL)

    assert viewer.close() is False  # File › Exit, then Cancel: the window stays
    assert not viewer._is_closing
    assert viewer.session.dataset_path == ds_a

    refused.failing = False
    vh.close_viewer(viewer)
    assert vh.saved_marks(ds_a) == {"a1": REASON_USER}


def test_a_collection_child_that_cannot_be_saved_is_named_and_copied(workspace, viewers, monkeypatch, tmp_path):
    col = workspace / "col"
    a = vh.prepare_dataset(vh.make_dataset(col / "a", ["a1"]), {})
    b = vh.prepare_dataset(vh.make_dataset(col / "b", ["b1"]), {})
    viewer = vh.open_viewer(monkeypatch, workspace)
    viewers.append(viewer)
    viewer._load_collection(col)
    _tag(viewer, "a/a1")
    _tag(viewer, "b/b1")
    _disk_fails_for(monkeypatch, a)
    rescue = tmp_path / "rescue"
    rescue.mkdir()
    _choose_folder(monkeypatch, rescue)
    asked = _answers(monkeypatch, dialog.CHOICE_SAVE_COPY)

    viewer._load_dataset(b)

    assert asked == [["a"]]
    assert vh.saved_marks(b) == {"b1": REASON_USER}
    copies = list(rescue.iterdir())
    assert len(copies) == 1
    assert yaml.safe_load(copies[0].read_text(encoding="utf-8"))["marks"]["a1"]["reason"] == REASON_USER


def test_a_dataset_already_copied_is_not_asked_about_again(workspace, viewers, monkeypatch, tmp_path):
    """Save a copy wrote a's copy but not b's: a Retry (whose save of a fails again) and a
    second Save a copy are about b alone, so a gets one copy only."""
    col = workspace / "col"
    a = vh.prepare_dataset(vh.make_dataset(col / "a", ["a1"]), {})
    b = vh.prepare_dataset(vh.make_dataset(col / "b", ["b1"]), {})
    viewer = vh.open_viewer(monkeypatch, workspace)
    viewers.append(viewer)
    viewer._load_collection(col)
    _tag(viewer, "a/a1")
    _tag(viewer, "b/b1")
    rescue = tmp_path / "rescue"
    rescue.mkdir()
    _choose_folder(monkeypatch, rescue)
    real = cache_service.save_yaml
    full = [a.resolve(), b.resolve()]
    rescue_full_for_b = [True]

    def save_yaml(path, *args, **kwargs):
        path = Path(path).resolve()
        if any(path.is_relative_to(folder) for folder in full):
            return False  # the datasets' disk stays full
        if rescue_full_for_b[0] and path.parent == rescue.resolve() and path.name.startswith("b"):
            return False  # b's copy does not fit in the rescue folder, the first time
        return real(path, *args, **kwargs)

    monkeypatch.setattr(cache_service, "save_yaml", save_yaml)
    asked: List[List[str]] = []
    choices = [dialog.CHOICE_SAVE_COPY, dialog.CHOICE_RETRY, dialog.CHOICE_SAVE_COPY]

    def ask(_parent, names, *, allow_cancel):
        asked.append(list(names))
        if len(asked) == 3:
            rescue_full_for_b[0] = False
        return choices[len(asked) - 1]

    monkeypatch.setattr(dialog, "ask_unsaved_changes", ask)

    viewer._load_dataset(b)

    assert asked == [["a", "b"], ["b"], ["b"]]
    copies = sorted(path.name for path in rescue.iterdir())
    assert len(copies) == 2 and copies[0].startswith("a") and copies[1].startswith("b")
    monkeypatch.setattr(cache_service, "save_yaml", real)



def test_a_copied_dataset_that_a_retry_then_saves_is_not_skipped(workspace, viewers, monkeypatch, tmp_path):
    """Save a copy wrote a's copy but not b's; then the disk has room for a, and a Retry saves
    it. a holds what the user saw again, so it is not among the files closed without their
    changes (which operations skip); b, copied next, is."""
    col = workspace / "col"
    a = vh.prepare_dataset(vh.make_dataset(col / "a", ["a1"]), {})
    b = vh.prepare_dataset(vh.make_dataset(col / "b", ["b1"]), {})
    viewer = vh.open_viewer(monkeypatch, workspace)
    viewers.append(viewer)
    viewer._load_collection(col)
    _tag(viewer, "a/a1")
    _tag(viewer, "b/b1")
    rescue = tmp_path / "rescue"
    rescue.mkdir()
    _choose_folder(monkeypatch, rescue)
    real = cache_service.save_yaml
    full = {a.resolve(), b.resolve()}
    rescue_full_for_b = [True]

    def save_yaml(path, *args, **kwargs):
        path = Path(path).resolve()
        if any(path.is_relative_to(folder) for folder in full):
            return False
        if rescue_full_for_b[0] and path.parent == rescue.resolve() and path.name.startswith("b"):
            return False
        return real(path, *args, **kwargs)

    monkeypatch.setattr(cache_service, "save_yaml", save_yaml)
    asked: List[List[str]] = []
    choices = [dialog.CHOICE_SAVE_COPY, dialog.CHOICE_RETRY, dialog.CHOICE_SAVE_COPY]

    def ask(_parent, names, *, allow_cancel):
        asked.append(list(names))
        if len(asked) == 2:
            full.discard(a.resolve())  # room for a again, before the Retry
        if len(asked) == 3:
            rescue_full_for_b[0] = False
        return choices[len(asked) - 1]

    monkeypatch.setattr(dialog, "ask_unsaved_changes", ask)

    check = viewer._save_before_closing()

    assert check.proceed and asked == [["a", "b"], ["b"], ["b"]]
    assert [path.parent.name for path in check.not_saved] == ["b"]
    assert vh.saved_marks(a) == {"a1": REASON_USER}
    monkeypatch.setattr(cache_service, "save_yaml", real)


@pytest.mark.parametrize("operation", ["untag", "delete"])
def test_a_dataset_closed_without_its_changes_is_read_again_after_the_operation(
        workspace, viewers, monkeypatch, operation):
    """The open dataset's untag of a1 cannot be saved and the user discards it before a
    workspace operation, which then skips the dataset: the viewer reads it again, so it shows
    what is on disk and the next save does not write the discarded untag."""
    from PyQt6.QtWidgets import QMessageBox

    ds = vh.prepare_dataset(vh.make_dataset(workspace / "d", ["a1", "a2", "a3"]),
                            {"a1": REASON_BLURRY, "a2": REASON_BLURRY})
    viewer = _open(monkeypatch, workspace, viewers, ds)
    viewer.current_index = viewer.session.get_all_bases().index("a1")
    viewer.load_current()
    assert viewer.marking_controller.apply_mark_reason("a1", None)
    refused = _disk_fails_for(monkeypatch, ds)
    _confirm_discard(monkeypatch, QMessageBox.StandardButton.Yes)

    def discard(*_args, **_kwargs):
        refused.failing = False  # the disk has room again after the choice
        return dialog.CHOICE_DISCARD

    monkeypatch.setattr(dialog, "ask_unsaved_changes", discard)

    if operation == "untag":
        viewer._run_workspace_untag_by_reason(REASON_BLURRY, "blurry")
    else:
        viewer._run_workspace_delete_by_reason(REASON_BLURRY, "blurry")
    vh.wait_until(lambda: viewer.operation_guard.running is None)
    vh.wait_for_workers()

    assert vh.saved_marks(ds) == {"a1": REASON_BLURRY, "a2": REASON_BLURRY}
    assert sorted(viewer.session.state.cache_data["marks"]) == ["a1", "a2"]
    _tag(viewer, "a3")
    viewer._flush_cache(wait=True)
    assert vh.saved_marks(ds) == {"a1": REASON_BLURRY, "a2": REASON_BLURRY, "a3": REASON_USER}

def test_a_save_that_raises_before_a_workspace_sweep_is_asked_about_and_releases_the_guard(
        workspace, viewers, monkeypatch):
    """The save before the sweep raises (an I/O error on a failing disk): the changes count as
    not saved, so the user is asked, and Cancel leaves the guard free and the sweep unstarted."""
    ds_a = vh.prepare_dataset(vh.make_dataset(workspace / "dsA", ["a1", "a2"]), {})
    viewer = _open(monkeypatch, workspace, viewers, ds_a)
    _tag(viewer, "a1")
    real_flush = viewer._flush_cache

    def flush_raising(*args, **kwargs):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(viewer, "_flush_cache", flush_raising)
    asked = _answers(monkeypatch, dialog.CHOICE_CANCEL)
    started = []
    monkeypatch.setattr(viewer.workspace_panel.thread_pool, "start", started.append)

    viewer.workspace_panel._start_sweep(run_missing=True, run_duplicates=False, run_quality=False,
                                        run_patterns=False, delete_marked=False, restore_all=False)

    assert asked == [["dsA"]] and started == []
    assert viewer.operation_guard.running is None and viewer._workspace_write_count == 0
    monkeypatch.setattr(viewer, "_flush_cache", real_flush)
