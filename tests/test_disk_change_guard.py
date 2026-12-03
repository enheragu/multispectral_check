"""On-disk change guard: a writer never replaces a .image_labels.yaml it has not seen.

A save whose base (the holder's read of the file) no longer matches the file, and that is not
this process's own last write either, keeps the file and saves the entry as a hidden conflict
copy next to it; that holder's later saves are refused and rewrite its copy until it reads the
file again (cache_service.save_dataset_cache_file, SaveBase).
"""
import os
from pathlib import Path
from typing import List

import pytest
import yaml

pytest.importorskip("PyQt6")

import viewer_harness as vh
from backend.services.cache_service import (SAVE_CONFLICT, SAVE_REFUSED, SAVE_WRITTEN, SaveBase,
                                            load_dataset_cache_file, save_dataset_cache_file)
from backend.services.cache_writer import write_cache_payload
from backend.services.dataset_session import DatasetSession, write_datasets
from backend.services.workspace_inspector import save_dataset_note
from common.reasons import REASON_BLURRY, REASON_DUPLICATE, REASON_MOTION
from common.ui_messages import NOT_SAVED_WHY, TITLE_NOT_SAVING, disk_conflict_message
from common.yaml_utils import file_stamp
from config import get_config


def _cache(ds: Path) -> Path:
    return ds / get_config().dataset_cache_filename


def _conflict_copies(ds: Path) -> List[Path]:
    return sorted(ds.glob(f"{get_config().dataset_cache_filename}{get_config().dataset_conflict_infix}*"))


def _disk_marks(path: Path) -> dict:
    return {base: entry["reason"] for base, entry in load_dataset_cache_file(path)[0]["marks"].items()}


def _external_mark(ds: Path, base: str, reason: str) -> None:
    """Another program adds a mark, replacing the file as an atomic save does."""
    data = yaml.safe_load(_cache(ds).read_text(encoding="utf-8"))
    data["marks"][base] = {"reason": reason, "auto": False}
    tmp = ds / "external.tmp"
    tmp.write_text(yaml.safe_dump(data), encoding="utf-8")
    os.replace(tmp, _cache(ds))


def _mark_and_flush(session: DatasetSession, base: str, reason: str):
    session.state.set_mark_reason(base, reason, reason)
    session.mark_cache_dirty()
    return write_cache_payload(session.snapshot_cache_payload())


@pytest.fixture
def ds(tmp_path):
    path = vh.make_dataset(tmp_path / "ws" / "ds", ["a", "b", "c", "d"])
    vh.prepare_dataset(path, {})
    return path


def test_external_change_is_kept_and_the_session_version_goes_to_one_conflict_copy(ds):
    session = DatasetSession()
    assert session.load(ds)
    _external_mark(ds, "a", REASON_DUPLICATE)
    external = _cache(ds).read_bytes()

    outcome = _mark_and_flush(session, "b", REASON_BLURRY)

    assert outcome.status == SAVE_CONFLICT
    assert _cache(ds).read_bytes() == external
    copies = _conflict_copies(ds)
    assert copies == [outcome.conflict_path]
    assert copies[0].name.startswith(".") and copies[0].suffix != ".yaml"
    assert _disk_marks(copies[0]) == {"b": REASON_BLURRY}

    # Refused from now on: no new copy, the file is still the external one, and the copy
    # holds the session's latest state.
    assert _mark_and_flush(session, "c", REASON_MOTION).status == SAVE_REFUSED
    assert _conflict_copies(ds) == copies
    assert _cache(ds).read_bytes() == external
    assert _disk_marks(copies[0]) == {"b": REASON_BLURRY, "c": REASON_MOTION}

    # Read again: saving works again, on top of the external change.
    assert session.load(ds)
    assert _mark_and_flush(session, "d", REASON_MOTION).status == SAVE_WRITTEN
    assert _disk_marks(_cache(ds)) == {"a": REASON_DUPLICATE, "d": REASON_MOTION}
    assert _conflict_copies(ds) == copies


def test_two_snapshots_of_one_session_are_both_written(ds):
    session = DatasetSession()
    assert session.load(ds)
    session.state.set_mark_reason("a", REASON_BLURRY, REASON_BLURRY)
    session.mark_cache_dirty()
    first = session.snapshot_cache_payload()
    session.state.set_mark_reason("b", REASON_MOTION, REASON_MOTION)
    session.mark_cache_dirty()
    second = session.snapshot_cache_payload()

    assert write_cache_payload(first).status == SAVE_WRITTEN
    assert write_cache_payload(second).status == SAVE_WRITTEN
    assert _disk_marks(_cache(ds)) == {"a": REASON_BLURRY, "b": REASON_MOTION}
    assert _conflict_copies(ds) == []


def test_a_note_saved_between_two_flushes_survives(ds):
    session = DatasetSession()
    assert session.load(ds)
    assert _mark_and_flush(session, "a", REASON_BLURRY).status == SAVE_WRITTEN
    # What the viewer does for a note saved in the workspace table.
    assert save_dataset_note(ds, "checked").status == SAVE_WRITTEN
    session.cache_service.set_dataset_note(ds, "checked")

    assert _mark_and_flush(session, "b", REASON_MOTION).status == SAVE_WRITTEN
    entry = load_dataset_cache_file(_cache(ds))[0]
    assert entry["note"] == "checked"
    assert {base: e["reason"] for base, e in entry["marks"].items()} == {"a": REASON_BLURRY, "b": REASON_MOTION}
    assert _conflict_copies(ds) == []


def test_a_collection_child_changed_on_disk_gets_a_conflict_copy_and_the_others_are_written(tmp_path):
    col = tmp_path / "col"
    a = vh.make_dataset(col / "a", ["a1", "a2"])
    b = vh.make_dataset(col / "b", ["b1"])
    vh.prepare_dataset(a, {})
    vh.prepare_dataset(b, {})
    session = DatasetSession()
    assert session.load_collection(col)
    _external_mark(a, "a1", REASON_DUPLICATE)

    session.state.set_mark_reason("a/a2", REASON_BLURRY, REASON_BLURRY)
    session.state.set_mark_reason("b/b1", REASON_MOTION, REASON_MOTION)
    session.mark_cache_dirty()
    outcomes = session.distribute_to_children()  # a collection writes its children

    assert sorted((o.cache_path.parent.name, o.status) for o in outcomes) == [
        ("a", SAVE_CONFLICT), ("b", SAVE_WRITTEN)]

    assert _disk_marks(_cache(a)) == {"a1": REASON_DUPLICATE}
    copies = _conflict_copies(a)
    assert len(copies) == 1 and _disk_marks(copies[0]) == {"a2": REASON_BLURRY}
    assert _disk_marks(_cache(b)) == {"b1": REASON_MOTION}
    assert _conflict_copies(b) == []


def test_two_saves_within_one_mtime_tick_have_different_stamps(ds):
    path = _cache(ds)
    entry, stamp = load_dataset_cache_file(path)
    assert save_dataset_cache_file(path, entry, SaveBase(stamp)).status == SAVE_WRITTEN
    first = file_stamp(path)
    assert save_dataset_cache_file(path, entry, SaveBase(first)).status == SAVE_WRITTEN
    os.utime(path, ns=(first[1], first[1]))  # both saves within one mtime tick
    second = file_stamp(path)

    assert second[1] == first[1]
    assert second[0] != first[0]  # every save replaces the file: a new inode


def test_viewer_asks_once_and_reload_shows_the_external_change(tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox
    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    ds = vh.make_dataset(ws / "ds", ["a", "b", "c"])
    vh.prepare_dataset(ds, {})
    viewer = vh.open_viewer(monkeypatch, ws)
    asked = []

    def _reload_now(box):
        asked.append((box.text(), viewer.windowTitle()))
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "exec", _reload_now)
    try:
        viewer._load_dataset(ds)
        vh.wait_for_workers()
        _external_mark(ds, "a", REASON_DUPLICATE)

        viewer.session.state.set_mark_reason("b", REASON_BLURRY, REASON_BLURRY)
        viewer._mark_cache_dirty()
        viewer._flush_cache()  # in the background
        vh.wait_until(lambda: bool(asked))
        vh.wait_for_workers()

        assert len(asked) == 1
        text, title = asked[0]
        assert _conflict_copies(ds)[0].name in text
        assert TITLE_NOT_SAVING in title
        # Reloaded: the external mark is shown, the session's own change is only in the copy.
        marks = viewer.session.state.cache_data["marks"]
        assert {base: e["reason"] for base, e in marks.items()} == {"a": REASON_DUPLICATE}
        assert TITLE_NOT_SAVING not in viewer.windowTitle()

        viewer.session.state.set_mark_reason("c", REASON_MOTION, REASON_MOTION)
        viewer._mark_cache_dirty()
        viewer._flush_cache(wait=True)
        vh.wait_for_workers()
        assert _disk_marks(_cache(ds)) == {"a": REASON_DUPLICATE, "c": REASON_MOTION}
        assert len(asked) == 1 and len(_conflict_copies(ds)) == 1
    finally:
        vh.close_viewer(viewer)


def test_viewer_asks_once_for_a_collection_child_changed_on_disk(tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox
    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    a = vh.make_dataset(ws / "col" / "a", ["a1", "a2"])
    b = vh.make_dataset(ws / "col" / "b", ["b1"])
    vh.prepare_dataset(a, {})
    vh.prepare_dataset(b, {})
    viewer = vh.open_viewer(monkeypatch, ws)
    asked = []

    def _later(box):
        asked.append((box.text(), viewer.windowTitle()))
        return QMessageBox.StandardButton.No

    monkeypatch.setattr(QMessageBox, "exec", _later)
    try:
        viewer._load_collection(ws / "col")
        vh.wait_for_workers()
        _external_mark(a, "a1", REASON_DUPLICATE)

        viewer.session.state.set_mark_reason("a/a2", REASON_BLURRY, REASON_BLURRY)
        viewer.session.state.set_mark_reason("b/b1", REASON_MOTION, REASON_MOTION)
        viewer._mark_cache_dirty()
        viewer._flush_cache(wait=True)
        vh.wait_until(lambda: bool(asked))
        # Later: nothing reloaded, the title keeps saying that a is not saved.
        viewer.session.state.set_mark_reason("a/a1", REASON_MOTION, REASON_MOTION)
        viewer._mark_cache_dirty()
        viewer._flush_cache(wait=True)
        vh.wait_for_workers()

        assert len(asked) == 1
        assert TITLE_NOT_SAVING in asked[0][1] and TITLE_NOT_SAVING in viewer.windowTitle()
        assert _disk_marks(_cache(a)) == {"a1": REASON_DUPLICATE}
        assert len(_conflict_copies(a)) == 1
        assert _disk_marks(_cache(b)) == {"b1": REASON_MOTION}
    finally:
        vh.close_viewer(viewer)


def test_a_note_saved_after_a_conflict_is_written_and_the_viewer_stays_refused(ds):
    """The note save is its own holder: it lands on top of the other program's version, and
    the stale session is still refused until it reads again."""
    session = DatasetSession()
    assert session.load(ds)
    _external_mark(ds, "a", REASON_DUPLICATE)
    assert _mark_and_flush(session, "b", REASON_BLURRY).status == SAVE_CONFLICT

    assert save_dataset_note(ds, "checked").status == SAVE_WRITTEN
    session.cache_service.set_dataset_note(ds, "checked")  # what the viewer does on noteSaved
    entry = load_dataset_cache_file(_cache(ds))[0]
    assert entry["note"] == "checked" and _disk_marks(_cache(ds)) == {"a": REASON_DUPLICATE}
    assert session.cache_service.not_saving()  # still not saving the session's stale entry

    assert _mark_and_flush(session, "c", REASON_MOTION).status == SAVE_REFUSED
    assert _disk_marks(_cache(ds)) == {"a": REASON_DUPLICATE}
    assert len(_conflict_copies(ds)) == 1

    # Reload brings the note back with the external change; saving works again.
    assert session.load(ds)
    assert session.cache_service.build_persist_payload().dataset_entry["note"] == "checked"
    assert _mark_and_flush(session, "d", REASON_MOTION).status == SAVE_WRITTEN
    entry = load_dataset_cache_file(_cache(ds))[0]
    assert entry["note"] == "checked"
    assert _disk_marks(_cache(ds)) == {"a": REASON_DUPLICATE, "d": REASON_MOTION}


def test_no_other_read_or_save_here_lets_a_conflicted_session_overwrite_the_external_change(ds):
    """Conflict, a note saved in the workspace table, then a workspace operation reads the
    dataset headlessly and changes nothing: the stale session is still refused."""
    session = DatasetSession()
    assert session.load(ds)
    _external_mark(ds, "a", REASON_DUPLICATE)
    assert _mark_and_flush(session, "b", REASON_BLURRY).status == SAVE_CONFLICT
    assert save_dataset_note(ds, "checked").status == SAVE_WRITTEN

    headless = DatasetSession()
    assert headless.load(ds)
    headless.reset_state()
    outcome = write_datasets([ds], lambda other: 0)
    assert (outcome.written, outcome.not_saved, outcome.in_use, outcome.unavailable) == ([], [], [], [])

    assert _mark_and_flush(session, "c", REASON_MOTION).status == SAVE_REFUSED
    assert _disk_marks(_cache(ds)) == {"a": REASON_DUPLICATE}
    assert load_dataset_cache_file(_cache(ds))[0]["note"] == "checked"
    copies = _conflict_copies(ds)
    assert len(copies) == 1 and _disk_marks(copies[0]) == {"b": REASON_BLURRY, "c": REASON_MOTION}


def test_a_conflict_copy_never_replaces_another(ds, monkeypatch):
    import time
    from types import SimpleNamespace
    import backend.services.cache_service as cache_service
    # Both conflicts within the same second, the copy name's time resolution.
    monkeypatch.setattr(cache_service, "time", SimpleNamespace(
        strftime=lambda fmt: "20261202-120000", perf_counter=time.perf_counter))
    first, second = DatasetSession(), DatasetSession()
    assert first.load(ds) and second.load(ds)
    _external_mark(ds, "a", REASON_DUPLICATE)

    one = _mark_and_flush(first, "b", REASON_BLURRY)
    two = _mark_and_flush(second, "c", REASON_MOTION)

    assert one.status == two.status == SAVE_CONFLICT
    assert one.conflict_path != two.conflict_path
    assert _conflict_copies(ds) == sorted([one.conflict_path, two.conflict_path])
    assert _disk_marks(one.conflict_path) == {"b": REASON_BLURRY}
    assert _disk_marks(two.conflict_path) == {"c": REASON_MOTION}


def test_a_workspace_operation_whose_save_conflicts_is_reported_not_written(ds):
    def _changed_meanwhile(session) -> int:
        session.state.set_mark_reason("b", REASON_BLURRY, REASON_BLURRY)
        session.mark_cache_dirty()
        _external_mark(ds, "a", REASON_DUPLICATE)  # another program, while the operation runs
        return 1

    outcome = write_datasets([ds], _changed_meanwhile)

    assert (outcome.changed, outcome.written, outcome.not_saved) == (1, [], [ds])
    assert outcome.with_skipped("Done", ds.parent).endswith("not saved, " + NOT_SAVED_WHY + ": ds")
    assert _disk_marks(_cache(ds)) == {"a": REASON_DUPLICATE}
    assert len(_conflict_copies(ds)) == 1


def test_a_conflict_copy_that_cannot_be_written_is_reported_as_not_kept(ds, monkeypatch):
    import backend.services.cache_service as cache_service
    session = DatasetSession()
    assert session.load(ds)
    _external_mark(ds, "a", REASON_DUPLICATE)
    external = _cache(ds).read_bytes()
    real_save_yaml = cache_service.save_yaml

    def _no_room_for_copies(path, data, **kwargs):
        if get_config().dataset_conflict_infix in Path(path).name:
            return False  # e.g. a full disk
        return real_save_yaml(path, data, **kwargs)

    monkeypatch.setattr(cache_service, "save_yaml", _no_room_for_copies)
    outcome = _mark_and_flush(session, "b", REASON_BLURRY)

    assert outcome.status == SAVE_CONFLICT and outcome.conflict_path is None
    assert _cache(ds).read_bytes() == external and _conflict_copies(ds) == []
    assert session.cache_service.not_saving() == {_cache(ds): None}
    refused = _mark_and_flush(session, "c", REASON_MOTION)
    assert refused.status == SAVE_REFUSED and refused.conflict_path is None
    # Room again: the next refused save writes the copy, with the latest state.
    monkeypatch.setattr(cache_service, "save_yaml", real_save_yaml)
    retried = _mark_and_flush(session, "d", REASON_MOTION)
    assert retried.status == SAVE_REFUSED and _conflict_copies(ds) == [retried.conflict_path]
    assert _disk_marks(retried.conflict_path) == {"b": REASON_BLURRY, "c": REASON_MOTION, "d": REASON_MOTION}
    assert session.cache_service.not_saving() == {_cache(ds): retried.conflict_path}
    message = disk_conflict_message([(ds.name, None)], is_open=True)
    assert "could NOT be saved" in message and "DISCARD" in message


def test_asking_about_conflicts_never_waits_for_a_save_in_progress(ds):
    import threading
    import backend.services.cache_service as cache_service
    session = DatasetSession()
    assert session.load(ds)
    answers = []
    with cache_service._SAVE_LOCK:  # a save holds this across its disk I/O
        asker = threading.Thread(target=lambda: answers.append(session.cache_service.not_saving()), daemon=True)
        asker.start()
        asker.join(timeout=5)
        assert not asker.is_alive()
    assert answers == [{}]


def test_viewer_asks_once_for_several_collection_children_changed_on_disk(tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox
    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    a = vh.make_dataset(ws / "col" / "a", ["a1", "a2"])
    b = vh.make_dataset(ws / "col" / "b", ["b1", "b2"])
    vh.prepare_dataset(a, {})
    vh.prepare_dataset(b, {})
    viewer = vh.open_viewer(monkeypatch, ws)
    asked = []

    def _later(box):
        asked.append(box.text())
        return QMessageBox.StandardButton.No

    monkeypatch.setattr(QMessageBox, "exec", _later)
    try:
        viewer._load_collection(ws / "col")
        vh.wait_for_workers()
        _external_mark(a, "a1", REASON_DUPLICATE)
        _external_mark(b, "b1", REASON_DUPLICATE)

        viewer.session.state.set_mark_reason("a/a2", REASON_BLURRY, REASON_BLURRY)
        viewer.session.state.set_mark_reason("b/b2", REASON_MOTION, REASON_MOTION)
        viewer._mark_cache_dirty()
        viewer._flush_cache(wait=True)
        vh.wait_until(lambda: bool(asked))
        vh.wait_for_workers()

        assert len(asked) == 1
        assert _conflict_copies(a)[0].name in asked[0] and _conflict_copies(b)[0].name in asked[0]
        assert TITLE_NOT_SAVING in viewer.windowTitle()
    finally:
        vh.close_viewer(viewer)


def test_after_later_the_copy_keeps_the_latest_state_and_closing_warns_once(tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox
    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    ds = vh.make_dataset(ws / "ds", ["a", "b", "c"])
    vh.prepare_dataset(ds, {})
    viewer = vh.open_viewer(monkeypatch, ws)
    asked = []

    def _later(box):
        asked.append(box.text())
        return QMessageBox.StandardButton.No

    monkeypatch.setattr(QMessageBox, "exec", _later)
    closed = False
    try:
        viewer._load_dataset(ds)
        vh.wait_for_workers()
        _external_mark(ds, "a", REASON_DUPLICATE)
        viewer.session.state.set_mark_reason("b", REASON_BLURRY, REASON_BLURRY)
        viewer._mark_cache_dirty()
        viewer._flush_cache(wait=True)
        vh.wait_until(lambda: bool(asked))
        assert len(asked) == 1

        # The workspace tab's title says it too.
        viewer.ui.tab_widget.setCurrentWidget(viewer.ui.tab_workspace)
        vh.wait_for_workers()
        assert TITLE_NOT_SAVING in viewer.windowTitle()

        # Work done after 'Later' is not lost: it goes to the same copy, and closing says where.
        viewer.session.state.set_mark_reason("c", REASON_MOTION, REASON_MOTION)
        viewer._mark_cache_dirty()
        vh.close_viewer(viewer)
        closed = True

        copies = _conflict_copies(ds)
        assert len(copies) == 1
        assert _disk_marks(copies[0]) == {"b": REASON_BLURRY, "c": REASON_MOTION}
        assert _disk_marks(_cache(ds)) == {"a": REASON_DUPLICATE}
        assert len(asked) == 2 and copies[0].name in asked[1]
        assert "Reload" not in asked[1]
    finally:
        if not closed:
            vh.close_viewer(viewer)
