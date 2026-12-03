"""write_dataset: the one 'headless session, lock, operation, save, outcome' step of every
workspace and collection write (the viewer's loops, the workspace sweep and reset workers).

Each dataset gets one status; skipped and not-saved datasets are reported by one path
(DatasetsWriteOutcome.with_skipped), a lock copied from another computer in its own wording.
"""
import os
from pathlib import Path

import pytest
import yaml

import viewer_harness as vh
from backend.services import dataset_lock
from backend.services.cache_service import load_dataset_cache_file
from backend.services.cache_writer import write_cache_payload
from backend.services.dataset_lock import LockUnavailableError
from backend.services.dataset_session import (DatasetSession, DatasetWriteOutcome, DatasetWriteStatus,
                                              DatasetsWriteOutcome, write_dataset, write_datasets)
from common.reasons import REASON_BLURRY, REASON_DUPLICATE
from config import get_config
from lock_helpers import hold_in_subprocess

LOCK_NAME = get_config().dataset_lock_filename


def _foreign_lock(ds: Path) -> None:
    """A lock file copied with the dataset from another computer."""
    (ds / LOCK_NAME).write_text(yaml.safe_dump({
        "kind": "gui", "tool": "viewer", "pid": 4242, "host": "other-host", "user": "someone",
        "app_version": "0.1.0", "started_at": "2026-11-30T10:00:00+01:00",
    }, sort_keys=False), encoding="utf-8")


def _disk_marks(ds: Path) -> dict:
    """The marks saved in the dataset's cache file, read without locking it."""
    entry = load_dataset_cache_file(ds / get_config().dataset_cache_filename)[0]
    return {base: mark["reason"] for base, mark in entry["marks"].items()}


def _mark(session: DatasetSession) -> int:
    session.state.set_mark_reason("b1", REASON_BLURRY, REASON_BLURRY)
    session.mark_cache_dirty()
    return 1


@pytest.fixture
def ds(tmp_path):
    path = vh.make_dataset(tmp_path / "ws" / "ds", ["b1", "b2"])
    session = DatasetSession()
    try:  # a saved cache file, and the lock let go
        assert session.load(path)
        session.mark_sweep_done("duplicates")
        write_cache_payload(session.snapshot_cache_payload())
    finally:
        session.reset_state()
    return path


def test_a_changed_dataset_is_written_and_its_lock_released(ds):
    outcome = write_dataset(ds, _mark)

    assert (outcome.status, outcome.changed) == (DatasetWriteStatus.WRITTEN, 1)
    assert _disk_marks(ds) == {"b1": REASON_BLURRY}
    assert dataset_lock.held_paths() == []


def test_an_unchanged_dataset_is_not_saved(ds):
    before = (ds / get_config().dataset_cache_filename).read_bytes()

    outcome = write_dataset(ds, lambda session: 0)

    assert outcome.status is DatasetWriteStatus.UNCHANGED
    assert (ds / get_config().dataset_cache_filename).read_bytes() == before


def test_a_folder_without_a_dataset_is_not_loaded(tmp_path):
    ran = []
    outcome = write_dataset(tmp_path / "missing", lambda session: ran.append(1) or 1)

    assert outcome.status is DatasetWriteStatus.NOT_LOADED and ran == []


def test_a_dataset_another_process_holds_is_skipped_as_in_use(ds):
    with hold_in_subprocess([ds]):
        outcome = write_dataset(ds, _mark)

    assert outcome.status is DatasetWriteStatus.IN_USE
    assert "lock_helper" in outcome.detail
    assert _disk_marks(ds) == {}


def test_a_lock_from_another_computer_is_skipped_as_foreign(ds):
    _foreign_lock(ds)

    outcome = write_dataset(ds, _mark)

    assert outcome.status is DatasetWriteStatus.FOREIGN
    assert _disk_marks(ds) == {}
    report = write_datasets([ds], _mark).with_skipped("Done", ds.parent)
    assert report == ("Done. 1 dataset skipped, marked as open on another computer (open it in the "
                      "viewer to take the lock over): ds")
    assert "in use by another program" not in report


def test_a_dataset_that_cannot_be_locked_is_unavailable(tmp_path):
    read_only = vh.make_dataset(tmp_path / "read_only", ["b1"])  # never opened: no lock file
    read_only.chmod(0o555)
    try:
        outcome = write_dataset(read_only, _mark)
    finally:
        read_only.chmod(0o755)

    assert outcome.status is DatasetWriteStatus.UNAVAILABLE
    assert str(read_only.resolve()) in outcome.detail
    assert dataset_lock.held_paths() == []


def test_a_save_that_finds_the_file_changed_on_disk_is_not_saved(ds):
    def changed_meanwhile(session) -> int:
        _mark(session)
        # Another program adds a mark between this load and this save (an atomic replace)
        data = yaml.safe_load((ds / get_config().dataset_cache_filename).read_text(encoding="utf-8"))
        data["marks"]["b2"] = {"reason": REASON_DUPLICATE, "auto": False}
        tmp = ds / "external.tmp"
        tmp.write_text(yaml.safe_dump(data), encoding="utf-8")
        os.replace(tmp, ds / get_config().dataset_cache_filename)
        return 1

    outcome = write_dataset(ds, changed_meanwhile)

    assert (outcome.status, outcome.changed) == (DatasetWriteStatus.NOT_SAVED, 1)
    assert _disk_marks(ds) == {"b2": REASON_DUPLICATE}


def test_outcomes_are_counted_by_status_and_reported_once(tmp_path):
    outcome = DatasetsWriteOutcome()
    root = tmp_path / "ws"
    for name, status, changed in (("a", DatasetWriteStatus.WRITTEN, 2), ("b", DatasetWriteStatus.UNCHANGED, 0),
                                  ("c", DatasetWriteStatus.IN_USE, 0), ("d", DatasetWriteStatus.FOREIGN, 0),
                                  ("e", DatasetWriteStatus.UNAVAILABLE, 0), ("f", DatasetWriteStatus.NOT_SAVED, 1),
                                  ("g", DatasetWriteStatus.NOT_LOADED, 0)):
        outcome.add(DatasetWriteOutcome(root / name, status, changed))

    assert outcome.changed == 3
    assert [p.name for p in outcome.written] == ["a"]
    assert outcome.has_skipped()
    lines = outcome.with_skipped("Done", root, separator="\n").splitlines()
    assert lines[0] == "Done"
    assert lines[1].endswith("in use by another program: c")
    assert lines[2].endswith("take the lock over): d")
    assert lines[3].endswith("cannot be locked (read-only or no permission): e")
    assert lines[4].startswith("1 dataset not saved") and lines[4].endswith(": f")
    assert not DatasetsWriteOutcome().has_skipped()


def test_a_collection_child_that_cannot_be_locked_is_named_by_the_error(tmp_path):
    col = tmp_path / "col"
    vh.make_dataset(col / "a", ["a1"])
    read_only = vh.make_dataset(col / "r", ["r1"])
    read_only.chmod(0o555)
    try:
        with pytest.raises(LockUnavailableError) as exc:
            DatasetSession().load_collection(col)
    finally:
        read_only.chmod(0o755)

    assert exc.value.path == read_only.resolve()
    assert dataset_lock.held_paths() == []
