"""DatasetSession holds the dataset_lock of what it has loaded (U4).

Every session writes its dataset, so it locks it on load: a collection locks every child,
all or nothing. A dataset another process holds is refused before anything changes, so the
session keeps what it had loaded, and its locks.
"""
import os
from pathlib import Path

import pytest

from backend.services import dataset_lock
from backend.services.dataset_lock import DatasetInUseError, LockState
from backend.services.dataset_session import DatasetSession, write_datasets
from common.provenance import sweep_origin
from common.reasons import REASON_BLURRY
from config import get_config
from lock_helpers import hold_in_subprocess, probe_in_subprocess
from viewer_harness import make_dataset

LOCK_NAME = get_config().dataset_lock_filename


def _held_here(path: Path) -> bool:
    return Path(path).resolve() in dataset_lock.held_paths()


def _held_by_us(path: Path) -> bool:
    """Another process sees the dataset held by this one."""
    state, holder = probe_in_subprocess(path)
    return state is LockState.IN_USE and holder.pid == os.getpid()


@pytest.fixture
def session():
    session = DatasetSession()
    yield session
    session.reset_state()


def test_load_holds_the_dataset_and_a_new_load_releases_the_previous_one(tmp_path, session):
    x = make_dataset(tmp_path / "x", ["a"])
    y = make_dataset(tmp_path / "y", ["b"])

    assert session.load(x)
    assert _held_here(x) and _held_by_us(x)

    assert session.load(y)
    assert _held_here(y) and not _held_here(x)
    assert probe_in_subprocess(x) == (LockState.FREE, None)

    assert session.load(y)  # reloading the same dataset keeps one reference
    session.reset_state()
    assert not _held_here(y)
    assert probe_in_subprocess(y) == (LockState.FREE, None)
    assert (y / LOCK_NAME).read_text(encoding="utf-8") == ""


def test_load_collection_holds_every_child(tmp_path, session):
    a = make_dataset(tmp_path / "col" / "a", ["x"])
    b = make_dataset(tmp_path / "col" / "b", ["y"])

    assert session.load_collection(tmp_path / "col")
    assert _held_here(a) and _held_here(b)
    session.reset_state()
    assert not _held_here(a) and not _held_here(b)


def test_collection_with_a_child_in_use_is_refused_and_the_open_dataset_stays(tmp_path, session):
    solo = make_dataset(tmp_path / "solo", ["s"])
    a = make_dataset(tmp_path / "col" / "a", ["x"])
    b = make_dataset(tmp_path / "col" / "b", ["y"])
    assert session.load(solo)

    with hold_in_subprocess([b]) as proc:
        with pytest.raises(DatasetInUseError) as exc:
            session.load_collection(tmp_path / "col")
        assert list(exc.value.holders) == [b.resolve()]
        assert exc.value.holders[b.resolve()].pid == proc.pid
        # Nothing changed: the dataset stays loaded and held, no child is held.
        assert session.dataset_path == solo and session.loaded_kind == "dataset"
        assert session.get_all_bases() == ["s"]
        assert _held_here(solo) and _held_by_us(solo)
        assert not _held_here(a)
        assert probe_in_subprocess(a) == (LockState.FREE, None)


def test_dataset_in_use_is_refused_before_anything_changes(tmp_path, session):
    solo = make_dataset(tmp_path / "solo", ["s"])
    other = make_dataset(tmp_path / "other", ["o"])
    assert session.load(solo)
    with hold_in_subprocess([other]):
        with pytest.raises(DatasetInUseError):
            session.load(other)
        assert session.dataset_path == solo and _held_here(solo)


def test_a_folder_without_dataset_releases_its_lock_and_unloads(tmp_path, session):
    solo = make_dataset(tmp_path / "solo", ["s"])
    empty = tmp_path / "empty"
    (empty / "lwir").mkdir(parents=True)
    (empty / "visible").mkdir()
    assert session.load(solo)

    assert not session.load(empty)
    assert session.dataset_path is None
    assert not _held_here(empty) and not _held_here(solo)
    assert not session.load(tmp_path / "missing")


def test_a_folder_that_is_not_a_dataset_is_not_locked(tmp_path, session):
    """No lock file is left in a folder without lwir/, visible/ or trash (opened by mistake)."""
    folder = tmp_path / "photos"
    folder.mkdir()
    (folder / "notes.txt").write_text("x", encoding="utf-8")

    assert not session.load(folder)
    assert not (folder / LOCK_NAME).exists()
    assert sorted(path.name for path in folder.iterdir()) == ["notes.txt"]


def test_reset_dataset_pristine_keeps_the_lock(tmp_path, session):
    ds = make_dataset(tmp_path / "ds", ["a", "b"])
    assert session.load(ds)
    session.state.set_mark_reason("a", REASON_BLURRY, REASON_BLURRY, origin=sweep_origin("quality"))
    assert session.delete_marked_entries().moved == 1

    assert session.reset_dataset_pristine()
    assert (ds / LOCK_NAME).exists()
    assert _held_here(ds) and _held_by_us(ds)


def test_write_datasets_skips_a_dataset_in_use_and_releases_the_others(tmp_path):
    free = make_dataset(tmp_path / "free", ["a"])
    busy = make_dataset(tmp_path / "busy", ["b"])
    seen = []

    def operation(session):
        seen.append(session.dataset_path)
        assert _held_here(session.dataset_path)
        return 1

    with hold_in_subprocess([busy]):
        outcome = write_datasets([free, busy, tmp_path / "missing"], operation)
    assert seen == [free]
    assert (outcome.changed, outcome.written, outcome.in_use) == (1, [free], [busy])
    assert outcome.with_skipped("Done", tmp_path) == "Done. 1 dataset skipped, in use by another program: busy"
    assert not _held_here(free)


def test_write_datasets_reports_a_dataset_that_cannot_be_locked(tmp_path):
    free = make_dataset(tmp_path / "free", ["a"])
    read_only = make_dataset(tmp_path / "read_only", ["b"])
    read_only.chmod(0o555)
    try:
        outcome = write_datasets([free, read_only], lambda session: 1)
    finally:
        read_only.chmod(0o755)
    assert (outcome.written, outcome.in_use, outcome.unavailable) == ([free], [], [read_only])
    assert outcome.with_skipped("Done", tmp_path) == (
        "Done. 1 dataset skipped, cannot be locked (read-only or no permission): read_only")
    assert dataset_lock.held_paths() == []
