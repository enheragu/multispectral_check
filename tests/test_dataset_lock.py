"""backend.services.dataset_lock: the per-dataset advisory lock shared by the viewer and CLIs.

A second process is a real subprocess (tests/lock_helpers), since flock locks of one
process never block that same process.
"""
import os
import threading
from datetime import datetime
from pathlib import Path

import pytest
import yaml

from backend.dataset_layout import classify_path
from backend.dataset_loader import DatasetLoader
from backend.services import dataset_lock
from backend.services.dataset_lock import (DatasetInUseError, LockState,
                                           LockUnavailableError)
from backend.services.workspace_inspector import invalidate_workspace_cache, scan_workspace
from common.provenance import host_name, user_name
from config import APP_VERSION, get_config
from lock_helpers import hold_in_subprocess, probe_in_subprocess
from viewer_harness import make_dataset

LOCK_NAME = get_config().dataset_lock_filename


@pytest.fixture
def ds(tmp_path):
    return make_dataset(tmp_path / "ds", ["a", "b"])


@pytest.fixture(autouse=True)
def no_leaked_locks():
    yield
    assert dataset_lock.held_paths() == []


def _content(ds: Path) -> str:
    return (ds / LOCK_NAME).read_text(encoding="utf-8")


def test_acquire_writes_every_holder_field_and_release_empties_it(ds):
    locks = dataset_lock.acquire([ds])
    holder = yaml.safe_load(_content(ds))
    assert holder["kind"] == "gui" and holder["tool"] == "pytest"
    assert holder["pid"] == os.getpid()
    assert holder["host"] == host_name() and holder["user"] == user_name()
    assert holder["app_version"] == APP_VERSION
    assert datetime.fromisoformat(holder["started_at"]).utcoffset() is not None
    assert dataset_lock.held_paths() == [ds.resolve()]
    assert dataset_lock.probe(ds)[0] is LockState.HELD_HERE

    locks.release()
    locks.release()  # a second release is a no-op
    assert _content(ds) == ""
    assert dataset_lock.probe(ds) == (LockState.FREE, None)

    # The file stays: a later open and close leaves the dataset folder's mtime alone.
    folder_mtime = ds.stat().st_mtime_ns
    with dataset_lock.acquire([ds]):
        pass
    assert ds.stat().st_mtime_ns == folder_mtime
    assert _content(ds) == ""


def test_probe_writes_nothing(ds):
    assert dataset_lock.probe(ds) == (LockState.FREE, None)
    assert not (ds / LOCK_NAME).exists()


def test_acquire_is_reentrant_within_the_process(ds):
    first = dataset_lock.acquire([ds])
    second = dataset_lock.acquire([ds])
    first.release()
    state, holder = probe_in_subprocess(ds)
    assert state is LockState.IN_USE
    assert holder.pid == os.getpid()
    second.release()
    assert probe_in_subprocess(ds) == (LockState.FREE, None)


def test_dataset_held_by_another_process_is_refused_until_it_exits(ds):
    with hold_in_subprocess([ds], kind="cli", tool="autolabel_cli") as proc:
        with pytest.raises(DatasetInUseError) as exc:
            dataset_lock.acquire([ds])
        holder = exc.value.holders[ds.resolve()]
        assert (holder.pid, holder.kind, holder.tool) == (proc.pid, "cli", "autolabel_cli")
        assert not exc.value.foreign
        state, probed = dataset_lock.probe(ds)
        assert state is LockState.IN_USE and probed.pid == proc.pid
    with dataset_lock.acquire([ds]):
        assert yaml.safe_load(_content(ds))["pid"] == os.getpid()


def test_lock_of_a_dead_process_is_recovered(ds, capsys):
    with hold_in_subprocess([ds], release=False) as proc:
        dead_pid = proc.pid
    assert yaml.safe_load(_content(ds))["pid"] == dead_pid  # left behind, as by a crash

    with dataset_lock.acquire([ds]):
        assert yaml.safe_load(_content(ds))["pid"] == os.getpid()
    out = capsys.readouterr().out
    assert "recovered" in out and str(dead_pid) in out


def test_lock_copied_from_another_host_needs_a_take_over(ds):
    (ds / LOCK_NAME).write_text(yaml.safe_dump({
        "kind": "gui", "tool": "viewer", "pid": 4242, "host": "other-host", "user": "someone",
        "app_version": "0.1.0", "started_at": "2026-11-30T10:00:00+01:00",
    }, sort_keys=False), encoding="utf-8")

    state, holder = dataset_lock.probe(ds)
    assert state is LockState.FOREIGN and holder.host == "other-host"
    with pytest.raises(DatasetInUseError) as exc:
        dataset_lock.acquire([ds])
    assert exc.value.foreign
    assert exc.value.holders[ds.resolve()].pid == 4242
    assert "other-host" in _content(ds)  # refused: untouched

    with dataset_lock.acquire([ds], take_over_foreign=True):
        written = yaml.safe_load(_content(ds))
        assert (written["host"], written["pid"]) == (host_name(), os.getpid())


def test_collection_is_locked_all_or_nothing(tmp_path):
    a = make_dataset(tmp_path / "col" / "a", ["x"])
    b = make_dataset(tmp_path / "col" / "b", ["y"])
    with hold_in_subprocess([b]) as proc:
        with pytest.raises(DatasetInUseError) as exc:
            dataset_lock.acquire([b, a])
        assert list(exc.value.holders) == [b.resolve()]
        assert exc.value.holders[b.resolve()].pid == proc.pid
        assert dataset_lock.held_paths() == []
        assert probe_in_subprocess(a) == (LockState.FREE, None)
    with dataset_lock.acquire([a, b]) as locks:
        assert locks.paths == [a.resolve(), b.resolve()]
        assert dataset_lock.held_paths() == [a.resolve(), b.resolve()]


def test_concurrent_acquire_and_release_from_threads_ends_free(ds):
    errors = []

    def cycle():
        try:
            for _ in range(100):
                with dataset_lock.acquire([ds]):
                    pass
        except Exception as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    threads = [threading.Thread(target=cycle) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert dataset_lock.probe(ds) == (LockState.FREE, None)
    assert _content(ds) == ""


def test_acquire_needs_a_process_holder(ds, monkeypatch):
    monkeypatch.setattr(dataset_lock, "_process_identity", None)
    with pytest.raises(RuntimeError):
        dataset_lock.acquire([ds])
    assert not (ds / LOCK_NAME).exists()


def test_set_process_holder_rejects_an_unknown_kind():
    with pytest.raises(ValueError):
        dataset_lock.set_process_holder("daemon", "x")


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores folder permissions")
def test_read_only_dataset_folder_makes_the_lock_unavailable(ds):
    ds.chmod(0o555)
    try:
        with pytest.raises(LockUnavailableError):
            dataset_lock.acquire([ds])
        assert dataset_lock.probe(ds) == (LockState.FREE, None)
    finally:
        ds.chmod(0o755)


def _snapshot(root: Path):
    """Every file and folder under root with its mtime."""
    return {path.relative_to(root).as_posix(): path.stat().st_mtime_ns for path in root.rglob("*")}


def _rows(infos, ws: Path):
    return {info.path.relative_to(ws).as_posix():
            (info.parent, info.is_collection, info.labels_total, info.stats.total_pairs, info.note)
            for info in infos}


def test_lock_file_is_invisible_to_discovery_and_scans(tmp_path):
    ws = tmp_path / "ws"
    solo = make_dataset(ws / "solo", ["s1", "s2"])
    (solo / "odom").mkdir()
    (solo / "odom" / "s1.txt").write_text("0 0 0", encoding="utf-8")
    child = make_dataset(ws / "col" / "x", ["x1"])
    # A labelled child without a labels summary cache: the scan derives its total and must
    # not persist the cache (only the workspace panel's background job does).
    label_file = child / "labels" / "visible" / "x1.yaml"
    label_file.parent.mkdir(parents=True)
    label_file.write_text(yaml.safe_dump({
        "image_file": "x1.png", "channel": "visible",
        "annotations": [{"class_id": "1", "bbox": [0.5, 0.5, 0.1, 0.1], "source": "manual", "id": i + 1}
                        for i in range(2)],
    }), encoding="utf-8")
    summary_cache = get_config().labels_summary_cache_filename
    loader = DatasetLoader(str(solo))
    loader.load_dataset()
    companions = loader.companion_dirs

    try:
        # The scan writes nothing into the datasets: it holds no lock.
        before = _snapshot(ws)
        rows = _rows(scan_workspace(ws), ws)
        assert _snapshot(ws) == before
        assert not (child / summary_cache).exists()
        assert rows["col/x"][2] == 2 and rows["col"][2] == 2

        with dataset_lock.acquire([solo]):
            with dataset_lock.acquire([child]):
                pass  # child keeps an empty lock file, solo a held one
            invalidate_workspace_cache(ws)
            assert classify_path(solo) == "dataset"
            assert classify_path(ws / "col") == "collection"
            loader.load_dataset()
            assert loader.companion_dirs == companions == ["odom"]

            with_locks = _snapshot(ws)
            assert _rows(scan_workspace(ws), ws) == rows
            assert _snapshot(ws) == with_locks
    finally:
        invalidate_workspace_cache(ws)
