"""Atomic save_yaml and strict load_yaml (common/yaml_utils.py)."""
from __future__ import annotations

import errno
import os
import stat
import threading
from pathlib import Path

import pytest

from common import yaml_utils
from common.provenance import parse_iso
from common.yaml_utils import (YamlReadError, get_metadata_fields, load_yaml, save_yaml,
                               without_metadata)


def _tmp_files(folder: Path) -> list:
    return [p.name for p in folder.iterdir() if p.name.endswith(".tmp")]


def test_round_trip(tmp_path):
    path = tmp_path / "data.yaml"
    data = {"marks": {"base_001": {"reason": "blurry", "auto": True}}, "items": [1, 2, 3], "note": "ñ"}
    assert save_yaml(path, data) is True
    assert load_yaml(path) == data
    assert _tmp_files(tmp_path) == []


def test_unrepresentable_object_keeps_original(tmp_path):
    path = tmp_path / "data.yaml"
    save_yaml(path, {"a": 1})
    original = path.read_bytes()

    assert save_yaml(path, {"a": object()}) is False
    assert path.read_bytes() == original
    assert _tmp_files(tmp_path) == []


def test_failed_replace_keeps_original_and_removes_temp(tmp_path, monkeypatch):
    path = tmp_path / "data.yaml"
    save_yaml(path, {"a": 1})
    original = path.read_bytes()

    def failing_replace(src, dst):
        assert Path(src).exists()  # the temp file was written before the rename
        raise OSError("disk full")

    monkeypatch.setattr(yaml_utils.os, "replace", failing_replace)
    assert save_yaml(path, {"a": 2}) is False
    assert path.read_bytes() == original
    assert _tmp_files(tmp_path) == []
    # A failed write never leaves anything a *.yaml glob would pick up.
    assert [p.name for p in tmp_path.glob("*.yaml")] == ["data.yaml"]


def test_temp_file_is_never_matched_by_yaml_glob(tmp_path, monkeypatch):
    path = tmp_path / "labels.yaml"
    seen = {}

    def spying_replace(src, dst):
        seen["tmp"] = Path(src).name
        seen["glob"] = sorted(p.name for p in tmp_path.glob("*.yaml"))
        os.rename(src, dst)

    monkeypatch.setattr(yaml_utils.os, "replace", spying_replace)
    assert save_yaml(path, {"a": 1}) is True
    assert seen["tmp"].startswith(".labels.yaml.") and seen["tmp"].endswith(".tmp")
    assert seen["glob"] == []


def test_existing_file_mode_is_preserved(tmp_path):
    path = tmp_path / "data.yaml"
    save_yaml(path, {"a": 1})
    path.chmod(0o640)

    assert save_yaml(path, {"a": 2}) is True
    assert stat.S_IMODE(path.stat().st_mode) == 0o640
    assert load_yaml(path) == {"a": 2}


def test_new_file_mode_follows_umask(tmp_path):
    path = tmp_path / "data.yaml"
    previous = os.umask(0o022)
    try:
        assert save_yaml(path, {"a": 1}) is True
    finally:
        os.umask(previous)
    assert stat.S_IMODE(path.stat().st_mode) == 0o644


def test_symlink_target_is_replaced(tmp_path):
    real = tmp_path / "real.yaml"
    save_yaml(real, {"a": 1})
    link = tmp_path / "link.yaml"
    link.symlink_to(real)

    assert save_yaml(link, {"a": 2}) is True
    assert link.is_symlink()
    assert load_yaml(real) == {"a": 2}


def test_concurrent_saves_of_same_path_do_not_collide(tmp_path):
    path = tmp_path / "data.yaml"
    payloads = [{"writer": i, "values": list(range(50))} for i in range(8)]
    results = []
    barrier = threading.Barrier(len(payloads))

    def writer(payload):
        barrier.wait()
        results.extend(save_yaml(path, payload) for _ in range(20))

    threads = [threading.Thread(target=writer, args=(p,)) for p in payloads]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert all(results) and len(results) == 8 * 20
    assert load_yaml(path, strict=True) in payloads
    assert _tmp_files(tmp_path) == []


def test_strict_load_raises_on_malformed_yaml(tmp_path):
    path = tmp_path / "broken.yaml"
    path.write_text("a: [1, 2\nb: {", encoding="utf-8")

    with pytest.raises(YamlReadError) as info:
        load_yaml(path, strict=True)
    assert info.value.path == path
    assert load_yaml(path) == {}


def test_strict_load_raises_file_not_found_on_missing_file(tmp_path):
    path = tmp_path / "missing.yaml"

    with pytest.raises(FileNotFoundError):
        load_yaml(path, strict=True)
    assert load_yaml(path) == {}


def test_chmod_unsupported_filesystem_still_saves(tmp_path, monkeypatch):
    path = tmp_path / "data.yaml"
    save_yaml(path, {"a": 1})

    def no_chmod(src, dst):
        raise OSError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(yaml_utils.shutil, "copymode", no_chmod)
    assert save_yaml(path, {"a": 2}) is True
    assert load_yaml(path) == {"a": 2}


def test_other_copymode_error_fails_the_save(tmp_path, monkeypatch):
    path = tmp_path / "data.yaml"
    save_yaml(path, {"a": 1})

    def broken(src, dst):
        raise OSError(errno.EIO, "I/O error")

    monkeypatch.setattr(yaml_utils.shutil, "copymode", broken)
    assert save_yaml(path, {"a": 2}) is False
    assert load_yaml(path) == {"a": 1}
    assert _tmp_files(tmp_path) == []


def test_without_metadata_compares_files_written_at_different_times(tmp_path):
    path = tmp_path / "f.yaml"
    save_yaml(path, {"version": 1, **get_metadata_fields(), "info": {"note": "x"}})
    on_disk = load_yaml(path)
    rewritten = {"version": 1, **get_metadata_fields(), "info": {"note": "x"}}
    rewritten["last_updated"] = "2000-01-01T00:00:00+00:00"

    assert without_metadata(on_disk) == without_metadata(rewritten) == {"version": 1, "info": {"note": "x"}}
    assert "last_updated" in rewritten  # the input is not modified
    assert without_metadata(on_disk) != without_metadata({**rewritten, "version": 2})


def test_metadata_time_is_a_tz_aware_iso_string_that_round_trips(tmp_path):
    path = tmp_path / "f.yaml"
    fields = get_metadata_fields()
    save_yaml(path, fields)

    assert set(fields) == {"last_updated", "app_version", "generated_by"}
    assert parse_iso(fields["last_updated"]).tzinfo is not None
    assert load_yaml(path)["last_updated"] == fields["last_updated"]  # a string, not a YAML timestamp


def test_without_metadata_with_other_stamp_keys():
    data = {"version": 2, "generated": {"at": "2026-12-02T10:00:00+01:00"}, "last_updated": "x"}

    assert without_metadata(data, keys=("generated",)) == {"version": 2, "last_updated": "x"}
    assert without_metadata({"info": data}, "info", keys=("generated",)) == {
        "info": {"version": 2, "last_updated": "x"}}


def test_without_metadata_of_a_section(tmp_path):
    summary = {"dataset_info": {"note": "n", **get_metadata_fields()}, "stats": {"img": {"total": 3}}}
    content = without_metadata(summary, "dataset_info")

    assert content == {"dataset_info": {"note": "n"}, "stats": {"img": {"total": 3}}}
    assert "last_updated" in summary["dataset_info"]  # the input is not modified
    assert without_metadata({}, "dataset_info") == {}  # a missing file loads as {}
