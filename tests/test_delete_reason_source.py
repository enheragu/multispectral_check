"""The delete record of each trashed base keeps that base's own mark (reason and source).

Dataset › Delete marked › "Delete <reason> images" used to record every target as automatic
when any of them was, and with the menu reason instead of the mark's own reason.
"""
import pytest

pytest.importorskip("PyQt6")

import viewer_harness as vh
from backend.services.dataset_session import DatasetSession
from common.provenance import sweep_origin
from common.reasons import REASON_BLURRY, REASON_PATTERN
from common.yaml_utils import load_yaml


def _record(ds, base):
    record = load_yaml(ds / "to_delete" / "reasons" / f"{base}.yaml")
    return record["reason"], record["source"]


def test_delete_by_reason_records_each_mark_source(tmp_path, monkeypatch):
    vh.isolate_app_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3", "b4"])
    vh.prepare_dataset(ds, {"b1": REASON_BLURRY, "b3": "pattern:logo"})  # automatic marks

    viewer = vh.open_viewer(monkeypatch, workspace)
    try:
        viewer._load_dataset(ds)
        assert viewer.state.set_mark_reason("b2", REASON_BLURRY, REASON_BLURRY)  # by hand
        assert viewer.state.set_mark_reason("b4", "pattern:logo", REASON_BLURRY)  # by hand
        viewer.dataset_actions.delete_by_reason(REASON_BLURRY)
        vh.wait_for_workers()
        viewer.dataset_actions.delete_by_reason(REASON_PATTERN)
        vh.wait_for_workers()
    finally:
        vh.close_viewer(viewer)

    assert _record(ds, "b1") == (REASON_BLURRY, "auto")
    assert _record(ds, "b2") == (REASON_BLURRY, "user")
    assert _record(ds, "b3") == ("pattern:logo", "auto")
    assert _record(ds, "b4") == ("pattern:logo", "user")


def test_delete_entries_records_each_mark_source(tmp_path):
    ds = vh.make_dataset(tmp_path / "ds", ["b1", "b2", "b3"])
    session = DatasetSession()
    assert session.load(ds)
    assert session.state.set_mark_reason("b1", REASON_BLURRY, REASON_BLURRY, origin=sweep_origin("quality"))
    assert session.state.set_mark_reason("b2", REASON_BLURRY, REASON_BLURRY)

    assert session.delete_entries(["b1", "b2"]).moved == 2

    assert _record(ds, "b1") == (REASON_BLURRY, "auto")
    assert _record(ds, "b2") == (REASON_BLURRY, "user")
