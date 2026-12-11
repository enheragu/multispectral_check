"""Dataset cache and data safety, backend side (no viewer): faults found by the reviews of the
fixes for data loss in deleting, restoring and resetting, and by the design audit.

Each test reproduces one of them and pins its fix: a dataset file read as empty and saved over,
a delete whose record was lost when the operation stopped half way, a candidate unmarked in
two steps, a collection child that could not be read getting a conflict copy, a summary flush
that raised and was never retried, write results ignored.
"""
from pathlib import Path

import pytest
import yaml

pytest.importorskip("PyQt6")

import viewer_harness as vh
import backend.services.cache_service as cache_service
from backend.services.cache_service import SAVE_FAILED, SAVE_WRITTEN
from backend.services.calibration.calibration_entries import ORIGIN_CHESSBOARD
from backend.services.calibration_corners_io import get_corners_file, load_corners
from backend.services.collection import Collection
from backend.services.dataset_session import DatasetSession, DatasetWriteStatus, write_dataset
from common.provenance import ORIGIN_MANUAL
from common.reasons import REASON_BLURRY, REASON_DUPLICATE
from config import get_config

CORNERS = {"lwir": [[1.0, 2.0], [3.0, 4.0]], "visible": [[5.0, 6.0], [7.0, 8.0]]}


def _cache(ds: Path) -> Path:
    return ds / get_config().dataset_cache_filename


def _conflict_copies(ds: Path):
    return sorted(ds.glob(f"{_cache(ds).name}{get_config().dataset_conflict_infix}*"))


# ----------------------------------------------------------------------
# A dataset file whose sections have the wrong type
# ----------------------------------------------------------------------
@pytest.mark.parametrize("section, value", [("marks", ["b1", "b2"]), ("calibration", 3),
                                            ("archived", "b2"), ("overrides", {"b1": True})])
def test_a_dataset_file_with_a_section_of_the_wrong_type_is_kept_and_never_saved_over(tmp_path, section, value):
    ds = vh.prepare_dataset(vh.make_dataset(tmp_path / "ds", ["b1", "b2"]), {"b1": REASON_BLURRY})
    content = yaml.safe_load(_cache(ds).read_text(encoding="utf-8"))
    content[section] = value  # a hand edit or a merge gone wrong: it still parses
    content["note"] = "board in frames 10-40"
    _cache(ds).write_text(yaml.safe_dump(content), encoding="utf-8")
    damaged = _cache(ds).read_text(encoding="utf-8")

    session = DatasetSession()
    try:
        assert session.load(ds)
        assert section in session.unreadable_cache_files()[_cache(ds)]
        session.state.set_mark_reason("b2", REASON_DUPLICATE, REASON_DUPLICATE)
        session.mark_cache_dirty()
        cache_service.save_dataset_cache_file(*_payload(session))
    finally:
        session.reset_state()
    outcome = write_dataset(ds, lambda s: s.untag_by_reason(None) and 1)  # a workspace operation

    assert _cache(ds).read_text(encoding="utf-8") == damaged  # the note and the rest are kept
    assert outcome.status is DatasetWriteStatus.UNREADABLE


def _payload(session):
    payload = session.snapshot_cache_payload()
    return payload.dataset_cache_path, payload.dataset_entry, payload.base, payload.corner_changes


# ----------------------------------------------------------------------
# A collection child that cannot be read
# ----------------------------------------------------------------------
def test_opening_a_collection_with_a_child_that_cannot_be_read_writes_no_conflict_copy(tmp_path):
    col = tmp_path / "col"
    a = vh.prepare_dataset(vh.make_dataset(col / "a", ["a1", "a2"]), {})
    b = vh.prepare_dataset(vh.make_dataset(col / "b", ["b1"]), {})
    # A CLI wrote a corner file into the child that cannot be read: opening the collection
    # imports corner files (they become calibration entries).
    from backend.services.calibration_corners_io import save_corners
    assert save_corners(a, "a1", CORNERS)
    _cache(a).write_text("<<<<<<< HEAD\nnote: kept\n", encoding="utf-8")

    session = DatasetSession()
    try:
        assert session.load_collection(col)
        assert list(session.unreadable_cache_files()) == [_cache(a)]
        session.distribute_to_children()  # the viewer's save after opening
    finally:
        session.reset_state()

    assert _conflict_copies(a) == []
    assert _cache(a).read_text(encoding="utf-8") == "<<<<<<< HEAD\nnote: kept\n"
    assert vh.saved_marks(b) == {}


# ----------------------------------------------------------------------
# write_dataset: an operation that stops half way
# ----------------------------------------------------------------------
def test_a_workspace_delete_that_stops_half_way_keeps_the_record_of_what_it_moved(tmp_path, monkeypatch):
    from backend.dataset_loader import DatasetLoader

    ds = vh.prepare_dataset(vh.make_dataset(tmp_path / "ds", ["b1", "b2", "b3"]),
                            {"b1": REASON_BLURRY, "b2": REASON_BLURRY})
    real = DatasetLoader.delete_entry

    def delete_entry(self, base, mark):
        if base == "b2":
            raise RuntimeError("the disk went away")  # not an OSError: delete_entries does not catch it
        return real(self, base, mark)

    monkeypatch.setattr(DatasetLoader, "delete_entry", delete_entry)
    with pytest.raises(RuntimeError):
        write_dataset(ds, lambda session: session.delete_marked_entries().moved)
    monkeypatch.setattr(DatasetLoader, "delete_entry", real)

    assert (ds / "to_delete" / "lwir" / "b1.png").exists()  # b1 was moved before the error
    session = DatasetSession()
    try:
        assert session.load(ds)
        assert session.restore_from_trash_by_reason(REASON_BLURRY) == 1
        assert session.state.get_mark_reason("b1") == REASON_BLURRY  # its tag comes back
    finally:
        session.reset_state()


# ----------------------------------------------------------------------
# Calibration candidates marked and unmarked in one step
# ----------------------------------------------------------------------
def _candidate_with_corners(tmp_path):
    ds = vh.prepare_dataset(vh.make_dataset(tmp_path / "ds", ["b1", "b2"]), {})
    session = DatasetSession()
    assert session.load(ds)
    assert session.record_calibration_detection("b1", {"lwir": True, "visible": True}, CORNERS,
                                                origin=ORIGIN_CHESSBOARD)
    assert cache_service.save_dataset_cache_file(*_payload(session)).status == SAVE_WRITTEN
    assert load_corners(ds, "b1") is not None
    return ds, session


def test_unmarking_a_candidate_removes_its_corner_file_with_the_save_of_its_entry(tmp_path):
    ds, session = _candidate_with_corners(tmp_path)
    try:
        assert session.set_calibration_candidate("b1", False, origin=ORIGIN_MANUAL)
        assert session.has_unsaved_changes  # the one call marks the session dirty
        # Not saved yet: the file still holds the candidate, so its corner file stays.
        assert get_corners_file(ds, "b1").exists()
        assert session.get_corners("b1") is None  # gone from what the session shows

        assert cache_service.save_dataset_cache_file(*_payload(session)).status == SAVE_WRITTEN
        assert not get_corners_file(ds, "b1").exists()
    finally:
        session.reset_state()

    reopened = DatasetSession()
    try:
        assert reopened.load(ds)
        assert not reopened.state.is_calibration_marked("b1")  # not brought back by its corner file
    finally:
        reopened.reset_state()


def test_unmarking_a_candidate_while_the_dataset_does_not_save_keeps_its_corner_file(tmp_path):
    ds, session = _candidate_with_corners(tmp_path)
    try:
        # Another program changes the dataset file: this session's saves are refused from now on.
        content = yaml.safe_load(_cache(ds).read_text(encoding="utf-8"))
        content["note"] = "changed elsewhere"
        _cache(ds).write_text(yaml.safe_dump(content), encoding="utf-8")

        assert session.set_calibration_candidate("b1", False, origin=ORIGIN_MANUAL)
        session.snapshot_cache_payload()
        cache_service.save_dataset_cache_file(*_payload(session))
    finally:
        session.reset_state()

    assert load_corners(ds, "b1") is not None  # it belongs to the version on disk, kept as it is


def test_marking_a_candidate_again_before_the_save_keeps_its_corner_file(tmp_path):
    ds, session = _candidate_with_corners(tmp_path)
    try:
        assert session.set_calibration_candidate("b1", False, origin=ORIGIN_MANUAL)
        assert session.set_calibration_candidate("b1", True, origin=ORIGIN_MANUAL)
        session.set_corners("b1", dict(CORNERS))  # its detection runs again
        assert cache_service.save_dataset_cache_file(*_payload(session)).status == SAVE_WRITTEN
    finally:
        session.reset_state()

    assert load_corners(ds, "b1") is not None


# ----------------------------------------------------------------------
# Collection: dead code that moved files without archiving them
# ----------------------------------------------------------------------
def test_a_collection_has_no_move_that_skips_the_archive():
    # Moving goes through each child's own session (DatasetSession.delete_entries,
    # restore_from_trash), which archives and reinstates the state of every pair it moves.
    assert not hasattr(Collection, "delete_entry")
    assert not hasattr(Collection, "restore_from_trash")


# ----------------------------------------------------------------------
# A collection child whose save raised
# ----------------------------------------------------------------------
def test_a_collection_child_whose_save_raised_is_reported_and_saved_by_the_next_flush(tmp_path, monkeypatch):
    col = tmp_path / "col"
    a = vh.prepare_dataset(vh.make_dataset(col / "a", ["a1"]), {})
    b = vh.prepare_dataset(vh.make_dataset(col / "b", ["b1"]), {})
    real = cache_service.serialize_dataset_entry
    calls = []

    def serialize_once_raising(entry):
        calls.append(entry)
        if len(calls) == 1:
            raise OSError("Input/output error")
        return real(entry)

    session = DatasetSession()
    assert session.load_collection(col)
    try:
        session.state.set_mark_reason("a/a1", REASON_BLURRY, REASON_BLURRY)
        session.state.set_mark_reason("b/b1", REASON_BLURRY, REASON_BLURRY)
        session.mark_cache_dirty()
        monkeypatch.setattr(cache_service, "serialize_dataset_entry", serialize_once_raising)
        outcomes = session.distribute_to_children()

        assert sorted(o.status for o in outcomes) == [SAVE_FAILED, SAVE_WRITTEN]
        assert session.failed_cache_files() == [_cache(a)]
        assert session.has_unsaved_changes
        session.distribute_to_children()  # the next flush
    finally:
        session.reset_state()

    assert vh.saved_marks(a) == {"a1": REASON_BLURRY}
    assert vh.saved_marks(b) == {"b1": REASON_BLURRY}


# ----------------------------------------------------------------------
# The summary cache (DatasetHandler)
# ----------------------------------------------------------------------
def test_a_summary_flush_that_raised_is_flushed_again(tmp_path, monkeypatch):
    import backend.services.dataset_handler as dataset_handler
    from backend.services.dataset_handler import DatasetHandler

    vh.isolate_app_home(tmp_path, monkeypatch)
    ds = vh.prepare_dataset(vh.make_dataset(tmp_path / "ds", ["b1", "b2"]), {"b1": REASON_BLURRY})
    handler = DatasetHandler(ds)
    statuses = []
    handler.saveStatusChanged.connect(statuses.append)
    handler.load_summary()
    handler.mark_dirty()
    real = dataset_handler.save_yaml

    def raising(*args, **kwargs):
        raise OSError("Input/output error")  # a failing disk, below save_yaml's own handling

    monkeypatch.setattr(dataset_handler, "save_yaml", raising)
    with pytest.raises(OSError):
        handler.force_flush()
    assert statuses[-1] == "error"

    monkeypatch.setattr(dataset_handler, "save_yaml", real)
    handler.force_flush()  # flush_all at close, or the next save's flush

    assert (ds / get_config().summary_cache_filename).exists()
    assert statuses[-1] == "saved"


# ----------------------------------------------------------------------
# Untag is a reset: what its confirmation promises
# ----------------------------------------------------------------------
def test_untag_all_lets_sweeps_tag_again_except_where_a_person_overrode_a_sweep(tmp_path):
    from common.provenance import stamp, sweep_origin
    from common.reasons import REASON_USER
    from common.ui_messages import MSG_UNTAG_IS_RESET

    ds = vh.prepare_dataset(vh.make_dataset(tmp_path / "ds", ["b1", "b2"]),
                            {"b1": REASON_BLURRY, "b2": REASON_BLURRY})
    session = DatasetSession()
    try:
        assert session.load(ds)
        session.state.set_mark_reason("b2", REASON_USER, REASON_USER)  # a person replaced the sweep's tag
        assert sorted(session.untag_by_reason(None)) == ["b1", "b2"]  # Untag all
        session.state.apply_auto_marks({"b1": REASON_BLURRY, "b2": REASON_BLURRY},
                                       stamp(sweep_origin("quality")))  # the sweep runs again

        assert session.state.get_mark_reason("b1") == REASON_BLURRY
        assert session.state.get_mark_reason("b2") is None
    finally:
        session.reset_state()
    # The confirmation says both (it promised that every untagged image may be tagged again).
    assert "may tag these images again" in MSG_UNTAG_IS_RESET and "by hand" in MSG_UNTAG_IS_RESET
