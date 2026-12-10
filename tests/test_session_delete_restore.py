"""Session-level delete/restore flow (DatasetSession orchestration).

Higher layer than test_delete_restore.py (which covers the loader file-moves):
deleting marked entries must clear the mark, archive the entry, and move the files;
restoring must bring the files back AND reinstate the mark (the 0.11.0 fix + the
deep-copied archive snapshot).
"""
from pathlib import Path

import cv2
import numpy as np

from backend.dataset_loader import DatasetLoader
from backend.services.cache_writer import write_cache_payload
from backend.services.calibration_corners_io import get_corners_file, load_corners, save_corners
from backend.services.dataset_session import DatasetSession
from common.provenance import sweep_origin
from common.reasons import REASON_BLURRY


def _make_dataset(root: Path, bases):
    for channel in ("lwir", "visible"):
        (root / channel).mkdir(parents=True, exist_ok=True)
        for base in bases:
            cv2.imwrite(str(root / channel / f"{base}.png"), np.full((8, 8, 3), 128, np.uint8))


def _session_for(ds: Path) -> DatasetSession:
    session = DatasetSession()
    session.loader = DatasetLoader(str(ds))
    assert session.loader.load_dataset()
    return session


def test_session_delete_and_restore(tmp_path):
    ds = tmp_path / "ds"
    _make_dataset(ds, ["b1", "b2", "b3"])
    session = _session_for(ds)

    session.state.set_mark_reason("b2", REASON_BLURRY, REASON_BLURRY, origin=sweep_origin("quality"))

    outcome = session.delete_marked_entries()
    assert outcome.moved == 1
    assert outcome.failed == []
    assert "b2" not in session.state.cache_data["marks"]      # mark cleared
    assert "b2" in session._archived_entries                  # state archived
    assert not (ds / "lwir" / "b2.png").exists()              # files moved out
    assert session.loader.image_bases == ["b1", "b3"]

    restored = session.restore_from_trash()
    assert restored >= 1
    assert session.loader.image_bases == ["b1", "b2", "b3"]   # files back
    assert (ds / "lwir" / "b2.png").exists()
    assert session.state.get_mark_reason("b2") == REASON_BLURRY  # mark reinstated


def test_delete_with_no_marks_is_noop(tmp_path):
    ds = tmp_path / "ds"
    _make_dataset(ds, ["b1"])
    session = _session_for(ds)
    outcome = session.delete_marked_entries()
    assert outcome.moved == 0
    assert session.loader.image_bases == ["b1"]


def test_trashed_candidate_gets_its_corner_file_back_in_a_later_session(tmp_path):
    """The corner file leaves with the pair; its corners travel in the archive (loaded from
    disk first, even if this session never read them) and a restore writes the file back."""
    ds = tmp_path / "ds"
    _make_dataset(ds, ["b1", "b2"])
    corners = {"lwir": [[1.0, 2.0], [3.0, 4.0]], "visible": [[5.0, 6.0]], "lwir_meta": [1.0, 0.0],
               "image_size": {"lwir": (8, 8), "visible": (8, 8)}}
    save_corners(ds, "b2", corners, image_sizes=corners["image_size"])
    original = load_corners(ds, "b2")

    first = DatasetSession()
    assert first.load(ds)
    assert first.state.is_calibration_marked("b2")
    assert "b2" not in first.state.cache_data["_corners"]  # never loaded in this session
    first.state.set_mark_reason("b2", REASON_BLURRY, REASON_BLURRY, origin=sweep_origin("quality"))
    assert first.delete_marked_entries().moved == 1
    assert not get_corners_file(ds, "b2").exists()
    write_cache_payload(first.snapshot_cache_payload())

    later = DatasetSession()
    assert later.load(ds)
    assert later.restore_from_trash() == 1
    write_cache_payload(later.snapshot_cache_payload())
    assert get_corners_file(ds, "b2").exists()

    reopened = DatasetSession()
    assert reopened.load(ds)
    assert reopened.get_corners("b2") == original
    assert reopened.state.is_calibration_marked("b2")


def test_a_trashed_missing_pair_counts_and_comes_back_with_its_tag(tmp_path):
    """A pair with one image (a missing pair) in the trash is a trashed pair: the restore
    counts it and reinstates its archived tag (the count was min(lwir, visible), so 0)."""
    ds = tmp_path / "ds"
    _make_dataset(ds, ["b1", "b2"])
    (ds / "visible" / "b2.png").unlink()
    first = DatasetSession()
    assert first.load(ds)  # tagged missing_pair when it loads
    assert first.delete_entries(["b2"]).moved == 1
    write_cache_payload(first.snapshot_cache_payload())
    first.reset_state()

    later = DatasetSession()
    try:
        assert later.load(ds)
        assert later.count_trash_pairs() == 1
        assert later.restore_from_trash() == 1
        assert (ds / "lwir" / "b2.png").exists()
        assert "b2" not in later._archived_entries
        assert later.state.get_mark_reason("b2") == "missing_pair"
        assert later.count_trash_pairs() == 0
    finally:
        later.reset_state()


def test_a_pair_whose_delete_record_cannot_be_written_stays_in_place(tmp_path, monkeypatch):
    """A pair is in the trash only with its delete record: a record that cannot be written
    (save_yaml returning False, or raising) moves the pair back and reports it as failed. The
    pairs moved before it stay archived, and the session is dirty, so the archive is saved."""
    import backend.dataset_loader as dataset_loader

    ds = tmp_path / "ds"
    _make_dataset(ds, ["b1", "b2", "b3"])
    session = _session_for(ds)
    for base in ("b1", "b2", "b3"):
        session.state.set_mark_reason(base, REASON_BLURRY, REASON_BLURRY, origin=sweep_origin("quality"))
    original_save_yaml = dataset_loader.save_yaml

    def save_yaml(path, payload, *args, **kwargs):
        if Path(path).name == "b2.yaml":
            return False  # what save_yaml does on a write error
        if Path(path).name == "b3.yaml":
            raise OSError(28, "No space left on device")
        return original_save_yaml(path, payload, *args, **kwargs)

    monkeypatch.setattr(dataset_loader, "save_yaml", save_yaml)
    outcome = session.delete_marked_entries()

    assert outcome.moved == 1 and sorted(outcome.failed) == ["b2", "b3"]
    for base in ("b2", "b3"):
        assert (ds / "lwir" / f"{base}.png").exists() and (ds / "visible" / f"{base}.png").exists()
        assert not (ds / "to_delete" / "lwir" / f"{base}.png").exists()
        assert session.state.get_mark_reason(base) == REASON_BLURRY
    assert (ds / "to_delete" / "lwir" / "b1.png").exists() and "b1" in session._archived_entries
    assert session.cache_dirty


def _reset(ds: Path) -> None:
    session = DatasetSession()
    try:
        assert session.load(ds)
        assert session.reset_dataset_pristine()
    finally:
        session.reset_state()


def test_reset_brings_everything_back_and_removes_only_what_the_app_wrote(tmp_path):
    """The reset restores every trashed pair (a missing pair too) and the corner file of a
    trashed candidate, keeps the dataset note and any folder it did not write (archive/),
    removes the delete records of what came back, and leaves in the trash a file it could
    not restore."""
    from backend.services.workspace_inspector import save_dataset_note
    from config import get_config

    ds = tmp_path / "ds"
    _make_dataset(ds, ["b1", "b2", "b3"])
    (ds / "visible" / "b3.png").unlink()  # a missing pair
    (ds / "archive").mkdir()
    (ds / "archive" / "b1.txt").write_text("raw sensor data")
    corners = {"lwir": [[1.0, 2.0]], "visible": [[3.0, 4.0]], "image_size": {"lwir": (8, 8), "visible": (8, 8)}}
    save_corners(ds, "b2", corners, image_sizes=corners["image_size"])
    original = load_corners(ds, "b2")
    first = DatasetSession()
    assert first.load(ds)
    first.state.set_mark_reason("b2", REASON_BLURRY, REASON_BLURRY, origin=sweep_origin("quality"))
    assert first.delete_entries(["b2", "b3"]).moved == 2
    write_cache_payload(first.snapshot_cache_payload())
    first.reset_state()
    save_dataset_note(ds, "fogged lens on b2")
    (ds / "to_delete" / "lwir" / "b9.tif").write_bytes(b"not an image the app reads")

    _reset(ds)

    assert all((ds / channel / f"{base}.png").exists()
               for channel in ("lwir", "visible") for base in ("b1", "b2"))
    assert (ds / "lwir" / "b3.png").exists()
    assert load_corners(ds, "b2") == original
    assert (ds / "archive" / "b1.txt").read_text() == "raw sensor data"
    assert (ds / "to_delete" / "lwir" / "b9.tif").exists()  # not restored: kept
    assert not (ds / "to_delete" / "reasons").exists()  # the records of what came back
    reopened = DatasetSession()
    try:
        assert reopened.load(ds)
        assert reopened.cache_service.load_dataset_entry()["note"] == "fogged lens on b2"
        assert reopened.state.get_mark_reason("b2") is None  # the marks are gone
        assert reopened._archived_entries == {}
    finally:
        reopened.reset_state()
    assert (ds / get_config().dataset_cache_filename).exists()


def test_reset_of_a_dataset_without_trash_or_note_leaves_no_cache_file(tmp_path):
    from config import get_config

    ds = tmp_path / "ds"
    _make_dataset(ds, ["b1"])
    first = DatasetSession()
    assert first.load(ds)
    first.state.set_mark_reason("b1", REASON_BLURRY, REASON_BLURRY, origin=sweep_origin("quality"))
    first.mark_cache_dirty()
    write_cache_payload(first.snapshot_cache_payload())
    first.reset_state()
    assert (ds / get_config().dataset_cache_filename).exists()

    _reset(ds)

    assert not (ds / get_config().dataset_cache_filename).exists()
    assert not (ds / "to_delete").exists()
