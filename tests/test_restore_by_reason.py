"""Restore from trash by reason (Dataset and Workspace menus).

delete_entry records the delete reason of each base under to_delete/reasons/. Restoring
one reason must bring back only the pairs recorded with it (both channels, the metadata
YAML, and the companion files), reinstate their archived state, and leave the other
trashed pairs and their archived state untouched. The workspace variant goes through
scan_workspace, so the trash folder must not look like a dataset and archived entries
must not break the summary.
"""
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from backend.dataset_loader import DatasetLoader
from backend.services.cache_writer import write_cache_payload
from backend.services.dataset_session import DatasetSession
from backend.services.summary_derivation import derive_summary_from_entry
from backend.services.workspace_inspector import scan_workspace
from common.provenance import sweep_origin
from common.reasons import (REASON_BLURRY, REASON_DUPLICATE, REASON_PATTERN,
                            reason_matches)


def _make_dataset(root: Path, bases):
    for channel in ("lwir", "visible"):
        (root / channel).mkdir(parents=True, exist_ok=True)
        for base in bases:
            cv2.imwrite(str(root / channel / f"{base}.png"), np.full((8, 8, 3), 128, np.uint8))
    (root / "odom").mkdir(exist_ok=True)
    for base in bases:
        (root / "lwir" / f"{base}.yaml").write_text("temperature: 21\n")
        (root / "odom" / f"{base}.txt").write_text(base)


def _loader_for(ds: Path) -> DatasetLoader:
    loader = DatasetLoader(str(ds))
    assert loader.load_dataset()
    return loader


def _session_for(ds: Path) -> DatasetSession:
    session = DatasetSession()
    session.loader = _loader_for(ds)
    return session


def _trash_with_marks(ds: Path, marks):
    """Tag the pairs through a loaded session, move them to the trash, and save the cache."""
    session = DatasetSession()
    assert session.load(ds)
    for base, reason in marks.items():
        session.state.set_mark_reason(base, reason, reason, origin=sweep_origin("quality"))
    assert session.delete_marked_entries().moved == len(marks)
    write_cache_payload(session.snapshot_cache_payload())


def _workspace_host(workspace: Path) -> SimpleNamespace:
    """The attributes the workspace menu handlers use from the viewer (their bodies are
    called on it, without the viewer's OperationGuard around them)."""
    return SimpleNamespace(
        _workspace_path_or_warn=lambda: workspace,
        _safe_status_message=lambda *args, **kwargs: None,
        workspace_panel=None,
        # No dataset is open in this stand-in: nothing to save before or reload after.
        _hold_open_dataset=lambda targets: (True, None),
        _changes_not_saved=lambda held: (),
        _finish_workspace_write=lambda held, written: None,
    )


def _answer_yes(monkeypatch):
    from PyQt6.QtWidgets import QMessageBox
    monkeypatch.setattr(
        QMessageBox, "question",
        staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Yes),
    )


def test_reason_matches_named_pattern_marks():
    assert reason_matches(REASON_BLURRY, REASON_BLURRY)
    assert reason_matches(REASON_PATTERN, REASON_PATTERN)
    assert reason_matches("pattern:logo", REASON_PATTERN)  # pattern sweep keeps the name
    assert not reason_matches("pattern:logo", REASON_BLURRY)
    assert not reason_matches(REASON_DUPLICATE, REASON_BLURRY)
    assert not reason_matches(None, REASON_PATTERN)


def test_loader_restores_only_the_matching_reason(tmp_path):
    ds = tmp_path / "ds"
    _make_dataset(ds, ["b1", "b2", "b3", "b4"])
    loader = _loader_for(ds)
    assert loader.delete_entry("b1", {"reason": REASON_BLURRY, "auto": True})
    assert loader.delete_entry("b2", {"reason": REASON_BLURRY, "auto": True})
    assert loader.delete_entry("b3", {"reason": REASON_DUPLICATE, "auto": True})

    assert loader.restore_from_trash_by_reason(REASON_BLURRY) == 2
    assert loader.image_bases == ["b1", "b2", "b4"]
    for base in ("b1", "b2"):
        assert (ds / "lwir" / f"{base}.png").exists()
        assert (ds / "visible" / f"{base}.png").exists()
        assert (ds / "lwir" / f"{base}.yaml").exists()  # metadata back next to its image
        assert (ds / "odom" / f"{base}.txt").exists()   # companion file back

    # The duplicate stays in the trash, and so does its record.
    assert not (ds / "lwir" / "b3.png").exists()
    assert (ds / "to_delete" / "lwir" / "b3.png").exists()
    assert (ds / "to_delete" / "visible" / "b3.png").exists()
    assert (ds / "to_delete" / "odom" / "b3.txt").exists()
    records = sorted(p.name for p in (ds / "to_delete" / "reasons").glob("*.yaml"))
    assert records == ["b3.yaml"]

    assert loader.restore_from_trash_by_reason(REASON_BLURRY) == 0


def test_named_pattern_delete_is_restored_as_pattern_match(tmp_path):
    ds = tmp_path / "ds"
    _make_dataset(ds, ["b1", "b2"])
    loader = _loader_for(ds)
    assert loader.delete_entry("b1", {"reason": "pattern:logo", "auto": True})
    assert loader.restore_from_trash_by_reason(REASON_PATTERN) == 1
    assert loader.image_bases == ["b1", "b2"]


def test_stale_record_does_not_claim_a_later_delete(tmp_path):
    # A full restore leaves the records behind. When the same base is deleted again,
    # the older record names the same trash files and must not take them.
    ds = tmp_path / "ds"
    _make_dataset(ds, ["b1", "b2"])
    loader = _loader_for(ds)
    assert loader.delete_entry("b1", {"reason": REASON_BLURRY, "auto": False})
    assert loader.restore_from_trash() == 1
    assert loader.delete_entry("b1", {"reason": REASON_DUPLICATE, "auto": False})

    assert loader.restore_from_trash_by_reason(REASON_BLURRY) == 0
    assert not (ds / "lwir" / "b1.png").exists()
    assert loader.restore_from_trash_by_reason(REASON_DUPLICATE) == 1
    assert (ds / "lwir" / "b1.png").exists()


def test_session_reinstates_only_the_restored_pairs(tmp_path):
    ds = tmp_path / "ds"
    _make_dataset(ds, ["b1", "b2", "b3", "b4"])
    session = _session_for(ds)
    state = session.state
    state.set_mark_reason("b1", REASON_BLURRY, REASON_BLURRY, origin=sweep_origin("quality"))
    state.set_mark_reason("b2", REASON_DUPLICATE, REASON_DUPLICATE, origin=sweep_origin("duplicates"))
    state.set_mark_reason("b3", "pattern:logo", REASON_PATTERN, origin=sweep_origin("patterns"))
    assert session.delete_marked_entries().moved == 3
    session.cache_dirty = False

    assert session.restore_from_trash_by_reason(REASON_BLURRY) == 1
    assert session.loader.image_bases == ["b1", "b4"]
    assert state.get_mark_reason("b1") == REASON_BLURRY  # archived mark reinstated
    assert state.cache_data["reason_counts"] == {REASON_BLURRY: 1}
    assert set(session._archived_entries) == {"b2", "b3"}  # still trashed, still archived
    assert session.cache_dirty

    assert session.restore_from_trash_by_reason(REASON_PATTERN) == 1
    assert state.get_mark_reason("b3") == "pattern:logo"
    assert set(session._archived_entries) == {"b2"}
    assert (ds / "to_delete" / "lwir" / "b2.png").exists()


def test_archive_snapshot_holds_the_latest_mark(tmp_path):
    # Each delete archives the mark the pair has at that moment: the second delete must not
    # archive the mark of the first one, or the restore brings back the wrong reason.
    ds = tmp_path / "ds"
    _make_dataset(ds, ["b1", "b2"])
    session = _session_for(ds)
    state = session.state
    state.set_mark_reason("b2", REASON_BLURRY, REASON_BLURRY, origin=sweep_origin("quality"))
    session.delete_marked_entries()
    session.restore_from_trash()
    state.set_mark_reason("b2", REASON_DUPLICATE, REASON_DUPLICATE)  # replaces the restored mark
    session.delete_marked_entries()

    assert session._archived_entries["b2"]["mark_reason"]["reason"] == REASON_DUPLICATE
    assert session.restore_from_trash_by_reason(REASON_DUPLICATE) == 1
    assert state.get_mark_reason("b2") == REASON_DUPLICATE


def test_summary_counts_archived_pairs_by_reason():
    entry = {
        "marks": {},
        "archived": {
            "b1": {"mark_reason": {"reason": REASON_BLURRY, "auto": True}},
            "b2": {"mark_reason": {"reason": "user_marked", "auto": False}},
        },
        "total_pairs": 3,
    }
    stats = derive_summary_from_entry(entry)["stats"]
    assert stats["img"]["removed"] == 2
    assert stats["removed"]["auto"] == {REASON_BLURRY: 1}
    assert stats["removed"]["user"] == {"user_marked": 1}


def test_workspace_scan_does_not_treat_the_trash_as_a_dataset(tmp_path):
    workspace = tmp_path / "ws"
    ds = workspace / "standalone"
    _make_dataset(ds, ["b1", "b2"])
    _trash_with_marks(ds, {"b1": REASON_BLURRY})

    infos = scan_workspace(workspace)
    assert [(info.name, info.is_collection) for info in infos] == [("standalone", False)]
    assert infos[0].stats.removed_total == 1


def test_workspace_restore_by_reason(tmp_path, monkeypatch):
    from frontend.image_viewer import ImageViewer

    workspace = tmp_path / "ws"
    datasets = [workspace / "dsA", workspace / "col" / "dsB"]  # standalone and in a collection
    for ds in datasets:
        _make_dataset(ds, ["b1", "b2", "b3"])
        _trash_with_marks(ds, {"b1": REASON_BLURRY, "b2": REASON_DUPLICATE})
    _answer_yes(monkeypatch)

    ImageViewer._workspace_restore_by_reason(_workspace_host(workspace), REASON_BLURRY, "blurry")

    for ds in datasets:
        assert (ds / "lwir" / "b1.png").exists()
        assert not (ds / "lwir" / "b2.png").exists()
        reloaded = DatasetSession()
        assert reloaded.load(ds)
        assert reloaded.state.get_mark_reason("b1") == REASON_BLURRY  # saved with the cache
        assert set(reloaded._archived_entries) == {"b2"}


def test_workspace_delete_by_reason_keeps_the_other_marks(tmp_path, monkeypatch):
    from frontend.image_viewer import ImageViewer

    workspace = tmp_path / "ws"
    ds = workspace / "dsA"
    _make_dataset(ds, ["b1", "b2", "b3", "b4"])
    session = DatasetSession()
    assert session.load(ds)
    session.state.set_mark_reason("b1", REASON_DUPLICATE, REASON_DUPLICATE, origin=sweep_origin("duplicates"))
    session.state.set_mark_reason("b2", REASON_BLURRY, REASON_BLURRY, origin=sweep_origin("quality"))
    session.state.set_mark_reason("b3", "pattern:logo", REASON_PATTERN, origin=sweep_origin("patterns"))
    session.mark_cache_dirty()
    write_cache_payload(session.snapshot_cache_payload())
    _answer_yes(monkeypatch)

    ImageViewer._workspace_delete_by_reason(_workspace_host(workspace), REASON_PATTERN, "pattern-match")

    assert (ds / "to_delete" / "lwir" / "b3.png").exists()
    reloaded = DatasetSession()
    assert reloaded.load(ds)
    assert reloaded.loader.image_bases == ["b1", "b2", "b4"]
    assert {base: entry["reason"] for base, entry in reloaded.state.cache_data["marks"].items()} == {
        "b1": REASON_DUPLICATE,
        "b2": REASON_BLURRY,
    }


def _make_nested_dataset(root: Path):
    """b2 at the channel root, seq1/b1 in a subfolder (with its metadata YAML)."""
    for channel in ("lwir", "visible"):
        for rel in ("b2", "seq1/b1"):
            path = root / channel / f"{rel}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), np.full((8, 8, 3), 128, np.uint8))
    (root / "lwir" / "seq1" / "b1.yaml").write_text("temperature: 21\n")


@pytest.mark.parametrize("by_reason", [False, True])
def test_nested_base_goes_back_to_its_subfolder(tmp_path, by_reason):
    ds = tmp_path / "ds"
    _make_nested_dataset(ds)
    session = _session_for(ds)
    assert session.loader.image_bases == ["b2", "seq1/b1"]
    session.state.set_mark_reason("seq1/b1", REASON_BLURRY, REASON_BLURRY, origin=sweep_origin("quality"))
    assert session.delete_marked_entries().moved == 1

    restored = (
        session.restore_from_trash_by_reason(REASON_BLURRY) if by_reason else session.restore_from_trash()
    )

    assert restored == 1
    for channel in ("lwir", "visible"):
        assert (ds / channel / "seq1" / "b1.png").exists()
        assert not (ds / channel / "b1.png").exists()  # not flattened to the channel root
    assert (ds / "lwir" / "seq1" / "b1.yaml").exists()
    assert session.loader.image_bases == ["b2", "seq1/b1"]
    assert session.state.get_mark_reason("seq1/b1") == REASON_BLURRY  # same base, tag back


def test_flat_trash_from_before_still_restores(tmp_path):
    # Trash written by earlier versions holds every file at to_delete/{channel}/{name}.
    ds = tmp_path / "ds"
    _make_dataset(ds, ["b1", "b2"])
    for channel in ("lwir", "visible"):
        (ds / "to_delete" / channel).mkdir(parents=True)
        (ds / channel / "b1.png").rename(ds / "to_delete" / channel / "b1.png")
    loader = _loader_for(ds)
    assert loader.restore_from_trash() == 1
    assert loader.image_bases == ["b1", "b2"]
