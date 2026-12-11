"""The one write rule for delete marks (ViewerState.set_mark_reason / apply_auto_marks).

- An automatic mark is skipped when the base has an override, a manual mark, or an
  automatic mark with another reason (the first automatic mark wins).
- The same reason again is a no-op and never turns a manual mark into an automatic one.
- A manual mark replaces any mark. Replacing an automatic mark records an override, and an
  existing override is kept: a sweep never marks again an image where a person overrode one.
- Untagging one image records an override; a bulk untag (untag all / by reason, in the
  dataset or the workspace) is a reset: no override, so a later sweep may mark it again.
- Trash and restore go through ViewerState too (archive_base / forget_base / restore_base),
  and archives written by 0.11.2 and earlier are still restored.

The rules are checked on ViewerState, then through the sweeps' own call sites (the helpers
pinned in test_characterization_sweeps) on images that already carry a mark.
"""
from pathlib import Path
from typing import Dict, Tuple
from unittest.mock import ANY

import cv2
import numpy as np
import pytest
import yaml

pytest.importorskip("PyQt6")

import viewer_harness as vh
from backend.services.cache_writer import write_cache_payload
from backend.services.calibration.calibration_entries import ORIGIN_CHESSBOARD, ORIGIN_SWEEP_INTRINSIC
from backend.services.dataset_session import DatasetSession
from backend.services.summary_derivation import derive_stats
from backend.services.viewer_state import ViewerState
from common.provenance import ORIGIN_MANUAL, stamp, sweep_origin
from common.reasons import (REASON_BLURRY, REASON_DUPLICATE, REASON_MISSING_PAIR, REASON_MOTION,
                            REASON_PATTERN, REASON_USER)
from common.ui_messages import MSG_UNTAG_IS_RESET
from config import get_config
from test_characterization_sweeps import (_copy_pair, _pattern_image, _run_gui_duplicate_sweep,
                                          _run_gui_pattern_sweep, _saved, _viewer_save, _write,
                                          open_viewer, workspace)  # noqa: F401 (fixtures)


def _marks(state: ViewerState) -> Dict[str, Tuple[str, bool]]:
    return {b: (e["reason"], e["auto"]) for b, e in state.cache_data["marks"].items()}


def _auto(state: ViewerState, base: str, reason: str) -> bool:
    return state.set_mark_reason(base, reason, reason, origin=sweep_origin("quality"))


def _sweep_stamp():
    return stamp(sweep_origin("quality"))


def _manual(state: ViewerState, base: str, reason: str) -> bool:
    return state.set_mark_reason(base, reason, REASON_USER)


# --- the rules on ViewerState -----------------------------------------------------------

def test_auto_never_replaces_a_manual_mark():
    state = ViewerState()
    assert _manual(state, "b1", REASON_USER)
    assert not _auto(state, "b1", REASON_BLURRY)
    assert _marks(state) == {"b1": (REASON_USER, False)}
    assert state.cache_data["reason_counts"] == {REASON_USER: 1}


def test_auto_with_the_same_reason_keeps_the_manual_mark():
    state = ViewerState()
    assert _manual(state, "b1", REASON_BLURRY)
    assert not _auto(state, "b1", REASON_BLURRY)
    assert _marks(state) == {"b1": (REASON_BLURRY, False)}


def test_the_first_auto_mark_wins():
    state = ViewerState()
    assert _auto(state, "b1", REASON_BLURRY)
    assert not _auto(state, "b1", REASON_DUPLICATE)
    assert not _auto(state, "b1", REASON_BLURRY)  # same reason: no-op
    assert _marks(state) == {"b1": (REASON_BLURRY, True)}
    assert state.cache_data["reason_counts"] == {REASON_BLURRY: 1}


def test_manual_mark_replaces_any_mark():
    state = ViewerState()
    _auto(state, "b1", REASON_BLURRY)
    _auto(state, "b2", REASON_BLURRY)
    assert _manual(state, "b1", REASON_BLURRY)  # promotes to manual
    assert _manual(state, "b2", REASON_MOTION)
    assert not _manual(state, "b2", REASON_MOTION)  # same manual mark: no-op
    assert _manual(state, "b2", REASON_USER)
    assert _marks(state) == {"b1": (REASON_BLURRY, False), "b2": (REASON_USER, False)}
    assert state.cache_data["reason_counts"] == {REASON_BLURRY: 1, REASON_USER: 1}


def test_an_override_blocks_auto_marks_and_outlives_manual_marks():
    state = ViewerState()
    _auto(state, "b1", REASON_BLURRY)
    assert state.set_mark_reason("b1", None, REASON_USER)  # a person removes it
    assert state.cache_data["overrides"] == {"b1"}
    assert not _auto(state, "b1", REASON_BLURRY)
    assert not _auto(state, "b1", REASON_DUPLICATE)
    assert "b1" not in state.cache_data["marks"]

    assert _manual(state, "b1", REASON_USER)  # tagged by hand, then untagged again
    assert state.cache_data["overrides"] == {"b1"}
    assert state.set_mark_reason("b1", None, REASON_USER)
    assert not _auto(state, "b1", REASON_BLURRY)
    assert state.cache_data["overrides"] == {"b1"}


def test_an_automatic_mark_turned_manual_then_removed_is_remembered():
    state = ViewerState()
    _auto(state, "b1", REASON_BLURRY)
    assert _manual(state, "b1", REASON_USER)  # Del, or "Manual delete" in the menu
    assert state.cache_data["overrides"] == {"b1"}
    assert state.set_mark_reason("b1", None, REASON_USER)  # Del again
    assert not _auto(state, "b1", REASON_BLURRY)  # the next sweep leaves it untagged
    assert "b1" not in state.cache_data["marks"]

    # A "Manual delete" set and removed by hand where no sweep marked anything is not an
    # override: a sweep may still mark the image.
    assert _manual(state, "b2", REASON_USER)
    assert state.set_mark_reason("b2", None, REASON_USER)
    assert state.cache_data["overrides"] == {"b1"}
    assert _auto(state, "b2", REASON_BLURRY)


def test_apply_auto_marks_counts_only_the_marks_it_changed():
    state = ViewerState()
    _manual(state, "b1", REASON_USER)
    _auto(state, "b2", REASON_MOTION)
    _auto(state, "b3", REASON_BLURRY)
    state.set_mark_reason("b3", None, REASON_USER)  # override

    changed = state.apply_auto_marks({b: REASON_BLURRY for b in ("b1", "b2", "b3", "b4", "b5")}, _sweep_stamp())

    assert changed == 2
    assert _marks(state) == {
        "b1": (REASON_USER, False),
        "b2": (REASON_MOTION, True),
        "b4": (REASON_BLURRY, True),
        "b5": (REASON_BLURRY, True),
    }
    assert state.apply_auto_marks({"b4": REASON_BLURRY, "b5": REASON_DUPLICATE}, _sweep_stamp()) == 0


# --- the rules through the sweeps' call sites --------------------------------------------

def _premark(ds: Path, marks: Dict[str, Tuple[str, bool]], *, untag=()) -> None:
    """Save ``marks`` (base -> (reason, auto)); ``untag`` bases are untagged by a person."""
    session = DatasetSession()
    assert session.load(ds)
    session.mark_sweep_done("duplicates")  # no background scan when the viewer opens it
    for base, (reason, auto) in marks.items():
        assert session.state.set_mark_reason(base, reason, REASON_USER,
                                             origin=sweep_origin("quality") if auto else ORIGIN_MANUAL)
    for base in untag:
        assert session.state.set_mark_reason(base, None, REASON_USER)
    session.mark_cache_dirty()
    write_cache_payload(session.snapshot_cache_payload())


def test_gui_pattern_sweep_keeps_existing_marks(workspace, open_viewer, monkeypatch, tmp_path):
    patterns_dir = tmp_path / "patterns"
    patterns_dir.mkdir()
    cv2.imwrite(str(patterns_dir / "square.png"), _pattern_image())
    ds = vh.make_dataset(workspace / "dsA", ["b1"])
    for base in ("manual", "auto", "free"):
        for channel in ("lwir", "visible"):
            _write(ds, channel, base, _pattern_image())
    _premark(ds, {"manual": (REASON_USER, False), "auto": (REASON_BLURRY, True)})
    viewer = open_viewer()
    viewer._load_dataset(ds)

    _run_gui_pattern_sweep(viewer, monkeypatch, patterns_dir)
    _viewer_save(viewer)

    assert _saved(ds) == {
        "manual": (REASON_USER, False),
        "auto": (REASON_BLURRY, True),
        "free": ("pattern:square.png", True),
    }


def test_gui_duplicate_sweep_keeps_existing_marks(workspace, open_viewer):
    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3", "b4", "b5"])
    _copy_pair(ds, "b1", "b2")
    _copy_pair(ds, "b4", "b5")
    _premark(ds, {"b1": (REASON_USER, False), "b4": (REASON_BLURRY, True)})
    viewer = open_viewer()
    viewer._load_dataset(ds)

    _run_gui_duplicate_sweep(viewer)
    _viewer_save(viewer)

    assert _saved(ds) == {
        "b1": (REASON_USER, False),
        "b2": (REASON_DUPLICATE, True),
        "b4": (REASON_BLURRY, True),
        "b5": (REASON_DUPLICATE, True),
    }


def test_missing_pair_sweep_keeps_manual_marks_and_overrides(workspace):
    ds = vh.make_dataset(workspace / "dsA", ["b1"])
    for base in ("m1", "m2", "m3"):
        _write(ds, "lwir", base, np.zeros((16, 16, 3), np.uint8))
    _premark(ds, {"m1": (REASON_USER, False)}, untag=["m2"])

    session = DatasetSession()
    assert session.load(ds)  # loading runs the missing-pair sweep
    assert _marks(session.state) == {
        "m1": (REASON_USER, False),
        "m3": (REASON_MISSING_PAIR, True),
    }


def test_reapplying_the_same_duplicate_signatures_reports_no_change(workspace):
    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2"])
    session = DatasetSession()
    assert session.load(ds)
    signature = bytes([7]) * 16

    assert session.apply_signatures(0, signature, signature, stamp(sweep_origin("duplicates"))) == (True, [])
    changed, duplicates = session.apply_signatures(1, signature, signature, stamp(sweep_origin("duplicates")))
    assert changed and set(duplicates) == {"b1", "b2"}

    changed, duplicates = session.apply_signatures(1, signature, signature, stamp(sweep_origin("duplicates")))
    assert not changed and set(duplicates) == {"b1", "b2"}
    assert _marks(session.state) == {"b1": (REASON_DUPLICATE, True), "b2": (REASON_DUPLICATE, True)}


def test_duplicate_signatures_over_an_earlier_mark_report_no_change(workspace):
    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2"])
    session = DatasetSession()
    assert session.load(ds)
    signature = bytes([7]) * 16
    session.apply_signatures(0, signature, signature, stamp(sweep_origin("duplicates")))
    session.apply_signatures(1, signature, signature, stamp(sweep_origin("duplicates")))
    session.state.set_mark_reason("b1", REASON_USER, REASON_USER)
    session.state.set_mark_reason("b2", REASON_USER, REASON_USER)

    changed, _ = session.apply_signatures(0, signature, signature, stamp(sweep_origin("duplicates")))

    assert not changed
    assert _marks(session.state) == {"b1": (REASON_USER, False), "b2": (REASON_USER, False)}


# --- untag: one image remembers, a bulk untag is a reset -----------------------------------

def test_remove_marks_is_a_reset_that_a_later_sweep_may_undo():
    state = ViewerState()
    _auto(state, "b1", REASON_BLURRY)
    _auto(state, "b2", REASON_BLURRY)
    _manual(state, "b3", REASON_BLURRY)
    _auto(state, "b4", REASON_MOTION)
    _auto(state, "b5", REASON_BLURRY)
    state.set_mark_reason("b5", None, REASON_USER)  # a person untagged b5 alone

    assert state.remove_marks(REASON_BLURRY) == ["b1", "b2", "b3"]

    assert _marks(state) == {"b4": (REASON_MOTION, True)}
    assert state.cache_data["reason_counts"] == {REASON_MOTION: 1}
    assert state.cache_data["overrides"] == {"b5"}  # none added, the existing one kept
    assert state.apply_auto_marks({b: REASON_BLURRY for b in ("b1", "b2", "b3", "b5")}, _sweep_stamp()) == 3
    assert "b5" not in state.cache_data["marks"]


def test_remove_marks_by_pattern_and_all():
    state = ViewerState()
    _auto(state, "b1", "pattern:logo")
    _auto(state, "b2", REASON_BLURRY)
    _manual(state, "b3", REASON_USER)

    assert state.remove_marks(REASON_PATTERN) == ["b1"]  # 'pattern' covers 'pattern:<name>'
    assert sorted(state.remove_marks(None)) == ["b2", "b3"]
    assert state.cache_data["marks"] == {} and state.cache_data["reason_counts"] == {}
    assert state.cache_data["overrides"] == set()
    assert state.remove_marks(None) == []


def test_single_image_untag_blocks_the_next_sweep_but_untag_by_reason_does_not(workspace):
    ds = vh.make_dataset(workspace / "dsA", ["b1"])
    for base in ("m1", "m2"):
        _write(ds, "lwir", base, np.zeros((16, 16, 3), np.uint8))
    session = DatasetSession()
    assert session.load(ds)  # the missing-pair sweep marks m1 and m2
    assert set(session.state.marked_bases(REASON_MISSING_PAIR)) == {"m1", "m2"}

    session.state.set_mark_reason("m1", None, REASON_USER)  # one image, untagged by a person
    session.cache_dirty = False
    assert session.untag_by_reason(REASON_MISSING_PAIR) == ["m2"]
    assert session.cache_dirty
    assert session.untag_by_reason(REASON_MISSING_PAIR) == []

    session.run_missing_pair_sweep()
    assert _marks(session.state) == {"m2": (REASON_MISSING_PAIR, True)}
    assert session.state.cache_data["overrides"] == {"m1"}


def test_dataset_untag_by_reason_asks_and_is_a_reset(workspace, open_viewer, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3"])
    _premark(ds, {"b1": (REASON_BLURRY, True), "b2": (REASON_BLURRY, False), "b3": (REASON_MOTION, True)})
    viewer = open_viewer()
    viewer._load_dataset(ds)
    asked = []

    def _question(_parent, title, text, *args, **kwargs):
        asked.append(text)
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", staticmethod(_question))
    viewer._untag_by_reason(REASON_BLURRY, "blurry")
    _viewer_save(viewer)

    assert len(asked) == 1 and MSG_UNTAG_IS_RESET in asked[0]
    assert _saved(ds) == {"b3": (REASON_MOTION, True)}
    reloaded = DatasetSession()
    assert reloaded.load(ds)
    assert reloaded.state.cache_data["overrides"] == set()


# --- the state of a base through trash and restore -----------------------------------------

def test_retain_bases_drops_the_state_of_absent_bases():
    state = ViewerState()
    for base in ("b1", "gone"):
        _auto(state, base, REASON_BLURRY)
        state.record_calibration_detection(base, {"lwir": True, "visible": True}, {}, origin=ORIGIN_CHESSBOARD)
        state.cache_data["reproj_errors"]["lwir"][base] = 0.5
        state.cache_data["extrinsic_errors"][base] = 0.7
        state.signatures[base] = {"lwir": b"x", "visible": b"y"}
    state.set_mark_reason("gone", None, REASON_USER)  # override

    state.retain_bases(["b1"])

    assert list(state.cache_data["marks"]) == ["b1"]
    assert state.cache_data["overrides"] == set()
    assert state.calibration_marked == {"b1"}
    assert state.cache_data["reproj_errors"]["lwir"] == {"b1": 0.5}
    assert state.cache_data["extrinsic_errors"] == {"b1": 0.7}
    assert list(state.signatures) == ["b1"]
    assert state.cache_data["reason_counts"] == {REASON_BLURRY: 1}
    assert derive_stats(state.cache_data)["calibration"]["auto"]["both"] == 1


def test_archive_forget_restore_round_trip_keeps_every_field():
    state = ViewerState()
    _auto(state, "b1", REASON_BLURRY)
    state.cache_data["marks"]["b1"]["provenance"] = {"sweep": "quality"}
    state.record_calibration_detection("b1", {"lwir": True, "visible": False}, {}, origin=ORIGIN_CHESSBOARD)
    state.set_calibration_outliers({"lwir": {"b1": True}}, origin=ORIGIN_SWEEP_INTRINSIC)
    state.cache_data["_corners"]["b1"] = {"lwir": [[1.0, 2.0]], "visible": None}
    state.cache_data["calibration"]["b1"]["future_key"] = 3
    live_mark = dict(state.cache_data["marks"]["b1"])
    live_calibration = dict(state.cache_data["calibration"]["b1"])
    live_corners = dict(state.cache_data["_corners"]["b1"])

    archived = state.archive_base("b1")
    state.forget_base("b1")

    assert state.cache_data["marks"] == {} and state.cache_data["calibration"] == {}
    assert state.cache_data["_corners"] == {}
    assert state.cache_data["reason_counts"] == {}
    state.restore_base("b1", archived)
    assert state.cache_data["marks"]["b1"] == live_mark
    assert state.cache_data["calibration"]["b1"] == live_calibration
    assert state.cache_data["_corners"]["b1"] == live_corners
    assert state.is_calibration_auto("b1")
    assert state.cache_data["reason_counts"] == {REASON_BLURRY: 1}
    assert derive_stats(state.cache_data)["calibration"]["auto"]["partial"] == 1


def test_delete_entries_moves_only_the_given_bases(workspace):
    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2", "b3"])
    session = DatasetSession()
    assert session.load(ds)
    _auto(session.state, "b1", REASON_BLURRY)
    _manual(session.state, "b2", REASON_DUPLICATE)

    with pytest.raises(ValueError):
        session.delete_entries(["b3"])
    outcome = session.delete_entries(["b2"])

    assert outcome.moved == 1 and not outcome.failed
    assert session.get_all_bases() == ["b1", "b3"]
    assert _marks(session.state) == {"b1": (REASON_BLURRY, True)}
    assert session._archived_entries["b2"]["mark_reason"] == {"reason": REASON_DUPLICATE, "auto": False,
                                                              "provenance": ANY}


def test_archive_written_by_0_11_2_is_restored(workspace):
    ds = vh.make_dataset(workspace / "dsA", ["b1", "b2"])
    session = DatasetSession()
    assert session.load(ds)
    _auto(session.state, "b2", REASON_BLURRY)
    assert session.delete_marked_entries().moved == 1
    write_cache_payload(session.snapshot_cache_payload())
    cache_file = ds / get_config().dataset_cache_filename
    on_disk = yaml.safe_load(cache_file.read_text(encoding="utf-8"))
    on_disk["archived"]["b2"] = {  # as 0.11.2 wrote it
        "mark_reason": {"reason": REASON_BLURRY, "auto": True},
        "auto_override": False,
        "calibration_marked": True,
        "outliers": {"lwir": True, "visible": False, "stereo": False},
        "calibration_results": {"lwir": True, "visible": False},
        "reproj_errors": {"lwir": 0.4, "visible": None},
        "calibration_corners": {"lwir": [[1.0, 2.0], [3.0, 4.0]], "visible": []},
    }
    cache_file.write_text(yaml.safe_dump(on_disk), encoding="utf-8")

    later = DatasetSession()
    assert later.load(ds)
    assert later.restore_from_trash() == 1

    assert _marks(later.state) == {"b2": (REASON_BLURRY, True)}
    assert later.state.cache_data["calibration"]["b2"] == {
        "auto": False,  # 0.11.2 did not archive the auto flag
        "outlier": {"lwir": True, "visible": False, "stereo": False},
        "results": {"lwir": True, "visible": False},
    }
    assert later.state.cache_data["_corners"]["b2"] == {"lwir": [[1.0, 2.0], [3.0, 4.0]], "visible": []}
    assert later._archived_entries == {}
