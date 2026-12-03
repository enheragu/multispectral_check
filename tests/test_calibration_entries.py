"""calibration_entries: the pure transitions of a calibration dict, shared by the GUI and the CLIs.

Each function works on a plain {base: entry} dict, the same object as
ViewerState.cache_data["calibration"] or the "calibration" of a loaded .image_labels.yaml.
The parity test runs the GUI's detection handler (CalibrationWorkflow.handle_calibration_ready)
and the pure function on the same inputs and compares the entries.
"""

import pytest

from backend.services.calibration.calibration_entries import (ORIGIN_CHESSBOARD, ORIGIN_SWEEP_INTRINSIC,
                                                              add_candidate, apply_chessboard_detection,
                                                              chessboard_search_targets, corners_have_interp,
                                                              empty_calibration_entry, entry_from_corner_file,
                                                              reset_outliers, set_outliers)
from common.provenance import ORIGIN_MANUAL

LWIR = [[1.0, 2.0], [3.0, 4.0]]
VIS = [[5.0, 6.0], [7.0, 8.0]]


def _without_provenance(calibration):
    return {base: {k: v for k, v in entry.items() if k != "provenance"} for base, entry in calibration.items()}


# --- detection --------------------------------------------------------------------------

def test_nothing_detected_on_a_non_candidate_stores_nothing():
    calibration = {}
    assert not apply_chessboard_detection(calibration, "b1", {"lwir": False, "visible": False},
                                          {"lwir": None, "visible": None}, origin=ORIGIN_CHESSBOARD)
    assert calibration == {}


def test_detection_on_a_non_candidate_makes_an_automatic_candidate_with_results():
    calibration = {}
    assert apply_chessboard_detection(calibration, "b1", {"lwir": True, "visible": False},
                                      {"lwir": LWIR, "visible": None}, origin=ORIGIN_CHESSBOARD)
    entry = calibration["b1"]
    assert entry["auto"] is True
    assert entry["results"] == {"lwir": True, "visible": False}
    assert entry["outlier"] == {"lwir": False, "visible": False, "stereo": False}
    assert entry["has_interp"] is False
    assert entry["provenance"]["candidate"]["origin"] == ORIGIN_CHESSBOARD
    assert entry["provenance"]["detection"]["origin"] == ORIGIN_CHESSBOARD


def test_a_manual_candidate_keeps_auto_false_and_its_outliers_and_gets_the_results():
    calibration = {"b1": {"auto": False, "outlier": {"lwir": True, "visible": False, "stereo": False},
                          "results": {}, "note": "kept"}}
    assert apply_chessboard_detection(calibration, "b1", {"lwir": False, "visible": False},
                                      {"lwir": None, "visible": None}, origin=ORIGIN_CHESSBOARD)
    entry = calibration["b1"]
    assert entry["auto"] is False
    assert entry["outlier"]["lwir"] is True
    assert entry["results"] == {"lwir": False, "visible": False}
    assert entry["note"] == "kept"
    assert "candidate" not in entry["provenance"]


def test_has_interp_comes_from_the_meta_of_the_corners():
    assert not corners_have_interp(None)
    assert not corners_have_interp({"lwir": LWIR, "visible": VIS})
    assert corners_have_interp({"lwir": LWIR, "lwir_meta": [1.0, 0.0]})
    assert corners_have_interp({"visible": VIS, "visible_meta": []})

    calibration = {}
    apply_chessboard_detection(calibration, "b1", {"lwir": True, "visible": True},
                               {"lwir": LWIR, "visible": VIS, "visible_meta": [0.0, 1.0]},
                               origin=ORIGIN_CHESSBOARD)
    assert calibration["b1"]["has_interp"] is True


@pytest.mark.parametrize("results, corners", [
    ({"lwir": True, "visible": False}, {"lwir": LWIR, "visible": None}),
    ({"lwir": False, "visible": False}, {"lwir": None, "visible": None}),
    ({"lwir": True, "visible": True}, {"lwir": LWIR, "visible": VIS, "lwir_meta": [1.0, 0.0]}),
])
@pytest.mark.parametrize("existing", [None, {"auto": False, "outlier": {"lwir": False, "visible": True,
                                                                       "stereo": False}, "results": {}}])
def test_the_gui_detection_handler_gives_the_same_entry(results, corners, existing):
    from backend.services.dataset_session import DatasetSession
    from frontend.services.calibration_workflow import CalibrationWorkflow

    session = DatasetSession()
    state = session.state
    plain = {}
    if existing is not None:
        state.hydrate({"calibration": {"b1": existing}})
        plain["b1"] = {key: (dict(value) if isinstance(value, dict) else value) for key, value in existing.items()}
    saved = []
    session.set_corners = lambda base, c: saved.append((base, c))
    workflow = CalibrationWorkflow(session, state, calibration_debugger=None, calibration_controller=None)

    workflow.handle_calibration_ready("b1", results, corners)
    recorded = apply_chessboard_detection(plain, "b1", results, corners, origin=ORIGIN_CHESSBOARD)

    assert _without_provenance(state.cache_data["calibration"]) == _without_provenance(plain)
    # The corners are saved with the detection stamp they carry from now on.
    assert [(base, _without_provenance({"c": c})["c"]) for base, c in saved] == (
        [("b1", corners)] if recorded else [])


# --- outliers ---------------------------------------------------------------------------

def test_set_outliers_touches_only_candidates_and_stamps_only_changes():
    calibration = {"b1": empty_calibration_entry(auto=True)}
    changed = set_outliers(calibration, {"lwir": {"b1": True, "b9": True}, "stereo": {"b1": False}},
                           origin=ORIGIN_MANUAL)

    assert changed == 1
    assert "b9" not in calibration
    assert calibration["b1"]["outlier"] == {"lwir": True, "visible": False, "stereo": False}
    assert set(calibration["b1"]["provenance"]["outlier"]) == {"lwir"}
    first = calibration["b1"]["provenance"]["outlier"]["lwir"]

    # Sending the same flag again (the dialog re-sends every row) keeps its stamp.
    assert set_outliers(calibration, {"lwir": {"b1": True}}, origin=ORIGIN_SWEEP_INTRINSIC) == 0
    assert calibration["b1"]["provenance"]["outlier"]["lwir"] is first

    with pytest.raises(ValueError):
        set_outliers(calibration, {"depth": {"b1": True}}, origin=ORIGIN_MANUAL)


def test_reset_outliers_keeps_manual_flags_and_clears_the_others():
    calibration = {base: empty_calibration_entry(auto=True) for base in ("manual", "solver", "legacy")}
    set_outliers(calibration, {"lwir": {"manual": True}, "stereo": {"manual": True}}, origin=ORIGIN_MANUAL)
    set_outliers(calibration, {"lwir": {"solver": True}}, origin=ORIGIN_SWEEP_INTRINSIC)
    calibration["legacy"]["outlier"]["lwir"] = True  # written before provenance existed

    assert reset_outliers(calibration, channels=("lwir",)) == 2

    assert calibration["manual"]["outlier"] == {"lwir": True, "visible": False, "stereo": True}
    assert calibration["solver"]["outlier"]["lwir"] is False
    assert "lwir" not in calibration["solver"]["provenance"]["outlier"]
    assert calibration["legacy"]["outlier"]["lwir"] is False


def test_reset_outliers_limited_to_some_bases():
    calibration = {base: empty_calibration_entry(auto=True) for base in ("b1", "b2")}
    set_outliers(calibration, {"visible": {"b1": True, "b2": True}}, origin=ORIGIN_SWEEP_INTRINSIC)

    assert reset_outliers(calibration, ["b2", "unknown"]) == 1
    assert calibration["b1"]["outlier"]["visible"] is True
    assert calibration["b2"]["outlier"]["visible"] is False


# --- candidates and search targets --------------------------------------------------------

def test_add_candidate_keeps_an_existing_entry():
    calibration = {}
    assert add_candidate(calibration, "b1", origin=ORIGIN_MANUAL)
    assert calibration["b1"]["auto"] is False
    assert calibration["b1"]["provenance"]["candidate"]["origin"] == ORIGIN_MANUAL
    calibration["b1"]["has_interp"] = True
    calibration["b1"]["results"] = {"lwir": True, "visible": True}

    assert not add_candidate(calibration, "b1", origin=ORIGIN_CHESSBOARD)
    assert calibration["b1"]["has_interp"] is True
    assert calibration["b1"]["results"] == {"lwir": True, "visible": True}
    assert calibration["b1"]["auto"] is False


def test_search_targets_skip_marked_and_single_channel_bases():
    both = {"lwir", "visible"}
    channel_map = {"b1": both, "b2": both, "b3": both, "b4": {"lwir"}, "b5": both}
    marks = {"b2": {"reason": "blurry", "auto": True}}
    calibration = {"b3": empty_calibration_entry(auto=False)}

    new, already = chessboard_search_targets(["b1", "b2", "b3", "b4", "b5", "b6"], marks, calibration,
                                             channel_map)

    assert new == ["b1", "b5"]
    assert already == ["b3"]


def test_entry_from_corner_file():
    entry = entry_from_corner_file({"lwir": LWIR, "visible": [], "lwir_meta": [1.0, 0.0]})
    assert entry == {"auto": True, "outlier": {"lwir": False, "visible": False, "stereo": False},
                     "results": {"lwir": True, "visible": False}, "has_interp": True}
