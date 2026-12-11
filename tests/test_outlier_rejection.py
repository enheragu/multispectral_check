"""Tests for the shared calibration outlier rule (0.11.0 ceiling logic): the solves and the outliers dialog."""
import numpy as np
import pytest

from backend.services.calibration.outlier_rejection import compute_reject_threshold

# Intrinsic defaults (config.intrinsic_reject_*).
K = dict(k_mad=2.5, floor_px=0.5, ceiling_px=1.7)


def _reference(errors, *, k_mad, floor_px, ceiling_px):
    finite = [float(e) for e in errors if np.isfinite(e)]
    if not finite:
        return None
    plausible = [e for e in finite if e <= ceiling_px] or finite
    med = float(np.median(plausible))
    mad = float(np.median([abs(e - med) for e in plausible]))
    return min(max(med + k_mad * 1.4826 * mad, floor_px), ceiling_px)


def test_none_when_no_finite_errors():
    assert compute_reject_threshold([], **K) is None
    assert compute_reject_threshold([float("inf"), float("nan")], **K) is None


def test_floor_wins_on_tight_low_cluster():
    # All tiny + near-zero MAD -> the absolute floor dominates.
    assert compute_reject_threshold([0.1, 0.12, 0.1, 0.11], **K) == 0.5


def test_band_capped_at_ceiling():
    # A wide spread would push median+k*MAD above the ceiling -> capped.
    assert compute_reject_threshold([1.0, 1.5, 1.6, 1.7], **K) == 1.7


def test_gross_outlier_excluded_then_rejected():
    # Ceiling-first: the 50px view is dropped before stats, so it can't inflate the
    # band; the threshold stays tight and that view is rejected, good views kept.
    errors = [0.4, 0.5, 0.6, 0.5, 0.45, 50.0]
    t = compute_reject_threshold(errors, **K)
    assert t < 1.7
    assert 50.0 > t
    assert all(e <= t for e in errors if e < 1.0)


def test_all_above_ceiling_falls_back_and_caps():
    # No value <= ceiling -> plausible falls back to all finite; band still caps at ceiling.
    assert compute_reject_threshold([5.0, 6.0, 7.0], **K) == 1.7


def test_matches_reference_formula():
    cases = [
        [0.3, 0.4, 0.5, 2.0],
        [1.0, 1.1, 1.2, 9.0, float("inf")],
        [0.6] * 5,
        [0.2, 0.9, 1.6, 1.65, 30.0],
    ]
    for errors in cases:
        assert compute_reject_threshold(errors, **K) == _reference(errors, **K)


def test_extrinsic_defaults_also_work():
    # Extrinsic uses a higher ceiling (7.0); a 6px pair is plausible there.
    EK = dict(k_mad=2.5, floor_px=0.5, ceiling_px=7.0)
    t = compute_reject_threshold([1.0, 1.2, 1.1, 6.0], **EK)
    assert t == _reference([1.0, 1.2, 1.1, 6.0], **EK)
    assert 0.5 <= t <= 7.0


def test_unreliable_when_final_error_is_above_the_ceiling_or_not_a_number():
    from backend.services.calibration.outlier_rejection import stereo_rule, unreliable_reason

    rule = stereo_rule()  # ceiling 7 px, at least 10 pairs
    assert unreliable_reason(0.8, rule, kept=34) is None
    assert unreliable_reason(7.0, rule, kept=34) is None
    for rms in (None, float("nan"), float("inf")):
        assert "not a finite number" in unreliable_reason(rms, rule, kept=0)
    reason = unreliable_reason(52.6, rule, kept=61)
    assert reason is not None and "52.60 px" in reason and "61 pairs kept" in reason


@pytest.mark.parametrize("stage", ["intrinsic", "extrinsic"])
def test_unreliable_when_solved_with_fewer_than_the_rejection_minimum(stage):
    """3 views (or pairs) are enough to solve, but the outlier rejection needs more, so a solve
    with fewer is saved but flagged: a bad view could not be rejected."""
    from backend.services.calibration.outlier_rejection import intrinsic_rule, stereo_rule, unreliable_reason

    rule = intrinsic_rule() if stage == "intrinsic" else stereo_rule()
    unit = "views" if stage == "intrinsic" else "pairs"
    assert unreliable_reason(0.3, rule, kept=rule.min_kept) is None
    reason = unreliable_reason(0.3, rule, kept=rule.min_kept - 1)
    assert reason is not None and f"Few {unit}" in reason and str(rule.min_kept) in reason
    assert "ceiling" not in reason
    both = unreliable_reason(rule.ceiling_px + 1, rule, kept=3)
    assert f"Few {unit}" in both and "ceiling" in both


def test_a_round_never_leaves_fewer_than_the_minimum():
    from backend.services.calibration.outlier_rejection import intrinsic_rule, reject_round

    rule = intrinsic_rule()
    errors = {f"v{i}": 0.3 for i in range(rule.min_kept)}
    errors["bad"] = 40.0
    threshold, dropped = reject_round(errors, rule)
    assert dropped == {"bad"} and threshold < 40.0
    del errors["v0"]  # dropping "bad" would leave one view fewer than the minimum
    assert reject_round(errors, rule) == (threshold, set())
    assert reject_round({"a": float("nan")}, rule) == (None, set())


# --- One rule for the solvers, the outliers dialog and the overlays -----------------------

# lwir: the raw 2.5*MAD band (1.25 px) would mark the 1.3 px view; the solver's band keeps it.
# stereo: the 6.5 px pair is above the solver's band.
LWIR_ERRORS = {f"v{i}": e for i, e in enumerate([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.3])}
STEREO_ERRORS = {f"v{i}": e for i, e in enumerate([1.0, 1.1, 1.2, 1.0, 1.1, 1.2, 1.0, 1.1, 1.2, 1.0, 1.1, 6.5])}


def _solver_threshold(errors, stage):
    """The threshold of one round of the solver on ``errors`` (config.<stage>_reject_*)."""
    from config import get_config

    cfg = get_config()
    return compute_reject_threshold(
        errors.values(), k_mad=getattr(cfg, f"{stage}_reject_k_mad"),
        floor_px=getattr(cfg, f"{stage}_reject_floor_px"), ceiling_px=getattr(cfg, f"{stage}_reject_ceiling_px"))


def _viewer_with_errors(tmp_path, monkeypatch):
    """A viewer on a dataset whose images are calibration candidates with the saved errors above."""
    import viewer_harness as vh
    from common.provenance import ORIGIN_MANUAL

    vh.isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    ds = vh.make_dataset(ws / "ds", sorted(STEREO_ERRORS))
    view = vh.open_viewer(monkeypatch, ws)
    view._load_dataset(ds)
    for base in STEREO_ERRORS:
        view.state.set_calibration_candidate(base, True, origin=ORIGIN_MANUAL)
    view.state.cache_data["reproj_errors"]["lwir"].update(LWIR_ERRORS)
    view.state.cache_data["extrinsic_errors"].update(STEREO_ERRORS)
    return view


def test_red_cells_and_overlays_use_the_solvers_threshold(tmp_path, monkeypatch):
    import viewer_harness as vh
    from frontend.widgets.calibration_outliers_dialog import OUTLIER_BG

    view = _viewer_with_errors(tmp_path, monkeypatch)
    try:
        thresholds = view._calibration_error_thresholds()  # the overlays and the outliers log
        assert thresholds["lwir"] == _solver_threshold(LWIR_ERRORS, "intrinsic")
        assert thresholds["stereo"] == _solver_threshold(STEREO_ERRORS, "extrinsic")

        view._open_calibration_outlier_dialog()
        table = view._outlier_dialog.table
        red = {(table.item(row, 1).text(), channel)
               for row in range(table.rowCount()) for col, channel in ((2, "lwir"), (4, "stereo"))
               if table.item(row, col).background().color() == OUTLIER_BG}
        assert red == {("v11", "stereo")}  # the 1.3 px view v7 is within the solver's band
    finally:
        vh.close_viewer(view)


def test_an_error_kept_for_an_image_no_longer_a_candidate_moves_no_threshold(tmp_path, monkeypatch):
    """A candidate unmarked after a solve keeps its saved error. Neither the dialog nor the
    overlays and the outliers log count it, so the three mark the same errors."""
    import viewer_harness as vh
    from common.provenance import ORIGIN_MANUAL

    view = _viewer_with_errors(tmp_path, monkeypatch)
    try:
        view.state.set_calibration_candidate("v7", False, origin=ORIGIN_MANUAL)
        assert "v7" in view.state.cache_data["reproj_errors"]["lwir"]
        kept = {base: error for base, error in LWIR_ERRORS.items() if base != "v7"}

        thresholds = view._calibration_error_thresholds()
        assert thresholds["lwir"] == _solver_threshold(kept, "intrinsic")
        view._open_calibration_outlier_dialog()
        assert view._outlier_dialog._thresholds == thresholds
    finally:
        vh.close_viewer(view)


def test_a_cell_changed_by_hand_is_a_persons_choice(tmp_path, monkeypatch):
    """An image unchecked in the outliers dialog is excluded by a person: stamped manual, so
    every later solve leaves it out."""
    import viewer_harness as vh
    from PyQt6.QtCore import Qt
    from backend.services.calibration.calibration_entries import excluded_by_person
    from common.provenance import ORIGIN_MANUAL

    view = _viewer_with_errors(tmp_path, monkeypatch)
    try:
        view._open_calibration_outlier_dialog()
        dialog = view._outlier_dialog
        row_of = {dialog.table.item(row, 1).text(): row for row in range(dialog.table.rowCount())}
        dialog.table.item(row_of["v11"], 7).setCheckState(Qt.CheckState.Unchecked)
        dialog.done(0)

        entry = view.state.cache_data["calibration"]["v11"]
        assert entry["provenance"]["outlier"]["stereo"]["origin"] == ORIGIN_MANUAL
        assert excluded_by_person(entry, "stereo")
        assert view.state.calibration_outliers_extrinsic == {"v11"}
    finally:
        vh.close_viewer(view)
