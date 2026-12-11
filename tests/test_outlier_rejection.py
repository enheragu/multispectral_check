"""Tests for the shared calibration outlier-rejection threshold (0.11.0 ceiling logic)."""
import numpy as np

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


def test_unreliable_only_when_final_error_is_above_the_ceiling_or_not_a_number():
    from backend.services.calibration.outlier_rejection import unreliable_reason

    assert unreliable_reason(0.8, ceiling_px=7.0, kept=34, unit="pairs") is None
    assert unreliable_reason(7.0, ceiling_px=7.0, kept=34, unit="pairs") is None
    for rms in (None, float("nan"), float("inf")):
        assert "not a finite number" in unreliable_reason(rms, ceiling_px=7.0, kept=0, unit="pairs")
    reason = unreliable_reason(52.6, ceiling_px=7.0, kept=61, unit="pairs")
    assert reason is not None and "52.60 px" in reason and "61 pairs kept" in reason
