"""Tests for priority view selection used to cap intrinsic calibration views.

Validates the three behaviours requested:
  - fully-direct views are preferred over interpolated ones,
  - coverage spread (FPS does NOT pick many near-identical poses when diverse
    views exist),
  - the cap is respected, and selection is deterministic.
"""
from __future__ import annotations

from typing import List, Tuple

import pytest

from backend.services.calibration.view_selection import (
    ViewCandidate,
    select_calibration_views,
)

PATTERN = (4, 3)  # cols, rows -> 12 corners


def _grid_corners(
    cx: float, cy: float, size: float, pattern: Tuple[int, int] = PATTERN
) -> List[List[float]]:
    """Build a regular cols*rows grid of normalized corners centred at (cx, cy).

    ``size`` is the half-extent of the board in normalized units.
    """
    cols, rows = pattern
    corners: List[List[float]] = []
    # Match the row-major order used by the solver's mgrid[0:cols,0:rows].T grid,
    # i.e. iterate columns outer, rows inner is what cv2 produces; here we emit in
    # the order the quad picker expects: index 0 = top-left, cols-1 = top-right,
    # -1 = bottom-right, -cols = bottom-left.
    for r in range(rows):
        for c in range(cols):
            fx = cx + (c / (cols - 1) - 0.5) * 2 * size
            fy = cy + (r / (rows - 1) - 0.5) * 2 * size
            corners.append([fx, fy])
    return corners


def _make(key, cx, cy, size=0.1, is_direct=True, in_both=False) -> ViewCandidate:
    return ViewCandidate(
        key=key,
        corners=_grid_corners(cx, cy, size),
        image_size=(1600, 1200),
        is_direct=is_direct,
        in_both=in_both,
    )


def test_returns_all_when_under_cap():
    cands = [_make(i, 0.3 + 0.01 * i, 0.5) for i in range(5)]
    out = select_calibration_views(cands, max_views=10, pattern_size=PATTERN)
    assert {c.key for c in out} == {c.key for c in cands}


def test_cap_is_respected():
    cands = [_make(i, 0.2 + 0.001 * i, 0.5) for i in range(200)]
    out = select_calibration_views(cands, max_views=50, pattern_size=PATTERN)
    assert len(out) == 50
    # All returned items are genuine input candidates (same representation).
    keys = {c.key for c in cands}
    assert all(c.key in keys for c in out)


def test_direct_preferred_over_interpolated():
    """With enough direct views to fill the cap, no interpolated view is kept."""
    direct = [_make(("d", i), 0.2 + 0.05 * (i % 10), 0.2 + 0.05 * (i // 10), is_direct=True)
              for i in range(40)]
    interp = [_make(("i", i), 0.3 + 0.05 * (i % 10), 0.3 + 0.05 * (i // 10), is_direct=False)
              for i in range(40)]
    out = select_calibration_views(direct + interp, max_views=20, pattern_size=PATTERN)
    assert len(out) == 20
    assert all(c.is_direct for c in out), "interpolated views must not be picked when direct suffice"


def test_interpolated_used_only_to_top_up():
    """If direct views are fewer than the cap, interpolated top up the rest."""
    direct = [_make(("d", i), 0.2 + 0.05 * i, 0.4, is_direct=True) for i in range(8)]
    interp = [_make(("i", i), 0.5 + 0.03 * i, 0.6, is_direct=False) for i in range(40)]
    out = select_calibration_views(direct + interp, max_views=20, pattern_size=PATTERN)
    assert len(out) == 20
    # All 8 direct kept, remaining 12 from interpolated.
    direct_keys = {("d", i) for i in range(8)}
    out_keys = {c.key for c in out}
    assert direct_keys.issubset(out_keys)
    assert sum(1 for c in out if not c.is_direct) == 12


def test_coverage_spread_not_clustered():
    """FPS must spread picks, not collapse onto a dense cluster of near-duplicates.

    Build many near-identical views in one tiny region plus a few well-separated
    distinct views. The selection should grab the distinct ones rather than fill
    up with clones.
    """
    # 100 near-identical clustered views around (0.30, 0.30)
    cluster = [_make(("c", i), 0.30 + 1e-4 * i, 0.30 + 1e-4 * i, size=0.08) for i in range(100)]
    # 6 distinct, well-separated views: different positions AND different sizes
    distinct_specs = [
        (0.15, 0.15, 0.05),
        (0.85, 0.15, 0.18),
        (0.15, 0.85, 0.12),
        (0.85, 0.85, 0.06),
        (0.50, 0.50, 0.20),
        (0.50, 0.10, 0.04),
    ]
    distinct = [_make(("x", j), cx, cy, size=s) for j, (cx, cy, s) in enumerate(distinct_specs)]

    out = select_calibration_views(cluster + distinct, max_views=10, pattern_size=PATTERN)
    out_keys = {c.key for c in out}

    # Every distinct/spread view should be selected (they are the farthest points).
    for j in range(len(distinct_specs)):
        assert ("x", j) in out_keys, f"spread view {j} should be selected by FPS"
    # And we must NOT have filled all 10 slots with clones of the same cluster.
    cluster_picked = sum(1 for c in out if isinstance(c.key, tuple) and c.key[0] == "c")
    assert cluster_picked <= 4


def test_deterministic():
    cands = [_make(i, 0.2 + 0.03 * (i % 12), 0.2 + 0.03 * (i // 12)) for i in range(60)]
    a = select_calibration_views(cands, max_views=25, pattern_size=PATTERN)
    b = select_calibration_views(cands, max_views=25, pattern_size=PATTERN)
    assert [c.key for c in a] == [c.key for c in b]


def test_in_both_bonus_breaks_ties():
    """Among otherwise-equivalent candidates the in_both ones are preferred."""
    # Two identical-position groups; one flagged in_both, one not. With a tight cap
    # and identical geometry the bonus should favour in_both views.
    plain = [_make(("p", i), 0.5, 0.5, in_both=False) for i in range(10)]
    both = [_make(("b", i), 0.5, 0.5, in_both=True) for i in range(10)]
    out = select_calibration_views(plain + both, max_views=5, pattern_size=PATTERN, both_bonus=1.0)
    picked_both = sum(1 for c in out if isinstance(c.key, tuple) and c.key[0] == "b")
    assert picked_both >= 3, "in_both views should win ties under a strong bonus"


def test_sharpness_tiebreak_optional_off_by_default():
    """sharpness_fn defaults to None and must not be invoked."""
    calls = {"n": 0}

    def sharp(_c):
        calls["n"] += 1
        return 1.0

    cands = [_make(i, 0.3 + 0.02 * i, 0.4) for i in range(30)]
    # Default off: function never passed -> never called.
    select_calibration_views(cands, max_views=10, pattern_size=PATTERN)
    assert calls["n"] == 0
    # When supplied it is allowed to be called (boundary candidates).
    select_calibration_views(cands, max_views=10, pattern_size=PATTERN, sharpness_fn=sharp)
    assert calls["n"] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
