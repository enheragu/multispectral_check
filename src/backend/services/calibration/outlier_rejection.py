"""Robust outlier-rejection threshold shared by the intrinsic and extrinsic solves.

Both solves iteratively drop views/pairs whose reprojection error is a robust
(median + k*1.4826*MAD) outlier, bounded by an absolute floor and ceiling. The
ceiling is applied BEFORE the robust stats so gross outliers don't inflate
median/MAD and loosen the band.
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np


def compute_reject_threshold(
    errors: Iterable[float],
    *,
    k_mad: float,
    floor_px: float,
    ceiling_px: float,
) -> Optional[float]:
    """Reprojection-error cutoff for one rejection round.

    Values with error <= the returned threshold are kept. Returns None if there
    are no finite errors (caller should stop the descent).
    """
    finite = [float(e) for e in errors if np.isfinite(e)]
    if not finite:
        return None
    plausible = [e for e in finite if e <= ceiling_px] or finite
    med = float(np.median(plausible))
    mad = float(np.median([abs(e - med) for e in plausible]))
    return min(max(med + k_mad * 1.4826 * mad, floor_px), ceiling_px)


def unreliable_reason(rms_px: Optional[float], *, ceiling_px: float, kept: int, unit: str) -> Optional[str]:
    """Why a solve result should be flagged as unreliable, or None if it is fine.

    The rejection loop drops views/pairs above the ceiling, but it never goes below a minimum
    number of them. When too few are under the ceiling, it cannot act and keeps them all, so the
    final RMS stays above the ceiling. The result is still saved (it may be better than nothing),
    but it is flagged so the report and the GUI can warn about it. `unit` is "views" or "pairs".
    An RMS that is missing or not a finite number is never fine (the solvers do not save such a
    result at all).
    """
    if rms_px is None or not np.isfinite(rms_px):
        return f"RMS error {rms_px} is not a finite number ({kept} {unit} kept)."
    if rms_px <= ceiling_px:
        return None
    return (
        f"RMS error {rms_px:.2f} px is above the {ceiling_px:g} px ceiling: too few {unit} were "
        f"accurate enough to reject the rest ({kept} {unit} kept). Add or recapture calibration images."
    )
