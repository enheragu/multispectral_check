"""The one rule for what is a calibration outlier, shared by the solves and the outliers dialog.

Both solves iteratively drop views/pairs whose reprojection error is a robust
(median + k*1.4826*MAD) outlier, bounded by an absolute floor and ceiling. The
ceiling is applied BEFORE the robust stats so gross outliers don't inflate
median/MAD and loosen the band. Each round is reject_round, with the rule of its
solve (intrinsic_rule or stereo_rule, from config.py). The outliers dialog, the
overlays and the outliers log mark the saved errors above the threshold of the same
round, on the errors of the images the dialog shows (channel_thresholds).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Optional, Set, Tuple, TypeVar

import numpy as np

from backend.services.calibration.calibration_entries import OUTLIER_CHANNELS
from config import get_config

K = TypeVar("K")


@dataclass(frozen=True)
class RejectRule:
    """The outlier rule of one solve (config.py ``intrinsic_reject_*`` or ``extrinsic_reject_*``)."""

    k_mad: float
    floor_px: float
    ceiling_px: float
    min_kept: int   # a round never leaves fewer views or pairs than this
    max_iters: int  # solves per run, so at most max_iters - 1 rejection rounds
    unit: str       # "views" or "pairs", for the messages


def intrinsic_rule() -> RejectRule:
    """The rule of the intrinsic solve (per-view errors of one camera)."""
    config = get_config()
    return RejectRule(config.intrinsic_reject_k_mad, config.intrinsic_reject_floor_px,
                      config.intrinsic_reject_ceiling_px, config.intrinsic_reject_min_views,
                      config.intrinsic_reject_max_iters, "views")


def stereo_rule() -> RejectRule:
    """The rule of the stereo solve (per-pair errors)."""
    config = get_config()
    return RejectRule(config.extrinsic_reject_k_mad, config.extrinsic_reject_floor_px,
                      config.extrinsic_reject_ceiling_px, config.extrinsic_reject_min_pairs,
                      config.extrinsic_reject_max_iters, "pairs")


def rule_for(channel: str) -> RejectRule:
    """The rule for the outlier flags of ``channel``: the stereo rule for "stereo", else the intrinsic one."""
    return stereo_rule() if channel == "stereo" else intrinsic_rule()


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


def reject_round(errors: Mapping[K, float], rule: RejectRule) -> Tuple[Optional[float], Set[K]]:
    """One rejection round on ``errors`` ({view or pair: error in px}): its threshold and what it drops.

    A view or pair is dropped when its error is not at most the threshold (a non-finite error
    too). Nothing is dropped when that would leave fewer than ``rule.min_kept``. With no
    finite error the threshold is None and nothing is dropped.
    """
    threshold = compute_reject_threshold(errors.values(), k_mad=rule.k_mad, floor_px=rule.floor_px,
                                         ceiling_px=rule.ceiling_px)
    if threshold is None:
        return None, set()
    dropped = {key for key, error in errors.items() if not error <= threshold}
    if len(errors) - len(dropped) < rule.min_kept:
        return threshold, set()
    return threshold, dropped



def row_errors(rows: Iterable[Mapping[str, Any]]) -> Dict[str, Dict[str, float]]:
    """The errors of the outliers dialog's rows (DatasetSession.build_outlier_rows), per channel:
    {"lwir" | "visible" | "stereo": {base: px}}, every channel present."""
    errors: Dict[str, Dict[str, float]] = {channel: {} for channel in OUTLIER_CHANNELS}
    for row in rows:
        for channel in OUTLIER_CHANNELS:
            value = row.get(channel)
            if isinstance(value, (int, float)):
                errors[channel][str(row.get("base", ""))] = float(value)
    return errors


def channel_thresholds(errors: Mapping[str, Mapping[Any, float]]) -> Dict[str, float]:
    """The threshold of one round of each channel's solve (reject_round) on its errors; 0.0 for
    a channel without a finite one. The dialog's red cells, the overlays and the outliers log
    mark the errors above it, on the errors of the same rows (row_errors)."""
    return {channel: reject_round(values, rule_for(channel))[0] or 0.0 for channel, values in errors.items()}


def unreliable_reason(rms_px: Optional[float], rule: RejectRule, *, kept: int) -> Optional[str]:
    """Why a solve result should be flagged as unreliable, or None if it is fine.

    The result is still saved (it may be better than nothing), but it is flagged so the report,
    the statistics and the GUI can warn about it. Two cases:
    - Fewer than ``rule.min_kept`` views or pairs were solved: the rejection cannot act on so
      few, so a bad one may remain in the solution.
    - The final RMS is above the ceiling. The rejection loop never goes below the minimum, so
      when too few are under the ceiling it keeps them all.
    An RMS that is missing or not a finite number is never fine (the solvers do not save such a
    result at all).
    """
    unit = rule.unit
    if rms_px is None or not np.isfinite(rms_px):
        return f"RMS error {rms_px} is not a finite number ({kept} {unit} kept)."
    if kept < rule.min_kept:
        reason = (f"Few {unit}: it was solved with {kept} {unit}, and rejecting outliers needs at least "
                  f"{rule.min_kept}, so a bad one may remain.")
        if rms_px > rule.ceiling_px:
            reason += f" Its RMS error {rms_px:.2f} px is above the {rule.ceiling_px:g} px ceiling."
    elif rms_px > rule.ceiling_px:
        reason = (f"RMS error {rms_px:.2f} px is above the {rule.ceiling_px:g} px ceiling: too few {unit} were "
                  f"accurate enough to reject the rest ({kept} {unit} kept).")
    else:
        return None
    return f"{reason} Add or recapture calibration images."
