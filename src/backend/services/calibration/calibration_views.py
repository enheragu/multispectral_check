"""Which chessboard views a calibration takes: the one rule for both solves and the GUI's counts.

A view is one channel's chessboard corners of one image, as the corner files store them:
fractions of the image width and height, with the size of that image. A solve admits a view
when (admit_views, admit_pairs):

- its image size is known (a corner file written before sizes were stored has none: detect
  the chessboard again);
- it has the pattern's number of corners;
- every corner coordinate is a finite number;
- its image size is the calibration's. For an intrinsic solve that is the size most of the
  channel's views have (on a tie, the larger image): one view of another size never decides
  it. For the stereo solve it is the size each channel's intrinsics were solved for, as they
  stay fixed and hold only for images of that size.

A solve needs MIN_VIEWS admitted views per channel (pairs for the stereo solve); with fewer it
solves and saves nothing. The views left out are counted per reason (LEFT_OUT_*), logged and
reported with the solve (describe_left_out). The GUI counts and collects the views of the open
dataset with the same rule (intrinsic_views, stereo_pairs), so what it offers is what the solve
takes; the cap on the view count picks among admitted views only (select_views, select_pairs).

A calibration applies only to images of the size it was solved for (calibration_size_mismatch):
the export and the viewer's undistortion (intrinsics_for_image) check it here.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import (TYPE_CHECKING, Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set,
                    Tuple)

import numpy as np

from backend.dataset_layout import CHANNEL_DIR_NAMES
from backend.services.calibration.calibration_entries import excluded_by_person
from backend.services.calibration.view_selection import ViewCandidate, select_calibration_views
from common.log_utils import log_warning

if TYPE_CHECKING:
    from backend.services.calibration.calibration_resolver import LoadedCalibration
    from backend.services.dataset_session import DatasetSession

Size = Tuple[int, int]  # (width, height)

# A solve needs at least this many admitted views per channel (pairs for the stereo solve).
MIN_VIEWS = 3

# Why a view was left out, in the order they are checked.
LEFT_OUT_NO_SIZE = "no_image_size"
LEFT_OUT_CORNER_COUNT = "corner_count"
LEFT_OUT_NON_FINITE = "non_finite"
LEFT_OUT_IMAGE_SIZE = "image_size"
LEFT_OUT_REASONS = (LEFT_OUT_NO_SIZE, LEFT_OUT_CORNER_COUNT, LEFT_OUT_NON_FINITE, LEFT_OUT_IMAGE_SIZE)


@dataclass(frozen=True)
class CalibrationSample:
    """One channel's chessboard corners of one image, for the intrinsic solve.

    ``interpolated`` and ``in_both`` only steer the view cap (select_views): views with no
    interpolated corner come first, and a board found in both channels gets a small bonus.
    """

    base: str
    channel: str
    corners: Sequence[Sequence[float]]  # fractions of the image width and height
    image_size: Optional[Size]          # (width, height); None when the corner file has none
    interpolated: bool = False
    in_both: bool = False


@dataclass(frozen=True)
class CalibrationExtrinsicSample:
    """Both channels' chessboard corners of one image pair, for the stereo solve."""

    base: str
    lwir_corners: Sequence[Sequence[float]]
    visible_corners: Sequence[Sequence[float]]
    lwir_size: Optional[Size]
    visible_size: Optional[Size]
    interpolated: bool = False  # some corner of either channel was interpolated

    def corners(self, channel: str) -> Sequence[Sequence[float]]:
        return self.lwir_corners if channel == "lwir" else self.visible_corners

    def size(self, channel: str) -> Optional[Size]:
        return self.lwir_size if channel == "lwir" else self.visible_size


@dataclass(frozen=True)
class AdmittedViews:
    """The views (or pairs) a solve takes, the image size they share per channel, and how
    many were left out per reason (LEFT_OUT_*)."""

    views: List[Any]
    image_sizes: Dict[str, Size] = field(default_factory=dict)
    left_out: Dict[str, int] = field(default_factory=dict)

    @property
    def enough(self) -> bool:
        return len(self.views) >= MIN_VIEWS


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------

def _size(value: Any) -> Optional[Size]:
    """``value`` as a (width, height) of two positive integers, or None."""
    try:
        width, height = (int(v) for v in value)
    except (TypeError, ValueError):
        return None
    return (width, height) if width > 0 and height > 0 else None


def _view_problem(corners: Sequence[Sequence[float]], size: Optional[Size], expected: int) -> Optional[str]:
    """Why a view cannot be solved whatever the calibration's size (a LEFT_OUT_* reason), or None."""
    if _size(size) is None:
        return LEFT_OUT_NO_SIZE
    if len(corners) != expected:
        return LEFT_OUT_CORNER_COUNT
    try:
        points = np.asarray(corners, dtype=np.float64)
    except (TypeError, ValueError):
        return LEFT_OUT_NON_FINITE
    if points.shape != (expected, 2) or not np.isfinite(points).all():
        return LEFT_OUT_NON_FINITE
    return None


def _majority_size(sizes: Iterable[Size]) -> Optional[Size]:
    """The size most views have; on a tie the larger image (then the wider one)."""
    counts = Counter(sizes)
    if not counts:
        return None
    return max(counts, key=lambda size: (counts[size], size[0] * size[1], size))


def admit_views(
    views: Iterable[CalibrationSample],
    pattern_size: Tuple[int, int],
    image_size: Optional[Size] = None,
) -> AdmittedViews:
    """The views of ONE channel an intrinsic solve takes (see the module docstring).

    ``image_size`` fixes the size the views must have; None takes the size most of the
    otherwise valid views have. The admitted views keep their input order.
    """
    expected = int(pattern_size[0]) * int(pattern_size[1])
    left_out: Counter = Counter()
    valid: List[CalibrationSample] = []
    channel = None
    for view in views:
        channel = view.channel
        problem = _view_problem(view.corners, view.image_size, expected)
        if problem:
            left_out[problem] += 1
        else:
            valid.append(view)
    size = _size(image_size) if image_size is not None else _majority_size(_size(v.image_size) for v in valid)
    kept = [view for view in valid if _size(view.image_size) == size]
    if len(kept) < len(valid):
        left_out[LEFT_OUT_IMAGE_SIZE] += len(valid) - len(kept)
    sizes = {channel: size} if channel is not None and size is not None else {}
    return AdmittedViews(kept, sizes, dict(left_out))


def admit_pairs(
    pairs: Iterable[CalibrationExtrinsicSample],
    pattern_size: Tuple[int, int],
    image_sizes: Mapping[str, Optional[Size]],
) -> AdmittedViews:
    """The pairs the stereo solve takes: both views admitted (see the module docstring).

    ``image_sizes`` gives each channel's required size (the intrinsics' own); a channel
    without one takes the size most of the otherwise valid pairs have. A pair left out counts
    once, under the first problem found (channels in CHANNEL_DIR_NAMES order).
    """
    expected = int(pattern_size[0]) * int(pattern_size[1])
    left_out: Counter = Counter()
    valid: List[CalibrationExtrinsicSample] = []
    for pair in pairs:
        problem = next((p for p in (_view_problem(pair.corners(ch), pair.size(ch), expected)
                                    for ch in CHANNEL_DIR_NAMES) if p), None)
        if problem:
            left_out[problem] += 1
        else:
            valid.append(pair)
    sizes: Dict[str, Size] = {}
    for channel in CHANNEL_DIR_NAMES:
        required = image_sizes.get(channel)
        size = _size(required) if required is not None else _majority_size(_size(p.size(channel)) for p in valid)
        if size is not None:
            sizes[channel] = size
    kept = [pair for pair in valid
            if all(_size(pair.size(channel)) == sizes.get(channel) for channel in CHANNEL_DIR_NAMES)]
    if len(kept) < len(valid):
        left_out[LEFT_OUT_IMAGE_SIZE] += len(valid) - len(kept)
    return AdmittedViews(kept, sizes, dict(left_out))


def merge_left_out(*counts: Optional[Mapping[str, int]]) -> Dict[str, int]:
    """The sum of several left-out counts (LEFT_OUT_* -> number)."""
    total: Counter = Counter()
    for count in counts:
        total.update(count or {})
    return {reason: total[reason] for reason in LEFT_OUT_REASONS if total[reason]}


def describe_left_out(
    left_out: Mapping[str, int],
    *,
    pattern_size: Tuple[int, int],
    image_size: Optional[Size] = None,
    noun: str = "view",
) -> str:
    """``left_out`` in words ('' when nothing was left out), for the log and the solve's message.

    ``image_size`` is the size the admitted views share (named for LEFT_OUT_IMAGE_SIZE);
    ``noun`` is "view" or "pair".
    """
    phrases = {
        LEFT_OUT_NO_SIZE: "without a known image size (detect the chessboard again)",
        LEFT_OUT_CORNER_COUNT: f"with another number of corners than the {pattern_size[0]}x{pattern_size[1]} pattern",
        LEFT_OUT_NON_FINITE: "with corner values that are not finite numbers",
        LEFT_OUT_IMAGE_SIZE: (f"of another image size than {image_size[0]}x{image_size[1]}" if image_size
                              else "of another image size than the calibration's"),
    }
    parts = [f"{left_out[reason]} {phrases[reason]}" for reason in LEFT_OUT_REASONS if left_out.get(reason)]
    if not parts:
        return ""
    total = sum(left_out.get(reason, 0) for reason in LEFT_OUT_REASONS)
    return f"{total} {noun}(s) left out: {', '.join(parts)}"


def shortfall(admitted: AdmittedViews, *, pattern_size: Tuple[int, int], image_size: Optional[Size] = None,
              noun: str = "view", left_out: Optional[Mapping[str, int]] = None) -> str:
    """Why ``admitted`` is not enough to solve: how many are usable and what was left out."""
    text = f"only {len(admitted.views)} usable {noun}(s), {MIN_VIEWS} needed"
    detail = describe_left_out(merge_left_out(admitted.left_out, left_out), pattern_size=pattern_size,
                               image_size=image_size, noun=noun)
    return f"{text} ({detail})" if detail else text


# ---------------------------------------------------------------------------
# The views of the open dataset (GUI)
# ---------------------------------------------------------------------------

def _size_of(sizes: Any, channel: str) -> Optional[Size]:
    return _size(sizes.get(channel)) if isinstance(sizes, Mapping) else None


def intrinsic_views(session: "DatasetSession", pattern_size: Tuple[int, int]) -> Dict[str, AdmittedViews]:
    """The views of each channel of the open dataset that an intrinsic solve takes.

    A view is a calibration candidate's corners in that channel, unless a person excluded it
    (an automatic outlier flag is re-evaluated by every solve, so its view is offered again);
    admit_views decides the rest. Loads the corner files it needs.
    """
    calibration = session.state.cache_data["calibration"]
    per_channel: Dict[str, List[CalibrationSample]] = {channel: [] for channel in CHANNEL_DIR_NAMES}
    for base in session.get_all_bases():
        entry = calibration.get(base)
        if not isinstance(entry, dict):
            continue
        corners = session.get_corners(base) or {}
        results = entry.get("results") or {}
        in_both = results.get("lwir") is True and results.get("visible") is True
        for channel in CHANNEL_DIR_NAMES:
            points = corners.get(channel)
            if not points or excluded_by_person(entry, channel):
                continue
            per_channel[channel].append(CalibrationSample(
                base=base, channel=channel, corners=points,
                image_size=_size_of(corners.get("image_size"), channel),
                interpolated=corners.get(f"{channel}_meta") is not None, in_both=in_both))
    return {channel: admit_views(views, pattern_size) for channel, views in per_channel.items()}


def stereo_pairs(session: "DatasetSession", pattern_size: Tuple[int, int]) -> AdmittedViews:
    """The pairs of the open dataset that the stereo solve takes, on the intrinsics in use.

    A pair is a calibration candidate with corners in both channels, unless a person excluded
    it from the stereo solve; admit_pairs decides the rest, with each channel's size fixed to
    the one its intrinsics were solved for.
    """
    calibration = session.state.cache_data["calibration"]
    loaded = session.loaded_calibration
    image_sizes = dict(loaded.image_size) if loaded is not None else {}
    pairs: List[CalibrationExtrinsicSample] = []
    for base in session.get_all_bases():
        entry = calibration.get(base)
        if not isinstance(entry, dict) or excluded_by_person(entry, "stereo"):
            continue
        corners = session.get_corners(base) or {}
        lwir, visible = corners.get("lwir"), corners.get("visible")
        if not lwir or not visible:
            continue
        sizes = corners.get("image_size")
        pairs.append(CalibrationExtrinsicSample(
            base=base, lwir_corners=lwir, visible_corners=visible,
            lwir_size=_size_of(sizes, "lwir"), visible_size=_size_of(sizes, "visible"),
            interpolated=corners.get("lwir_meta") is not None or corners.get("visible_meta") is not None))
    return admit_pairs(pairs, pattern_size, image_sizes)


def select_views(views: Sequence[CalibrationSample], max_views: Optional[int],
                 pattern_size: Tuple[int, int]) -> List[CalibrationSample]:
    """At most ``max_views`` of one channel's admitted views (view_selection's priority); all
    of them when ``max_views`` is None or not positive."""
    if not max_views or max_views <= 0 or len(views) <= max_views:
        return list(views)
    candidates = [ViewCandidate(key=index, corners=view.corners, image_size=view.image_size or (1, 1),
                                is_direct=not view.interpolated, in_both=view.in_both)
                  for index, view in enumerate(views)]
    return [views[c.key] for c in select_calibration_views(candidates, max_views, pattern_size=pattern_size)]  # type: ignore[index]


def select_pairs(pairs: Sequence[CalibrationExtrinsicSample], max_views: Optional[int],
                 pattern_size: Tuple[int, int]) -> List[CalibrationExtrinsicSample]:
    """At most ``max_views`` of the admitted pairs, picked on their LWIR view as select_views does."""
    if not max_views or max_views <= 0 or len(pairs) <= max_views:
        return list(pairs)
    candidates = [ViewCandidate(key=index, corners=pair.lwir_corners, image_size=pair.lwir_size or (1, 1),
                                is_direct=not pair.interpolated, in_both=True)
                  for index, pair in enumerate(pairs)]
    return [pairs[c.key] for c in select_calibration_views(candidates, max_views, pattern_size=pattern_size)]  # type: ignore[index]


# ---------------------------------------------------------------------------
# The images a calibration applies to
# ---------------------------------------------------------------------------

def calibration_size_mismatch(
    calib: "LoadedCalibration",
    channel: str,
    native_size: Size,
) -> Optional[str]:
    """Why an image of ``native_size`` (w, h) cannot take the calibration of ``channel``, or None.

    The calibration applies only to images of the size it was solved for; a channel the
    calibration does not cover gives None.
    """
    calibrated = calib.image_size.get(channel)
    if calibrated is None or tuple(native_size) == tuple(calibrated):
        return None
    return (f"{channel} images are {native_size[0]}x{native_size[1]} but the calibration "
            f"was solved for {calibrated[0]}x{calibrated[1]}")


_MISMATCH_LOGGED: Set[Tuple[str, Size, Size]] = set()


def intrinsics_for_image(
    calib: Optional["LoadedCalibration"],
    channel: str,
    image_size: Optional[Size],
) -> Optional[Dict[str, Any]]:
    """The intrinsic section of ``channel`` to undistort an image of ``image_size`` with.

    None without one, or when the calibration was solved for images of another size
    (calibration_size_mismatch, logged once per sizes): such an image is shown as it is.
    """
    if calib is None:
        return None
    section = calib.matrices.get(channel)
    if not section or image_size is None:
        return section or None
    mismatch = calibration_size_mismatch(calib, channel, image_size)
    if mismatch is None:
        return section
    key = (channel, tuple(image_size), tuple(calib.image_size[channel]))
    if key not in _MISMATCH_LOGGED:
        _MISMATCH_LOGGED.add(key)  # type: ignore[arg-type]
        log_warning(f"Not undistorted: {mismatch}", "CALIB")
    return None
