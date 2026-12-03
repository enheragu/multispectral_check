"""Attribute propagation between consecutive frames.

Propagates class attributes (role, age, state, etc.) between an image and its
previous and next images in the browsing order, in both directions, by
matching annotations spatially.

Matching strategy (two-step):
  1. Direct IoU — if the bbox of a donor annotation overlaps the target
     annotation enough (>= _IOU_THRESHOLD) and they share the same class,
     the attributes are considered transferable.
  2. Sparse Lucas-Kanade optical flow — when IoU is too low to be conclusive,
     a 3×3 grid of points inside the donor bbox is tracked to the target frame
     to estimate the displacement. The predicted new bbox position is then
     compared with the target annotation via IoU.

Rules (a person's value is never changed):
  - Donors are reviewed or manual annotations, and only the values a person
    confirmed count (keys not in the donor's ``suggested_attrs``).
  - Only the class-specific attributes of the schema propagate; universal ones
    (occlusion, truncation) are frame-specific.
  - Only keys absent from the target are filled; they are added to the
    target's ``suggested_attrs`` so the editor can highlight them.
  - When the target's confirmed value contradicts the donor's, the donor value
    is recorded in the target's ``attr_conflicts`` instead, once: a key that
    already holds a conflict (still open, or reviewed by a person) is left as it
    is, so frames that keep disagreeing are not rewritten on every navigation.
    A reviewed conflict is dropped only when the person changes that value.
  - Pending detector suggestions are not labels (LabelService.annotations never
    lists them), so they are neither donors nor targets.
  - Neighbours from another dataset of a collection are skipped.
"""
from __future__ import annotations

from typing import Any, Dict, NamedTuple, Optional, Sequence, Tuple

import cv2
import numpy as np

from common.log_utils import log_debug, log_info

from .bbox_transform import bbox_iou, bbox_to_xyxy
from .label_service import LabelService
from .label_types import Annotation

# ── Tuneable constants ────────────────────────────────────────────────────────

_IOU_THRESHOLD = 0.25        # direct IoU match
_LK_IOU_THRESHOLD = 0.20     # IoU match after LK-flow prediction
_LK_MAX_LEVEL = 3            # pyramid levels; level N handles ~winSize*2^N px displacement

# Minimum number of successfully tracked LK points to trust the result
_LK_MIN_TRACKED = 3


class PropagationResult(NamedTuple):
    """Annotations changed by one propagation, per image base."""
    filled: Dict[str, int]     # annotations that received suggested values
    conflicts: Dict[str, int]  # annotations with a newly flagged contradiction


# Per target image: (fills, conflicts) keyed by annotation id, as fill_attributes takes them
_Plan = Tuple[Dict[int, Dict[str, Any]], Dict[int, Dict[str, Dict[str, Any]]]]


# ── Internal helpers ──────────────────────────────────────────────────────────

def _confirmed_class_attrs(service: LabelService, ann: Annotation) -> Dict[str, Any]:
    """Class-specific schema attributes of *ann* whose value a person set or confirmed."""
    cls_def = service.config.classes.get(ann.class_id) if service.config else None
    if cls_def is None:
        return {}
    return {
        key: ann.attributes[key] for key in cls_def.attributes
        if ann.attributes.get(key) is not None and key not in ann.suggested_attrs
    }


def _sample_bbox_points(
    bbox: Tuple[float, float, float, float],
    img_w: int,
    img_h: int,
) -> np.ndarray:
    """Return a 3×3 grid of pixel coordinates inside *bbox* (normalized cx,cy,w,h)."""
    x0, y0, x1, y1 = bbox_to_xyxy(bbox)
    xs = np.linspace(x0 * img_w, x1 * img_w, 3)
    ys = np.linspace(y0 * img_h, y1 * img_h, 3)
    pts = np.array(
        [[x, y] for y in ys for x in xs], dtype=np.float32
    ).reshape(-1, 1, 2)
    return pts


def _predict_bbox_via_lk(
    source_bbox: Tuple[float, float, float, float],
    source_gray: np.ndarray,
    target_gray: np.ndarray,
) -> Optional[Tuple[float, float, float, float]]:
    """Predict where *source_bbox* moved in *target_gray* using sparse LK flow.

    Returns the predicted bbox in normalised (cx, cy, w, h) coords, or None if
    tracking fails (too few good points).
    """
    h, w = source_gray.shape[:2]
    pts = _sample_bbox_points(source_bbox, w, h)

    lk_params = dict(
        winSize=(21, 21),
        maxLevel=_LK_MAX_LEVEL,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )
    new_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        source_gray, target_gray, pts, None, **lk_params
    )

    if new_pts is None or status is None:
        return None

    mask = status.squeeze() == 1
    good_old = pts[mask]
    good_new = new_pts[mask]

    if len(good_old) < _LK_MIN_TRACKED:
        return None

    dx = float(np.median(good_new[:, 0, 0] - good_old[:, 0, 0])) / w
    dy = float(np.median(good_new[:, 0, 1] - good_old[:, 0, 1])) / h

    cx, cy, bw, bh = source_bbox
    return (cx + dx, cy + dy, bw, bh)


def _plan_pair(
    service: LabelService,
    donor_base: str,
    target_base: str,
    channel: str,
    plan: _Plan,
) -> None:
    """Add to *plan* what the annotations of *donor_base* give those of *target_base*.

    A key already planned for a target annotation (by an earlier donor frame) is
    left as planned.
    """
    donors = [
        (ann, values) for ann in service.annotations(donor_base, channel)
        if (values := _confirmed_class_attrs(service, ann))
    ]
    if not donors:
        return
    fills, conflicts = plan
    donor_gray: Optional[np.ndarray] = None
    target_gray: Optional[np.ndarray] = None
    lk_attempted = False  # read the images lazily, at most once per pair

    for target_ann in service.annotations(target_base, channel):
        candidates = [(ann, values) for ann, values in donors if ann.class_id == target_ann.class_id]
        if not candidates:
            continue

        # ── Step 1: direct IoU match ──────────────────────────────────────
        best_iou, best = max(
            ((bbox_iou(ann.bbox, target_ann.bbox), (ann, values)) for ann, values in candidates),
            key=lambda item: item[0],
        )
        if best_iou < _IOU_THRESHOLD:
            # ── Step 2: sparse optical flow ───────────────────────────────
            best = None
            if not lk_attempted:
                lk_attempted = True
                donor_gray = service.read_image(donor_base, channel, gray=True)
                target_gray = service.read_image(target_base, channel, gray=True)
            if donor_gray is not None and target_gray is not None:
                best_lk_iou = 0.0
                for ann, values in candidates:
                    predicted = _predict_bbox_via_lk(ann.bbox, donor_gray, target_gray)
                    if predicted is None:
                        continue
                    iou = bbox_iou(predicted, target_ann.bbox)
                    if iou > best_lk_iou:
                        best_lk_iou, best = iou, (ann, values)
                if best_lk_iou < _LK_IOU_THRESHOLD:
                    best = None
                else:
                    log_debug(
                        f"LK match ({best_lk_iou:.2f}) {donor_base} → {target_base} "
                        f"ann_id={target_ann.annotation_id}",
                        "PROPAGATOR",
                    )
        if best is None:
            continue

        _, donor_values = best
        target_confirmed = _confirmed_class_attrs(service, target_ann)
        ann_fills = fills.setdefault(target_ann.annotation_id, {})
        ann_conflicts = conflicts.setdefault(target_ann.annotation_id, {})
        for key, value in donor_values.items():
            if target_ann.attributes.get(key) is None:
                ann_fills.setdefault(key, value)
            elif (key in target_confirmed and target_confirmed[key] != value
                  and key not in target_ann.attr_conflicts):
                ann_conflicts.setdefault(key, {"value": value, "from": donor_base})


# ── Public API ────────────────────────────────────────────────────────────────

def propagate_to_neighbours(
    service: LabelService,
    base: str,
    channel: str,
    ordered_bases: Sequence[str],
) -> PropagationResult:
    """Exchange class attributes between *base* and its previous and next images.

    The neighbours are the images before and after *base* in *ordered_bases*
    (the browsing order) that belong to the same dataset; in a collection, a
    neighbour from another child dataset is skipped. Attributes go from each
    neighbour to *base* and from *base* to each neighbour, following the rules
    of this module. Each changed image is written once (LabelService.fill_attributes).

    Returns:
        Per image base, how many annotations were filled and how many got a
        contradiction flagged (images without changes are left out).
    """
    result = PropagationResult({}, {})
    if base not in ordered_bases:
        return result
    idx = ordered_bases.index(base)
    dataset = service.dataset_key(base)
    neighbours = [
        ordered_bases[i] for i in (idx - 1, idx + 1)
        if 0 <= i < len(ordered_bases) and service.dataset_key(ordered_bases[i]) == dataset
    ]
    if not neighbours:
        return result

    plans: Dict[str, _Plan] = {}
    for neighbour in neighbours:
        _plan_pair(service, neighbour, base, channel, plans.setdefault(base, ({}, {})))
        _plan_pair(service, base, neighbour, channel, plans.setdefault(neighbour, ({}, {})))

    for target_base, (fills, conflicts) in plans.items():
        fills = {ann_id: keys for ann_id, keys in fills.items() if keys}
        conflicts = {ann_id: keys for ann_id, keys in conflicts.items() if keys}
        if not fills and not conflicts:
            continue
        service.fill_attributes(target_base, channel, fills, conflicts)
        if fills:
            result.filled[target_base] = len(fills)
        if conflicts:
            result.conflicts[target_base] = len(conflicts)
        log_info(
            f"Attribute propagation into {target_base} ({channel}): "
            f"{len(fills)} annotation(s) filled, {len(conflicts)} contradiction(s) flagged",
            "PROPAGATOR",
        )
    return result
