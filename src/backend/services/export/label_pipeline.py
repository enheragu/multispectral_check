"""Label transformation pipeline for dataset export.

Each channel's bbox is mapped affinely from its native frame into the
shared cropped output (no projective warp), so labels stay coherent
with the cropped/resized images produced by ``transform_aligned_pair``
(the crop the viewer's Max overlap view shows, ``max_overlap_crop``).

Behavior:
- Every annotation of the label files is exported: they hold only boxes a person
  validated (detector suggestions live in ``labels/suggestions/`` and are never
  exported).
- Output is the **union** of both channels' annotations expressed in
  the exported channel's frame:
    * Annotations native to this channel pass through (subject to the
      undistortion and the affine crop / resize the image had).
    * Annotations from the other channel are projected via the
      channel projection (``export_projection``: the plane at the reference depth;
      into the undistorted frame when the image is undistorted) and then through the same affine crop, so they end up
      in the same coordinate system as the native ones. Only a calibration that relates
      the channels projects them (``maps_between_channels``); without one they are left
      out, as documented. With one, a label that cannot be brought onto the exported
      image (the other image's size is unknown, the extrinsic does not read, the mapping
      fails) is reported in ``lost``, never dropped silently.
- When both channels are exported aligned, both YAMLs end up carrying
  identical normalized coordinates because the cropped+resized frames
  share the same scene area at the same output size.

Exported label file (export_label_dict), the project's label format without the
app's internal bookkeeping:
- ``image_file``, ``channel`` and ``annotations``; no ``next_id`` (the next id the
  app would assign) and no file header (``app_version``, ``schema_version``,
  ``last_updated``: the export's own stamp is in ``.export_info.yaml``).
- Each annotation keeps ``class_id``, ``bbox``, ``source``, ``attributes``, ``id``
  and ``provenance`` (who created and modified it, and the suggestion it came from),
  so exported labels stay traceable. ``suggested_attrs`` and ``attr_conflicts`` (the
  review state of machine-filled attributes) are dropped. A label projected from the
  other channel has ``attributes.projected_from`` set to that channel.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Optional, Tuple

from backend.services.calibration.calibration_resolver import LoadedCalibration
from backend.services.calibration.channel_projection import maps_between_channels, other_channel, undistort_box
from backend.services.export.image_pipeline import TransformParams, export_projection
from backend.services.labels.bbox_transform import BBox, BoxMappingError
from backend.services.labels.label_types import Annotation, ImageLabels


def build_exported_labels(
    *,
    target_channel: str,
    target_image_file: str,
    target_image_size: Tuple[int, int],
    own_native_size: Optional[Tuple[int, int]],
    other_native_size: Optional[Tuple[int, int]],
    own_labels: Optional[ImageLabels],
    other_labels: Optional[ImageLabels],
    calib: Optional[LoadedCalibration],
    params: TransformParams,
    own_crop_in_native: Optional[Tuple[int, int, int, int]] = None,
    lost: Optional[List[str]] = None,
) -> ImageLabels:
    """Return the ImageLabels object to write for ``target_channel``.

    Args:
        target_channel: ``"lwir"`` or ``"visible"`` — channel being exported.
        target_image_file: Filename to record in the YAML.
        target_image_size: Size of the exported image (post crop+resize).
        own_native_size: This channel's native pixel size (matches
            normalized bboxes in ``own_labels``).
        other_native_size: Other channel's native pixel size (matches
            normalized bboxes in ``other_labels``).
        own_labels / other_labels: Source label sets.
        calib: Calibration applied (or None — no projection then).
        params: Transform parameters. With ``undistort`` the exported image
            is undistorted, and so are the boxes (own and projected) before
            the crop; it needs the channel's intrinsics (ValueError).
        own_crop_in_native: The (x, y, w, h) of this channel's native frame
            (undistorted with ``undistort``) the exported image keeps
            (``AlignedPair`` / ``TransformResult``); None: the whole frame.
            Boxes are clamped to it and re-normalized to it, which equals
            normalized coords in the resized output (resize is uniform).
        lost: When given, one line is appended for each label that cannot be
            brought onto the exported image (see the module docstring); a box
            that just falls outside the image is not lost.
    """
    out = ImageLabels(image_file=target_image_file, channel=target_channel)
    if own_native_size is None:
        return out
    crop = own_crop_in_native or (0, 0, own_native_size[0], own_native_size[1])
    lost = lost if lost is not None else []

    # ── own labels ────────────────────────────────────────────────────────
    for ann in own_labels.annotations if own_labels is not None else ():
        bbox: Optional[BBox] = tuple(ann.bbox)
        if params.undistort:
            try:
                bbox = undistort_box(calib, target_channel, bbox, own_native_size)
            except BoxMappingError as exc:
                lost.append(f"{target_channel} label {ann.class_id!r}: {exc}")
                continue
        new_bbox = _apply_affine_crop(bbox, own_native_size, crop) if bbox is not None else None
        if new_bbox is not None:
            out.add_annotation(_clone_annotation(ann, new_bbox))

    # ── projected labels from the other channel ──────────────────────────
    if other_labels is None or not other_labels.annotations or not maps_between_channels(calib):
        return out
    source = other_channel(target_channel)
    projection = export_projection(calib, params)
    problem = ("the extrinsic calibration cannot be read" if projection is None
               else f"the size of the {source} image is unknown" if other_native_size is None else None)
    for ann in other_labels.annotations:
        if problem is not None:
            lost.append(f"{source} label {ann.class_id!r} not projected: {problem}")
            continue
        try:
            projected = projection.project_box(source, ann.bbox, other_native_size, own_native_size,
                                               undistorted_target=params.undistort)
        except BoxMappingError as exc:
            lost.append(f"{source} label {ann.class_id!r} not projected: {exc}")
            continue
        new_bbox = _apply_affine_crop(projected, own_native_size, crop) if projected is not None else None
        if new_bbox is not None:
            out.add_annotation(_clone_annotation(ann, new_bbox, projected_from=source))
    return out


def _apply_affine_crop(
    bbox_norm: Tuple[float, float, float, float],
    native_size: Tuple[int, int],
    crop: Tuple[int, int, int, int],
) -> Optional[Tuple[float, float, float, float]]:
    """Re-normalize a normalized bbox into a cropped patch of ``native_size``.

    ``crop = (x, y, w, h)`` is the patch in native pixel coords. Returns
    ``None`` if the bbox falls entirely outside the patch.
    """
    nw, nh = native_size
    cx, cy, cw, ch = crop
    if cw <= 0 or ch <= 0:
        return None

    # Native pixel bounds of the bbox.
    px_xc = bbox_norm[0] * nw
    px_yc = bbox_norm[1] * nh
    px_w = bbox_norm[2] * nw
    px_h = bbox_norm[3] * nh
    left = px_xc - px_w / 2.0
    right = px_xc + px_w / 2.0
    top = px_yc - px_h / 2.0
    bottom = px_yc + px_h / 2.0

    # Clamp to crop bounds.
    left = max(left, float(cx))
    top = max(top, float(cy))
    right = min(right, float(cx + cw))
    bottom = min(bottom, float(cy + ch))
    new_w = right - left
    new_h = bottom - top
    if new_w <= 0 or new_h <= 0:
        return None

    # Re-normalize against the cropped patch (resize is uniform, so
    # normalized coords are preserved across the resize).
    new_xc = (left + right) / 2.0 - cx
    new_yc = (top + bottom) / 2.0 - cy
    return (new_xc / cw, new_yc / ch, new_w / cw, new_h / ch)


def _clone_annotation(
    ann: Annotation,
    new_bbox: Tuple[float, float, float, float],
    *,
    projected_from: Optional[str] = None,
) -> Annotation:
    """Return the exported copy of ``ann`` with the given bbox.

    Keeps the attributes and the provenance, drops the review bookkeeping of
    machine-filled attributes (``suggested_attrs``, ``attr_conflicts``) and the id
    (the exported file numbers its own). When the annotation was projected from
    another channel, a ``projected_from`` attribute is added so external consumers
    can distinguish native vs projected labels.
    """
    attributes = dict(ann.attributes)
    if projected_from is not None:
        attributes["projected_from"] = projected_from
    return dataclasses.replace(
        ann,
        bbox=tuple(new_bbox),
        attributes=attributes,
        annotation_id=None,
        suggested_attrs=[],
        attr_conflicts={},
    )


def export_label_dict(labels: ImageLabels) -> Dict[str, Any]:
    """YAML content of an exported label file (the keys the module docstring lists)."""
    data = labels.to_dict()
    del data["next_id"]
    return data


__all__ = [
    "build_exported_labels",
    "export_label_dict",
]
