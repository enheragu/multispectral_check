"""Label Service - Orchestrates label operations for multispectral datasets.

This is the main entry point for labelling functionality, coordinating:
- LabelStorage: Persistence layer
- DetectionModel: Auto-detection
- BBox transforms: Cross-channel projection
- Source workflow: AUTO → REVIEWED → MANUAL

Follows DESIGN_PHILOSOPHY.md:
- Single source of truth (LabelStorage._cache)
- Pure backend (no Qt dependencies)
- Pluggable detection models
- Lazy loading of heavy dependencies

Usage:
    service = LabelService(dataset_path)
    service.load_config("config/labels_multispectral_dataset.yaml")

    # Auto-detect on visible channel
    annotations = service.auto_detect("image_001", "visible", image)

    # User reviews
    service.mark_reviewed("image_001", "visible", annotation_indices=[0, 1])

    # Save
    service.save_all()
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from common.log_utils import log_debug, log_info, log_warning
from config import get_config

from .label_types import (
    Annotation,
    AnnotationSource,
    ImageLabels,
    LabelConfig,
)
from .label_storage import LabelStorage
from .detection import (
    ClassMapper,
    DetectionModel,
    DetectionResult,
    detections_to_annotations,
    get_default_coco_mapper,
)


# =============================================================================
# Helpers
# =============================================================================

def _bbox_iou(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> float:
    """Intersection-over-Union for two normalised centre-format boxes.

    Each box is ``(cx, cy, w, h)`` with values in [0, 1].
    """
    ax1 = a[0] - a[2] / 2
    ay1 = a[1] - a[3] / 2
    ax2 = a[0] + a[2] / 2
    ay2 = a[1] + a[3] / 2

    bx1 = b[0] - b[2] / 2
    by1 = b[1] - b[3] / 2
    bx2 = b[0] + b[2] / 2
    by2 = b[1] + b[3] / 2

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = a[2] * a[3]
    area_b = b[2] * b[3]
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


# Edge threshold for auto-detecting truncation (same as LabelEditDialog)
_EDGE_THRESHOLD = 0.02


def _auto_set_truncation(ann: Annotation) -> None:
    """Set ``truncation=True`` when the bbox touches an image edge.

    Uses the same 2 % threshold as :class:`LabelEditDialog` to stay
    consistent with the manual labelling flow.  Only sets the attribute
    when it is not already present.
    """
    if ann.attributes.get("truncation"):
        return  # Already marked — don't overwrite
    cx, cy, w, h = ann.bbox
    left = cx - w / 2
    right = cx + w / 2
    top = cy - h / 2
    bottom = cy + h / 2
    at_edge = (
        left <= _EDGE_THRESHOLD
        or right >= (1.0 - _EDGE_THRESHOLD)
        or top <= _EDGE_THRESHOLD
        or bottom >= (1.0 - _EDGE_THRESHOLD)
    )
    if at_edge:
        ann.attributes["truncation"] = True


# =============================================================================
# Label Service
# =============================================================================

class LabelService:
    """Orchestrates all label operations for a dataset.

    Responsibilities:
    - Manage label configuration (schema)
    - Coordinate storage operations
    - Run auto-detection with pluggable models
    - Project labels between channels
    - Handle source workflow (AUTO → REVIEWED → MANUAL)

    Thread Safety:
    - NOT thread-safe. Use from main thread or with external locking.
    - Detection can be run in background thread, results merged on main thread.
    """

    def __init__(
        self,
        dataset_path: Optional[Path] = None,
        config_path: Optional[Path] = None,
    ) -> None:
        """Initialize label service.

        Args:
            dataset_path: Path to dataset root (can be set later via set_dataset)
            config_path: Path to label config YAML (can be set later via load_config)
        """
        self._dataset_path: Optional[Path] = None
        self._config: Optional[LabelConfig] = None
        self._config_path: Optional[Path] = None
        self._storage: Optional[LabelStorage] = None

        # Collection mode: per-child storage pool
        self._collection_children: Dict[str, Path] = {}
        self._child_storages: Dict[str, LabelStorage] = {}

        # Detection model (lazy loaded)
        self._detector: Optional[DetectionModel] = None
        self._class_mapper: Optional[ClassMapper] = None

        # Initialize if paths provided
        if dataset_path:
            self.set_dataset(dataset_path)
        if config_path:
            self.load_config(config_path)

    # =========================================================================
    # Configuration
    # =========================================================================

    def load_config(self, config_path: Path) -> None:
        """Load label configuration from YAML file."""
        self._config = LabelConfig.from_yaml(config_path)
        self._config_path = config_path
        log_info(f"Loaded label config: {len(self._config.classes)} classes")

        # Re-initialize storage with new config if dataset is set
        if self._dataset_path and self._config:
            self._init_storage()

    def set_dataset(self, dataset_path: Path) -> None:
        """Set the active dataset path."""
        self._dataset_path = Path(dataset_path)

        # Initialize storage if config is loaded
        if self._config:
            self._init_storage()

    def _init_storage(self) -> None:
        """Initialize label storage for current dataset and config."""
        if not self._dataset_path or not self._config:
            return

        self._storage = LabelStorage(dataset_path=self._dataset_path)
        log_debug(f"Label storage initialized for {self._dataset_path}")

    @property
    def config(self) -> Optional[LabelConfig]:
        """Get current label configuration."""
        return self._config

    @property
    def is_ready(self) -> bool:
        """Check if service is ready for operations."""
        if self._collection_children:
            return self._config is not None
        return self._storage is not None and self._config is not None

    # =========================================================================
    # Collection Support
    # =========================================================================

    def set_collection_children(self, children: Dict[str, Path]) -> None:
        """Configure collection mode with child dataset paths.

        In collection mode, namespaced bases like ``child_key/actual_base``
        are routed to per-child LabelStorage instances so that label files
        live under each child dataset's ``labels/`` directory.

        Args:
            children: Maps child_key to child dataset directory path.
        """
        self._collection_children = dict(children)
        self._child_storages.clear()
        log_debug(f"Collection label mode: {len(children)} children configured")

    def _resolve(self, image_base: str) -> Tuple[Optional[LabelStorage], str]:
        """Resolve storage and base name for potentially namespaced bases.

        In collection mode, splits ``child_key/actual_base`` and routes
        to the child's :class:`LabelStorage`.  In single-dataset mode,
        returns ``self._storage`` unchanged.

        Returns:
            ``(storage, local_base)`` — *storage* may be ``None`` when the
            service is uninitialised or the child key is unknown.
        """
        if self._collection_children and "/" in image_base:
            child_key, local_base = image_base.rsplit("/", 1)
            child_path = self._collection_children.get(child_key)
            if child_path:
                if child_key not in self._child_storages:
                    self._child_storages[child_key] = LabelStorage(dataset_path=child_path)
                return self._child_storages[child_key], local_base
        return self._storage, image_base

    def _all_storages(self) -> List[LabelStorage]:
        """Return every active storage (main + per-child)."""
        storages: List[LabelStorage] = []
        if self._storage:
            storages.append(self._storage)
        storages.extend(self._child_storages.values())
        return storages

    def _save_and_invalidate(self, storage: LabelStorage, channel: str, base: str) -> bool:
        """Save a single image's labels and mark the summary cache stale."""
        result = storage.save_labels(channel, base)
        self.invalidate_labels_summary_cache()
        return result

    # =========================================================================
    # Detection Model
    # =========================================================================

    def set_detector(
        self,
        detector: DetectionModel,
        class_mapper: Optional[ClassMapper] = None,
    ) -> None:
        """Set the detection model to use for auto-detection.

        Args:
            detector: DetectionModel instance
            class_mapper: Optional mapper from model classes to schema classes.
                         If None, uses default COCO mapper.
        """
        self._detector = detector
        self._class_mapper = class_mapper or get_default_coco_mapper()
        log_info(f"Detector set: {detector.get_model_info().name}")
        self._validate_mapper_attrs()

    def load_detector(
        self,
        model_key: str,
        *,
        file_path: Optional[str] = None,
        confidence_threshold: Optional[float] = None,
        image_size: Optional[Tuple[int, int]] = None,
    ) -> None:
        """Load a detection model by key via the detector factory.

        All model-specific knowledge lives in ``detector_factory``; this
        method just bridges the factory and ``set_detector()``.

        Args:
            model_key: Key from ``detector_factory.list_available_models()``
                       (e.g. ``"gdino-base"``, ``"yolov8"``).
            file_path: Weights file (required for models that need one).
            confidence_threshold: Optional override for the model default.
            image_size: Dataset image dimensions ``(width, height)``.
                        Used to configure processing resolution so the
                        detector sees images at their full native size.
        """
        from .detection.detector_factory import create_detector

        detector, mapper = create_detector(
            model_key,
            label_config=self._config,
            file_path=file_path,
            confidence_threshold=confidence_threshold,
            image_size=image_size,
        )
        self.set_detector(detector, mapper)

    @property
    def has_detector(self) -> bool:
        """Check if a detection model is configured."""
        return self._detector is not None

    def _validate_mapper_attrs(self) -> None:
        """Warn if mapper-inferred attribute keys don't match loaded schema.

        Runs at detector-setup time so mismatches between
        ``DEFAULT_COCO_TO_ATTRS`` and the YAML schema are caught early
        instead of silently producing orphaned attributes at detection time.
        """
        if not self._config or not self._class_mapper:
            return
        mapper = self._class_mapper
        for model_id in mapper.mapped_model_classes:
            inferred = mapper.get_inferred_attrs(model_id)
            if not inferred:
                continue
            schema_id = mapper.to_schema(model_id)
            if schema_id is None:
                continue
            cls_def = self._config.classes.get(str(schema_id))
            if cls_def is None:
                continue
            for attr_key in inferred:
                if attr_key not in cls_def.attributes:
                    log_warning(
                        f"Mapper attr '{attr_key}' for model class {model_id} "
                        f"→ schema class '{cls_def.name}' ({cls_def.class_id}) "
                        f"not found in YAML schema attributes: "
                        f"{list(cls_def.attributes.keys())}"
                    )

    # =========================================================================
    # Label Operations - Read
    # =========================================================================

    def get_labels(
        self,
        image_base: str,
        channel: str,
    ) -> Optional[ImageLabels]:
        """Get labels for an image.

        Args:
            image_base: Image base name (without extension)
            channel: Channel name ('visible' or 'lwir')

        Returns:
            ImageLabels or None if storage not initialized
        """
        storage, image_base = self._resolve(image_base)
        if not storage:
            return None
        return storage.load_labels(channel, image_base)

    def get_annotations(
        self,
        image_base: str,
        channel: str,
    ) -> List[Annotation]:
        """Get annotations for an image.

        Args:
            image_base: Image base name
            channel: Channel name

        Returns:
            List of annotations (empty if none)
        """
        labels = self.get_labels(image_base, channel)
        return labels.annotations if labels else []

    def get_annotations_by_source(
        self,
        image_base: str,
        channel: str,
        source: AnnotationSource,
    ) -> List[Annotation]:
        """Get annotations filtered by source.

        Args:
            image_base: Image base name
            channel: Channel name
            source: Filter by this source (AUTO, REVIEWED, MANUAL)

        Returns:
            List of matching annotations
        """
        labels = self.get_labels(image_base, channel)
        if not labels:
            return []
        return [a for a in labels.annotations if a.source == source]

    def count_annotations(
        self,
        image_base: str,
        channel: str,
    ) -> Dict[str, int]:
        """Count annotations by source.

        Returns:
            Dict with keys 'auto', 'reviewed', 'manual', 'total'
        """
        labels = self.get_labels(image_base, channel)
        if not labels:
            return {"auto": 0, "reviewed": 0, "manual": 0, "total": 0}

        counts = labels.count_by_source()
        return {
            "auto": counts[AnnotationSource.AUTO],
            "reviewed": counts[AnnotationSource.REVIEWED],
            "manual": counts[AnnotationSource.MANUAL],
            "total": len(labels.annotations),
        }

    def has_labels(self, image_base: str, channel: str) -> bool:
        """Check if image has any labels."""
        labels = self.get_labels(image_base, channel)
        return labels is not None and len(labels.annotations) > 0

    def has_unreviewed(self, image_base: str, channel: str) -> bool:
        """Check if image has unreviewed (AUTO) annotations."""
        labels = self.get_labels(image_base, channel)
        if not labels:
            return False
        return any(a.source == AnnotationSource.AUTO for a in labels.annotations)

    # =========================================================================
    # Label Operations - Write
    # =========================================================================

    def add_annotation(
        self,
        image_base: str,
        channel: str,
        annotation: Annotation,
    ) -> None:
        """Add a single annotation.

        Args:
            image_base: Image base name
            channel: Channel name
            annotation: Annotation to add
        """
        storage, image_base = self._resolve(image_base)
        if not storage:
            raise RuntimeError("LabelService not initialized")

        # LabelStorage.add_annotation handles load + mark_dirty
        storage.add_annotation(channel, image_base, annotation)

    def add_annotations(
        self,
        image_base: str,
        channel: str,
        annotations: List[Annotation],
    ) -> None:
        """Add multiple annotations.

        Args:
            image_base: Image base name
            channel: Channel name
            annotations: Annotations to add
        """
        storage, image_base = self._resolve(image_base)
        if not storage:
            raise RuntimeError("LabelService not initialized")

        for ann in annotations:
            storage.add_annotation(channel, image_base, ann)

    def set_annotations(
        self,
        image_base: str,
        channel: str,
        annotations: List[Annotation],
    ) -> None:
        """Replace all annotations for an image.

        Args:
            image_base: Image base name
            channel: Channel name
            annotations: New annotations (replaces existing)
        """
        storage, image_base = self._resolve(image_base)
        if not storage:
            raise RuntimeError("LabelService not initialized")

        labels = storage.load_labels(channel, image_base)
        labels.annotations = list(annotations)
        storage.mark_dirty(channel, image_base)

    def remove_annotation(
        self,
        image_base: str,
        channel: str,
        index: int,
    ) -> Optional[Annotation]:
        """Remove annotation by index.

        Returns:
            Removed annotation or None if index invalid
        """
        storage, image_base = self._resolve(image_base)
        if not storage:
            raise RuntimeError("LabelService not initialized")

        labels = storage.load_labels(channel, image_base)
        if not labels or index < 0 or index >= len(labels.annotations):
            return None

        removed = labels.annotations.pop(index)
        storage.mark_dirty(channel, image_base)
        # Save immediately for manual deletions
        self._save_and_invalidate(storage, channel, image_base)
        return removed

    def update_annotation(
        self,
        image_base: str,
        channel: str,
        annotation_id: Optional[int],
        new_class_id: Optional[str] = None,
        new_attributes: Optional[Dict[str, Any]] = None,
        new_bbox: Optional[Tuple[float, float, float, float]] = None,
    ) -> bool:
        """Update an existing annotation's class, bbox, and/or attributes.

        Args:
            image_base: Image base name
            channel: Channel name
            annotation_id: ID of annotation to update (None uses index search)
            new_class_id: New class ID (None keeps existing)
            new_attributes: New attributes dict (merged with existing)
            new_bbox: New bounding box (x_center, y_center, width, height) normalized

        Returns:
            True if annotation was updated, False if not found
        """
        storage, image_base = self._resolve(image_base)
        if not storage:
            raise RuntimeError("LabelService not initialized")

        labels = storage.load_labels(channel, image_base)
        if not labels:
            return False

        # Find annotation by ID or index
        target_ann = None
        target_idx = None
        for idx, ann in enumerate(labels.annotations):
            if ann.annotation_id == annotation_id:
                target_ann = ann
                target_idx = idx
                break

        if target_ann is None:
            # No annotation with this id. Do NOT fall back to using the id as a list index:
            # ids are not positions, so that could silently edit a different box.
            return False

        # Update class if provided
        if new_class_id is not None:
            target_ann.class_id = new_class_id

        # Update bbox if provided
        if new_bbox is not None:
            # Annotation.bbox is a tuple, we need to create a new dataclass instance
            # or update the field directly if it's mutable
            from dataclasses import replace
            labels.annotations[target_idx] = replace(target_ann, bbox=new_bbox)
            target_ann = labels.annotations[target_idx]

        # Merge attributes
        if new_attributes:
            if target_ann.attributes is None:
                target_ann.attributes = {}
            target_ann.attributes.update(new_attributes)

        storage.mark_dirty(channel, image_base)
        # Save immediately for manual edits
        self._save_and_invalidate(storage, channel, image_base)
        log_debug(f"Updated annotation {annotation_id} in {channel}/{image_base}", "LABELS")
        return True

    def clear_annotations(
        self,
        image_base: str,
        channel: str,
        source_filter: Optional[AnnotationSource] = None,
    ) -> int:
        """Clear annotations, optionally filtered by source.

        Args:
            image_base: Image base name
            channel: Channel name
            source_filter: If set, only clear annotations with this source

        Returns:
            Number of annotations removed
        """
        storage, image_base = self._resolve(image_base)
        if not storage:
            raise RuntimeError("LabelService not initialized")

        labels = storage.load_labels(channel, image_base)
        if not labels:
            return 0

        if source_filter is None:
            count = len(labels.annotations)
            labels.annotations.clear()
        else:
            original = labels.annotations
            labels.annotations = [a for a in original if a.source != source_filter]
            count = len(original) - len(labels.annotations)

        if count > 0:
            storage.mark_dirty(channel, image_base)
        return count

    # =========================================================================
    # Source Workflow
    # =========================================================================

    def mark_reviewed(
        self,
        image_base: str,
        channel: str,
        indices: Optional[List[int]] = None,
    ) -> int:
        """Mark AUTO annotations as REVIEWED.

        Args:
            image_base: Image base name
            channel: Channel name
            indices: Specific indices to mark, or None for all AUTO

        Returns:
            Number of annotations marked
        """
        storage, image_base = self._resolve(image_base)
        if not storage:
            raise RuntimeError("LabelService not initialized")

        labels = storage.load_labels(channel, image_base)
        if not labels:
            return 0

        count = 0
        for i, ann in enumerate(labels.annotations):
            if ann.source == AnnotationSource.AUTO:
                if indices is None or i in indices:
                    ann.source = AnnotationSource.REVIEWED
                    count += 1

        if count > 0:
            storage.mark_dirty(channel, image_base)
            self._save_and_invalidate(storage, channel, image_base)
        return count

    def mark_all_reviewed(
        self,
        image_base: str,
        channel: str,
    ) -> int:
        """Mark all AUTO annotations as REVIEWED."""
        return self.mark_reviewed(image_base, channel, indices=None)

    def accept_annotation(
        self,
        image_base: str,
        channel: str,
        annotation_id: int,
    ) -> bool:
        """Accept a single AUTO annotation by its annotation_id.

        Convenience wrapper around mark_reviewed that finds the list
        index for the given annotation_id.

        Returns:
            True if annotation was accepted, False if not found or not AUTO
        """
        storage, image_base = self._resolve(image_base)
        if not storage:
            raise RuntimeError("LabelService not initialized")
        labels = storage.load_labels(channel, image_base)
        if not labels:
            return False
        for i, ann in enumerate(labels.annotations):
            if ann.annotation_id == annotation_id:
                if ann.source == AnnotationSource.AUTO:
                    ann.source = AnnotationSource.REVIEWED
                    storage.mark_dirty(channel, image_base)
                    self._save_and_invalidate(storage, channel, image_base)
                    return True
                return False
        return False

    # =========================================================================
    # Auto Detection
    # =========================================================================

    def auto_detect(
        self,
        image_base: str,
        channel: str,
        image: np.ndarray,
        confidence_threshold: Optional[float] = None,
        replace_existing_auto: bool = True,
    ) -> List[Annotation]:
        """Run auto-detection on an image.

        If the image already has AUTO annotations that match the new
        detections (same classes, similar bounding boxes), the method
        returns the existing set without touching storage — avoiding
        unnecessary writes and preserving any user-reviewed edits.

        Args:
            image_base: Image base name
            channel: Channel name
            image: Image as numpy array (BGR format)
            confidence_threshold: Override detector threshold
            replace_existing_auto: If True, removes existing AUTO annotations first

        Returns:
            List of new AUTO annotations added (empty if skipped)
        """
        if not self._detector:
            raise RuntimeError("No detector configured. Call set_detector() first.")
        storage, local_base = self._resolve(image_base)
        if not storage:
            raise RuntimeError("LabelService not initialized")

        # Run detection
        detections = self._detector.detect(image, confidence_threshold)
        log_debug(f"Detection found {len(detections)} objects")

        # Convert to annotations with source=AUTO
        annotations = detections_to_annotations(detections, self._class_mapper)
        log_debug(f"Mapped to {len(annotations)} annotations")

        # Add model info to attributes
        model_info = self._detector.get_model_info()
        for ann in annotations:
            ann.attributes["model"] = model_info.name
            ann.attributes["model_version"] = model_info.version
            # Auto-detect truncation when bbox touches image edges
            _auto_set_truncation(ann)

        # ── Per-class confidence filtering ──
        # If the label config defines min_confidence per class, discard
        # annotations that passed the detector's global threshold but
        # fall below their class-specific minimum.
        if self._config:
            before = len(annotations)
            filtered: List[Annotation] = []
            for ann in annotations:
                cls_def = self._config.classes.get(ann.class_id)
                if cls_def and cls_def.min_confidence is not None:
                    if ann.confidence < cls_def.min_confidence:
                        log_debug(
                            f"Filtered {ann.class_id} ({ann.confidence:.0%} "
                            f"< min {cls_def.min_confidence:.0%})",
                            "DETECTION",
                        )
                        continue
                filtered.append(ann)
            annotations = filtered
            dropped = before - len(annotations)
            if dropped:
                log_debug(
                    f"Per-class confidence filter removed {dropped} annotation(s)",
                    "DETECTION",
                )

        # ── Skip if existing AUTO labels already match ──
        if replace_existing_auto:
            existing = [
                a for a in self.get_annotations(image_base, channel)
                if a.source == AnnotationSource.AUTO
            ]
            if self._annotations_match(existing, annotations):
                log_debug(
                    f"Skipping {image_base}/{channel}: "
                    f"existing {len(existing)} AUTO labels match new detections"
                )
                return []
            self.clear_annotations(image_base, channel, AnnotationSource.AUTO)

        # Add new annotations
        self.add_annotations(image_base, channel, annotations)
        # Flush to disk so label report / workspace table see the change
        self._save_and_invalidate(storage, channel, local_base)

        return annotations

    # ------------------------------------------------------------------

    @staticmethod
    def _annotations_match(
        existing: List[Annotation],
        new: List[Annotation],
        iou_threshold: float = 0.70,
    ) -> bool:
        """Check whether two annotation sets are equivalent.

        Returns True when both sets have the same number of items and
        each existing annotation has a matching new one (same class_id,
        IoU ≥ *iou_threshold*).  This is an O(N²) comparison but N is
        typically ≤ 50 per image so the cost is negligible.

        The threshold is intentionally high so that two *distinct*
        nearby instances of the same class are not confused as duplicates.
        """
        if len(existing) != len(new):
            return False
        if not existing:
            return True  # both empty

        matched = [False] * len(new)
        for old in existing:
            found = False
            for j, cur in enumerate(new):
                if matched[j]:
                    continue
                if old.class_id != cur.class_id:
                    continue
                if _bbox_iou(old.bbox, cur.bbox) >= iou_threshold:
                    matched[j] = True
                    found = True
                    break
            if not found:
                return False
        return True

    def auto_detect_batch(
        self,
        image_bases: List[str],
        channel: str,
        image_loader: Callable[[str, str], Optional[np.ndarray]],
        confidence_threshold: Optional[float] = None,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> Dict[str, int]:
        """Run auto-detection on multiple images.

        Args:
            image_bases: List of image base names
            channel: Channel to detect on
            image_loader: Function(base, channel) -> image array
            confidence_threshold: Override detector threshold
            progress_callback: Optional callback(current, total, base)

        Returns:
            Dict mapping image_base to number of detections
        """
        if not self._detector:
            raise RuntimeError("No detector configured")

        results: Dict[str, int] = {}
        total = len(image_bases)

        for i, base in enumerate(image_bases):
            if progress_callback:
                progress_callback(i, total, base)

            image = image_loader(base, channel)
            if image is None:
                log_warning(f"Could not load image for {base}/{channel}")
                results[base] = 0
                continue

            annotations = self.auto_detect(
                base, channel, image, confidence_threshold
            )
            results[base] = len(annotations)

        if progress_callback:
            progress_callback(total, total, "Done")

        return results

    # =========================================================================
    # Persistence
    # =========================================================================

    def save(self, image_base: str, channel: str) -> bool:
        """Save labels for a specific image.

        Returns:
            True if saved successfully
        """
        storage, image_base = self._resolve(image_base)
        if not storage:
            return False
        return self._save_and_invalidate(storage, channel, image_base)

    def save_all(self, force: bool = False) -> int:
        """Save all dirty labels.

        Args:
            force: If True, save all labels regardless of dirty state (not implemented)

        Returns:
            Number of files saved
        """
        saved = 0
        for storage in self._all_storages():
            saved += storage.save_all_dirty()
        if saved:
            self.invalidate_labels_summary_cache()
        return saved

    def has_unsaved_changes(self) -> bool:
        """Check if there are unsaved label changes."""
        return any(s.has_dirty() for s in self._all_storages())

    # =========================================================================
    # Statistics
    # =========================================================================

    def get_dataset_stats(self) -> Dict[str, Any]:
        """Get labelling statistics for the dataset.

        Returns:
            Dict with stats like total_annotations, by_class, by_source, etc.
        """
        storages = self._all_storages()
        if not storages:
            return {}

        stats: Dict[str, Any] = {
            "images_with_labels": 0,
            "total_annotations": 0,
            "by_source": {"auto": 0, "reviewed": 0, "manual": 0},
            "by_channel": {"visible": 0, "lwir": 0},
            "by_class": {},
        }

        # Iterate all active storages (main + per-child)
        for storage in self._all_storages():
            for (channel, image_base), labels in storage._cache.items():
                if not labels.annotations:
                    continue

                stats["images_with_labels"] += 1
                stats["by_channel"][channel] = stats["by_channel"].get(channel, 0) + len(labels.annotations)

                for ann in labels.annotations:
                    stats["total_annotations"] += 1

                    # By source
                    source_key = ann.source.value
                    stats["by_source"][source_key] = stats["by_source"].get(source_key, 0) + 1

                    # By class
                    class_id = ann.class_id
                    stats["by_class"][class_id] = stats["by_class"].get(class_id, 0) + 1

        return stats

    def get_labels_summary(self, force_rebuild: bool = False) -> Dict[str, Any]:
        """Get label summary for the dataset (cached to disk).

        Uses ``.labels_summary_cache.yaml`` following the same cache pattern as
        the main summary cache.  Pass *force_rebuild=True* to re-derive from
        individual label YAML files on disk.

        In collection mode, derives from each child and merges.
        """
        from backend.services.labels.label_summary_derivation import (
            derive_labels_summary_from_disk,
            load_labels_summary_cache,
            save_labels_summary_cache,
        )

        if not self._dataset_path:
            return {}

        # Collection mode: aggregate child summaries
        if self._collection_children:
            from backend.services.labels.label_summary_derivation import merge_labels_summaries
            child_summaries = []
            for child_path in self._collection_children.values():
                child_summaries.append(
                    derive_labels_summary_from_disk(child_path, config_path=self._config_path)
                )
            return merge_labels_summaries(child_summaries)

        if not force_rebuild:
            cached = load_labels_summary_cache(self._dataset_path)
            if cached is not None:
                return cached

        summary = derive_labels_summary_from_disk(self._dataset_path,
                                                  config_path=self._config_path)
        save_labels_summary_cache(self._dataset_path, summary)
        return summary

    def invalidate_labels_summary_cache(self) -> None:
        """Delete the cached label summary so it is rebuilt on next request.

        In collection mode, also invalidates per-child caches since
        workspace-level tools read those directly.
        """
        if not self._dataset_path:
            return

        paths_to_invalidate = [self._dataset_path]
        if self._collection_children:
            paths_to_invalidate.extend(self._collection_children.values())

        for path in paths_to_invalidate:
            cache_path = path / get_config().labels_summary_cache_filename
            if cache_path.exists():
                try:
                    cache_path.unlink()
                    log_debug(f"Invalidated labels summary cache: {path.name}", "LABEL_SUMMARY")
                except OSError:
                    pass

    # =========================================================================
    # Cleanup
    # =========================================================================

    def shutdown(self) -> None:
        """Shutdown service, saving any pending changes."""
        for storage in self._all_storages():
            storage.save_all_dirty()
        log_info("LabelService shutdown complete")

        # Unload detector if needed
        if self._detector:
            self._detector.unload()
            self._detector = None

    # =========================================================================
    # UI Helpers - Overlay and Interaction
    # =========================================================================

    def get_overlay_boxes(
        self,
        image_base: str,
        channel: str,
    ) -> List[Tuple[str, float, float, float, float, Tuple[int, int, int], bool]]:
        """Get annotations formatted for UI overlay rendering.

        Returns list of tuples:
            (display_name, x_center, y_center, width, height, (r,g,b), is_auto)
        All coordinates normalized [0,1].  *is_auto* is True when the
        annotation has source AUTO (pending review).
        """
        from backend.utils.labels import class_color

        annotations = self.get_annotations(image_base, channel)
        result: List[Tuple[str, float, float, float, float, Tuple[int, int, int]]] = []

        # Internal / separately-rendered attributes that should not appear
        # in the overlay text.  'confidence' and 'source' are shown via
        # their own dedicated formatting, not through the attribute list.
        # Universal attributes (occlusion, truncation) are hidden too —
        # only class-specific attributes add value on the overlay.
        _HIDDEN_ATTRS = {
            "model", "model_version", "raw_label", "confidence", "source",
            "occlusion", "truncation", "_propagated_attrs",
        }

        for ann in annotations:
            # Get class name from config or use ID
            cls_name = ann.class_id
            if self._config:
                cls_def = self._config.classes.get(ann.class_id)
                if cls_def:
                    cls_name = cls_def.name

            # Display format: "id: name" if different, else just name
            display = f"{ann.class_id}: {cls_name}" if ann.class_id != cls_name else cls_name

            # Append useful attributes in parentheses
            visible_attrs = [
                str(v) for k, v in ann.attributes.items()
                if k not in _HIDDEN_ATTRS and v not in (None, "", "unknown")
            ]
            if visible_attrs:
                display += f" ({', '.join(visible_attrs)})"

            # Append confidence percentage for auto detections (never persisted, always fresh)
            if ann.source == AnnotationSource.AUTO and ann.confidence < 1.0:
                display += f" {ann.confidence:.0%}"

            # Get color from class name
            color = class_color(cls_name)

            is_auto = ann.source == AnnotationSource.AUTO
            result.append((display, ann.x_center, ann.y_center, ann.width, ann.height, color, is_auto))

        return result

    def label_file_path(self, image_base: str, channel: str) -> Path:
        """Get the path where labels for this image/channel would be stored."""
        storage, local_base = self._resolve(image_base)
        if storage:
            return storage.dataset_path / "labels" / channel / f"{local_base}.yaml"
        if not self._dataset_path:
            raise RuntimeError("Dataset path not set")
        return self._dataset_path / "labels" / channel / f"{image_base}.yaml"

    def label_signature(
        self,
        image_base: str,
        channel: str,
    ) -> Optional[Tuple[Any, ...]]:
        """Get a signature for cache invalidation.

        Returns tuple of (mtime, compact_boxes) or None if no labels.
        Used by overlay cache to detect changes.
        """
        labels = self.get_labels(image_base, channel)
        if not labels or not labels.annotations:
            return None

        path = self.label_file_path(image_base, channel)
        try:
            mtime = path.stat().st_mtime if path.exists() else 0.0
        except OSError:
            mtime = 0.0

        # Compact representation for comparison
        compact = tuple(
            (a.class_id, round(a.x_center, 4), round(a.y_center, 4),
             round(a.width, 4), round(a.height, 4), a.source.value)
            for a in labels.annotations
        )
        return (mtime, compact)

    def find_annotation_at(
        self,
        image_base: str,
        channel: str,
        x_norm: float,
        y_norm: float,
    ) -> Optional[Tuple[int, Annotation]]:
        """Find annotation containing or nearest to a point.

        When multiple annotations contain the point, returns the
        **smallest** one (by area) so that inner / overlapping boxes
        are preferred over larger enclosing ones.

        Args:
            image_base: Image base name
            channel: Channel name
            x_norm: X coordinate [0,1]
            y_norm: Y coordinate [0,1]

        Returns:
            Tuple of (index, annotation) or None if no annotations
        """
        annotations = self.get_annotations(image_base, channel)
        if not annotations:
            return None

        # Collect ALL containing annotations, pick smallest by area
        containing: list[Tuple[int, Annotation, float]] = []
        for idx, ann in enumerate(annotations):
            left = ann.x_center - ann.width / 2
            right = ann.x_center + ann.width / 2
            top = ann.y_center - ann.height / 2
            bottom = ann.y_center + ann.height / 2
            if left <= x_norm <= right and top <= y_norm <= bottom:
                area = ann.width * ann.height
                containing.append((idx, ann, area))

        if containing:
            # Return the annotation with the smallest area
            containing.sort(key=lambda t: t[2])
            return (containing[0][0], containing[0][1])

        # Fallback: find nearest by center
        best_idx = 0
        best_dist = float('inf')
        for idx, ann in enumerate(annotations):
            dist = (ann.x_center - x_norm) ** 2 + (ann.y_center - y_norm) ** 2
            if dist < best_dist:
                best_dist = dist
                best_idx = idx

        return (best_idx, annotations[best_idx])

    def find_all_annotations_at(
        self,
        image_base: str,
        channel: str,
        x_norm: float,
        y_norm: float,
    ) -> list[Tuple[int, Annotation]]:
        """Find ALL annotations containing the given point.

        Returns them sorted by area ascending (smallest first) so the
        most precise / innermost box is first in the list.

        Args:
            image_base: Image base name
            channel: Channel name
            x_norm: X coordinate [0,1]
            y_norm: Y coordinate [0,1]

        Returns:
            List of (index, annotation) tuples, sorted by area ascending.
            Empty list when no annotations contain the point.
        """
        annotations = self.get_annotations(image_base, channel)
        if not annotations:
            return []

        hits: list[Tuple[int, Annotation, float]] = []
        for idx, ann in enumerate(annotations):
            left = ann.x_center - ann.width / 2
            right = ann.x_center + ann.width / 2
            top = ann.y_center - ann.height / 2
            bottom = ann.y_center + ann.height / 2
            if left <= x_norm <= right and top <= y_norm <= bottom:
                area = ann.width * ann.height
                hits.append((idx, ann, area))

        hits.sort(key=lambda t: t[2])
        return [(idx, ann) for idx, ann, _ in hits]

    def delete_annotation_at(
        self,
        image_base: str,
        channel: str,
        x_norm: float,
        y_norm: float,
    ) -> Optional[str]:
        """Delete annotation at or near a point.

        Returns:
            Display name of deleted annotation, or None if nothing deleted
        """
        result = self.find_annotation_at(image_base, channel, x_norm, y_norm)
        if not result:
            return None

        idx, ann = result
        removed = self.remove_annotation(image_base, channel, idx)
        if not removed:
            return None

        # Format display name
        cls_name = removed.class_id
        if self._config:
            cls_def = self._config.classes.get(removed.class_id)
            if cls_def:
                cls_name = cls_def.name

        return f"{removed.class_id}: {cls_name}" if removed.class_id != cls_name else cls_name

    def add_manual_box(
        self,
        image_base: str,
        channel: str,
        class_id: str,
        x_center: float,
        y_center: float,
        width: float,
        height: float,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Add a manually-drawn bounding box.

        Convenience method that creates a MANUAL annotation.
        Saves immediately to ensure persistence.

        Args:
            image_base: Image base name
            channel: Channel name
            class_id: Class ID
            x_center, y_center, width, height: Normalized bbox coordinates
            attributes: Optional dict of attributes (occlusion, truncation, etc.)
        """
        ann = Annotation(
            class_id=class_id,
            bbox=(x_center, y_center, width, height),
            source=AnnotationSource.MANUAL,
            confidence=1.0,
            attributes=attributes or {},
        )
        self.add_annotation(image_base, channel, ann)
        # Save immediately for manual edits
        storage, local_base = self._resolve(image_base)
        if storage:
            self._save_and_invalidate(storage, channel, local_base)

    def clear_labels(self, image_base: str) -> None:
        """Clear all labels for an image (both channels)."""
        for channel in ("visible", "lwir"):
            self.clear_annotations(image_base, channel)

    def clear_cache(self) -> None:
        """Clear internal caches (for reload scenarios)."""
        for storage in self._all_storages():
            storage._cache.clear()
            storage._dirty.clear()

    # =========================================================================
    # Class Management - UI helpers
    # =========================================================================

    def class_choices(self) -> List[str]:
        """Get list of class choices for UI dropdown.

        Returns:
            List of "class_id: class_name" strings
        """
        if not self._config:
            return []
        return [
            f"{cls_def.class_id}: {cls_def.name}"
            for cls_def in sorted(
                self._config.classes.values(),
                key=lambda c: c.class_id
            )
        ]

    def class_id_for_value(self, value: str) -> Optional[str]:
        """Resolve a user input to a class ID.

        Handles formats like:
        - "0" (direct ID)
        - "person" (class name)
        - "0: person" (combo format)

        Returns:
            The class_id or None if not found
        """
        if not self._config:
            # No config - just return value as-is if non-empty
            return value.strip() if value and value.strip() else None

        value = value.strip()
        if not value:
            return None

        # Handle "id: name" format
        if ":" in value:
            leading = value.split(":", 1)[0].strip()
            if leading and leading in self._config.classes:
                return leading

        # Direct ID match
        if value in self._config.classes:
            return value

        # Name match (case-insensitive)
        value_lower = value.lower()
        for cls_id, cls_def in self._config.classes.items():
            if cls_def.name.lower() == value_lower:
                return cls_id
            # Also check aliases
            for alias in cls_def.aliases:
                if alias.lower() == value_lower:
                    return cls_id

        return None
