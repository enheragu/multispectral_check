"""Ensemble detector — fuse results from multiple detection models.

Runs N ``DetectionModel`` instances on the same image and merges their
outputs using IoU-based duplicate suppression.  When two boxes from
different models overlap above a threshold *and* map to the same schema
class, they are merged into one detection with boosted confidence.

Design goals (DESIGN_PHILOSOPHY.md):
- Pure backend, no Qt dependencies.
- Encapsulates all fusion logic — callers just see a ``DetectionModel``.
- Pluggable: accepts any ``(DetectionModel, ClassMapper)`` pair.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.log_utils import log_debug, log_info

from ..bbox_transform import bbox_iou
from .base import ClassMapper, DetectionModel, DetectionResult, ModelInfo


# ============================================================================
# Merged detection helper
# ============================================================================

@dataclass
class _MergedBox:
    """Accumulates overlapping detections for fusion."""

    schema_class_id: int
    class_name: str
    bbox: Tuple[float, float, float, float]  # normalised (cx, cy, w, h)
    best_confidence: float
    # Phrase and inferred attributes of the best-scoring member
    phrase: Optional[str] = None
    attributes: Dict[str, Any] = field(default_factory=dict)
    source_models: List[str] = field(default_factory=list)
    _confidences: List[float] = field(default_factory=list)

    @property
    def fused_confidence(self) -> float:
        """Noisy-OR fusion: ``1 - ∏(1 - c_i)``."""
        product = 1.0
        for c in self._confidences:
            product *= (1.0 - c)
        return 1.0 - product


# ============================================================================
# EnsembleDetector
# ============================================================================

class EnsembleDetector(DetectionModel):
    """Run multiple detectors and fuse their outputs.

    Each sub-model is registered with its own ``ClassMapper`` so heterogeneous
    ID spaces (COCO for YOLO, schema-direct for GDINO) are handled
    transparently.

    Fusion strategy:
    1. Every sub-model runs at the same threshold: the explicit one, or the
       ensemble default (the lowest sub-model default).
    2. Each sub-model's raw ``DetectionResult`` is mapped to **schema class IDs**
       via its ``ClassMapper``; the mapper's inferred attributes are added to
       the detector's own (which win on conflict).
    3. Mapped results from all models are pooled.
    4. Greedy IoU suppression merges overlapping boxes of the **same schema
       class** and combines their confidences with noisy-OR.  The fused box
       keeps the phrase and attributes of its best-scoring member.

    Attributes:
        iou_threshold: IoU above which two same-class boxes are merged.
        key: Factory key reported in ``ModelInfo.key``.
    """

    def __init__(
        self,
        models: Optional[List[Tuple[DetectionModel, ClassMapper]]] = None,
        *,
        iou_threshold: float = 0.50,
        key: Optional[str] = None,
    ) -> None:
        self._models: List[Tuple[DetectionModel, ClassMapper]] = list(models or [])
        self.iou_threshold = iou_threshold
        self.key = key

    # ------------------------------------------------------------------
    # Sub-model management
    # ------------------------------------------------------------------

    def add_model(self, detector: DetectionModel, mapper: ClassMapper) -> None:
        """Register an additional sub-model."""
        self._models.append((detector, mapper))

    @property
    def num_models(self) -> int:
        return len(self._models)

    def configure_from_schema(self, config: Any) -> None:
        """Set up the schema-dependent sub-models (Grounding DINO) for the label schema
        *config*: their prompts and their identity mapper. The other sub-models (COCO
        mapper) are kept as they are."""
        models: List[Tuple[DetectionModel, ClassMapper]] = []
        for detector, mapper in self._models:
            configure = getattr(detector, "configure_from_schema", None)
            if configure is not None:
                configure(config)
                mapper = ClassMapper.identity(detector.supported_class_ids)
            models.append((detector, mapper))
        self._models = models

    # ------------------------------------------------------------------
    # DetectionModel ABC
    # ------------------------------------------------------------------

    def detect(
        self,
        image: np.ndarray,
        confidence_threshold: Optional[float] = None,
    ) -> List[DetectionResult]:
        """Run all sub-models at one threshold and fuse results."""
        if not self._models:
            return []

        thr = (
            self.default_confidence_threshold if confidence_threshold is None
            else confidence_threshold
        )

        # 1. Collect mapped detections from every sub-model ----------------
        all_mapped: List[Tuple[DetectionResult, int, str, Dict[str, Any]]] = []
        # Each element: (original_det, schema_class_id, model_name, attributes)

        for detector, mapper in self._models:
            model_name = detector.get_model_info().name
            raw = detector.detect(image, thr)
            for det in raw:
                schema_id = mapper.to_schema(det.class_id)
                if schema_id is None:
                    continue  # unmappable class, skip
                # The ensemble outputs schema IDs (identity mapper downstream),
                # so the sub-model mapper's inferred attributes are applied here.
                attrs = mapper.get_inferred_attrs(det.class_id)
                attrs.update(det.attributes)
                all_mapped.append((det, schema_id, model_name, attrs))

        log_debug(
            f"Ensemble: {len(all_mapped)} raw detections from "
            f"{len(self._models)} models"
        )

        if not all_mapped:
            return []

        # 2. Greedy IoU merge (same schema class) -------------------------
        merged = self._fuse(all_mapped)

        # 3. Convert back to DetectionResult with schema IDs ---------------
        results: List[DetectionResult] = []
        for m in merged:
            results.append(DetectionResult(
                class_id=m.schema_class_id,
                class_name=m.class_name,
                bbox=m.bbox,
                confidence=m.fused_confidence,
                attributes={
                    **m.attributes,
                    "source_models": m.source_models,
                    "multi_model": len(m.source_models) > 1,
                },
                phrase=m.phrase,
            ))

        log_debug(f"Ensemble: fused to {len(results)} detections")
        return results

    def _fuse(
        self,
        mapped: List[Tuple[DetectionResult, int, str, Dict[str, Any]]],
    ) -> List[_MergedBox]:
        """Greedy IoU merge on mapped detections.

        Iterates through every detection.  If it overlaps (IoU ≥ threshold)
        with an existing ``_MergedBox`` of the **same schema class**, the
        confidence is added to that box; otherwise a new box is created.
        """
        boxes: List[_MergedBox] = []

        for det, schema_id, model_name, attrs in mapped:
            matched = False

            for mb in boxes:
                if mb.schema_class_id != schema_id:
                    continue
                if bbox_iou(det.bbox, mb.bbox) >= self.iou_threshold:
                    # Merge: keep the box with highest confidence,
                    # accumulate confidence list for noisy-OR.
                    mb._confidences.append(det.confidence)
                    if det.confidence > mb.best_confidence:
                        mb.best_confidence = det.confidence
                        mb.bbox = det.bbox  # adopt tighter box
                        mb.class_name = det.class_name
                        mb.phrase = det.phrase
                        mb.attributes = attrs
                    if model_name not in mb.source_models:
                        mb.source_models.append(model_name)
                    matched = True
                    break

            if not matched:
                boxes.append(_MergedBox(
                    schema_class_id=schema_id,
                    class_name=det.class_name,
                    bbox=det.bbox,
                    best_confidence=det.confidence,
                    phrase=det.phrase,
                    attributes=attrs,
                    source_models=[model_name],
                    _confidences=[det.confidence],
                ))

        return boxes

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    @property
    def default_confidence_threshold(self) -> float:
        """Lowest sub-model default, so no sub-model loses detections."""
        return min(d.get_model_info().confidence_threshold for d, _ in self._models)

    def get_model_info(self) -> ModelInfo:
        infos = [d.get_model_info() for d, _ in self._models]
        names = [i.name for i in infos]
        # Revision/runtime are known only once every sub-model is loaded
        revisions = [i.revision for i in infos if i.revision is not None]
        runtimes = [i.runtime for i in infos if i.runtime is not None]
        complete = len(revisions) == len(infos) and len(runtimes) == len(infos)
        return ModelInfo(
            name="ensemble(" + "+".join(names) + ")",
            version="1.0",
            source="ensemble",
            confidence_threshold=self.default_confidence_threshold,
            extra={"sub_models": names, "iou_threshold": self.iou_threshold},
            key=self.key,
            model_id="+".join(i.model_id or i.name for i in infos),
            revision="+".join(revisions) if complete else None,
            runtime=", ".join(dict.fromkeys(runtimes)) if complete else None,
        )

    @property
    def supported_class_ids(self) -> List[int]:
        """Union of all sub-model schema class IDs."""
        ids: set[int] = set()
        for _, mapper in self._models:
            ids.update(mapper.mapped_schema_classes)
        return sorted(ids)

    @property
    def class_names(self) -> Dict[int, str]:
        """Merge class names from all sub-models (last writer wins)."""
        names: Dict[int, str] = {}
        for det, mapper in self._models:
            for model_id, name in det.class_names.items():
                schema_id = mapper.to_schema(model_id)
                if schema_id is not None:
                    names[schema_id] = name
        return names

    def load(self) -> None:
        for det, _ in self._models:
            det.load()

    def unload(self) -> None:
        for det, _ in self._models:
            det.unload()

    @property
    def is_loaded(self) -> bool:
        return all(d.is_loaded for d, _ in self._models)
