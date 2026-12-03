"""Label services for multispectral annotation system.

Use LabelService as the main entry point: one instance per app session, opened on
the dataset or collection being labelled.

Module Structure:
    labels/
    ├── label_service.py    - LabelService, the facade (use this!)
    ├── label_types.py      - Core types (LabelConfig, Annotation, ImageLabels, etc.)
    ├── label_storage.py    - Persistence layer (one per dataset)
    ├── bbox_transform.py   - Box geometry, cross-channel projection and DisplayMapping
    └── detection/          - Pluggable detection models (DetectionModel, ClassMapper, factory)
"""

from .label_service import LabelService, OverlayBox
from .label_types import Annotation, AnnotationSource, LabelConfig

__all__ = [
    "LabelService",
    "OverlayBox",
    "Annotation",
    "AnnotationSource",
    "LabelConfig",
]
