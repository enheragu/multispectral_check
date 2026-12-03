"""The image source a scan task resolves its base against."""
from __future__ import annotations

from typing import TYPE_CHECKING, Union

if TYPE_CHECKING:
    from backend.dataset_loader import DatasetLoader
    from backend.services.collection import Collection

# Resolves a base to its image files: a DatasetLoader (local bases) or a Collection
# (namespaced bases). Scan managers capture it when they schedule a task, so a queued task
# keeps resolving against the dataset it was scheduled for.
ImageSource = Union["DatasetLoader", "Collection"]
