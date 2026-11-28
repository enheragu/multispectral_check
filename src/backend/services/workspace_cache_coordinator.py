"""Centralized coordinator for workspace, collection, and dataset cache management.

Ensures consistent cache invalidation and persistence across the entire workspace hierarchy.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Set
from threading import Lock

from backend.services.workspace_inspector import invalidate_workspace_cache
from common.log_utils import log_debug


class WorkspaceCacheCoordinator:
    """Manages cache invalidation for workspace, collections, and datasets.

    Ensures that when a dataset changes:
    1. Its own cache is marked for save
    2. The workspace in-memory cache is evicted on flush, which also refreshes any
       parent collection's aggregated stats (collections have no cache file; they
       re-aggregate from child datasets on read)
    """

    def __init__(self):
        self._lock = Lock()
        self._dirty_datasets: Set[Path] = set()
        self._workspace_path: Optional[Path] = None
        self._workspace_dirty = False

    def set_workspace(self, workspace_path: Path) -> None:
        """Set the current workspace path."""
        with self._lock:
            self._workspace_path = workspace_path

    def mark_dataset_dirty(self, dataset_path: Path) -> None:
        """Mark a dataset as needing cache save.

        This will also invalidate parent collection and workspace caches.
        """
        debug = os.environ.get("DEBUG_CACHE", "").lower() in {"1", "true", "on"}

        with self._lock:
            self._dirty_datasets.add(dataset_path)

            # Collections have no cache file of their own: DatasetHandler skips cache
            # save for collections, and Collection re-aggregates its stats from the
            # child datasets' .image_labels.yaml on every read. So there is nothing to
            # unlink here — the aggregated view is refreshed by evicting the in-memory
            # workspace cache in flush_workspace() (invalidate_workspace_cache).

            # Mark workspace as dirty
            if not self._workspace_dirty:
                self._workspace_dirty = True
                if debug:
                    log_debug(f"Marking workspace as dirty: {self._workspace_path}", "CACHE_COORD")

    def flush_workspace(self) -> None:
        """Flush workspace cache invalidation.

        Should be called after dataset caches are saved.
        """
        debug = os.environ.get("DEBUG_CACHE", "").lower() in {"1", "true", "on"}

        with self._lock:
            if self._workspace_dirty and self._workspace_path:
                if debug:
                    log_debug(f"Flushing workspace cache: {self._workspace_path.name}", "CACHE_COORD")
                invalidate_workspace_cache(self._workspace_path)
                self._workspace_dirty = False
                self._dirty_datasets.clear()

    def is_dirty(self) -> bool:
        """Check if there are pending cache changes."""
        with self._lock:
            return bool(self._dirty_datasets) or self._workspace_dirty

    def reset(self) -> None:
        """Reset all dirty flags (used when closing/switching workspaces)."""
        with self._lock:
            self._dirty_datasets.clear()
            self._workspace_dirty = False


# Global singleton instance
_cache_coordinator = WorkspaceCacheCoordinator()


def get_cache_coordinator() -> WorkspaceCacheCoordinator:
    """Get the global cache coordinator instance."""
    return _cache_coordinator
