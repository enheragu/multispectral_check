"""WorkspaceManager: Orchestrates DatasetHandlers without direct file reading."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Callable, Set, Tuple

from PyQt6.QtCore import QObject, Qt, pyqtSignal, pyqtSlot

from backend.dataset_layout import discover_workspace, reserved_name_reason
from backend.services.dataset_handler import DatasetHandler
from backend.services.labels.label_summary_derivation import load_labels_summary_cache
from backend.services.workspace_inspector import WorkspaceDatasetInfo
from common.timing import timed
from common.log_utils import log_debug, log_info, log_warning, is_debug_enabled


class WorkspaceManager(QObject):
    """
    Manages workspace-level operations by coordinating DatasetHandlers.

    Features:
    - Creates and manages handlers for each dataset
    - Aggregates stats on demand from handlers
    - No direct file reading (delegates to handlers)
    - Invalidates workspace cache on changes
    """

    # Emitted by notify_dataset_changed from any thread (cache flushes run on pool threads);
    # delivered to on_dataset_changed later, by the event loop of the thread that created the
    # manager (the GUI thread).
    datasetChanged = pyqtSignal(object)

    def __init__(self, workspace_path: Path, on_dataset_changed: Optional[Callable[[Path], None]] = None) -> None:
        super().__init__()
        self.workspace_path = workspace_path
        self.handlers: Dict[Path, DatasetHandler] = {}
        self._on_dataset_changed = on_dataset_changed
        self.skipped_reserved: List[str] = []
        # Datasets of the last scan without a cached label total (listed with 0 until filled in).
        self.uncached_labels_totals: List[Path] = []
        # Queued to a slot of this QObject: it runs on this object's thread, whichever emits.
        self.datasetChanged.connect(self._deliver_dataset_changed, Qt.ConnectionType.QueuedConnection)
        log_info(f"Initialized for {workspace_path}", "[WorkspaceManager]")

    @timed
    def scan_workspace(self) -> List[WorkspaceDatasetInfo]:
        """
        Scan workspace and create handlers for each dataset.
        Returns list of WorkspaceDatasetInfo with stats from summary caches.

        Label totals come from the label summary caches only: the scan derives and writes
        nothing. Deriving a missing one reads every label YAML, so the datasets without one
        are listed in uncached_labels_totals for the caller to derive off the UI thread
        (workspace_inspector.load_labels_total) and fill_labels_totals.

        WARNING: This creates QObject handlers, must be called from main thread!
        """
        log_debug("===== scan_workspace START =====", "WORKSPACE_MGR")
        log_debug(f"Workspace path: {self.workspace_path}", "WORKSPACE_MGR")

        # Discover all datasets and collections (the workspace root itself is never one)
        parents, collection_paths = self._discover_layout()

        log_debug(f"Discovered {len(parents)} paths:", "WORKSPACE_MGR")
        for p in parents:
            log_debug(f"  - {p.relative_to(self.workspace_path)} (collection={p in collection_paths})",
                      "WORKSPACE_MGR")

        # Create handlers for new datasets (QObjects - must be in main thread!)
        for dataset_path in parents:
            if dataset_path not in self.handlers:
                handler = DatasetHandler(dataset_path, workspace_manager=self)
                self.handlers[dataset_path] = handler

                # Register in global registry
                from backend.services.handler_registry import get_handler_registry
                get_handler_registry().register(dataset_path, handler)

                log_info(f"Created handler for {dataset_path.name}", "[WorkspaceManager]")

        # Remove handlers for deleted datasets
        removed_paths = [p for p in self.handlers.keys() if p not in parents]
        for path in removed_paths:
            log_debug(f"Removed handler for {path.name}", "WORKSPACE_MGR")
            del self.handlers[path]

        # Aggregate stats from all handlers
        infos: List[WorkspaceDatasetInfo] = []
        self.uncached_labels_totals = []
        for handler in self.handlers.values():
            log_debug(f"\nLoading summary for {handler.dataset_path.name}...", "WORKSPACE_MGR")
            # Always force rebuild to get fresh data from disk (sweep_flags may have changed)
            summary = handler.load_summary(force_rebuild=True)
            is_collection = handler.dataset_path in collection_paths
            parent = parents[handler.dataset_path]
            log_debug(f"  {handler.dataset_path.name}: is_collection={is_collection}, parent={parent}", "WORKSPACE_MGR")
            # A collection's total is the sum of its children (_aggregate_collection_stats).
            cached_labels = None if is_collection else load_labels_summary_cache(handler.dataset_path)
            labels_total = int(cached_labels["total_annotations"]) if cached_labels else None
            if labels_total is None and not is_collection:
                self.uncached_labels_totals.append(handler.dataset_path)
            info = WorkspaceDatasetInfo(
                name=handler.dataset_path.name,
                path=handler.dataset_path,
                stats=summary.to_stats(),
                note=summary.dataset_info.get("note", ""),
                is_collection=is_collection,
                parent=parent,
                labels_total=labels_total or 0,
            )
            infos.append(info)

            log_debug(f"✓ {info.name}: pairs={info.stats.total_pairs}, "
                      f"calib={info.stats.calibration_marked}/{info.stats.calibration_both}, "
                      f"manual={info.stats.tagged_manual}, auto={info.stats.tagged_auto}, "
                      f"removed={info.stats.removed_total}, is_collection={info.is_collection}")

        # Aggregate children stats into collections
        self._aggregate_collection_stats(infos)

        log_debug(f"\nFinal result: {len(infos)} infos", "WORKSPACE_MGR")
        for info in infos:
            log_debug(f"  - {info.name}: is_collection={info.is_collection}, parent={info.parent}, pairs={info.stats.total_pairs}", "WORKSPACE_MGR")
        log_debug("===== scan_workspace END =====\n", "WORKSPACE_MGR")

        return infos

    def fill_labels_totals(self, infos: List[WorkspaceDatasetInfo], totals: Dict[Path, int]) -> None:
        """Set the label totals derived for uncached_labels_totals and re-sum the collections."""
        for info in infos:
            if info.path in totals:
                info.labels_total = totals[info.path]
        self._aggregate_collection_stats(infos)

    def _aggregate_collection_stats(self, infos: List[WorkspaceDatasetInfo]) -> None:
        """Aggregate stats and label totals from children into their parent collections."""
        from backend.services.stats_manager import DatasetStats

        # Group by parent
        children_by_parent: Dict[str, List[WorkspaceDatasetInfo]] = {}
        for info in infos:
            if info.parent:
                children_by_parent.setdefault(info.parent, []).append(info)

        # Every collection from the layout has at least one child dataset.
        for info in infos:
            if info.is_collection:
                children = children_by_parent[info.name]
                # Merge children stats - collections should ONLY show aggregated data
                merged_stats = DatasetStats()
                for child in children:
                    merged_stats.merge(child.stats)

                # REPLACE collection stats entirely with merged stats from children
                info.stats = merged_stats
                info.labels_total = sum(child.labels_total for child in children)

                log_debug(f"Updated collection {info.name}: "
                          f"pairs={info.stats.total_pairs} (aggregated from {len(children)} children)")

    def _discover_layout(self) -> Tuple[Dict[Path, Optional[str]], Set[Path]]:
        """Discover the workspace's datasets and collections through discover_workspace.

        Returns every discovered folder mapped to its parent collection name (None for a
        standalone dataset or a collection), and the set of collection folders. Records the
        reserved-name folders it skipped in skipped_reserved for the workspace banner.
        """
        layout = discover_workspace(self.workspace_path)
        self.skipped_reserved = layout.skipped_reserved
        for name in layout.skipped_reserved:
            log_warning(f"Skipping '{name}': {reserved_name_reason(name)}", "WORKSPACE_MGR")

        parents: Dict[Path, Optional[str]] = {path: None for path in layout.standalone}
        collection_paths: Set[Path] = set()
        for name, children in layout.collections.items():
            parents.update((child, name) for child in children)
            collection_path = self.workspace_path / name
            parents[collection_path] = None
            collection_paths.add(collection_path)
        return parents, collection_paths

    def notify_dataset_changed(self, dataset_path: Path) -> None:
        """
        Called by handlers when dataset data changes.
        Calls on_dataset_changed on the manager's thread (see datasetChanged).
        Thread-safe: Can be called from any thread.
        """
        if is_debug_enabled("workspace"):
            log_debug(f"Dataset changed: {dataset_path.name}", "WorkspaceManager")
        self.datasetChanged.emit(dataset_path)

        # TODO: Optionally invalidate .workspace_index.json
        # For now, we can skip workspace index entirely and aggregate on-demand

    @pyqtSlot(object)
    def _deliver_dataset_changed(self, dataset_path: Path) -> None:
        if self._on_dataset_changed is not None:
            self._on_dataset_changed(dataset_path)

    def flush_all(self) -> None:
        """Force flush all handlers (called on GUI close)."""
        log_debug(f"Flushing all {len(self.handlers)} handlers", "WORKSPACE_MGR")

        for handler in self.handlers.values():
            handler.force_flush()

        log_debug("Flush complete", "WORKSPACE_MGR")

    def get_handler(self, dataset_path: Path) -> Optional[DatasetHandler]:
        """Get handler for specific dataset path."""
        return self.handlers.get(dataset_path)

    def create_handler(self, dataset_path: Path) -> DatasetHandler:
        """Create and register a new handler for dataset."""
        if dataset_path in self.handlers:
            return self.handlers[dataset_path]

        handler = DatasetHandler(dataset_path, workspace_manager=self)
        self.handlers[dataset_path] = handler

        log_debug(f"Created handler for {dataset_path.name}", "WORKSPACE_MGR")

        return handler

    def regenerate_all_summaries(self) -> int:
        """Force rebuild all summary caches from filesystem and full caches."""
        log_info(f"Regenerating all summary caches for {len(self.handlers)} handlers", "WORKSPACE_MGR")

        count = 0
        for handler in self.handlers.values():
            # Force rebuild
            handler.load_summary(force_rebuild=True)
            handler.force_flush()
            count += 1

        log_info(f"Regenerated {count} summary caches", "WORKSPACE_MGR")

        return count
