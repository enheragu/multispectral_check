"""Helpers to inspect workspace datasets and persist per-dataset notes."""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.dataset_layout import (WORKSPACE_SIGNATURE_PATHS, WORKSPACE_SIGNATURE_TREES,
                                    WorkspaceLayout, discover_workspace, is_dataset_dir)
from backend.dataset_loader import list_channel_bases
from backend.services.cache_service import (SaveBase, SaveOutcome, empty_dataset_entry,
                                            load_dataset_cache_file,
                                            save_dataset_cache_file)
from backend.services.stats_manager import DatasetStats
from backend.services.summary_derivation import derive_summary_from_entry
from backend.services.thread_pool_manager import get_thread_pool_manager
from common.dict_helpers import get_dict_path
from common.log_utils import log_debug, log_perf
from config import get_config

# NOTE: We intentionally DON'T cache workspace index to disk.
# Reason: Workspace scanning is fast (reads .summary_cache.yaml from each dataset)
# and a disk cache would duplicate data, causing synchronization issues.
# See DESIGN_PHILOSOPHY.md: "Don't duplicate data"


@dataclass
class WorkspaceDatasetInfo:
    """Information about a dataset or collection in the workspace."""
    name: str
    path: Path
    note: str = ""
    is_collection: bool = False
    children: List["WorkspaceDatasetInfo"] = field(default_factory=list)
    parent: Optional[str] = None
    stats: DatasetStats = field(default_factory=DatasetStats)
    labels_total: int = 0


def scan_workspace(workspace_dir: Path) -> List[WorkspaceDatasetInfo]:
    """Return the workspace table rows: each collection followed by its children, then the
    standalone datasets. The datasets come from discover_workspace."""
    if not workspace_dir.is_dir():
        return []
    layout = discover_workspace(workspace_dir)
    sig = _workspace_signature(layout)
    cached = _workspace_cache.get(workspace_dir)
    if cached and cached["layout"] == layout and cached["sig"] == sig:
        log_perf(f"scan_workspace cache hit: {workspace_dir}", "perf:workspace")
        return cached["entries"]
    start = time.perf_counter()

    # (dataset dir, parent collection name); a standalone dataset has no parent.
    dataset_meta: List[Tuple[Path, Optional[str]]] = [
        (child, name) for name, children in layout.collections.items() for child in children
    ]
    dataset_meta.extend((path, None) for path in layout.standalone)

    max_workers = get_thread_pool_manager().limits.workspace_scan
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(collect_dataset_info, path, parent) for path, parent in dataset_meta]
        infos = [info for info in (future.result() for future in futures) if info]

    # Rows in order: each collection (aggregated) followed by its children, then standalone datasets.
    entries: List[WorkspaceDatasetInfo] = []
    for name in layout.collections:
        children = [info for info in infos if info.parent == name]
        if children:
            log_debug(f"Creating collection entry for {name} with {len(children)} children", "WORKSPACE_MGR")
            entries.append(_aggregate_collection(workspace_dir / name, children))
            entries.extend(children)
    entries.extend(info for info in infos if info.parent is None)

    _workspace_cache[workspace_dir] = {"layout": layout, "sig": sig, "entries": entries}
    log_perf(f"scan_workspace built {len(entries)} entries in {time.perf_counter() - start:.3f}s","perf:workspace")
    return entries


def collect_dataset_info(dataset_dir: Path, parent: Optional[str] = None) -> WorkspaceDatasetInfo | None:
    """Collect dataset info from filesystem/cache.

    Uses derive_summary_from_entry() for consistency - single source of truth.
    """
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        return None
    if not is_dataset_dir(dataset_dir):
        return None
    start = time.perf_counter()
    cache_entry, _ = load_dataset_cache_file(dataset_dir / get_config().dataset_cache_filename)
    # total_pairs is never persisted: always counted on disk, in memory only.
    cache_entry["total_pairs"] = _quick_count_pairs(dataset_dir)

    # Derive summary and build info (single source of truth)
    summary_dict = derive_summary_from_entry(cache_entry)
    stats_data = get_dict_path(summary_dict, "stats", {}, expected_type=dict) or {}
    stats = DatasetStats(stats_data)
    note = get_dict_path(summary_dict, "dataset_info.note", "", expected_type=str) or ""

    info = WorkspaceDatasetInfo(
        name=dataset_dir.name,
        path=dataset_dir,
        note=note,
        parent=parent,
        stats=stats,
        labels_total=load_labels_total(dataset_dir, persist=False),
    )
    log_perf(
        f"dataset {dataset_dir.name}: pairs={stats.total_pairs} removed={stats.removed_total} "
        f"calib={stats.calibration_marked} in {time.perf_counter() - start:.3f}s",
        "perf:workspace"
    )
    return info


def save_dataset_note(dataset_dir: Path, note: str) -> SaveOutcome:
    """Save a dataset's note on top of its cache file as it is on disk now.

    The entry is read here just before the save and is its own holder (SaveBase): a viewer
    that stopped saving the dataset after a conflict stays refused, and the note lands on
    top of the other program's version.
    """
    cache_path = dataset_dir / get_config().dataset_cache_filename
    entry, stamp = load_dataset_cache_file(cache_path)
    if not isinstance(entry, dict):
        entry = empty_dataset_entry()
    entry["note"] = note.strip()
    return save_dataset_cache_file(cache_path, entry, SaveBase(stamp))


def _load_dataset_note(dataset_dir: Path) -> str:
    cache_path = dataset_dir / get_config().dataset_cache_filename
    entry, _ = load_dataset_cache_file(cache_path)
    note = entry.get("note") if isinstance(entry, dict) else ""
    return note if isinstance(note, str) else ""


def _workspace_signature(layout: WorkspaceLayout) -> float:
    """Return the newest mtime among the workspace's datasets.

    Structural changes (a dataset added, removed or moved) change the layout itself, which the
    cache compares as well; the mtimes catch changes inside a dataset.
    """
    return max((_dataset_signature(path) for path in layout.dataset_dirs()), default=0.0)


def _dataset_signature(dataset_dir: Path) -> float:
    try:
        mtimes = [dataset_dir.stat().st_mtime]
        # The watched paths and why: WORKSPACE_SIGNATURE_PATHS and WORKSPACE_SIGNATURE_TREES.
        watched = [dataset_dir / relative for relative in WORKSPACE_SIGNATURE_PATHS]
        for relative in WORKSPACE_SIGNATURE_TREES:
            watched.extend(_subfolder_tree(dataset_dir / relative))
        for path in watched:
            if path.exists():
                try:
                    mtimes.append(path.stat().st_mtime)
                except OSError:
                    pass
        for yaml_path in _reason_files(dataset_dir):
            try:
                mtimes.append(yaml_path.stat().st_mtime)
            except OSError:
                continue
        return max(mtimes)
    except OSError:
        return 0.0


def _subfolder_tree(root: Path) -> List[Path]:
    """Return root and every folder below it, symlinks not followed (root even if missing).

    DirEntry.is_dir(follow_symlinks=False) takes the type from the listing (d_type), so the
    per-image files are skipped with no stat each; on a filesystem that does not report
    d_type it is one lstat per entry. Listing the folders is the cost (WORKSPACE_SIGNATURE_TREES).
    """
    folders = [root]
    for folder in folders:  # grows while it is read: breadth first
        try:
            with os.scandir(folder) as entries:
                folders.extend(Path(entry.path) for entry in entries if entry.is_dir(follow_symlinks=False))
        except OSError:
            continue
    return folders


_workspace_cache: Dict[Path, Dict[str, Any]] = {}


def invalidate_workspace_cache(workspace_dir: Path) -> None:
    """Invalidate workspace cache so it rescans on next access.

    Call this after modifying dataset statistics (marks, calibration, etc.)
    to ensure workspace panel shows updated data.
    """

    if workspace_dir in _workspace_cache:
        log_debug(f"Removing workspace from memory cache: {workspace_dir.name}", "CacheInvalidate")
        del _workspace_cache[workspace_dir]


def _quick_count_pairs(dataset_dir: Path) -> int:
    """Count the dataset's image pairs on disk: the union of both channels' bases."""
    return len(list_channel_bases(dataset_dir, "lwir") | list_channel_bases(dataset_dir, "visible"))


def _reason_files(dataset_dir: Path) -> List[Path]:
    reasons_dir = dataset_dir / get_config().to_delete_dir / "reasons"
    if not reasons_dir.exists() or not reasons_dir.is_dir():
        return []
    return [p for p in reasons_dir.rglob("*.yaml") if p.is_file()]


def _aggregate_collection(collection_dir: Path, children: List[WorkspaceDatasetInfo]) -> WorkspaceDatasetInfo:
    """Aggregate collection info from children by merging stats.

    Uses DatasetStats.merge() for proper aggregation (sums ints, ORs bools).
    """

    child_names = [c.name for c in children]
    log_debug(f"Collection {collection_dir.name}: aggregating from {len(children)} children: {child_names}", "INSPECTOR")

    # Create collection stats by merging all children
    collection_stats = DatasetStats()
    labels_total = 0
    for child in children:
        collection_stats.merge(child.stats)
        labels_total += child.labels_total

    log_debug(f"Collection {collection_dir.name}: aggregated - "
              f"pairs={collection_stats.total_pairs}, "
              f"manual={collection_stats.tagged_manual}, "
              f"auto={collection_stats.tagged_auto}", "INSPECTOR")

    return WorkspaceDatasetInfo(
        name=collection_dir.name,
        path=collection_dir,
        note="",
        is_collection=True,
        children=children,
        parent=None,
        stats=collection_stats,
        labels_total=labels_total,
    )


# NOTE: _load_workspace_index and _save_workspace_index removed.
# We no longer cache workspace index to disk - scanning is fast enough
# and the disk cache was causing synchronization issues.


def load_labels_total(dataset_dir: Path, *, persist: bool = True) -> int:
    """Total annotation count of a dataset, from get_labels_summary (cache, else derived).

    persist=False writes nothing: scan_workspace reads it in its worker threads and holds
    no dataset lock, and on a cache miss it skips the suggestion files (review counts),
    which the total does not need. The workspace panel's background job, which fills the
    totals WorkspaceManager.scan_workspace found uncached, persists the derived summaries
    in full (unless another process holds the dataset) so the next scans read the cache.
    """
    from backend.services.labels.label_summary_derivation import get_labels_summary

    summary = get_labels_summary(dataset_dir, persist=persist, review=persist)
    return int(summary["total_annotations"])


