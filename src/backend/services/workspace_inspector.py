"""Helpers to inspect workspace datasets and persist per-dataset notes."""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from backend.services.cache_service import (empty_dataset_entry,
                                            load_dataset_cache_file,
                                            save_dataset_cache_file)
from backend.services.stats_manager import DatasetStats
from backend.services.summary_derivation import derive_summary_from_entry
from backend.utils.cache import DatasetCache
from common.dict_helpers import get_dict_path, normalize_int_dict
from common.log_utils import log_debug, log_perf
from common.yaml_utils import load_yaml
from config import get_config

if TYPE_CHECKING:
    from backend.services.thread_pool_manager import ThreadPoolManager

try:
    from backend.services.thread_pool_manager import get_thread_pool_manager
except ImportError:
    get_thread_pool_manager = None  # type: ignore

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
    if not workspace_dir.exists() or not workspace_dir.is_dir():
        return []
    cached = _workspace_cache.get(workspace_dir)
    sig = _workspace_signature(workspace_dir)
    if cached and cached.get("sig") == sig:
        log_perf(f"scan_workspace cache hit: {workspace_dir}", "perf:workspace")
        entries_obj = cached.get("entries", [])
        if isinstance(entries_obj, list):
            return entries_obj
        return []
    start = time.perf_counter()
    entries: List[WorkspaceDatasetInfo] = []
    dataset_infos: Dict[str, WorkspaceDatasetInfo] = {}
    futures: List[Tuple] = []

    dataset_meta: List[Tuple[Path, str, Optional[str]]] = []
    for entry in sorted(p for p in workspace_dir.iterdir() if p.is_dir()):
        # First check if this directory has dataset children (is a collection)
        child_dirs = [p for p in entry.iterdir() if p.is_dir() and _is_dataset_dir(p)]
        if child_dirs:
            # This is a collection - add all children with parent hint
            for child in sorted(child_dirs):
                dataset_meta.append((child, str(child.relative_to(workspace_dir)), entry.name))
                log_debug(f"Added child {child.name} with parent={entry.name}", "WORKSPACE_MGR")
        elif _is_dataset_dir(entry):
            # Standalone dataset (no children)
            dataset_meta.append((entry, str(entry.relative_to(workspace_dir)), None))
            log_debug(f"Added standalone {entry.name} with parent=None", "WORKSPACE_MGR")

    # Use ThreadPoolManager for coordinated resource usage if available
    if get_thread_pool_manager is not None:
        pool_manager = get_thread_pool_manager()
        max_workers = pool_manager.limits.workspace_scan
    else:
        max_workers = _scan_workers()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for path, rel, parent in dataset_meta:
            futures.append((executor.submit(collect_dataset_info, path, parent), rel))

        for future, rel in futures:
            info = future.result()
            if not info:
                continue
            dataset_infos[rel] = info

    # Build collections from dataset infos
    collections: Dict[str, List[WorkspaceDatasetInfo]] = {}
    standalone_datasets: List[WorkspaceDatasetInfo] = []

    log_debug(f"Building collections dict from {len(dataset_infos)} dataset_infos", "WORKSPACE_MGR")

    for info in dataset_infos.values():
        if info.parent:
            collections.setdefault(info.parent, []).append(info)
            log_debug(f"Added {info.name} to collection {info.parent}", "WORKSPACE_MGR")
        elif not info.is_collection:
            # Dataset without parent = standalone
            standalone_datasets.append(info)
            log_debug(f"Added {info.name} as standalone", "WORKSPACE_MGR")

    # Add entries in order: collections+children, then standalone datasets
    log_debug(f"Processing {len(collections)} collections", "WORKSPACE_MGR")
    for coll_name, coll_children in collections.items():
        log_debug(f"Collection {coll_name} has {len(coll_children)} children", "WORKSPACE_MGR")

    for entry in sorted(p for p in workspace_dir.iterdir() if p.is_dir()):
        # Check if this directory has children (is a collection)
        children = collections.get(entry.name, [])
        if children:
            # This is a collection - aggregate and add with children
            log_debug(f"Creating collection entry for {entry.name} with {len(children)} children", "WORKSPACE_MGR")
            collection_info = _aggregate_collection(entry, children)
            entries.append(collection_info)
            entries.extend(children)
            continue
        # If not a collection and not a dataset dir, skip
        if not _is_dataset_dir(entry):
            continue

    # Add standalone datasets at the end
    entries.extend(sorted(standalone_datasets, key=lambda x: x.name))

    _workspace_cache[workspace_dir] = {"sig": sig, "entries": entries}
    log_perf(f"scan_workspace built {len(entries)} entries in {time.perf_counter() - start:.3f}s","perf:workspace")
    return entries


def collect_dataset_info(dataset_dir: Path, parent: Optional[str] = None) -> WorkspaceDatasetInfo | None:
    """Collect dataset info from filesystem/cache.

    Uses derive_summary_from_entry() for consistency - single source of truth.
    """
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        return None
    if not _is_dataset_dir(dataset_dir):
        return None
    start = time.perf_counter()
    cache_path = dataset_dir / get_config().dataset_cache_filename
    cache_entry: DatasetCache = load_dataset_cache_file(cache_path)
    cache_mtime = cache_path.stat().st_mtime if cache_path.exists() else 0.0

    # Check if we can use cached shortcut
    quick_sig = _quick_signature(dataset_dir)
    cached_sig = cache_entry.get("workspace_sig") if isinstance(cache_entry, dict) else None
    if cached_sig and abs(float(cached_sig) - quick_sig) < 1e-6:
        info = _build_info_from_cache(cache_entry, dataset_dir, parent)
        if info:
            log_perf(f"dataset {dataset_dir.name}: cache_shortcut=True in {time.perf_counter() - start:.3f}s", "perf:workspace")
            return info

    # Cache miss - ensure total_pairs is updated
    cache_valid = cache_mtime >= _dataset_signature(dataset_dir)
    total_pairs, pairs_dirty = _load_total_pairs(dataset_dir, cache_entry, cache_valid)
    if pairs_dirty:
        cache_entry["total_pairs"] = total_pairs

    # Update workspace signature
    cache_entry["workspace_sig"] = quick_sig
    if pairs_dirty:
        save_dataset_cache_file(cache_path, cache_entry)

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
        labels_total=_load_labels_total(dataset_dir),
    )
    log_perf(
        f"dataset {dataset_dir.name}: pairs={stats.total_pairs} removed={stats.removed_total} "
        f"calib={stats.calibration_marked} cache_valid={cache_valid} in {time.perf_counter() - start:.3f}s",
        "perf:workspace"
    )
    return info


def save_dataset_note(dataset_dir: Path, note: str) -> None:
    cache_path = dataset_dir / get_config().dataset_cache_filename
    entry: DatasetCache = load_dataset_cache_file(cache_path)
    if not isinstance(entry, dict):
        entry = empty_dataset_entry()
    entry["note"] = note.strip()
    save_dataset_cache_file(cache_path, entry)


def _load_dataset_note(dataset_dir: Path) -> str:
    cache_path = dataset_dir / get_config().dataset_cache_filename
    entry: DatasetCache = load_dataset_cache_file(cache_path)
    note = entry.get("note") if isinstance(entry, dict) else ""
    return note if isinstance(note, str) else ""


def _load_total_pairs(dataset_dir: Path, cache_entry: DatasetCache, cache_valid: bool) -> tuple[int, bool]:
    """Count total image pairs from filesystem.

    NOTE: total_pairs is NOT persisted to YAML (derived from filesystem).
    Always counts from filesystem for accuracy.
    """
    total_pairs = _quick_count_pairs(dataset_dir)
    cache_entry["total_pairs"] = total_pairs  # Update in-memory cache
    return total_pairs, False  # Never dirty (not persisted)


# Folders that should NOT be treated as datasets even if they have lwir/visible structure
_EXCLUDED_DATASET_NAMES = frozenset({
    "labels",
    "corners",
    "calibration",
    "calibration_corners",
    "annotations",
    "masks",
    "output",
    "outputs",
    "results",
    "to_delete",
    "trash",
    ".trash",
})


def _is_dataset_dir(path: Path) -> bool:
    """Check if path is a valid dataset directory (has lwir/ and visible/ subdirs).

    Excludes special folders like 'labels', 'corners', 'calibration' etc.
    """
    # Exclude special folder names
    if path.name.lower() in _EXCLUDED_DATASET_NAMES:
        return False
    return (path / "lwir").is_dir() and (path / "visible").is_dir()


def _workspace_signature(workspace_dir: Path) -> float:
    """Compute signature for workspace based on directory mtimes."""
    try:
        mtimes = [workspace_dir.stat().st_mtime]
        for entry in workspace_dir.iterdir():
            if not entry.is_dir():
                continue
            try:
                mtimes.append(entry.stat().st_mtime)
            except OSError:
                continue
            if _is_dataset_dir(entry):
                mtimes.append(_dataset_signature(entry))
                continue
            for child in entry.iterdir():
                if child.is_dir() and _is_dataset_dir(child):
                    mtimes.append(_dataset_signature(child))
        return max(mtimes)
    except OSError:
        return 0.0


def _dataset_signature(dataset_dir: Path) -> float:
    try:
        mtimes = [dataset_dir.stat().st_mtime]
        # Watch the cache files too: marks/sweep-flag/calibration changes rewrite
        # .image_labels.yaml without moving any image, so folder mtimes alone would
        # not change and the workspace-table cache would serve a stale row. (Mirrors
        # _quick_signature, which already watches these.)
        for cache_name in (get_config().dataset_cache_filename, get_config().labels_summary_cache_filename):
            cache_path = dataset_dir / cache_name
            if cache_path.exists():
                try:
                    mtimes.append(cache_path.stat().st_mtime)
                except OSError:
                    pass
        for folder in (
            dataset_dir / "lwir",
            dataset_dir / "visible",
            dataset_dir / "to_delete",
            dataset_dir / "to_delete" / "lwir",
            dataset_dir / "to_delete" / "visible",
            dataset_dir / "to_delete" / "reasons",
            dataset_dir / "labels",
            dataset_dir / "labels" / "lwir",
            dataset_dir / "labels" / "visible",
        ):
            if folder.exists():
                try:
                    mtimes.append(folder.stat().st_mtime)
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


_workspace_cache: Dict[Path, Dict[str, object]] = {}


def invalidate_workspace_cache(workspace_dir: Path) -> None:
    """Invalidate workspace cache so it rescans on next access.

    Call this after modifying dataset statistics (marks, calibration, etc.)
    to ensure workspace panel shows updated data.
    """

    if workspace_dir in _workspace_cache:
        log_debug(f"Removing workspace from memory cache: {workspace_dir.name}", "CacheInvalidate")
        del _workspace_cache[workspace_dir]


def _quick_signature(dataset_dir: Path) -> float:
    try:
        sigs = [dataset_dir.stat().st_mtime]
        for cache_name in (get_config().dataset_cache_filename, get_config().labels_summary_cache_filename):
            cache_path = dataset_dir / cache_name
            if cache_path.exists():
                try:
                    sigs.append(cache_path.stat().st_mtime)
                except OSError:
                    pass
        for sub in (dataset_dir / "lwir", dataset_dir / "visible",
                    dataset_dir / "labels", dataset_dir / "labels" / "lwir",
                    dataset_dir / "labels" / "visible"):
            try:
                sigs.append(sub.stat().st_mtime)
            except OSError:
                continue
        return max(sigs)
    except OSError:
        return 0.0


def _quick_count_pairs(dataset_dir: Path) -> int:
    try:
        lwir_dir = dataset_dir / "lwir"
        vis_dir = dataset_dir / "visible"
        if not lwir_dir.exists() or not vis_dir.exists():
            return 0

        def _bases(root: Path, type_dir: str) -> set:
            bases = set()
            for cur, dirs, files in os.walk(root):
                dirs[:] = [d for d in dirs if d not in {"to_delete", "reasons"}]
                for name in files:
                    suffix = Path(name).suffix.lower()
                    if suffix not in {".jpg", ".jpeg", ".png"}:
                        continue
                    rel_parent = Path(cur).relative_to(root)
                    stem = Path(name).stem
                    if stem.startswith(f"{type_dir}_"):
                        stem = stem[len(type_dir) + 1 :]
                    base = str(rel_parent / stem) if rel_parent != Path(".") else stem
                    bases.add(base)
            return bases

        lwir_bases = _bases(lwir_dir, "lwir")
        vis_bases = _bases(vis_dir, "visible")
        return len(lwir_bases | vis_bases)
    except OSError:
        return 0


def _build_info_from_cache(cache_entry: DatasetCache, dataset_dir: Path, parent: Optional[str]) -> Optional[WorkspaceDatasetInfo]:
    """Build WorkspaceDatasetInfo from cache entry using derive_summary_from_entry().

    This ensures consistency: summary is DERIVED from entry, not manually computed.
    """
    if not isinstance(cache_entry, dict):
        return None

    # ✅ Use derive_summary_from_entry() for consistency (single source of truth)
    summary_dict = derive_summary_from_entry(cache_entry)

    # Extract stats dict directly - much simpler!
    stats_data = get_dict_path(summary_dict, "stats", {}, expected_type=dict) or {}
    stats = DatasetStats(stats_data)

    # Note from dataset_info
    note = get_dict_path(summary_dict, "dataset_info.note", "", expected_type=str) or ""

    return WorkspaceDatasetInfo(
        name=dataset_dir.name,
        path=dataset_dir,
        note=note,
        parent=parent,
        stats=stats,
        labels_total=_load_labels_total(dataset_dir),
    )


def _reason_files(dataset_dir: Path) -> List[Path]:
    reasons_dir = dataset_dir / "to_delete" / "reasons"
    if not reasons_dir.exists() or not reasons_dir.is_dir():
        return []
    return [p for p in reasons_dir.glob("*.yaml") if p.is_file()]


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


def _scan_workers() -> int:
    cpu = os.cpu_count() or 2
    return max(2, min(8, cpu))


def _load_labels_total(dataset_dir: Path) -> int:
    """Read total annotation count, deriving from disk if cache is absent.

    Fast path: read from ``.labels_summary_cache.yaml``.
    Slow path (cache miss): derive from label YAML files and persist cache
    so subsequent scans are instant.  This runs inside a ThreadPoolExecutor
    worker, so it won't block the UI.
    """
    from backend.services.labels.label_summary_derivation import (
        derive_labels_summary_from_disk,
        save_labels_summary_cache,
    )

    cache_path = dataset_dir / get_config().labels_summary_cache_filename
    if cache_path.exists():
        try:
            data = load_yaml(cache_path)
            if isinstance(data, dict):
                return int(data.get("total_annotations", 0))
        except Exception:  # noqa: BLE001
            pass

    # Cache miss — derive from disk and persist
    try:
        summary = derive_labels_summary_from_disk(dataset_dir)
        total = int(summary.get("total_annotations", 0))
        if total > 0:
            save_labels_summary_cache(dataset_dir, summary)
        return total
    except Exception:  # noqa: BLE001
        return 0


