"""Helpers to inspect workspace datasets and persist per-dataset notes."""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.dataset_layout import (CHANNEL_DIR_NAMES, MANAGED_SUBDIRS, WORKSPACE_SIGNATURE_PATHS,
                                    WORKSPACE_SIGNATURE_TREES, WorkspaceLayout, discover_workspace,
                                    has_channel_dir, is_dataset_dir, is_reserved_dir_name)
from backend.dataset_loader import list_channel_bases
from backend.services.cache_service import (SaveOutcome, load_dataset_cache_file,
                                            save_dataset_note_entry)
from backend.services.labels.label_summary_derivation import (get_labels_summary,
                                                              load_labels_summary_cache)
from backend.services.stats_manager import DatasetStats
from backend.services.summary_derivation import derive_summary_from_entry
from backend.services.thread_pool_manager import get_thread_pool_manager
from common.dict_helpers import get_dict_path
from common.log_utils import log_debug, log_perf
from config import get_config

# The scan is never cached on disk: it reads each dataset's own cache file, and a copy of the
# rows on disk would only go stale. scan_workspace keeps its last rows in memory
# (_workspace_cache) while the workspace signature stays the same.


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
    # No label summary cache, and the scan did not derive the total (scan_workspace with
    # derive_labels=False): labels_total is 0 until fill_labels_totals sets it.
    labels_pending: bool = False


def scan_workspace(workspace_dir: Path, *, layout: Optional[WorkspaceLayout] = None,
                   derive_labels: bool = True) -> List[WorkspaceDatasetInfo]:
    """Return the workspace table rows: each collection followed by its children, then the
    standalone datasets.

    The one workspace scan, for the workspace table, the export dialog, the viewer's
    background scan and the sweep log. The datasets come from discover_workspace (``layout``:
    its result, when the caller already has it). Each dataset's cache file is read
    (load_dataset_cache_file) and its stats derived (derive_summary_from_entry) in worker
    threads; nothing is written.

    derive_labels=False, for a caller on the UI thread (the workspace table), reads the label
    totals from the label summary caches only: deriving a missing one reads every label file.
    A dataset without one gets labels_pending, for the caller to derive its total off the UI
    thread (load_labels_total) and fill_labels_totals. Such a scan neither uses nor keeps the
    rows in memory.
    """
    if not workspace_dir.is_dir():
        return []
    if layout is None:
        layout = discover_workspace(workspace_dir)
    sig = _workspace_signature(layout)
    cached = _workspace_cache.get(workspace_dir)
    if derive_labels and cached and cached["layout"] == layout and cached["sig"] == sig:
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
        futures = [executor.submit(collect_dataset_info, path, parent, derive_labels=derive_labels)
                   for path, parent in dataset_meta]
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

    if derive_labels:
        _workspace_cache[workspace_dir] = {"layout": layout, "sig": sig, "entries": entries}
    log_perf(f"scan_workspace built {len(entries)} entries in {time.perf_counter() - start:.3f}s","perf:workspace")
    return entries


def collect_dataset_info(dataset_dir: Path, parent: Optional[str] = None, *,
                         derive_labels: bool = True) -> WorkspaceDatasetInfo | None:
    """Collect dataset info from filesystem/cache.

    Uses derive_summary_from_entry() for consistency - single source of truth. The label
    total as scan_workspace says (``derive_labels``).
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
    if derive_labels:
        labels_total, labels_pending = load_labels_total(dataset_dir, persist=False), False
    else:
        cached_labels = load_labels_summary_cache(dataset_dir)
        labels_total = int(cached_labels["total_annotations"]) if cached_labels else 0
        labels_pending = cached_labels is None

    info = WorkspaceDatasetInfo(
        name=dataset_dir.name,
        path=dataset_dir,
        note=note,
        parent=parent,
        stats=stats,
        labels_total=labels_total,
        labels_pending=labels_pending,
    )
    log_perf(
        f"dataset {dataset_dir.name}: pairs={stats.total_pairs} removed={stats.removed_total} "
        f"calib={stats.calibration_marked} in {time.perf_counter() - start:.3f}s",
        "perf:workspace"
    )
    return info


def save_dataset_note(dataset_dir: Path, note: str) -> SaveOutcome:
    """Save a dataset's note, and only the note, on top of its cache file as it is on disk now
    (cache_service.save_dataset_note_entry): the saves of the entries held elsewhere in this
    process keep it, a viewer that stopped saving the dataset after a conflict stays refused,
    and a file that cannot be read is kept as it is ('unreadable', nothing written).
    """
    return save_dataset_note_entry(dataset_dir / get_config().dataset_cache_filename, note.strip())


def _cache_file_removable(cache_path: Path) -> bool:
    """Whether a dataset cache file holds nothing of a person's: it can be read and has no note.
    One that cannot be read may hold anything (a note, marks), so it stays."""
    entry, base = load_dataset_cache_file(cache_path)
    return base.unreadable is None and not entry["note"].strip()


def _load_dataset_note(dataset_dir: Path) -> str:
    cache_path = dataset_dir / get_config().dataset_cache_filename
    entry, _ = load_dataset_cache_file(cache_path)
    note = entry.get("note") if isinstance(entry, dict) else ""
    return note if isinstance(note, str) else ""


@dataclass(frozen=True)
class RemovableDatasetDir:
    """A dataset folder that "Clear empty dataset folders" may delete, and its entries
    ("lwir/", ".image_labels.yaml") with the file browsers' files at any depth
    ("lwir/Thumbs.db"): what deleting it removes, as the confirmation lists it."""
    path: Path
    contents: Tuple[str, ...]


# The files a file browser leaves in the folders it shows (macOS Finder, Windows Explorer):
# they hold nothing of a dataset. Exactly these two names; any other file keeps a folder.
_FILE_BROWSER_FILES = frozenset({".DS_Store", "Thumbs.db"})


def _removable_app_files() -> frozenset:
    """The files the app writes in a dataset folder that hold only derived state, regenerated
    when the dataset opens: deleting them loses nothing. The cache file also holds the
    dataset note, checked on its own (removable_dataset_contents)."""
    config = get_config()
    return frozenset({
        config.dataset_cache_filename,
        config.summary_cache_filename,
        config.labels_summary_cache_filename,
        config.calibration_errors_filename,
        config.calibration_report_cache_filename,
        config.dataset_lock_filename,
    })


def _file_browser_files_below(folder: Path, *, datasets_allowed: bool) -> Optional[List[str]]:
    """The file browsers' files (_FILE_BROWSER_FILES) at any depth in ``folder``, as paths
    relative to its parent, when it holds nothing else: no other file, no link, and, unless
    ``datasets_allowed`` (a folder the dataset manages, such as to_delete/ with its channel
    subfolders), no dataset folder. None when it holds something else."""
    found: List[str] = []
    for current, dirs, files in os.walk(folder):
        current_path = Path(current)
        for name in files:
            path = current_path / name
            if name not in _FILE_BROWSER_FILES or path.is_symlink() or not path.is_file():
                return None
            found.append(path.relative_to(folder.parent).as_posix())
        if any((current_path / name).is_symlink() for name in dirs):
            return None
        if not datasets_allowed and any(name in CHANNEL_DIR_NAMES for name in dirs):
            return None
    return sorted(found)


def removable_dataset_contents(folder: Path) -> Optional[Tuple[str, ...]]:
    """The entries of dataset folder ``folder`` when deleting it loses nothing; None otherwise.

    Deleting it loses nothing when everything in it is the app's: empty folders (channel,
    trash, labels or calibration folders left empty) and the cache files that are rebuilt
    when a dataset opens (_removable_app_files), the dataset cache without a note; or the
    files a file browser leaves in any folder (.DS_Store and Thumbs.db, those two names only),
    which are listed too. Anything else keeps it: an image of any format, a metadata or label
    file, a computed calibration, a trash record, a conflict copy, a link, a file of another
    program (LiDAR, odometry, a README), a note (or a dataset cache that cannot be read, which
    may hold one), or a child dataset (even an empty one: its own folder is offered on its own).
    """
    app_files = _removable_app_files()
    contents: List[str] = []
    try:
        entries = sorted(folder.iterdir())
    except OSError:
        return None
    for entry in entries:
        if entry.is_symlink():
            return None
        if entry.is_dir():
            inside = _file_browser_files_below(entry, datasets_allowed=entry.name in MANAGED_SUBDIRS)
            if inside is None:
                return None
            contents.extend([f"{entry.name}/", *inside])
        elif entry.name in app_files:
            if entry.name == get_config().dataset_cache_filename and not _cache_file_removable(entry):
                return None
            contents.append(entry.name)
        elif entry.name in _FILE_BROWSER_FILES and entry.is_file():
            contents.append(entry.name)
        else:
            return None
    return tuple(contents)


def find_removable_dataset_dirs(root: Path) -> List[RemovableDatasetDir]:
    """The dataset folders (an lwir/ or visible/ subfolder) under ``root``, ``root`` included,
    that "Clear empty dataset folders" may delete (removable_dataset_contents).

    A dataset folder that must stay is searched for removable child datasets; reserved and
    linked folders and the folders a dataset manages (channels, trash, labels, calibration)
    are not searched. A removable folder is listed alone, whatever it holds.
    """
    found: List[RemovableDatasetDir] = []
    stack: List[Path] = [Path(root)]
    visited: set = set()
    while stack:
        current = stack.pop()
        if current in visited or not current.is_dir():
            continue
        visited.add(current)
        is_dataset = has_channel_dir(current)
        if is_dataset:
            contents = removable_dataset_contents(current)
            if contents is not None:
                found.append(RemovableDatasetDir(current, contents))
                continue
        try:
            children = list(current.iterdir())
        except OSError:
            continue
        for child in children:
            if (child.is_dir() and not child.is_symlink() and not is_reserved_dir_name(child.name)
                    and not (is_dataset and child.name in MANAGED_SUBDIRS)):
                stack.append(child)
    return sorted(found, key=lambda item: item.path)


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
        note=_load_dataset_note(collection_dir),  # the table's note editor saves it there too
        is_collection=True,
        children=children,
        parent=None,
        stats=collection_stats,
        labels_total=labels_total,
    )


def fill_labels_totals(infos: List[WorkspaceDatasetInfo], totals: Dict[Path, int]) -> None:
    """Set the label totals derived for the rows scan_workspace left labels_pending
    (dataset folder -> total), and sum the collections' rows again from their children."""
    for info in infos:
        if info.path in totals:
            info.labels_total = totals[info.path]
            info.labels_pending = False
    for info in infos:
        if info.is_collection:
            info.labels_total = sum(child.labels_total for child in infos if child.parent == info.name)


def load_labels_total(dataset_dir: Path, *, persist: bool = True) -> int:
    """Total annotation count of a dataset, from get_labels_summary (cache, else derived).

    persist=False writes nothing: scan_workspace reads it in its worker threads and holds
    no dataset lock, and on a cache miss it skips the suggestion files (review counts),
    which the total does not need. The workspace panel's background job, which fills the
    totals its scan left labels_pending, persists the derived summaries in full (unless
    another process holds the dataset) so the next scans read the cache.
    """
    summary = get_labels_summary(dataset_dir, persist=persist, review=persist)
    return int(summary["total_annotations"])


