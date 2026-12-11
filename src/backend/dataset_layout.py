"""Dataset layout rules: which folders are datasets, collections or reserved names.

A dataset is a folder with lwir/ and visible/ subfolders. A collection is a folder with at
least one descendant dataset; a dataset that also holds child datasets is a collection, and
every enumeration lists its children, never the dataset itself. Every discovery (workspace
scan, collection children, open_datasets, recents, empty-folder cleanup) uses these
predicates, so a folder is classified the same way everywhere and
discover_workspace(ws).dataset_dirs() equals iter_dataset_dirs(ws). Inside a collection an
image is named "<child key>/<local base>"; namespaced_base builds that name and
split_namespaced_base is the one rule that splits it.

Pure pathlib/os plus the dataset folder names from config: no backend imports, no side effects.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

from config import get_config

_CONFIG = get_config()

# Tool and trash folders: skipped silently.
SYSTEM_DIR_NAMES = frozenset({".git", "__pycache__", _CONFIG.to_delete_dir, "trash", ".trash"})

# Content folders that may hold lwir/ + visible/ subfolders but are never datasets
# (a dataset's labels/{lwir,visible}, labels/suggestions/...). The workspace scan
# skips them with a warning so the user knows why a folder is ignored.
RESERVED_CONTENT_NAMES = frozenset({
    _CONFIG.labels_dir, _CONFIG.calibration_corners_dir, _CONFIG.suggestions_dir,
    "corners", "calibration_corners", "annotations", "masks", "output", "outputs", "results",
})

# The image channels: the subfolders that make a folder a dataset, and the one channel
# vocabulary of labels, suggestions, calibration corners and detection results. Visible
# first, the order the label summary and report list them in.
CHANNEL_DIR_NAMES = ("visible", "lwir")

# Subfolders a dataset manages itself: never companion data dirs, never walked for child datasets.
MANAGED_SUBDIRS = frozenset({*CHANNEL_DIR_NAMES, _CONFIG.to_delete_dir,
                             _CONFIG.calibration_corners_dir, _CONFIG.labels_dir})

# Paths inside a dataset whose mtimes make up its workspace-table signature: the cache files,
# and the folders whose entries change when an image moves or a label, suggestion, autolabel
# run or corner file is written (save_yaml renames onto the target, so even a rewrite of an
# existing file updates its folder). A GUI or CLI writing any of them refreshes the table.
WORKSPACE_SIGNATURE_PATHS: Tuple[str, ...] = (
    _CONFIG.dataset_cache_filename,
    _CONFIG.labels_summary_cache_filename,
    *CHANNEL_DIR_NAMES,
    _CONFIG.to_delete_dir,
    *(f"{_CONFIG.to_delete_dir}/{name}" for name in (*CHANNEL_DIR_NAMES, "reasons")),
    _CONFIG.labels_dir,
    *(f"{_CONFIG.labels_dir}/{name}" for name in CHANNEL_DIR_NAMES),
    f"{_CONFIG.labels_dir}/{_CONFIG.autolabel_runs_filename}",
)

# Folders whose every subfolder's mtime is part of the signature too: the per-image files of a
# nested local base ("seq1/IMG_001") go to a subfolder (calibration/seq1/IMG_001.yaml), whose
# own mtime is the only one a write there changes. Listing them is the signature's main cost:
# about 7 ms per dataset with 7000 suggestion and corner files (local disk, warm cache), more
# on a slow network disk; the files themselves cost no stat where the filesystem reports d_type
# (workspace_inspector._subfolder_tree).
WORKSPACE_SIGNATURE_TREES: Tuple[str, ...] = (
    f"{_CONFIG.labels_dir}/{_CONFIG.suggestions_dir}",
    _CONFIG.calibration_corners_dir,
)


def is_system_dir_name(name: str) -> bool:
    """Return True for a tool or trash folder name (case-insensitive): skipped silently."""
    return name.lower() in SYSTEM_DIR_NAMES


def is_reserved_dir_name(name: str) -> bool:
    """Return True for a system or reserved content folder name (case-insensitive)."""
    lowered = name.lower()
    return lowered in SYSTEM_DIR_NAMES or lowered in RESERVED_CONTENT_NAMES


def reserved_name_reason(name: str) -> str:
    """Return the user-facing text explaining why a reserved-name folder is ignored."""
    return (f"name is reserved ({name.lower()!r} is a reserved folder name). "
            f"Rename the folder to include it.")


def _is_folder(path: Path) -> bool:
    """Path.is_dir, False also when it cannot be checked (a parent folder that cannot be
    entered): such a folder is not looked into, as _walk_dataset_dirs skips one it cannot
    list, and one folder never stops the scan of a whole workspace."""
    try:
        return path.is_dir()
    except OSError:
        return False


def has_channel_dir(path: Path) -> bool:
    """Return True if path has an lwir/ or a visible/ subfolder (a dataset, maybe incomplete)."""
    return any(_is_folder(path / name) for name in CHANNEL_DIR_NAMES)


def is_dataset_dir(path: Path) -> bool:
    """Return True if path is a dataset: a non-reserved folder with lwir/ and visible/."""
    if is_reserved_dir_name(path.name):
        return False
    return all(_is_folder(path / name) for name in CHANNEL_DIR_NAMES)


def is_reserved_dataset_dir(path: Path) -> bool:
    """Return True if path has lwir/ and visible/ but is not a dataset because its name is reserved."""
    return (is_reserved_dir_name(path.name)
            and all(_is_folder(path / name) for name in CHANNEL_DIR_NAMES))


def _list_subdirs(path: Path) -> List[Path]:
    """Return the sorted subfolders of path (symlinks to folders included).

    os.scandir + DirEntry.is_dir() uses the d_type from the listing, so files in large
    companion folders (lidar_range/, odom/...) cost no stat each.
    """
    with os.scandir(path) as entries:
        return sorted(Path(entry.path) for entry in entries if entry.is_dir())


def _walk_dataset_dirs(root: Path) -> Iterator[Path]:
    """Yield the descendant datasets of root (root excluded) that hold no child dataset, lazily.

    The one enumeration rule: a dataset that also holds child datasets is a collection, so
    only its children are yielded, never the dataset itself. Symlinked folders are followed
    and visited once per resolved path, so a symlink loop terminates and a dataset symlinked
    into a collection is still found. Reserved names are skipped, and a dataset's managed
    subfolders (lwir/, visible/, labels/...) are never listed; its other subfolders are,
    because a dataset can also hold child datasets.
    """
    visited = set()

    def walk(current: Path) -> Iterator[Path]:
        try:
            resolved = current.resolve()
        except OSError:
            return
        if resolved in visited:
            return
        visited.add(resolved)

        is_dataset = is_dataset_dir(current)
        try:
            children = _list_subdirs(current)
        except OSError:
            children = []
        has_child_dataset = False
        for child in children:
            if is_reserved_dir_name(child.name):
                continue
            if is_dataset and child.name in MANAGED_SUBDIRS:
                continue
            for found in walk(child):
                has_child_dataset = True
                yield found
        if is_dataset and current != root and not has_child_dataset:
            yield current

    yield from walk(root)


def iter_dataset_dirs(root: Path) -> List[Path]:
    """Return the sorted descendant datasets of root (root excluded); a dataset with child
    datasets is not listed, its children are."""
    if not root.is_dir():
        return []
    return sorted(_walk_dataset_dirs(root))


def is_collection_dir(path: Path) -> bool:
    """Return True if path holds at least one descendant dataset (stops at the first one)."""
    if not path.is_dir():
        return False
    return any(True for _ in _walk_dataset_dirs(path))


def classify_path(path: Path) -> Optional[str]:
    """Return 'collection', 'dataset' or None. A dataset with child datasets is a collection."""
    if not path.is_dir():
        return None
    if is_collection_dir(path):
        return "collection"
    if is_dataset_dir(path):
        return "dataset"
    return None


@dataclass(frozen=True)
class WorkspaceLayout:
    """The datasets of a workspace, grouped by top-level folder.

    standalone: top-level datasets without child datasets, sorted.
    collections: top-level folder name -> its descendant datasets (any depth), sorted by name.
    skipped_reserved: top-level folders ignored because their name is a reserved content name
    (system and trash folders are skipped silently and not listed).
    """
    standalone: List[Path]
    collections: Dict[str, List[Path]]
    skipped_reserved: List[str]

    def dataset_dirs(self) -> List[Path]:
        """Return every dataset of the workspace: the standalone ones and every collection child."""
        children = [child for collection in self.collections.values() for child in collection]
        return sorted(self.standalone + children)


def discover_workspace(workspace_dir: Path) -> WorkspaceLayout:
    """Classify the top-level folders of a workspace (the workspace root itself never counts).

    A top-level folder with descendant datasets is a collection (even if it is a dataset too);
    otherwise it is a standalone dataset if is_dataset_dir. Every workspace enumeration (table
    scanners, signature, sweeps, resets, label report) uses this; open_datasets on a workspace
    root walks the same rule, so they all list the same datasets.
    """
    standalone: List[Path] = []
    collections: Dict[str, List[Path]] = {}
    skipped_reserved: List[str] = []
    for entry in _list_subdirs(workspace_dir):
        if is_reserved_dir_name(entry.name):
            if not is_system_dir_name(entry.name):
                skipped_reserved.append(entry.name)
            continue
        children = iter_dataset_dirs(entry)
        if children:
            collections[entry.name] = children
        elif is_dataset_dir(entry):
            standalone.append(entry)
    return WorkspaceLayout(standalone=standalone, collections=collections,
                           skipped_reserved=skipped_reserved)


def namespaced_base(child_key: str, local_base: str) -> str:
    """The viewer's name of an image: "<child key>/<local base>" inside a collection, the
    local base itself for a lone dataset (child key ''). split_namespaced_base splits it."""
    return f"{child_key}/{local_base}" if child_key else local_base


def split_namespaced_base(base: str, child_keys: Iterable[str]) -> Optional[Tuple[str, str]]:
    """Split a collection base "<child key>/<local base>" into (child key, local base).

    Child keys and local bases may both contain '/' (nested child folders, images in
    subfolders), so the longest child key k with base.startswith(k + "/") wins. Returns
    None when no child key matches or the local base would be empty.
    """
    matches = [key for key in child_keys if base.startswith(key + "/") and len(base) > len(key) + 1]
    if not matches:
        return None
    child_key = max(matches, key=len)
    return child_key, base[len(child_key) + 1:]
