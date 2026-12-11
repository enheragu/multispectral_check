"""Label summary derivation — scan label YAML files on disk and produce counts.

Mirrors the pattern of ``summary_derivation.py`` for the main dataset cache.
The produced dict is written to ``.labels_summary_cache.yaml`` at dataset root
and can be aggregated across datasets for workspace-level reports.

Principle: the cache is **derived**, not authoritative.  Individual per-image
label YAML files under ``labels/{channel}/`` are the source of truth.

Only the dataset's active images count (``list_channel_bases``: images moved to
the trash folder are left out, with their labels and suggestions). Besides the
label counts, ``review.by_class`` gives the detector suggestions per class and
status (``{class_id: {status: n}}``, SuggestionStore.review_counts; a suggestion whose
label a person gave another class counts as ``reclassified``). ``class_names``
names every class counted (labelled or suggested) from the schema.

The cache records which images were active (``active_images_digest``); a cache whose
digest differs from the dataset's current active images is a miss. So trashing,
restoring or adding images needs no invalidation call of its own, whichever code
path or process moves the files.
"""
from __future__ import annotations

import hashlib
import random
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from common.log_utils import log_debug, log_warning
from common.provenance import now_iso
from common.yaml_utils import load_yaml, save_yaml, yaml_bases
from config import get_config

from backend.dataset_loader import list_channel_bases
from backend.services import dataset_lock
from backend.services.dataset_lock import LockState, LockUnavailableError
from backend.services.labels.label_types import LABEL_CHANNELS, LABEL_SOURCES, LabelConfig, resolve_labels_config
from backend.services.labels.suggestion_store import SuggestionFileError, SuggestionStore

# ---------------------------------------------------------------------------
# Types returned by derivation
# ---------------------------------------------------------------------------
LabelsSummaryDict = Dict[str, Any]

# Chart histogram/grid parameters
_GRID_CELLS = 50       # N×N cells for position and size heatmaps
_MAX_BBOX_SAMPLES = 4000  # reservoir sample cap for bbox overlay plot

# How many times each dataset's cache was invalidated in this process (resolved dataset folder
# -> count). A summary is cached only if no invalidation came while it was derived: one that
# came may be a label or suggestion write the derivation did not read. _CACHE_LOCK guards the
# counts and holds the check and the cache write together.
_invalidations: Dict[Path, int] = {}
_CACHE_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_labels_summary(
    dataset_path: Path,
    *,
    config_path: Optional[Path] = None,
    force: bool = False,
    persist: bool = True,
    review: bool = True,
) -> LabelsSummaryDict:
    """Label summary of one dataset: its cache, else derived from the label files.

    The single cache-then-derive path: every summary or label total goes through it.

    Args:
        dataset_path: Root of the dataset directory.
        config_path: Label schema the user chose (see derive_labels_summary_from_disk).
        force: Ignore the cache and derive again.
        persist: Write the derived summary to the cache. Only when the dataset has
            labels or suggestions (a dataset with neither gets no cache file, and a
            stale one is removed) and no other process holds the dataset (dataset_lock),
            so a summary is never written while a CLI rewrites its labels. False writes
            nothing: the workspace scans hold no lock and stay write-free.
        review: Count the suggestions too (``review.by_class``). False, for a caller
            that reads only the label counts, skips reading the suggestion files on a
            cache miss; such a summary has empty review counts and is never cached.
    """
    # Without a labels folder the summary is empty whatever the images: skip listing them
    has_labels = (dataset_path / get_config().labels_dir).is_dir()
    active_bases = _active_bases(dataset_path) if has_labels else set()
    if not force:
        cached = load_labels_summary_cache(dataset_path, active_bases=active_bases)
        if cached is not None:
            return cached
    key = Path(dataset_path).resolve()
    with _CACHE_LOCK:
        invalidations = _invalidations.get(key, 0)
    summary = derive_labels_summary_from_disk(dataset_path, config_path=config_path,
                                              active_bases=active_bases, review=review)
    if persist and review and _may_write(dataset_path):
        if summary["total_annotations"] > 0 or summary["review"]["by_class"]:
            with _CACHE_LOCK:
                if _invalidations.get(key, 0) == invalidations:
                    _save_labels_summary_cache(dataset_path, summary)
                else:
                    log_debug(f"Labels summary of {dataset_path.name} not cached: its labels or "
                              "suggestions changed while it was derived", "LABEL_SUMMARY")
        else:
            invalidate_labels_summary_cache(dataset_path)
    return summary


def summarize_datasets(
    dataset_paths: Iterable[Path],
    *,
    config_path: Optional[Path] = None,
    force: bool = False,
) -> LabelsSummaryDict:
    """Merged label summary of several datasets (a collection or a workspace).

    Each dataset's summary comes from get_labels_summary; a collection keeps no
    summary cache of its own.
    """
    return merge_labels_summaries([
        get_labels_summary(path, config_path=config_path, force=force) for path in dataset_paths
    ])


def derive_labels_summary_from_disk(
    dataset_path: Path,
    config_path: Optional[Path] = None,
    *,
    active_bases: Optional[Set[str]] = None,
    review: bool = True,
) -> LabelsSummaryDict:
    """Scan ``labels/`` on disk and return a summary dict.

    The function reads the ``labels/{channel}/*.yaml`` file of every active image
    (one in ``list_channel_bases`` of either channel; a trashed image is left out)
    and aggregates counts **and** chart data (size histograms + position heatmap
    grid), plus the review counts of the suggestions of those images
    (``review.by_class``, with the classes of the labels read). A suggestion file that
    cannot be read leaves the review counts of the dataset empty, with a warning.
    Each file is parsed by ``label_storage.read_label_file`` (the rule LabelStorage
    uses), so files written by older versions are migrated and only schema
    attributes are counted. It keeps no ``LabelStorage`` (no in-memory state), so
    it can safely be called from background threads or when no service is active.
    A file that cannot be read (LabelFileError) is skipped with a warning.

    Bbox values are already normalised [0,1] centre-xywh in the YAML files,
    so no image dimensions are needed.

    Args:
        dataset_path: Root of the dataset directory.
        config_path: Optional label schema the user chose. A workspace
            ``labels_config.yaml`` found walking up from the dataset wins over it
            (see ``resolve_labels_config``).
        active_bases: The dataset's active images (``_active_bases``), when the
            caller already listed them.
        review: Count the suggestions (``review.by_class``); False leaves them empty
            and reads no suggestion file.
    """
    # label_storage imports this module (cache invalidation after every write)
    from backend.services.labels.label_storage import LabelFileError, read_label_file

    labels_dir = dataset_path / get_config().labels_dir
    summary = _empty_labels_summary()
    if active_bases is None:
        active_bases = _active_bases(dataset_path)
    summary["active_images_digest"] = _active_images_digest(active_bases)

    if not labels_dir.is_dir():
        _stamp(summary)
        return summary

    # Load class name map from the schema that applies to this dataset
    name_map = _load_class_name_map(labels_dir, config_path=config_path)
    # (base, channel) -> {label id: class id}, for the review counts (reclassified suggestions)
    label_classes: Dict[Tuple[str, str], Dict[int, str]] = {}

    for channel in LABEL_CHANNELS:
        channel_dir = labels_dir / channel
        if not channel_dir.is_dir():
            continue
        for base in yaml_bases(channel_dir):
            if base not in active_bases:
                continue
            yaml_path = channel_dir / f"{base}.yaml"
            try:
                labels = read_label_file(yaml_path)
            except LabelFileError as exc:
                log_warning(f"{exc} (skipped in the label summary)", "LABEL_SUMMARY")
                continue
            if labels is None or labels.is_empty():
                continue
            label_classes[(base, channel)] = {ann.annotation_id: ann.class_id for ann in labels.annotations}

            summary["images_labeled"][channel] += 1

            for ann in labels.annotations:
                source = ann.source.value
                class_id = ann.class_id

                summary["total_annotations"] += 1
                summary["by_channel"][channel] = summary["by_channel"].get(channel, 0) + 1
                summary["by_source"][source] = summary["by_source"].get(source, 0) + 1

                # Per-class bucket
                cls_bucket = summary["by_class"].setdefault(class_id, _empty_class_bucket())
                cls_bucket["name"] = name_map.get(class_id)
                cls_bucket["total"] += 1
                cls_bucket["by_source"][source] = cls_bucket["by_source"].get(source, 0) + 1
                cls_bucket["by_channel"][channel] = cls_bucket["by_channel"].get(channel, 0) + 1

                # Attribute value distribution (attributes hold schema attributes only)
                for attr_name, attr_val in ann.attributes.items():
                    if attr_val in (None, "", "unknown"):
                        continue
                    attr_bucket = cls_bucket["attributes"].setdefault(attr_name, {})
                    val_str = str(attr_val)
                    attr_bucket[val_str] = attr_bucket.get(val_str, 0) + 1

                # Chart data — 2-D grids + bbox samples (bbox is normalised [cx, cy, w, h])
                if len(ann.bbox) == 4:
                    cx, cy, w, h = (float(v) for v in ann.bbox)
                    idx = summary["total_annotations"]  # already incremented
                    _accumulate_charts(summary["charts"], cx, cy, w, h, idx)
                    cls_idx = cls_bucket["total"]        # already incremented
                    _accumulate_charts(cls_bucket["charts"], cx, cy, w, h, cls_idx)

    try:
        if review:
            summary["review"]["by_class"] = SuggestionStore(dataset_path).review_counts(active_bases, label_classes)
    except SuggestionFileError as exc:
        log_warning(f"{exc} (no review counts in the label summary)", "LABEL_SUMMARY")
    summary["class_names"] = {
        class_id: name_map[class_id]
        for class_id in {*summary["by_class"], *summary["review"]["by_class"]}
        if name_map.get(class_id)
    }

    _stamp(summary)
    return summary


def load_labels_summary_cache(
    dataset_path: Path,
    *,
    active_bases: Optional[Set[str]] = None,
) -> Optional[LabelsSummaryDict]:
    """Load cached summary from disk (fast path).  Returns *None* on miss.

    A cache without ``review`` (written before the review counts existed) is a miss,
    and so is one derived from another set of active images (``active_images_digest``:
    images were trashed, restored or added since). *active_bases* are the dataset's
    active images when the caller already listed them (``_active_bases``).
    """
    cache_path = dataset_path / get_config().labels_summary_cache_filename
    if not cache_path.exists():
        return None
    try:
        data = load_yaml(cache_path)
    except Exception as exc:  # noqa: BLE001
        log_warning(f"Failed to load labels summary cache: {exc}", "LABEL_SUMMARY")
        return None
    if not (isinstance(data, dict) and "total_annotations" in data and "review" in data):
        return None
    if active_bases is None:
        active_bases = _active_bases(dataset_path)
    if data.get("active_images_digest") != _active_images_digest(active_bases):
        log_debug(f"Labels summary cache of {dataset_path.name} is for other active images",
                  "LABEL_SUMMARY")
        return None
    return data


def _save_labels_summary_cache(dataset_path: Path, summary: LabelsSummaryDict) -> None:
    """Persist summary to disk (only through get_labels_summary). A summary that could not be
    written (save_yaml logged why) is derived again by the next request."""
    cache_path = dataset_path / get_config().labels_summary_cache_filename
    if save_yaml(cache_path, summary):
        log_debug(f"Saved labels summary cache for {dataset_path.name}", "LABEL_SUMMARY")
    else:
        log_warning(f"Labels summary cache of {dataset_path.name} not saved: derived again next time",
                    "LABEL_SUMMARY")


def invalidate_labels_summary_cache(dataset_path: Path) -> None:
    """Delete the dataset's cached label summary so the next request derives it again.

    Called by LabelStorage after every label write. A collection keeps no summary cache
    of its own (it merges its children's), so invalidating the child dataset is enough. A
    summary being derived meanwhile is then not cached (get_labels_summary).
    """
    key = Path(dataset_path).resolve()
    with _CACHE_LOCK:
        _invalidations[key] = _invalidations.get(key, 0) + 1
    cache_path = dataset_path / get_config().labels_summary_cache_filename
    try:
        cache_path.unlink()
    except FileNotFoundError:
        return
    except OSError as exc:
        log_warning(f"Failed to invalidate labels summary cache {cache_path}: {exc}", "LABEL_SUMMARY")
        return
    log_debug(f"Invalidated labels summary cache: {dataset_path.name}", "LABEL_SUMMARY")


def merge_labels_summaries(summaries: List[LabelsSummaryDict]) -> LabelsSummaryDict:
    """Merge multiple per-dataset summaries into one aggregate.

    Used for workspace-level reports — sums all numeric fields, merges
    per-class buckets and review counts, and sums chart histograms/grids
    element-wise.
    """
    merged = _empty_labels_summary()
    for s in summaries:
        merged["total_annotations"] += s.get("total_annotations", 0)
        for ch in LABEL_CHANNELS:
            merged["images_labeled"][ch] += s.get("images_labeled", {}).get(ch, 0)
            merged["by_channel"][ch] += s.get("by_channel", {}).get(ch, 0)
        for src in LABEL_SOURCES:
            merged["by_source"][src] += s.get("by_source", {}).get(src, 0)
        for class_id, name in s.get("class_names", {}).items():
            merged["class_names"].setdefault(class_id, name)
        for class_id, statuses in s.get("review", {}).get("by_class", {}).items():
            dest_statuses = merged["review"]["by_class"].setdefault(class_id, {})
            for status, count in statuses.items():
                dest_statuses[status] = dest_statuses.get(status, 0) + count
        # Global charts
        _merge_charts(merged["charts"], s.get("charts", {}))
        for class_id, cls_bucket in s.get("by_class", {}).items():
            dest = merged["by_class"].setdefault(class_id, _empty_class_bucket())
            # Prefer non-None name
            if cls_bucket.get("name") and not dest.get("name"):
                dest["name"] = cls_bucket["name"]
            dest["total"] += cls_bucket.get("total", 0)
            for src in LABEL_SOURCES:
                dest["by_source"][src] += cls_bucket.get("by_source", {}).get(src, 0)
            for ch in LABEL_CHANNELS:
                dest["by_channel"][ch] += cls_bucket.get("by_channel", {}).get(ch, 0)
            for attr_name, val_counts in cls_bucket.get("attributes", {}).items():
                attr_dest = dest["attributes"].setdefault(attr_name, {})
                for val, cnt in val_counts.items():
                    attr_dest[val] = attr_dest.get(val, 0) + cnt
            # Per-class charts
            _merge_charts(dest["charts"], cls_bucket.get("charts", {}))
    _stamp(merged)
    return merged


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

def _empty_charts() -> Dict[str, Any]:
    """Return empty chart data structure.

    ``position_grid``
        *_GRID_CELLS × _GRID_CELLS* 2-D array counting bbox **centre**
        density.  Row = y-bin, Col = x-bin, both in normalised [0, 1).

    ``size_wh_grid``
        *_GRID_CELLS × _GRID_CELLS* 2-D array counting bbox **size**
        density.  Row = height-bin (top=small), Col = width-bin (left=small).

    ``bbox_samples``
        Up to *_MAX_BBOX_SAMPLES* randomly-sampled ``[cx, cy, w, h]``
        entries (reservoir sampling) for the overlay plot.
    """
    return {
        "position_grid": [[0] * _GRID_CELLS for _ in range(_GRID_CELLS)],
        "size_wh_grid": [[0] * _GRID_CELLS for _ in range(_GRID_CELLS)],
        "bbox_samples": [],
    }


def _empty_labels_summary() -> LabelsSummaryDict:
    return {
        "total_annotations": 0,
        "images_labeled": {ch: 0 for ch in LABEL_CHANNELS},
        "by_channel": {ch: 0 for ch in LABEL_CHANNELS},
        "by_source": {src: 0 for src in LABEL_SOURCES},
        "by_class": {},
        "review": {"by_class": {}},
        "class_names": {},
        "charts": _empty_charts(),
    }


def _empty_class_bucket() -> Dict[str, Any]:
    return {
        "name": None,
        "total": 0,
        "by_source": {src: 0 for src in LABEL_SOURCES},
        "by_channel": {ch: 0 for ch in LABEL_CHANNELS},
        "attributes": {},
        "charts": _empty_charts(),
    }


def _accumulate_charts(
    charts: Dict[str, Any],
    cx: float, cy: float, w: float, h: float,
    ann_index: int,
) -> None:
    """Accumulate one bbox into chart grids and bbox sample reservoir.

    Args:
        charts: The ``charts`` sub-dict to update (global or per-class).
        cx, cy: Normalised centre coordinates [0, 1].
        w, h: Normalised width/height [0, 1].
        ann_index: Running annotation counter (1-based) for reservoir sampling.
    """
    n = _GRID_CELLS

    # Position grid — centre density
    col = min(int(cx * n), n - 1)
    row = min(int(cy * n), n - 1)
    if 0 <= row < n and 0 <= col < n:
        charts["position_grid"][row][col] += 1

    # Size w×h grid — width on x, height on y
    wc = min(int(w * n), n - 1)
    hc = min(int(h * n), n - 1)
    if 0 <= hc < n and 0 <= wc < n:
        charts["size_wh_grid"][hc][wc] += 1

    # Bbox samples — reservoir sampling (Vitter's Algorithm R)
    samples = charts["bbox_samples"]
    entry = [round(cx, 4), round(cy, 4), round(w, 4), round(h, 4)]
    if len(samples) < _MAX_BBOX_SAMPLES:
        samples.append(entry)
    else:
        j = random.randint(0, ann_index - 1)
        if j < _MAX_BBOX_SAMPLES:
            samples[j] = entry


def _merge_charts(dest: Dict[str, Any], src: Dict[str, Any]) -> None:
    """Merge *src* chart bins into *dest* element-wise."""
    if not src:
        return
    # Merge 2-D grids (position_grid, size_wh_grid)
    for key in ("position_grid", "size_wh_grid"):
        s_grid = src.get(key, [])
        d_grid = dest.get(key)
        if not s_grid:
            continue
        if d_grid is None:
            dest[key] = [list(row) for row in s_grid]
            continue
        for r, s_row in enumerate(s_grid):
            if r < len(d_grid):
                for c, v in enumerate(s_row):
                    if c < len(d_grid[r]):
                        d_grid[r][c] += v
    # Merge bbox samples — concatenate then downsample if over cap
    s_samples = src.get("bbox_samples", [])
    d_samples = dest.setdefault("bbox_samples", [])
    d_samples.extend(s_samples)
    if len(d_samples) > _MAX_BBOX_SAMPLES:
        random.shuffle(d_samples)
        del d_samples[_MAX_BBOX_SAMPLES:]


def _active_bases(dataset_path: Path) -> Set[str]:
    """The dataset's active (non-trashed) image bases, of either channel."""
    return set().union(*(list_channel_bases(dataset_path, channel) for channel in LABEL_CHANNELS))


def _active_images_digest(active_bases: Iterable[str]) -> str:
    """Digest of a set of active image bases (the cache's ``active_images_digest``)."""
    return hashlib.sha1("\n".join(sorted(active_bases)).encode("utf-8")).hexdigest()


def _stamp(d: Dict[str, Any]) -> None:
    d["last_updated"] = now_iso()


def _may_write(dataset_path: Path) -> bool:
    """Whether a summary cache may be written into the dataset: no other process holds it."""
    try:
        state, holder = dataset_lock.probe(dataset_path)
    except LockUnavailableError as exc:
        log_debug(f"Not caching the labels summary of {dataset_path.name}: {exc}", "LABEL_SUMMARY")
        return False
    if state in (LockState.FREE, LockState.HELD_HERE):
        return True
    holder_text = holder.describe() if holder else "another process"
    log_debug(f"Not caching the labels summary of {dataset_path.name}: held by {holder_text}",
              "LABEL_SUMMARY")
    return False


def _load_class_name_map(
    labels_dir: Path,
    config_path: Optional[Path] = None,
) -> Dict[str, Optional[str]]:
    """Class id→name from the schema that applies to the dataset; {} without a readable one.

    The schema is chosen by ``resolve_labels_config`` starting at the dataset
    (``labels_dir.parent``), with *config_path* as the preferred schema. An unreadable
    schema is logged with LabelConfig.from_yaml's message.
    """
    path = resolve_labels_config(labels_dir.parent, config_path)
    if path is None:
        return {}
    try:
        config = LabelConfig.from_yaml(path)
    except ValueError as exc:
        log_warning(f"Label summary without class names: {exc}", "LABEL_SUMMARY")
        return {}
    return {class_id: cls_def.name for class_id, cls_def in config.classes.items()}
