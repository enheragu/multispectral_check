"""Suggestion files and the autolabel run registry of one dataset.

The only code that knows their layout and format:

    dataset/
    └── labels/
        ├── autolabel_runs.yaml     # run registry (config.autolabel_runs_filename)
        └── suggestions/            # config.suggestions_dir
            └── {base}.yaml         # both channels of the image in one file

Image subfolders are kept (base ``sub/0001`` -> ``suggestions/sub/0001.yaml``), but
there are never per-channel folders, so ``suggestions/`` cannot look like a dataset.
The registry lives outside ``suggestions/``: clearing the suggestions never removes a
run, and a run is pruned only when no label and no suggestion cites it.

Concurrency:
    Every write is a read-modify-write of the file on disk, written atomically
    (``save_yaml``). A module-level threading.Lock per file serialises it between
    the threads of one process, across every SuggestionStore instance. Exclusion
    between processes comes from the per-dataset lock (dataset_lock): only a
    process holding the dataset writes its suggestion files or its run registry.

Reads are cached and checked against the file's stamp (``file_stamp``: inode, mtime,
size), so a file rewritten by another thread or process is read again, even within
one mtime tick. A file that exists but cannot be read raises SuggestionFileError and
is never overwritten.
"""
from __future__ import annotations

import dataclasses
import threading
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Set, Tuple

from common.log_utils import log_debug, log_error
from common.yaml_utils import YamlReadError, file_stamp, load_yaml, save_yaml, yaml_bases
from config import get_config

from backend.services.labels.label_types import (
    LABEL_CHANNELS, REVIEW_RECLASSIFIED, ImageSuggestions, Suggestion, SuggestionRun,
)

# Channel folder names a base may never contain (they would make suggestions/ a dataset).
_CHANNEL_NAMES = frozenset(LABEL_CHANNELS)
# Format of the time part of a run id (from SuggestionRun.started).
_RUN_ID_TIME_FORMAT = "%Y%m%d-%H%M"
# Characters of the label schema sha256 kept in a run id.
_RUN_ID_SHA_CHARS = 6

# One lock per file (resolved path), shared by every store of the process. Entries are
# never removed: a lock is a few bytes and a dataset has a bounded number of files.
_FILE_LOCKS: Dict[Path, threading.Lock] = {}
_FILE_LOCKS_GUARD = threading.Lock()


class SuggestionFileError(Exception):
    """A suggestion file or the run registry exists but cannot be read; it is never overwritten."""

    def __init__(self, path: Path, cause: Exception) -> None:
        super().__init__(f"Cannot read suggestion file {path}: {cause}")
        self.path = Path(path)
        self.cause = cause


def _file_lock(path: Path) -> threading.Lock:
    """The process-wide lock of *path*."""
    key = path.resolve()
    with _FILE_LOCKS_GUARD:
        lock = _FILE_LOCKS.get(key)
        if lock is None:
            lock = _FILE_LOCKS[key] = threading.Lock()
        return lock


def _read_mapping(path: Path) -> Optional[Dict[str, Any]]:
    """Top-level mapping of *path*; None when the file is absent or empty.

    Raises:
        YamlReadError: the file exists but cannot be read or parsed.
    """
    try:
        return load_yaml(path, strict=True) or None
    except FileNotFoundError:
        return None


def _write_mapping(path: Path, data: Dict[str, Any]) -> None:
    """Write *data* to *path* atomically, creating its folder.

    Raises:
        OSError: the file could not be written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if not save_yaml(path, data):
        raise OSError(f"Cannot write {path}")


class SuggestionStore:
    """Reads and writes the suggestion files and run registry of a single dataset.

    Thread Safety: every write holds the file's process-wide lock; load() and the
    other reads may run from any thread.
    """

    def __init__(self, dataset_path: Path) -> None:
        """Initialize the store of a dataset (the folder that holds ``labels/``)."""
        config = get_config()
        self.dataset_path = Path(dataset_path)
        labels_dir = self.dataset_path / config.labels_dir
        self._suggestions_dir = labels_dir / config.suggestions_dir
        self._runs_path = labels_dir / config.autolabel_runs_filename
        # base -> (file stamp when read or written, its suggestions)
        self._cache: Dict[str, Tuple[Any, ImageSuggestions]] = {}
        # (file stamp, run id -> run) of the registry
        self._runs_cache: Optional[Tuple[Any, Dict[str, SuggestionRun]]] = None

    # =========================================================================
    # Suggestion files
    # =========================================================================

    def path_for(self, base: str) -> Path:
        """Path of the suggestion file of an image (``labels/suggestions/<base>.yaml``).

        Raises:
            ValueError: *base* is empty, absolute, climbs with ``..`` or has a
                channel folder name (visible, lwir) as a component.
        """
        parts = PurePosixPath(base).parts
        if (not parts or PurePosixPath(base).is_absolute() or ".." in parts
                or _CHANNEL_NAMES.intersection(parts)):
            raise ValueError(f"Invalid image base for a suggestion file: {base!r}")
        return self._suggestions_dir / f"{base}.yaml"

    def load(self, base: str) -> ImageSuggestions:
        """Suggestions of an image (empty when it has no file); treat the result as read-only.

        Read again whenever the file changed since the last read or write.

        Raises:
            SuggestionFileError: the file exists but cannot be read (logged; never cached).
        """
        path = self.path_for(base)
        stamp = file_stamp(path)
        cached = self._cache.get(base)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        suggestions = self._read(base, path)
        self._cache[base] = (stamp, suggestions)
        return suggestions

    def update(self, base: str, fn: Callable[[ImageSuggestions], None]) -> ImageSuggestions:
        """Read the image's file from disk, apply *fn* to it and write it back atomically.

        *fn* changes the ImageSuggestions it receives in place. The file is deleted
        when no channel holds a suggestion afterwards. Holds the file's lock throughout,
        so concurrent updates of one image (e.g. its two channels) never lose a change.

        Returns:
            The suggestions as written (empty when the file was deleted).

        Raises:
            SuggestionFileError: the file exists but cannot be read (nothing is written).
            OSError: the file could not be written or deleted.
        """
        path = self.path_for(base)
        with _file_lock(path):
            self._cache.pop(base, None)
            suggestions = self._read(base, path)
            fn(suggestions)
            if suggestions.is_empty():
                if path.exists():
                    path.unlink()
                    log_debug(f"Deleted suggestion file (no suggestions left): {path}", "LABELS")
                suggestions = ImageSuggestions(base=base)  # what reading the absent file gives
            else:
                _write_mapping(path, suggestions.to_dict())
            self._cache[base] = (file_stamp(path), suggestions)
        return suggestions

    def bases(self) -> List[str]:
        """Sorted bases of every suggestion file (hidden files skipped)."""
        return yaml_bases(self._suggestions_dir)

    def clear(
        self,
        bases: Optional[Iterable[str]] = None,
        *,
        keep: Optional[Callable[[str, str, List[Suggestion]], Iterable[Suggestion]]] = None,
    ) -> int:
        """Remove the suggestions of *bases* (every file when None); return how many.

        ``keep(base, channel, suggestions)`` (read under the file's lock) names the
        suggestions of a channel to keep; none when *keep* is None. LabelService keeps
        what a person reviewed, so a later run does not propose it again. The kept ones
        are carried over with their own run (ChannelSuggestions.carried) and the channel
        is left without a run, so it counts as not detected and the next run detects it
        again; a channel left empty is dropped and an empty file deleted. The run registry
        is never touched.
        """
        removed = 0

        def drop(suggestions: ImageSuggestions, base: str) -> None:
            nonlocal removed
            for name in list(suggestions.channels):
                channel = suggestions.channels[name]
                kept = channel.carried(keep(base, name, channel.suggestions)) if keep is not None else []
                removed += len(channel.suggestions) - len(kept)
                if kept:
                    channel.run, channel.suggestions = None, kept
                else:
                    del suggestions.channels[name]

        for base in (self.bases() if bases is None else list(bases)):
            self.update(base, lambda suggestions, base=base: drop(suggestions, base))
        return removed

    def review_counts(
        self,
        active_bases: Iterable[str],
        label_classes: Mapping[Tuple[str, str], Mapping[int, str]],
    ) -> Dict[str, Dict[str, int]]:
        """Suggestion counts per class and status (``{class_id: {status: n}}``), both channels.

        Only the images in *active_bases* count, so suggestions of trashed images
        are left out. An accepted or edited suggestion whose label now has another class
        (Suggestion.is_reclassified) counts under ``REVIEW_RECLASSIFIED``, not under its
        status: the suggested class was wrong. Statuses without suggestions are omitted.

        Args:
            active_bases: The dataset's active images.
            label_classes: Class id of each label by label id, per ``(base, channel)``
                (an image channel absent from it has no readable labels).
        """
        counts: Dict[str, Dict[str, int]] = {}
        for base in sorted(set(active_bases).intersection(self.bases())):
            for name, channel in self.load(base).channels.items():
                classes = label_classes.get((base, name), {})
                for suggestion in channel.suggestions:
                    per_class = counts.setdefault(suggestion.class_id, {})
                    key = REVIEW_RECLASSIFIED if suggestion.is_reclassified(classes) else suggestion.status.value
                    per_class[key] = per_class.get(key, 0) + 1
        return counts

    def _read(self, base: str, path: Path) -> ImageSuggestions:
        """Parse *base*'s file from disk; empty suggestions when it is absent."""
        try:
            data = _read_mapping(path)
            return ImageSuggestions.from_dict(base, data) if data else ImageSuggestions(base=base)
        except (YamlReadError, ValueError, KeyError, TypeError, AttributeError) as exc:
            error = SuggestionFileError(path, exc.cause if isinstance(exc, YamlReadError) else exc)
            log_error(str(error), "LABELS")
            raise error from exc

    # =========================================================================
    # Run registry
    # =========================================================================

    def begin_run(self, run: SuggestionRun) -> str:
        """Append *run* to the registry under a new unique id and return the id.

        The id is ``YYYYmmdd-HHMM-<model key>-<schema sha256[:6]>`` from ``run.started``,
        ``run.model["key"]`` and ``run.config["sha256"]``, with a ``-2``, ``-3``...
        suffix when the registry already has it. ``run.run_id`` is set to it.

        Raises:
            ValueError: the run has no model key or schema sha256, or ``started``
                is not an ISO time.
            SuggestionFileError: the registry exists but cannot be read.
            OSError: the registry could not be written.
        """
        key, sha = run.model.get("key"), run.config.get("sha256")
        if not key or not sha:
            raise ValueError("An autolabel run needs a model key and a label schema sha256")
        stem = (f"{datetime.fromisoformat(run.started).strftime(_RUN_ID_TIME_FORMAT)}"
                f"-{key}-{sha[:_RUN_ID_SHA_CHARS]}")

        def append(runs: Dict[str, SuggestionRun]) -> None:
            run_id, suffix = stem, 1
            while run_id in runs:
                suffix += 1
                run_id = f"{stem}-{suffix}"
            run.run_id = run_id
            runs[run_id] = run

        self._update_runs(append)
        return run.run_id

    def finish_run(self, run_id: str, **fields: Any) -> None:
        """Set *fields* (``finished``, ``images``, ``errors``, ``cancelled``...) of a run.

        Raises:
            KeyError: the registry has no run *run_id*.
            TypeError: a field is not a SuggestionRun field.
        """

        def change(runs: Dict[str, SuggestionRun]) -> None:
            runs[run_id] = dataclasses.replace(runs[run_id], **fields)

        self._update_runs(change)

    def runs(self) -> Dict[str, SuggestionRun]:
        """Every run of the registry by id, oldest first; treat the result as read-only."""
        stamp = file_stamp(self._runs_path)
        if self._runs_cache is not None and self._runs_cache[0] == stamp:
            return self._runs_cache[1]
        runs = self._read_runs()
        self._runs_cache = (stamp, runs)
        return runs

    def prune_runs(self, cited: Set[str]) -> int:
        """Remove the finished runs that neither *cited* nor any suggestion cites; return how many.

        *cited* holds the runs the dataset's labels cite (``provenance.suggestion.run``);
        the store adds the runs its suggestion files cite. A run still in progress
        (``finished`` unset) is kept: it may not have written any suggestion yet. So is a
        run that finished after the listing of the suggestion files began: another process
        (a batch run on the same dataset) may have written files the listing did not see.
        Only the runs already finished before the listing can be pruned, since a run writes
        all its files before it finishes.
        """
        prunable = {r for r, run in self._read_runs().items() if run.finished is not None}
        in_use = set(cited)
        for base in self.bases():
            for channel in self.load(base).channels.values():
                if channel.run:
                    in_use.add(channel.run)
                in_use.update(s.run for s in channel.suggestions if s.run)
        removed = 0

        def prune(runs: Dict[str, SuggestionRun]) -> None:
            nonlocal removed
            for run_id in [r for r in runs if r in prunable and r not in in_use]:
                del runs[run_id]
                removed += 1

        self._update_runs(prune)
        return removed

    def _update_runs(self, fn: Callable[[Dict[str, SuggestionRun]], None]) -> None:
        """Read-modify-write of the registry under its lock (written only when *fn* changed it)."""
        with _file_lock(self._runs_path):
            self._runs_cache = None
            runs = self._read_runs()
            before = [r.to_dict() for r in runs.values()]
            fn(runs)
            after = [r.to_dict() for r in runs.values()]
            if after != before:
                _write_mapping(self._runs_path, {"runs": after})
            self._runs_cache = (file_stamp(self._runs_path), runs)

    def _read_runs(self) -> Dict[str, SuggestionRun]:
        """Parse the registry from disk; empty when it is absent."""
        try:
            data = _read_mapping(self._runs_path) or {}
            runs = [SuggestionRun.from_dict(r) for r in data.get("runs") or []]
            if len({run.run_id for run in runs}) != len(runs):
                raise ValueError("duplicate run ids")
        except (YamlReadError, ValueError, KeyError, TypeError, AttributeError) as exc:
            error = SuggestionFileError(self._runs_path,
                                        exc.cause if isinstance(exc, YamlReadError) else exc)
            log_error(str(error), "LABELS")
            raise error from exc
        return {run.run_id: run for run in runs}
